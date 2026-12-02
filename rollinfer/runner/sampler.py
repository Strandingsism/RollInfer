"""Token sampler decoupled from model forward, supporting batched fast top-p and n=G atomic fork."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from rollinfer.protocol.tito import SamplingParams

# Fast exact nucleus top-p short-circuit width: for real LLMs top-256 covers >99.9% of
# probability mass, avoiding O(V log V) full-vocab sorting while falling back to exact
# full-vocab sort on any row whose top-256 mass < top_p.
_FAST_TOPP_K = 256


def derive_step_seed(base_seed: int, gen_step: int) -> int:
    """Deterministically mix (base_seed, gen_step) via SplitMix64 into a 63-bit seed.

    Ensures consecutive decode steps draw independent pseudorandom tokens while remaining
    100% reproducible across reruns, batch orders, and RETRACT_RESUME continuations.
    """
    if gen_step < 0:
        raise ValueError(f"gen_step must be >= 0, got {gen_step}")
    mask64 = (1 << 64) - 1
    x = ((base_seed & mask64) + ((gen_step + 1) * 0x9E3779B97F4A7C15)) & mask64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64
    x = (x ^ (x >> 31)) & ((1 << 63) - 1)
    return int(x)


def _seed_to_uniform_f32(base_seed: int, gen_step: int) -> float:
    """Map (base_seed, gen_step) deterministically into a float32 uniform value in (0, 1)."""
    h = derive_step_seed(base_seed, gen_step)
    # Use 24 top bits of the 63-bit SplitMix64 hash for exact float32 mantissa uniformity.
    u24 = (h >> 39) & ((1 << 24) - 1)
    return (u24 + 0.5) / float(1 << 24)


@dataclass(frozen=True)
class SampleSpec:
    """Sampling request for a single logits row (num_samples=1 or n=G atomic fork)."""

    params: SamplingParams
    num_samples: int = 1
    return_model_logprobs: bool = False
    # Generation step offset combined with params.seeds via derive_step_seed when > 0.
    gen_step: int = 0


@dataclass
class SampleOutput:
    """Sampled tokens with strictly separated behavior vs raw-model logprobs.

    - sampling_logprobs: exact logprob under the actually executed sampling distribution
      (strictly 0.0 for deterministic greedy temperature==0.0; filtered & scaled
      log_softmax for temperature > 0.0).
    - model_logprobs: optional unscaled, unfiltered raw model log_softmax(logits)
      at the chosen tokens (None for rows where return_model_logprobs=False).
    """

    token_ids: list[torch.Tensor]  # len == B, each [num_samples] int64
    sampling_logprobs: list[torch.Tensor]  # len == B, each [num_samples] float32
    model_logprobs: list[torch.Tensor | None]  # len == B, each [num_samples] float32 | None
    # Optional per-row sampler top-K candidates when return_top_logprobs > 0:
    # ids: [k_i] int32, vals: [k_i] float32, support_complete: bool (True iff k_i covers full support).
    top_logprob_ids: list[torch.Tensor | None] | None = None
    top_logprob_vals: list[torch.Tensor | None] | None = None
    support_complete: list[bool | None] | None = None


def _apply_top_k_top_p(
    scaled_logits: torch.Tensor, top_k: int, top_p: float
) -> torch.Tensor:
    """Exact full-vocab top-k then nucleus top-p filtering on a 1D FP32 logits vector."""
    filtered = scaled_logits
    vocab_size = filtered.shape[-1]

    if 0 < top_k < vocab_size:
        topk_vals, _ = torch.topk(filtered, top_k)
        cutoff = topk_vals[-1]
        filtered = filtered.masked_fill(filtered < cutoff, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token whose cumulative probability crosses top_p.
        remove_sorted = (cum_probs - sorted_probs) >= top_p
        remove_sorted[0] = False
        remove_mask = torch.zeros_like(remove_sorted)
        remove_mask.scatter_(0, sorted_indices, remove_sorted)
        filtered = filtered.masked_fill(remove_mask, float("-inf"))

    return filtered


def _build_uniform_draws(
    specs: list[SampleSpec],
    max_n: int,
    device: torch.device,
) -> torch.Tensor:
    """Build [B, max_n] FP32 uniform draws in (0, 1), honoring per-branch seeds deterministically."""
    bsz = len(specs)
    has_any_seed = any(s.params.seeds is not None for s in specs)
    if not has_any_seed:
        return torch.rand((bsz, max_n), device=device, dtype=torch.float32)

    all_seeded = all(s.params.seeds is not None for s in specs)
    if all_seeded:
        u_rows: list[list[float]] = []
        for s in specs:
            assert s.params.seeds is not None
            row = [_seed_to_uniform_f32(sd, s.gen_step) for sd in s.params.seeds]
            if len(row) < max_n:
                row.extend([0.5] * (max_n - len(row)))
            u_rows.append(row)
        return torch.tensor(u_rows, device=device, dtype=torch.float32)

    u = torch.rand((bsz, max_n), device=device, dtype=torch.float32)
    for i, s in enumerate(specs):
        if s.params.seeds is not None:
            vals = [_seed_to_uniform_f32(sd, s.gen_step) for sd in s.params.seeds]
            u[i, : len(vals)] = torch.tensor(vals, device=device, dtype=torch.float32)
    return u


class Sampler:
    """Model-agnostic batched sampler supporting exact fast top-p and n=G atomic fork."""

    @torch.inference_mode()
    def sample(
        self,
        logits: torch.Tensor,  # [B, vocab_size] float32
        specs: list[SampleSpec],
    ) -> SampleOutput:
        if logits.ndim != 2:
            raise ValueError(
                f"Expected 2D logits [B, V], got shape {tuple(logits.shape)}"
            )
        batch_size, vocab_size = logits.shape
        if len(specs) != batch_size:
            raise ValueError(
                f"len(specs)={len(specs)} must match batch_size={batch_size}"
            )
        if batch_size == 0:
            return SampleOutput(token_ids=[], sampling_logprobs=[], model_logprobs=[])

        for spec in specs:
            if spec.num_samples < 1:
                raise ValueError(f"num_samples must be >= 1, got {spec.num_samples}")
            spec.params.validate(num_branches=spec.num_samples)

        device = logits.device
        out_tokens: list[torch.Tensor | None] = [None] * batch_size
        out_sampling_lps: list[torch.Tensor | None] = [None] * batch_size
        out_model_lps: list[torch.Tensor | None] = [None] * batch_size
        want_any_top_lp = any(spec.params.return_top_logprobs > 0 for spec in specs)
        out_top_ids: list[torch.Tensor | None] | None = (
            [None] * batch_size if want_any_top_lp else None
        )
        out_top_vals: list[torch.Tensor | None] | None = (
            [None] * batch_size if want_any_top_lp else None
        )
        out_support_complete: list[bool | None] | None = (
            [None] * batch_size if want_any_top_lp else None
        )

        greedy_rows: list[int] = []
        sample_rows: list[int] = []
        for row_idx, spec in enumerate(specs):
            if spec.params.temperature == 0.0:
                greedy_rows.append(row_idx)
            else:
                sample_rows.append(row_idx)

        # 1. Batched greedy path (single argmax kernel across all greedy rows).
        if greedy_rows:
            g_logits = (
                logits
                if len(greedy_rows) == batch_size
                else logits.index_select(
                    0, torch.tensor(greedy_rows, dtype=torch.int64, device=device)
                )
            )
            g_argmax = torch.argmax(g_logits, dim=-1).to(torch.int64)  # [G]
            need_raw_idx = [
                i for i, r in enumerate(greedy_rows) if specs[r].return_model_logprobs
            ]
            raw_lp_map: dict[int, torch.Tensor] = {}
            if need_raw_idx:
                idx_t = torch.tensor(need_raw_idx, dtype=torch.int64, device=device)
                sub_raw = g_logits.index_select(0, idx_t).float()
                sub_tok = g_argmax.index_select(0, idx_t)
                sub_lps = F.log_softmax(sub_raw, dim=-1).gather(
                    1, sub_tok.unsqueeze(1)
                ).squeeze(1)
                for j, pos_i in enumerate(need_raw_idx):
                    raw_lp_map[pos_i] = sub_lps[j]

            for pos_i, row_idx in enumerate(greedy_rows):
                n_s = specs[row_idx].num_samples
                tok_val = g_argmax[pos_i : pos_i + 1]
                out_tokens[row_idx] = tok_val.expand(n_s).clone() if n_s > 1 else tok_val
                out_sampling_lps[row_idx] = torch.zeros(
                    (n_s,), dtype=torch.float32, device=device
                )
                if pos_i in raw_lp_map:
                    lp_val = raw_lp_map[pos_i].unsqueeze(0)
                    out_model_lps[row_idx] = lp_val.expand(n_s).clone() if n_s > 1 else lp_val

        # 2. Batched stochastic path (exact top-k / top-p with fast top-256 short-circuit).
        if sample_rows:
            s_specs = [specs[r] for r in sample_rows]
            s_bsz = len(sample_rows)
            s_logits = (
                logits.float()
                if s_bsz == batch_size
                else logits.index_select(
                    0, torch.tensor(sample_rows, dtype=torch.int64, device=device)
                ).float()
            )
            max_n = max(s.num_samples for s in s_specs)
            u_all = _build_uniform_draws(s_specs, max_n, device)

            temps = torch.tensor(
                [s.params.temperature for s in s_specs],
                dtype=torch.float32,
                device=device,
            ).unsqueeze(1)
            scaled = s_logits / temps

            all_unfiltered = all(
                s.params.top_k == -1 and s.params.top_p == 1.0 for s in s_specs
            )
            if all_unfiltered:
                log_dist = F.log_softmax(scaled, dim=-1)
                probs = log_dist.exp()
                cdf = torch.cumsum(probs, dim=-1)
                cdf[:, -1] = 1.0
                sampled_toks = torch.searchsorted(cdf, u_all, right=True).clamp(
                    max=vocab_size - 1
                )
                sampled_lps = log_dist.gather(1, sampled_toks)
                if want_any_top_lp:
                    assert (
                        out_top_ids is not None
                        and out_top_vals is not None
                        and out_support_complete is not None
                    )
                    max_req_k = max(
                        min(s.params.return_top_logprobs, vocab_size) for s in s_specs
                    )
                    if max_req_k > 0:
                        top_vals, top_idx = torch.topk(
                            log_dist, k=max_req_k, dim=-1, sorted=True
                        )
                        top_idx_i32 = top_idx.to(torch.int32)
                        top_vals_f32 = top_vals.to(torch.float32)
                        for i, sp in enumerate(s_specs):
                            req_k = sp.params.return_top_logprobs
                            if req_k > 0:
                                k_i = min(req_k, vocab_size)
                                row_idx = sample_rows[i]
                                out_top_ids[row_idx] = top_idx_i32[i, :k_i]
                                out_top_vals[row_idx] = top_vals_f32[i, :k_i]
                                out_support_complete[row_idx] = k_i == vocab_size
                self._scatter_stochastic_outputs(
                    sample_rows=sample_rows,
                    s_specs=s_specs,
                    s_logits=s_logits,
                    scaled_log_dist_if_identity=log_dist,
                    sampled_toks=sampled_toks,
                    sampled_lps=sampled_lps,
                    out_tokens=out_tokens,
                    out_sampling_lps=out_sampling_lps,
                    out_model_lps=out_model_lps,
                )
            else:
                # Two-stage exact short-circuit: check whether top-K_FAST covers top_p (and top_k)
                # for each row in one batched topk call, avoiding O(V log V) full-vocab sorting.
                k_fast = min(vocab_size, _FAST_TOPP_K)
                probs_full = torch.softmax(scaled, dim=-1)
                topk_probs, topk_idx = torch.topk(
                    probs_full, k=k_fast, dim=-1, sorted=True
                )
                # Prefix sum excluding the last slot guarantees the kept nucleus stays
                # strictly inside [:k_fast - 1] with zero boundary-tie or FP32-sum ambiguity.
                topk_prefix_sums = (
                    topk_probs.sum(dim=-1) - topk_probs[:, -1]
                ).tolist()
                # Check tie-free top_k boundary on CPU only for rows with 0 < top_k < k_fast.
                fast_pos: list[int] = []
                fallback_pos: list[int] = []
                for i, sp in enumerate(s_specs):
                    tk = sp.params.top_k
                    tp = sp.params.top_p
                    tk_ok = tk == -1 or (
                        0 < tk < k_fast
                        and float(topk_probs[i, tk - 1].item())
                        > float(topk_probs[i, tk].item())
                    )
                    if not tk_ok:
                        fallback_pos.append(i)
                        continue
                    if tp >= 1.0:
                        if tk > 0:
                            fast_pos.append(i)
                        else:
                            fallback_pos.append(i)
                    else:
                        if tk > 0:
                            # Restrict sum check to top_k items; renormalized top_p always covered.
                            fast_pos.append(i)
                        elif k_fast == vocab_size or topk_prefix_sums[i] >= tp + 1e-5:
                            fast_pos.append(i)
                        else:
                            fallback_pos.append(i)

                if fast_pos:
                    if len(fast_pos) == s_bsz:
                        f_idx = topk_idx
                        f_probs = topk_probs
                        f_scaled = scaled
                        f_u = u_all
                    else:
                        fp_t = torch.tensor(fast_pos, dtype=torch.int64, device=device)
                        f_idx = topk_idx.index_select(0, fp_t)
                        f_probs = topk_probs.index_select(0, fp_t)
                        f_scaled = scaled.index_select(0, fp_t)
                        f_u = u_all.index_select(0, fp_t)

                    f_specs = [s_specs[i] for i in fast_pos]
                    f_logits = f_scaled.gather(1, f_idx)

                    # Apply per-row top_k mask on [B_fast, k_fast] if any row uses top_k > 0.
                    has_tk = any(s.params.top_k > 0 for s in f_specs)
                    if has_tk:
                        col_arange = torch.arange(k_fast, device=device).unsqueeze(0)
                        tk_row_mask = torch.tensor(
                            [s.params.top_k > 0 for s in f_specs],
                            dtype=torch.bool,
                            device=device,
                        ).unsqueeze(1)
                        tk_limits = torch.tensor(
                            [
                                s.params.top_k if s.params.top_k > 0 else k_fast
                                for s in f_specs
                            ],
                            device=device,
                        ).unsqueeze(1)
                        tk_remove = tk_row_mask & (col_arange >= tk_limits)
                        f_logits = f_logits.masked_fill(tk_remove, float("-inf"))
                        # Recompute sorted probs ONLY for rows that applied top_k > 0;
                        # top_k == -1 rows must keep full-vocab probs for exact top_p.
                        f_probs = torch.where(
                            tk_row_mask,
                            torch.softmax(f_logits, dim=-1),
                            f_probs,
                        )

                    # Apply exact nucleus top_p mask only to rows with 0 < top_p < 1.
                    has_tp = any(0.0 < s.params.top_p < 1.0 for s in f_specs)
                    if has_tp:
                        tp_row_mask = torch.tensor(
                            [0.0 < s.params.top_p < 1.0 for s in f_specs],
                            dtype=torch.bool,
                            device=device,
                        ).unsqueeze(1)
                        tp_thresh = torch.tensor(
                            [s.params.top_p for s in f_specs],
                            dtype=torch.float32,
                            device=device,
                        ).unsqueeze(1)
                        cum_p = torch.cumsum(f_probs, dim=-1)
                        tp_remove = tp_row_mask & ((cum_p - f_probs) >= tp_thresh)
                        tp_remove[:, 0] = False
                        f_logits = f_logits.masked_fill(tp_remove, float("-inf"))

                    kept_log_probs = F.log_softmax(f_logits, dim=-1)
                    kept_probs = kept_log_probs.exp()
                    cdf = torch.cumsum(kept_probs, dim=-1)
                    cdf[:, -1] = 1.0
                    pos_in_k = torch.searchsorted(cdf, f_u, right=True).clamp(
                        max=k_fast - 1
                    )
                    f_toks = f_idx.gather(1, pos_in_k)
                    f_lps = kept_log_probs.gather(1, pos_in_k)

                    self._scatter_stochastic_outputs(
                        sample_rows=[sample_rows[i] for i in fast_pos],
                        s_specs=f_specs,
                        s_logits=(
                            s_logits
                            if len(fast_pos) == s_bsz
                            else s_logits.index_select(
                                0, torch.tensor(fast_pos, dtype=torch.int64, device=device)
                            )
                        ),
                        scaled_log_dist_if_identity=None,
                        sampled_toks=f_toks,
                        sampled_lps=f_lps,
                        out_tokens=out_tokens,
                        out_sampling_lps=out_sampling_lps,
                        out_model_lps=out_model_lps,
                    )

                # Exact full-vocab fallback only for rare rows uncovered by top-K_FAST.
                for i in fallback_pos:
                    row_idx = sample_rows[i]
                    spec = s_specs[i]
                    row_raw = s_logits[i]
                    filtered = _apply_top_k_top_p(
                        scaled[i], top_k=spec.params.top_k, top_p=spec.params.top_p
                    )
                    log_dist_1d = F.log_softmax(filtered, dim=-1)
                    probs_1d = log_dist_1d.exp()
                    cdf_1d = torch.cumsum(probs_1d, dim=-1)
                    cdf_1d[-1] = 1.0
                    u_row = u_all[i, : spec.num_samples]
                    toks = torch.searchsorted(cdf_1d, u_row, right=True).clamp(
                        max=vocab_size - 1
                    )
                    out_tokens[row_idx] = toks.to(torch.int64)
                    out_sampling_lps[row_idx] = log_dist_1d.index_select(0, toks).to(
                        torch.float32
                    )
                    if spec.return_model_logprobs:
                        is_id = (
                            spec.params.temperature == 1.0
                            and spec.params.top_k == -1
                            and spec.params.top_p == 1.0
                        )
                        raw_ld = (
                            log_dist_1d if is_id else F.log_softmax(row_raw, dim=-1)
                        )
                        out_model_lps[row_idx] = raw_ld.index_select(0, toks).to(
                            torch.float32
                        )
                    if spec.params.return_top_logprobs > 0:
                        assert (
                            out_top_ids is not None
                            and out_top_vals is not None
                            and out_support_complete is not None
                        )
                        k_i = min(spec.params.return_top_logprobs, vocab_size)
                        tv, ti = torch.topk(log_dist_1d, k=k_i, dim=-1, sorted=True)
                        out_top_ids[row_idx] = ti.to(torch.int32)
                        out_top_vals[row_idx] = tv.to(torch.float32)
                        out_support_complete[row_idx] = k_i == vocab_size

        return SampleOutput(
            token_ids=[t for t in out_tokens if t is not None],
            sampling_logprobs=[lp for lp in out_sampling_lps if lp is not None],
            model_logprobs=out_model_lps,
            top_logprob_ids=out_top_ids,
            top_logprob_vals=out_top_vals,
            support_complete=out_support_complete,
        )

    @staticmethod
    def _scatter_stochastic_outputs(
        sample_rows: list[int],
        s_specs: list[SampleSpec],
        s_logits: torch.Tensor,
        scaled_log_dist_if_identity: torch.Tensor | None,
        sampled_toks: torch.Tensor,
        sampled_lps: torch.Tensor,
        out_tokens: list[torch.Tensor | None],
        out_sampling_lps: list[torch.Tensor | None],
        out_model_lps: list[torch.Tensor | None],
    ) -> None:
        device = s_logits.device
        need_raw: list[int] = []
        for i, spec in enumerate(s_specs):
            row_idx = sample_rows[i]
            n_s = spec.num_samples
            out_tokens[row_idx] = sampled_toks[i, :n_s].to(torch.int64)
            out_sampling_lps[row_idx] = sampled_lps[i, :n_s].to(torch.float32)
            if spec.return_model_logprobs:
                is_id = (
                    scaled_log_dist_if_identity is not None
                    and spec.params.temperature == 1.0
                    and spec.params.top_k == -1
                    and spec.params.top_p == 1.0
                )
                if is_id:
                    out_model_lps[row_idx] = out_sampling_lps[row_idx].clone()
                else:
                    need_raw.append(i)

        if need_raw:
            idx_t = torch.tensor(need_raw, dtype=torch.int64, device=device)
            raw_ld = F.log_softmax(s_logits.index_select(0, idx_t), dim=-1)
            for j, i in enumerate(need_raw):
                row_idx = sample_rows[i]
                toks = out_tokens[row_idx]
                assert toks is not None
                out_model_lps[row_idx] = raw_ld[j].index_select(0, toks).to(torch.float32)
