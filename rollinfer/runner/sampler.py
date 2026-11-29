"""Token sampler decoupled from model forward, supporting n=G atomic fork."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from rollinfer.protocol.tito import SamplingParams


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


def _apply_top_k_top_p(
    scaled_logits: torch.Tensor, top_k: int, top_p: float
) -> torch.Tensor:
    """Apply top-k then nucleus top-p filtering on a 1D FP32 logits vector."""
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


class Sampler:
    """Independent sampler supporting multi-branch sampling from shared logits rows."""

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
        batch_size = logits.shape[0]
        if len(specs) != batch_size:
            raise ValueError(
                f"len(specs)={len(specs)} must match batch_size={batch_size}"
            )

        out_tokens: list[torch.Tensor] = []
        out_sampling_lps: list[torch.Tensor] = []
        out_model_lps: list[torch.Tensor | None] = []
        device = logits.device

        for row_idx, spec in enumerate(specs):
            if spec.num_samples < 1:
                raise ValueError(f"num_samples must be >= 1, got {spec.num_samples}")
            spec.params.validate(num_branches=spec.num_samples)
            row_logits = logits[row_idx].float()

            if spec.params.temperature == 0.0:
                # Deterministic argmax selects the chosen token with probability 1 (logprob 0.0).
                tok = torch.argmax(row_logits, dim=-1)
                toks = tok.expand(spec.num_samples).clone().to(torch.int64)
                samp_lps = torch.zeros(
                    (spec.num_samples,), dtype=torch.float32, device=device
                )
                if spec.return_model_logprobs:
                    raw_lp = F.log_softmax(row_logits, dim=-1)[tok]
                    mod_lps: torch.Tensor | None = raw_lp.expand(
                        spec.num_samples
                    ).clone()
                else:
                    mod_lps = None
                out_tokens.append(toks)
                out_sampling_lps.append(samp_lps)
                out_model_lps.append(mod_lps)
                continue

            is_identity_dist = (
                spec.params.temperature == 1.0
                and spec.params.top_k == -1
                and spec.params.top_p == 1.0
            )
            if is_identity_dist:
                sampling_log_dist = F.log_softmax(row_logits, dim=-1)
            else:
                scaled = row_logits / spec.params.temperature
                filtered = _apply_top_k_top_p(
                    scaled, top_k=spec.params.top_k, top_p=spec.params.top_p
                )
                sampling_log_dist = F.log_softmax(filtered, dim=-1)

            probs = sampling_log_dist.exp()

            if spec.params.seeds is not None:
                # Independent per-branch generators mixed with gen_step so each step draws
                # fresh randomness while remaining invariant to G and batch order.
                sampled_list: list[torch.Tensor] = []
                for seed in spec.params.seeds:
                    effective_seed = (
                        seed
                        if spec.gen_step == 0
                        else derive_step_seed(seed, spec.gen_step)
                    )
                    gen = torch.Generator(device=device)
                    gen.manual_seed(effective_seed)
                    sampled_list.append(
                        torch.multinomial(probs, num_samples=1, generator=gen)
                    )
                toks = torch.cat(sampled_list, dim=0).to(torch.int64)
            else:
                toks = torch.multinomial(
                    probs, num_samples=spec.num_samples, replacement=True
                ).to(torch.int64)

            samp_lps = sampling_log_dist.index_select(0, toks).to(torch.float32)
            if spec.return_model_logprobs:
                raw_log_dist = (
                    sampling_log_dist
                    if is_identity_dist
                    else F.log_softmax(row_logits, dim=-1)
                )
                mod_lps = raw_log_dist.index_select(0, toks).to(torch.float32)
            else:
                mod_lps = None

            out_tokens.append(toks)
            out_sampling_lps.append(samp_lps)
            out_model_lps.append(mod_lps)

        return SampleOutput(
            token_ids=out_tokens,
            sampling_logprobs=out_sampling_lps,
            model_logprobs=out_model_lps,
        )
