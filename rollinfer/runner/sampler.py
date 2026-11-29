"""Token sampler decoupled from model forward, supporting n=G atomic fork."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from rollinfer.protocol.tito import SamplingParams


@dataclass(frozen=True)
class SampleSpec:
    """Sampling request for a single logits row (num_samples=1 or n=G atomic fork)."""

    params: SamplingParams
    num_samples: int = 1


@dataclass
class SampleOutput:
    """Sampled tokens and exact logprobs under the applied sampling distribution."""

    token_ids: list[torch.Tensor]  # len == B, each [num_samples] int64
    logprobs: list[torch.Tensor]  # len == B, each [num_samples] float32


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
            raise ValueError(f"Expected 2D logits [B, V], got shape {tuple(logits.shape)}")
        batch_size = logits.shape[0]
        if len(specs) != batch_size:
            raise ValueError(f"len(specs)={len(specs)} must match batch_size={batch_size}")

        out_tokens: list[torch.Tensor] = []
        out_logprobs: list[torch.Tensor] = []
        device = logits.device

        for row_idx, spec in enumerate(specs):
            if spec.num_samples < 1:
                raise ValueError(f"num_samples must be >= 1, got {spec.num_samples}")
            spec.params.validate(num_branches=spec.num_samples)
            row_logits = logits[row_idx].float()

            if spec.params.temperature == 0.0:
                # Greedy decoding: argmax token, reporting base log_softmax at chosen token.
                log_probs = F.log_softmax(row_logits, dim=-1)
                tok = torch.argmax(row_logits, dim=-1)
                lp = log_probs[tok]
                out_tokens.append(tok.expand(spec.num_samples).clone())
                out_logprobs.append(lp.expand(spec.num_samples).clone())
                continue

            scaled = row_logits / spec.params.temperature
            filtered = _apply_top_k_top_p(
                scaled, top_k=spec.params.top_k, top_p=spec.params.top_p
            )
            log_probs = F.log_softmax(filtered, dim=-1)
            probs = log_probs.exp()

            if spec.params.seeds is not None:
                # Independent per-branch generators ensure branch i is invariant to G.
                sampled_list: list[torch.Tensor] = []
                for seed in spec.params.seeds:
                    gen = torch.Generator(device=device)
                    gen.manual_seed(seed)
                    sampled_list.append(
                        torch.multinomial(probs, num_samples=1, generator=gen)
                    )
                toks = torch.cat(sampled_list, dim=0).to(torch.int64)
            else:
                toks = torch.multinomial(
                    probs, num_samples=spec.num_samples, replacement=True
                ).to(torch.int64)

            lps = log_probs.index_select(0, toks).to(torch.float32)
            out_tokens.append(toks)
            out_logprobs.append(lps)

        return SampleOutput(token_ids=out_tokens, logprobs=out_logprobs)
