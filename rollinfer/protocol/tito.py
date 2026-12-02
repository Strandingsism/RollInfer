"""TITO (Token-In, Token-Out) request and response schemas for the Data channel."""

from enum import StrEnum

import msgspec


class FinishReason(StrEnum):
    STOP = "STOP"
    LENGTH = "LENGTH"
    PREEMPTED = "PREEMPTED"
    ABORTED = "ABORTED"
    ERROR = "ERROR"


class SamplingParams(msgspec.Struct, kw_only=True):
    """Sampling hyperparameters for generation."""

    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1  # -1 disables top-k filtering
    stop_token_ids: list[int] = msgspec.field(default_factory=list)
    seeds: list[int] | None = None  # Optional per-branch RNG seeds (len == n)
    # Optional number of top-K sampler distribution candidates returned per generated token (0 disables).
    return_top_logprobs: int = 0

    def validate(self, num_branches: int = 1) -> None:
        if self.max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {self.max_new_tokens}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.top_k == 0 or self.top_k < -1:
            raise ValueError(f"top_k must be -1 or >= 1, got {self.top_k}")
        if self.return_top_logprobs < 0:
            raise ValueError(
                f"return_top_logprobs must be >= 0, got {self.return_top_logprobs}"
            )
        if self.return_top_logprobs > 0:
            if self.temperature == 0.0:
                raise ValueError(
                    "return_top_logprobs > 0 requires stochastic sampling (temperature > 0.0)"
                )
            if self.top_p < 1.0 or self.top_k != -1:
                raise ValueError(
                    "return_top_logprobs > 0 currently requires unfiltered sampling "
                    "(top_p == 1.0 and top_k == -1)"
                )
        if self.seeds is not None and len(self.seeds) != num_branches:
            raise ValueError(
                f"len(seeds)={len(self.seeds)} must match num_branches={num_branches}"
            )


class TokenVersionSpan(msgspec.Struct, kw_only=True):
    """Run-length encoding of policy versions across generated token spans."""

    start_offset: int
    length: int
    policy_version: int


class GenerateReq(msgspec.Struct, kw_only=True):
    """Token-in rollout generation request supporting native n=G atomic forking."""

    req_id: str
    rollout_ids: list[str]
    token_ids: list[int]
    n: int = 1
    parent_rollout_id: str | None = None
    group_id: str | None = None
    rollout_start_ts: float = 0.0
    sampling_params: SamplingParams = msgspec.field(default_factory=SamplingParams)
    loop_budget: int | None = None
    return_routing_trace: bool = False
    return_model_logprobs: bool = False
    deterministic: bool = True

    def validate(self) -> None:
        if self.n < 1:
            raise ValueError(f"n must be >= 1, got {self.n}")
        if len(self.rollout_ids) != self.n:
            raise ValueError(
                f"len(rollout_ids)={len(self.rollout_ids)} must match n={self.n}"
            )
        if not self.token_ids:
            raise ValueError("token_ids must be non-empty")
        if self.loop_budget is not None and self.loop_budget < 1:
            raise ValueError(f"loop_budget must be >= 1, got {self.loop_budget}")
        self.sampling_params.validate(num_branches=self.n)


class BranchOutput(msgspec.Struct, kw_only=True):
    """Generation output for a single rollout branch."""

    rollout_id: str
    output_token_ids: list[int]
    # Exact logprob under the actual applied sampling distribution (0.0 for greedy T=0).
    sampling_logprobs: list[float]
    token_versions: list[TokenVersionSpan]
    finish_reason: FinishReason
    # Optional raw unscaled model log_softmax(logits) when return_model_logprobs=True.
    model_logprobs: list[float] | None = None
    # Optional serialized int16 array for branch-private tokens:
    # shape [len(output_token_ids), num_moe_layers, num_passes, top_k]
    branch_routing_trace: bytes | None = None
    # Optional compact top-K sampler distribution candidates per generated token:
    # top_logprob_ids: little-endian int32 [R, K], top_logprob_vals: little-endian float32 [R, K],
    # support_complete: uint8 bool [R] (1 iff recorded K slots cover the full sampling support).
    top_logprob_k: int = 0
    top_logprob_ids: bytes | None = None
    top_logprob_vals: bytes | None = None
    support_complete: bytes | None = None


class GenerateResp(msgspec.Struct, kw_only=True):
    """Token-out generation response with deduplicated shared-prefix routing trace."""

    req_id: str
    group_id: str | None
    branches: list[BranchOutput]
    # Deduplicated once per n=G response for the shared prompt prefix
    shared_prefix_routing_trace: bytes | None = None
    error_msg: str | None = None
