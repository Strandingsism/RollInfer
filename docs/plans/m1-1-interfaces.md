# Milestone 1-1 核心数据结构与接口设计

本文档对齐 `RollInfer` Milestone 1-1 落地前的四组核心接口边界：
1. `rollinfer/protocol/`：跨进程与对外 TITO / Control 协议结构体；
2. `rollinfer/models/base.py`：三段式 `LoopModel` 与可紧缩的 `LoopCarry` 抽象；
3. `rollinfer/runner/forward_batch.py`：逻辑批描述 `ForwardBatch` / `PassContext` 与按 KV 池解析的 `KVStateAccessor` / `LayerKVView`；
4. `rollinfer/runner/` 与 `rollinfer/kernels/`：分离的 `LoopModelRunner.forward`（算 logits）与 `Sampler.sample`（采样 1 或 `G` 次），以及两阶段算子签名。

**四项落地约束**：
1. **页表与写入槽位跟随所属 KV 池**：不同状态池（`KV_FULL`、`KV_SWA`、`per_loop` 各轮、`last_loop` 共享槽）在 M1-2 中可独立分配与驱逐物理页，因此 `page_table` 与 `slot_mapping` 不硬编码为全局唯一一份，而是由 `KVStateAccessor` 按 `(physical_layer, pass_idx)` 所属池动态给出 `LayerKVView`。
2. **「算出 logits」与「采样几次」严格解耦**：`LoopModelRunner.forward()` 只产出 `[B, vocab_size]` FP32 `logits`；`Sampler.sample()` 独立接收 `logits` 并按每行指定的 `num_samples`（`1` 或 `n = G`）采样并计算精确 `sampling_logprobs`。
3. **「早退算对」与「逐位一致」分立为两项独立验收**：异构轮次混跑与单跑对比检验数值等价性（容忍不同 batch size 下 GEMM 分块归约的正常浮点 ULP 差）；逐位一致（`torch.equal`）单独在固定 batch 形状、分块与确定性算子路径下验证。
4. **先 PyTorch 参考跑通，再接 Triton 算子与原地换权**：M1-1 严格分 Phase A（纯 PyTorch 参考主干全绿）与 Phase B（接入 Triton 融合核 + `load_weights_inplace` 原地换权）两步推进。

---

## 1. 协议层：`rollinfer/protocol/`

全部跨进程帧使用 `msgspec.Struct`（`kw_only=True`），兼顾紧凑二进制编码与字段校验。

### 1.1 `protocol/tito.py`（Data 通道）

```python
from enum import StrEnum
import msgspec


class FinishReason(StrEnum):
    STOP = "STOP"
    LENGTH = "LENGTH"
    PREEMPTED = "PREEMPTED"
    ABORTED = "ABORTED"
    ERROR = "ERROR"


class SamplingParams(msgspec.Struct, kw_only=True):
    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1                  # -1 disables top-k filtering
    stop_token_ids: list[int] = msgspec.field(default_factory=list)
    seeds: list[int] | None = None   # Optional per-branch RNG seeds (len == n)


class TokenVersionSpan(msgspec.Struct, kw_only=True):
    """Run-length encoding of policy versions for generated tokens."""
    start_offset: int                # Offset within output_token_ids
    length: int
    policy_version: int


class GenerateReq(msgspec.Struct, kw_only=True):
    req_id: str
    rollout_ids: list[str]           # One rollout_id per branch; len(rollout_ids) == n
    token_ids: list[int]
    n: int = 1                       # Atomic fork count after single Prefill
    parent_rollout_id: str | None = None
    group_id: str | None = None
    rollout_start_ts: float = 0.0    # Earliest timestamp of the multi-turn rollout
    sampling_params: SamplingParams = msgspec.field(default_factory=SamplingParams)
    loop_budget: int | None = None   # None uses model default_loops
    return_routing_trace: bool = False
    deterministic: bool = True


class BranchOutput(msgspec.Struct, kw_only=True):
    rollout_id: str
    output_token_ids: list[int]
    sampling_logprobs: list[float]   # Exact logprob under applied sampling distribution
    token_versions: list[TokenVersionSpan]
    finish_reason: FinishReason
    # Optional serialized int16 array for branch-private tokens:
    # shape [len(output_token_ids), num_moe_layers, num_passes, top_k]
    branch_routing_trace: bytes | None = None


class GenerateResp(msgspec.Struct, kw_only=True):
    req_id: str
    group_id: str | None
    branches: list[BranchOutput]
    # Deduplicated once per n=G response for the shared prompt segment
    shared_prefix_routing_trace: bytes | None = None
    error_msg: str | None = None
```

### 1.2 `protocol/control.py`（Control 通道）

```python
from enum import StrEnum
import msgspec


class ReplicaState(StrEnum):
    STARTING = "STARTING"
    READY = "READY"
    PAUSING = "PAUSING"
    UPDATING_WEIGHTS = "UPDATING_WEIGHTS"
    SLEEPING = "SLEEPING"
    WAKING = "WAKING"
    UNHEALTHY = "UNHEALTHY"


class PauseMode(StrEnum):
    PREEMPT_RETURN = "preempt_return"  # RL default: stop at 1-token boundary and return partial rollout
    RETRACT_RESUME = "retract_resume"  # Optional: freeze locally and resume after weight update


class PauseCmd(msgspec.Struct, kw_only=True, tag="pause"):
    cmd_id: str
    mode: PauseMode = PauseMode.PREEMPT_RETURN


class ResumeCmd(msgspec.Struct, kw_only=True, tag="resume"):
    cmd_id: str
    new_policy_version: int


class UpdateWeightsCmd(msgspec.Struct, kw_only=True, tag="update_weights"):
    cmd_id: str
    target_policy_version: int
    source_uri: str                    # Local path / IPC handle / NCCL group tag


class SleepCmd(msgspec.Struct, kw_only=True, tag="sleep"):
    cmd_id: str
    tags: list[str]                    # Subset of ["kv_cache", "weights"]


class WakeCmd(msgspec.Struct, kw_only=True, tag="wake"):
    cmd_id: str
    tags: list[str]


class ControlAck(msgspec.Struct, kw_only=True):
    cmd_id: str
    replica_id: str
    ok: bool
    state: ReplicaState
    policy_version: int
    error_msg: str | None = None


class HealthSnapshot(msgspec.Struct, kw_only=True):
    replica_id: str
    state: ReplicaState
    policy_version: int
    last_step_id: int                  # Monotonic counter; stalls detect GPU hang
    running_reqs: int
    waiting_reqs: int
    kv_usage_ratio: float
    timestamp: float
```

---

## 2. 模型抽象层：`rollinfer/models/base.py`

将 `Prelude → Core → Coda` 三段执行、状态池规格声明与跨轮状态紧缩抽象为统一接口，兼容 `Dory1.0-4B` 与 Phase 2 `Inkling 2 Mini`。

```python
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal
import torch
from torch import nn


class StateKind(StrEnum):
    KV_FULL = "kv_full"
    KV_SWA = "kv_swa"
    SHORT_CONV_ATTN = "short_conv_attn"  # Phase 2: Inkling 2 Mini
    SHORT_CONV_MLP = "short_conv_mlp"    # Phase 2: Inkling 2 Mini


@dataclass(frozen=True)
class LayerStateSpec:
    physical_layer: int
    stage: Literal["prelude", "core", "coda"]
    state_kind: StateKind
    num_kv_heads: int = 0
    head_dim: int = 0
    sliding_window: int | None = None
    kv_mode: Literal["per_loop", "last_loop"] = "per_loop"
    conv_kernel_size: int | None = None


@dataclass(frozen=True)
class ModelStatePlan:
    num_physical_layers: int
    default_loops: int
    max_loops: int
    hidden_size: int
    vocab_size: int
    layer_specs: tuple[LayerStateSpec, ...]
    num_moe_layers: int = 0
    moe_top_k: int = 0


class LoopCarry(ABC):
    """Per-token state carried across Core loop passes with early-exit compaction."""

    @abstractmethod
    def compact(self, keep_indices: torch.Tensor) -> "LoopCarry":
        """Slice all per-token carry tensors to the still-active subset."""

    @abstractmethod
    def extract_output(self, done_indices: torch.Tensor) -> torch.Tensor:
        """Return hidden states [len(done_indices), H] ready for Coda."""


class LoopModel(nn.Module, ABC):
    @abstractmethod
    def get_state_plan(self) -> ModelStatePlan: ...

    @abstractmethod
    def forward_prelude(
        self,
        input_ids: torch.Tensor,      # [T]
        positions: torch.Tensor,      # [T]
        batch: "ForwardBatch",
        kv_cache: "KVStateAccessor",
    ) -> LoopCarry: ...

    @abstractmethod
    def forward_core_pass(
        self,
        pass_idx: int,
        carry: LoopCarry,
        pass_ctx: "PassContext",
        kv_cache: "KVStateAccessor",
    ) -> LoopCarry: ...

    @abstractmethod
    def forward_coda(
        self,
        hidden_states: torch.Tensor,  # [T, H], all tokens reassembled in original order
        positions: torch.Tensor,      # [T]
        batch: "ForwardBatch",
        kv_cache: "KVStateAccessor",
    ) -> torch.Tensor: ...

    @abstractmethod
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute FP32 scaled logits [B, vocab_size] on selected positions."""

    @abstractmethod
    def load_weights_inplace(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        """Overwrite weights in-place without reallocating parameter storage."""
```

---

## 3. 执行批与按 KV 池解耦：`rollinfer/runner/forward_batch.py`

### 3.1 `LayerKVView` 与 `KVStateAccessor`（页表与写入槽位绑定到所属 KV 池）

```python
from dataclasses import dataclass
from typing import Protocol
import torch


@dataclass(frozen=True)
class LayerKVView:
    """Physical KV storage and addressing bound to a specific (physical_layer, pass_idx) pool."""
    k_cache: torch.Tensor            # [num_pages, page_size, num_kv_heads, head_dim]
    v_cache: torch.Tensor            # [num_pages, page_size, num_kv_heads, head_dim]
    page_size: int
    page_table: torch.Tensor         # [B_active, max_pages] int32, pages in THIS KV pool
    slot_mapping: torch.Tensor       # [T_active] int32, write slots in THIS KV pool
    seq_lens: torch.Tensor           # [B_active] int32, valid KV length visible in THIS pool


class KVStateAccessor(Protocol):
    """Pool-aware KV accessor shared by M1-1 SimpleKVCache and M1-2 3D StatePool."""

    @property
    def page_size(self) -> int: ...

    def get_layer_kv_view(
        self,
        physical_layer: int,
        pass_idx: int,
        seq_ids: tuple[int, ...],
        token_positions: torch.Tensor,  # [T_active] int64
        token_to_seq: torch.Tensor,     # [T_active] int32 (0..len(seq_ids)-1)
    ) -> LayerKVView:
        """Resolve the exact (k_cache, v_cache, page_table, slot_mapping, seq_lens)
        for the KV pool owning (physical_layer, pass_idx):
        - Prelude/Coda layers use pass_idx = 0.
        - Dory per_loop core layers resolve separate pools per pass_idx.
        - Dory last_loop core layers map every pass_idx to the single shared pool.
        - Full vs SWA pools may maintain independent physical page tables in M1-2.
        """

    def write_kv(
        self,
        kv_view: LayerKVView,
        k: torch.Tensor,                # [T_active, num_kv_heads, head_dim]
        v: torch.Tensor,                # [T_active, num_kv_heads, head_dim]
    ) -> None: ...
```

### 3.2 `ForwardBatch` 与 `PassContext`（纯逻辑批描述）

```python
from dataclasses import dataclass
from enum import StrEnum
import torch


class BatchMode(StrEnum):
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass
class ForwardBatch:
    mode: BatchMode
    seq_ids: tuple[int, ...]         # Logical sequence IDs of length B
    input_ids: torch.Tensor          # [T] int64
    positions: torch.Tensor          # [T] int64, logical trajectory position_ids
    query_start_loc: torch.Tensor    # [B + 1] int32, CSR offsets of queries per sequence
    token_to_seq: torch.Tensor       # [T] int32, maps each token to 0..B-1

    # Heterogeneous loop_budget scheduling
    loop_budgets: torch.Tensor       # [B] int32
    token_loop_budgets: torch.Tensor # [T] int32, equal to loop_budgets[token_to_seq]
    max_loops_in_batch: int

    # Output extraction and execution flags
    logits_indices: torch.Tensor     # [B] int32, rows extracted after Coda for compute_logits
    deterministic: bool = True
    capture_routing: bool = False    # Phase 2 MoE Router Replay


@dataclass
class PassContext:
    """Active subset view for a single Core pass after early-exit compaction."""
    pass_idx: int
    mode: BatchMode
    seq_ids: tuple[int, ...]         # Active sequence IDs of length B_active
    positions: torch.Tensor          # [T_active] int64
    query_start_loc: torch.Tensor    # [B_active + 1] int32
    token_to_seq: torch.Tensor       # [T_active] int32, remapped to 0..B_active-1
    deterministic: bool
```

---

## 4. 前向与采样解耦：`rollinfer/runner/` 与 `rollinfer/kernels/`

### 4.1 `LoopModelRunner.forward`（只算 logits）与 `Sampler.sample`（独立采样 1 或 `G` 次）

```python
@dataclass
class ForwardOutput:
    logits: torch.Tensor             # [B, vocab_size] float32


@dataclass(frozen=True)
class SampleSpec:
    """Sampling specification for one logits row; supports n=G atomic fork."""
    params: SamplingParams
    num_samples: int = 1             # 1 for normal decode; G for atomic fork after Prefill


@dataclass
class SampleOutput:
    # Nested per logits row: len == B, each inner tensor has shape [spec.num_samples]
    token_ids: list[torch.Tensor]    # Each [num_samples] int64
    logprobs: list[torch.Tensor]     # Each [num_samples] float32 (exact applied distribution)


class LoopModelRunner:
    def __init__(self, model: LoopModel, device: torch.device, dtype: torch.dtype) -> None: ...

    @torch.inference_mode()
    def forward(
        self,
        batch: ForwardBatch,
        kv_cache: KVStateAccessor,
    ) -> ForwardOutput: ...

    def update_weights_inplace(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]: ...


class Sampler:
    @torch.inference_mode()
    def sample(
        self,
        logits: torch.Tensor,        # [B, vocab_size] float32
        specs: list[SampleSpec],     # len == B
    ) -> SampleOutput: ...
```

### 4.2 算子两阶段签名

- **`kernels/dory_ops.py`**：
  - `justnorm(x, eps=1e-6, backend="auto")`（Phase A 先通 `torch` 参考版，Phase B 接 `triton` 融合核）
  - `slerp_alpha(residual, delta, alpha, alpha_scale, eps=1e-6, backend="auto")`
- **`kernels/loop_ops.py`**：
  - `compact_rows(src, keep_indices, backend="auto")`
  - `scatter_rows(dst, src, dst_indices, backend="auto")`
- **`kernels/attention.py`**：
  - `paged_attention(q, kv_view, query_start_loc, scale, sliding_window=None, deterministic=True)`（Phase A 先通纯 PyTorch 确定性分页参考实现，覆盖 Full / SWA 与 GQA）

---

## 5. M1-1 两阶段落地与分项验收标准

### 实施顺序
1. **Phase A（PyTorch 参考主干先全绿）**：完成 `protocol/`、`models/base.py`、`runner/forward_batch.py`（含 `SimpleKVCache`）、`kernels/{dory_ops,loop_ops,attention}.py` 的纯 PyTorch 路径、`models/dory.py`、`runner/model_runner.py`、`runner/sampler.py` 并通过全部 Phase A 单测。
2. **Phase B（接 Triton 算子与原地换权）**：补齐 `justnorm` / `slerp_alpha` / `compact_rows` / `scatter_rows` 的 Triton 核与 `load_weights_inplace` / `update_weights_inplace`，完成全套对照与换权单测。

### 分项验收（五项独立检查）
1. **模型数值对齐**：小规模 `DoryConfig`（覆盖 `sliding_attention`、`full_attention`、`mlp` 及 `per_loop` / `last_loop`）下，Prefill + 多步 Decode 的 logits 与对照 `vllm/dory.py` 数学公式写的独立参考实现对齐（FP32 `atol <= 1e-5`、BF16 预期容限内）。
2. **早退算对（数值等价性）**：同一 batch 混跑 `loop_budget = [1, 2, 4]`（Prefill 与 Decode 均测），各序列输出与按各自 `loop_budget` 单独前向的结果在对应精度容限内一致（不把跨 batch size 的正常 GEMM ULP 差混同为逐位一致）。
3. **逐位一致（Bitwise 确定性）**：在固定相同 batch 形状、相同分页布局与确定性算子路径下，重复执行与原地换回同权重前后的 logits 满足 `torch.equal`（0 bit 差异）。
4. **前向与多分支采样解耦**：单次 Prefill 产出 `[1, vocab_size]` logits 后，调用 `Sampler.sample(..., num_samples=G)` 可产出 `G` 路独立样本、不同种子结果独立、且 `sampling_logprobs` 与施加 `temperature / top_k / top_p` 后的精确 `log_softmax` 一致。
5. **Phase B 算子对照与原地换权**：Triton 融合核与 PyTorch 参考在多种 `(T, H)` 形状下逐元素对齐；`update_weights_inplace` 后全模型参数 `data_ptr()` 不变且输出立即反映新权重。
