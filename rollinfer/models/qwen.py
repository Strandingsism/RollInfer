"""Standard Dense Qwen2 / Qwen3 CausalLM adapter implementing RollInfer's LoopModel interface."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from rollinfer.kernels.attention import AttentionBackend, paged_attention
from rollinfer.kernels.dory_ops import OpsBackend
from rollinfer.kernels.norm_ops import silu_and_mul
from rollinfer.models.base import (
    LayerStateSpec,
    LoopCarry,
    LoopModel,
    ModelStatePlan,
    SingleTensorCarry,
    StateKind,
)
from rollinfer.models.layers import (
    RMSNorm,
    RotaryEmbedding,
    WeightCopyError,
    iter_safetensors_dir,
)

if TYPE_CHECKING:
    from rollinfer.runner.forward_batch import (
        ForwardBatch,
        KVStateAccessor,
        PassContext,
    )


@dataclass
class QwenConfig:
    """Architecture configuration supporting HuggingFace Qwen2 / Qwen2.5 / Qwen3 Dense models."""

    model_type: str = "qwen3"
    vocab_size: int = 151936
    hidden_size: int = 1024
    num_hidden_layers: int = 28
    intermediate_size: int = 3072
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int | None = 128
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    attention_bias: bool = False
    qk_norm: bool | None = None
    tie_word_embeddings: bool = True
    sliding_window: int | None = None
    use_sliding_window: bool = False

    def __post_init__(self) -> None:
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.qk_norm is None:
            self.qk_norm = self.model_type == "qwen3"
        if not self.use_sliding_window:
            self.sliding_window = None
        self.validate()

    def validate(self) -> None:
        if self.num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.head_dim is None or self.head_dim <= 0:
            raise ValueError("head_dim must be positive")

    @classmethod
    def from_pretrained(
        cls, model_dir: str | Path, **overrides: Any
    ) -> QwenConfig:
        """Load QwenConfig from a HuggingFace checkpoint directory or config.json."""
        path = Path(model_dir)
        cfg_path = path / "config.json" if path.is_dir() else path
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        hidden_act = raw.get("hidden_act")
        if hidden_act is not None and hidden_act != "silu":
            raise NotImplementedError(f"Unsupported Qwen hidden_act: {hidden_act}")
        if raw.get("rope_scaling") is not None:
            raise NotImplementedError("Qwen rope_scaling is not yet supported")

        model_type = str(raw.get("model_type", "qwen3"))
        known_fields = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in raw.items() if k in known_fields}
        # Qwen2 / Qwen2.5 defaults to attention_bias=True, qk_norm=False.
        if model_type == "qwen2":
            kwargs.setdefault("attention_bias", True)
            kwargs.setdefault("qk_norm", False)
        elif model_type == "qwen3":
            kwargs.setdefault("attention_bias", False)
            kwargs.setdefault("qk_norm", True)
        kwargs.update(overrides)
        return cls(**kwargs)


class QwenAttention(nn.Module):
    """GQA Attention for Qwen2/Qwen3 with optional pre-RoPE per-head QK RMSNorm."""

    def __init__(
        self,
        config: QwenConfig,
        layer_idx: int,
        ops_backend: OpsBackend = "torch",
        attention_backend: AttentionBackend = "torch",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ops_backend: OpsBackend = ops_backend
        self.attention_backend: AttentionBackend = attention_backend
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        assert config.head_dim is not None
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.sliding_window = config.sliding_window

        self.qkv_proj = nn.Linear(
            self.hidden_size,
            self.q_size + 2 * self.kv_size,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(self.q_size, self.hidden_size, bias=False)

        self.qk_norm = bool(config.qk_norm)
        if self.qk_norm:
            self.q_norm = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, ops_backend=ops_backend
            )
            self.k_norm = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, ops_backend=ops_backend
            )

        self.rotary_emb = RotaryEmbedding(
            head_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_theta=float(config.rope_theta),
            partial_rotary_factor=1.0,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_ids: tuple[int, ...],
        query_start_loc: torch.Tensor,
        token_to_seq: torch.Tensor,
        kv_cache: KVStateAccessor,
        deterministic: bool = True,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        num_tokens = q.shape[0]
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        k = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        v = v.view(num_tokens, self.num_kv_heads, self.head_dim)

        # Qwen3 applies per-head QK RMSNorm BEFORE RoPE.
        if self.qk_norm:
            q = self.q_norm(q)  # type: ignore[assignment]
            k = self.k_norm(k)  # type: ignore[assignment]

        q, k = self.rotary_emb(positions, q, k)

        kv_view = kv_cache.get_layer_kv_view(
            physical_layer=self.layer_idx,
            pass_idx=0,
            seq_ids=seq_ids,
            token_positions=positions,
            token_to_seq=token_to_seq,
        )
        kv_cache.write_kv(kv_view, k, v)

        out = paged_attention(
            q=q,
            positions=positions,
            kv_view=kv_view,
            query_start_loc=query_start_loc,
            scale=self.scale,
            sliding_window=self.sliding_window,
            deterministic=deterministic,
            backend=self.attention_backend,
            token_to_seq=token_to_seq,
            skip_host_validation=getattr(
                kv_cache, "skip_host_attention_validation", False
            ),
        )
        out = out.reshape(num_tokens, self.q_size)
        return self.o_proj(out)


class QwenMLP(nn.Module):
    """Standard SwiGLU MLP with packed gate_up_proj."""

    def __init__(self, config: QwenConfig, ops_backend: OpsBackend = "torch") -> None:
        super().__init__()
        self.ops_backend: OpsBackend = ops_backend
        self.ffn = config.intermediate_size
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * self.ffn, bias=False)
        self.down_proj = nn.Linear(self.ffn, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(hidden_states)
        act = silu_and_mul(gate_up, backend=self.ops_backend)
        return self.down_proj(act)


class QwenDecoderLayer(nn.Module):
    """Standard pre-norm Transformer decoder block with fused residual+RMSNorm."""

    def __init__(
        self,
        config: QwenConfig,
        layer_idx: int,
        ops_backend: OpsBackend = "torch",
        attention_backend: AttentionBackend = "torch",
    ) -> None:
        super().__init__()
        self.self_attn = QwenAttention(
            config,
            layer_idx,
            ops_backend=ops_backend,
            attention_backend=attention_backend,
        )
        self.mlp = QwenMLP(config, ops_backend=ops_backend)
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, ops_backend=ops_backend
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, ops_backend=ops_backend
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        seq_ids: tuple[int, ...],
        query_start_loc: torch.Tensor,
        token_to_seq: torch.Tensor,
        kv_cache: KVStateAccessor,
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)  # type: ignore[assignment]
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)  # type: ignore[misc]
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            seq_ids=seq_ids,
            query_start_loc=query_start_loc,
            token_to_seq=token_to_seq,
            kv_cache=kv_cache,
            deterministic=deterministic,
        )
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)  # type: ignore[misc]
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class QwenModel(nn.Module):
    """Container matching HF Qwen2/Qwen3 parameter naming (model.embed_tokens, model.layers.*, model.norm)."""

    def __init__(
        self,
        config: QwenConfig,
        ops_backend: OpsBackend = "torch",
        attention_backend: AttentionBackend = "torch",
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                QwenDecoderLayer(
                    config,
                    i,
                    ops_backend=ops_backend,
                    attention_backend=attention_backend,
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, ops_backend=ops_backend
        )


class QwenForCausalLM(LoopModel):
    """Non-looped Dense Qwen2/Qwen3 model mapped onto RollInfer's single-stage fast path."""

    def __init__(
        self,
        config: QwenConfig,
        ops_backend: OpsBackend = "torch",
        attention_backend: AttentionBackend = "torch",
    ) -> None:
        super().__init__()
        self.config = config
        self.ops_backend: OpsBackend = ops_backend
        self.attention_backend: AttentionBackend = attention_backend
        self.model = QwenModel(
            config, ops_backend=ops_backend, attention_backend=attention_backend
        )
        self.lm_head: nn.Linear | None = (
            None
            if config.tie_word_embeddings
            else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        )
        self.set_ops_backend(ops_backend)
        self.set_attention_backend(attention_backend)

    def set_ops_backend(self, backend: OpsBackend) -> None:
        self.ops_backend = backend
        self.model.norm.ops_backend = backend
        for layer in self.model.layers:
            layer.input_layernorm.ops_backend = backend
            layer.post_attention_layernorm.ops_backend = backend
            layer.mlp.ops_backend = backend
            layer.self_attn.ops_backend = backend
            if layer.self_attn.qk_norm:
                layer.self_attn.q_norm.ops_backend = backend
                layer.self_attn.k_norm.ops_backend = backend

    def set_attention_backend(self, backend: AttentionBackend) -> None:
        self.attention_backend = backend
        for layer in self.model.layers:
            layer.self_attn.attention_backend = backend

    def get_state_plan(self) -> ModelStatePlan:
        c = self.config
        assert c.head_dim is not None
        state_kind = (
            StateKind.KV_SWA if c.sliding_window is not None else StateKind.KV_FULL
        )
        specs = tuple(
            LayerStateSpec(
                physical_layer=idx,
                stage="prelude",
                state_kind=state_kind,
                num_kv_heads=c.num_key_value_heads,
                head_dim=c.head_dim,
                sliding_window=c.sliding_window,
                kv_mode="per_loop",
            )
            for idx in range(c.num_hidden_layers)
        )
        return ModelStatePlan(
            num_physical_layers=c.num_hidden_layers,
            default_loops=1,
            max_loops=1,
            hidden_size=c.hidden_size,
            vocab_size=c.vocab_size,
            layer_specs=specs,
            max_position_embeddings=c.max_position_embeddings,
            has_core=False,
        )

    def forward_prelude(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        batch: ForwardBatch,
        kv_cache: KVStateAccessor,
    ) -> SingleTensorCarry:
        h = self.model.embed_tokens(input_ids)
        residual: torch.Tensor | None = None
        for layer in self.model.layers:
            h, residual = layer(
                positions=positions,
                hidden_states=h,
                residual=residual,
                seq_ids=batch.seq_ids,
                query_start_loc=batch.query_start_loc,
                token_to_seq=batch.token_to_seq,
                kv_cache=kv_cache,
                deterministic=batch.deterministic,
            )
        assert residual is not None
        h, _ = self.model.norm(h, residual)  # type: ignore[misc]
        return SingleTensorCarry(hidden_states=h, ops_backend=self.ops_backend)

    def forward_core_pass(
        self,
        pass_idx: int,
        carry: LoopCarry,
        pass_ctx: PassContext,
        kv_cache: KVStateAccessor,
    ) -> LoopCarry:
        _ = (pass_idx, pass_ctx, kv_cache)
        return carry

    def forward_coda(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        batch: ForwardBatch,
        kv_cache: KVStateAccessor,
    ) -> torch.Tensor:
        _ = (positions, batch, kv_cache)
        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            return F.linear(hidden_states, self.model.embed_tokens.weight).float()
        return self.lm_head(hidden_states).float()

    def _copy_staged_weights(
        self,
        staged: list[tuple[str, nn.Parameter, slice | None, torch.Tensor]],
    ) -> None:
        has_cuda = False
        for _, param, row_slice, weight in staged:
            src = weight.to(device=param.device, dtype=param.dtype)
            if row_slice is None:
                param.data.copy_(src)
            else:
                param.data[row_slice].copy_(src)
            del src
            if param.device.type == "cuda":
                has_cuda = True
        if has_cuda:
            torch.cuda.synchronize()

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        ops_backend: OpsBackend = "triton",
        attention_backend: AttentionBackend = "triton",
        **config_overrides: Any,
    ) -> QwenForCausalLM:
        """Instantiate QwenForCausalLM on target device/dtype and load HF safetensors."""
        config = QwenConfig.from_pretrained(model_dir, **config_overrides)
        target_device = torch.device(device)
        with torch.device("meta"):
            model = cls(
                config=config,
                ops_backend=ops_backend,
                attention_backend=attention_backend,
            )
        model = model.to(dtype=dtype)
        model = model.to_empty(device=target_device)
        model.load_weights_inplace(
            iter_safetensors_dir(model_dir), require_complete=True
        )
        model.eval()
        return model

    @torch.no_grad()
    def load_weights_inplace(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        require_complete: bool = True,
    ) -> set[str]:
        """Two-stage in-place weight loader preserving parameter data_ptr() addresses."""
        c = self.config
        assert c.head_dim is not None
        q_size = c.num_attention_heads * c.head_dim
        kv_size = c.num_key_value_heads * c.head_dim
        ffn_size = c.intermediate_size

        shard_specs: list[tuple[str, str, int, int]] = [
            ("qkv_proj", "q_proj", 0, q_size),
            ("qkv_proj", "k_proj", q_size, kv_size),
            ("qkv_proj", "v_proj", q_size + kv_size, kv_size),
            ("gate_up_proj", "gate_proj", 0, ffn_size),
            ("gate_up_proj", "up_proj", ffn_size, ffn_size),
        ]
        required_shards_by_mod: dict[str, set[str]] = {
            "qkv_proj": {"q_proj", "k_proj", "v_proj"},
            "gate_up_proj": {"gate_proj", "up_proj"},
        }

        params = dict(self.named_parameters())
        staged: list[tuple[str, nn.Parameter, slice | None, torch.Tensor]] = []
        covered_full: set[str] = set()
        covered_shards: dict[str, tuple[str, set[str]]] = {}

        for name, weight in weights:
            # Skip redundant lm_head.weight in checkpoints when embeddings are tied.
            if c.tie_word_embeddings and name == "lm_head.weight":
                continue

            matched_shard = False
            for target_mod, shard_name, row_start, row_len in shard_specs:
                marker = f".{shard_name}."
                if marker not in name:
                    continue
                target_name = name.replace(marker, f".{target_mod}.")
                if target_name not in params:
                    raise ValueError(
                        f"Unknown mapped Qwen weight '{name}' -> '{target_name}'"
                    )
                if target_name in covered_full:
                    raise ValueError(
                        f"Conflicting stacked and sharded weight for '{target_name}'"
                    )
                _, seen_shards = covered_shards.setdefault(
                    target_name, (target_mod, set())
                )
                if shard_name in seen_shards:
                    raise ValueError(
                        f"Duplicate shard '{shard_name}' for '{target_name}'"
                    )
                param = params[target_name]
                expected_shape = (row_len, *param.shape[1:])
                if tuple(weight.shape) != expected_shape:
                    raise ValueError(
                        f"Weight '{name}' shape {tuple(weight.shape)} != expected {expected_shape}"
                    )
                seen_shards.add(shard_name)
                staged.append(
                    (name, param, slice(row_start, row_start + row_len), weight)
                )
                matched_shard = True
                break

            if matched_shard:
                continue

            if name not in params:
                raise ValueError(f"Unknown Qwen weight parameter '{name}'")
            if name in covered_full or name in covered_shards:
                raise ValueError(f"Duplicate or conflicting weight for '{name}'")
            param = params[name]
            if tuple(weight.shape) != tuple(param.shape):
                raise ValueError(
                    f"Weight '{name}' shape {tuple(weight.shape)} != expected {tuple(param.shape)}"
                )
            covered_full.add(name)
            staged.append((name, param, None, weight))

        for target_name, (target_mod, seen_shards) in covered_shards.items():
            req_shards = required_shards_by_mod[target_mod]
            missing_shards = req_shards - seen_shards
            if missing_shards:
                raise ValueError(
                    f"Incomplete shards for '{target_name}': missing {sorted(missing_shards)}"
                )

        loaded = covered_full | set(covered_shards.keys())
        if require_complete:
            missing_params = set(params.keys()) - loaded
            if missing_params:
                raise ValueError(
                    f"Incomplete Qwen weight update: missing {len(missing_params)} params "
                    f"(e.g. {sorted(missing_params)[:3]})"
                )

        try:
            self._copy_staged_weights(staged)
        except Exception as exc:
            raise WeightCopyError(
                f"GPU weight copy failed mid-update: {exc}"
            ) from exc
        return loaded
