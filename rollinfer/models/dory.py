"""Dory (Normalized Latent Recurrent Transformer) three-stage LoopModel adapter."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from rollinfer.kernels.attention import AttentionBackend, paged_attention
from rollinfer.kernels.dory_ops import OpsBackend, justnorm, slerp_alpha
from rollinfer.kernels.loop_ops import compact_rows
from rollinfer.models.base import (
    LayerStateSpec,
    LoopCarry,
    LoopModel,
    ModelStatePlan,
    StateKind,
)
from rollinfer.runner.forward_batch import ForwardBatch, KVStateAccessor, PassContext


class WeightCopyError(RuntimeError):
    """Raised when an error occurs during Phase 2 GPU weight copy (weights may be half-written)."""


@dataclass
class DoryConfig:
    """Architecture configuration matching NVIDIA Dory (vLLM DoryConfig)."""

    vocab_size: int = 131072
    hidden_size: int = 2560
    num_hidden_layers: int = 72
    intermediate_size: int = 7168
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    max_position_embeddings: int = 8192
    initializer_range: float = 0.02
    sliding_window: int | None = 1024
    rope_parameters: dict[str, dict[str, float | str]] | None = None
    layer_types: list[str] | None = None
    ngpt_alpha_init: float = 0.05
    attention_output_gate_logit_scale_init: float | None = None
    n_input_layers: int = 8
    n_recurrent_layers: int | None = None
    n_output_layers: int = 8
    n_recurrent_loops: int = 2
    max_recurrent_loops: int | None = None
    recurrent_kv_cache_mode: Literal["per_loop", "last_loop"] = "per_loop"

    def __post_init__(self) -> None:
        if self.layer_types is None:
            self.layer_types = [
                "mlp"
                if i % 2
                else "full_attention"
                if i % 8 == 6
                else "sliding_attention"
                for i in range(self.num_hidden_layers)
            ]
        if self.rope_parameters is None:
            self.rope_parameters = {
                kind: {"rope_theta": 10_000.0, "partial_rotary_factor": 1.0}
                for kind in ("sliding_attention", "full_attention")
                if kind in self.layer_types
            }
        if self.n_recurrent_layers is None:
            self.n_recurrent_layers = (
                self.num_hidden_layers - self.n_input_layers - self.n_output_layers
            )
        if self.max_recurrent_loops is None:
            self.max_recurrent_loops = max(self.n_recurrent_loops, 4)
        self.validate()

    def validate(self) -> None:
        if self.layer_types is None or len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types length must equal num_hidden_layers")
        valid_types = {"sliding_attention", "full_attention", "mlp"}
        if any(t not in valid_types for t in self.layer_types):
            raise ValueError(f"Unsupported layer type in {self.layer_types}")
        if self.n_recurrent_layers is None or (
            self.n_input_layers + self.n_recurrent_layers + self.n_output_layers
            != self.num_hidden_layers
        ):
            raise ValueError(
                "n_input_layers + n_recurrent_layers + n_output_layers must equal num_hidden_layers"
            )
        if self.n_recurrent_loops < 1:
            raise ValueError("n_recurrent_loops must be >= 1")
        if self.max_recurrent_loops is None or (
            self.max_recurrent_loops < self.n_recurrent_loops
        ):
            raise ValueError("max_recurrent_loops must be >= n_recurrent_loops")
        if self.recurrent_kv_cache_mode not in ("per_loop", "last_loop"):
            raise ValueError("recurrent_kv_cache_mode must be per_loop or last_loop")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if "sliding_attention" in self.layer_types and (
            self.sliding_window is None or self.sliding_window <= 0
        ):
            raise ValueError("sliding_window must be positive for sliding_attention")

    @classmethod
    def from_pretrained(
        cls, model_dir: str | Path, **overrides: Any
    ) -> DoryConfig:
        """Load DoryConfig from a HuggingFace checkpoint directory or config.json."""
        path = Path(model_dir)
        cfg_path = path / "config.json" if path.is_dir() else path
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if raw.get("tie_word_embeddings", False):
            raise NotImplementedError("Dory tie_word_embeddings=True is not supported")
        if raw.get("mlp_bias", False) or raw.get("attention_bias", False):
            raise NotImplementedError("Dory bias=True projections are not supported")
        hidden_act = raw.get("hidden_act")
        if hidden_act is not None and hidden_act != "silu":
            raise NotImplementedError(f"Unsupported Dory hidden_act: {hidden_act}")

        known_fields = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in raw.items() if k in known_fields}
        kwargs.update(overrides)
        return cls(**kwargs)


class DoryRotaryEmbedding(nn.Module):
    """NeoX-style rotary position embedding supporting partial_rotary_factor.

    Stores only FP32 inv_freq [rotary_dim // 2] (O(D) memory instead of O(max_pos * D))
    and preserves exact FP32 precision across model.to(dtype=torch.bfloat16) transfers.
    """

    def __init__(
        self,
        head_dim: int,
        max_position: int,
        rope_theta: float = 10_000.0,
        partial_rotary_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_position = max_position
        self.rotary_dim = int(head_dim * partial_rotary_factor)
        if self.rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim must be even, got {self.rotary_dim}")
        # Always construct exact FP32 inverse frequencies on CPU (safe under meta device).
        self._inv_freq_fp32 = 1.0 / (
            rope_theta
            ** (
                torch.arange(
                    0, self.rotary_dim, 2, dtype=torch.float32, device="cpu"
                )
                / self.rotary_dim
            )
        )
        self.register_buffer("inv_freq", self._inv_freq_fp32.clone(), persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Preserve exact FP32 inv_freq across dtype casts (e.g. .to(dtype=torch.bfloat16))
        # and initialize values after meta -> target device materialization (.to_empty).
        super()._apply(fn, recurse=recurse)
        if self.inv_freq.device.type != "meta":
            self.inv_freq = self._inv_freq_fp32.to(device=self.inv_freq.device)
        return self

    def _apply_one(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x_rot = x[..., : self.rotary_dim].float()
        x1, x2 = x_rot.chunk(2, dim=-1)
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        y_rot = torch.cat((y1, y2), dim=-1).to(x.dtype)
        if self.rotary_dim == self.head_dim:
            return y_rot
        return torch.cat((y_rot, x[..., self.rotary_dim :]), dim=-1)

    def forward(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = (
            self.inv_freq
            if self.inv_freq.device == positions.device
            and self.inv_freq.dtype == torch.float32
            else self._inv_freq_fp32.to(device=positions.device)
        )
        freqs = positions.to(dtype=torch.float32).unsqueeze(-1) * inv_freq
        cos = freqs.cos().unsqueeze(1)  # [T, 1, rot//2]
        sin = freqs.sin().unsqueeze(1)
        return self._apply_one(q, cos, sin), self._apply_one(k, cos, sin)


class DoryAttention(nn.Module):
    """GQA attention with post-RoPE nGPT qk-norm, sigmoid output gate, and justnorm."""

    def __init__(
        self,
        config: DoryConfig,
        layer_idx: int,
        ops_backend: OpsBackend = "torch",
        attention_backend: AttentionBackend = "torch",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ops_backend = ops_backend
        self.attention_backend: AttentionBackend = attention_backend
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        layer_type = config.layer_types[layer_idx]
        self.sliding_window = (
            config.sliding_window if layer_type == "sliding_attention" else None
        )

        self.qkv_proj = nn.Linear(
            self.hidden_size, self.q_size + 2 * self.kv_size, bias=False
        )
        self.g_proj = nn.Linear(self.hidden_size, self.q_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, self.hidden_size, bias=False)

        std = config.initializer_range
        self.sqk = nn.Parameter(torch.full((self.q_size,), std))
        self.s_gate = nn.Parameter(torch.full((self.q_size,), std))
        self._sqk_factor = (self.head_dim**0.5) / std
        g0 = config.attention_output_gate_logit_scale_init
        if g0 is None:
            g0 = config.hidden_size**0.5
        self._s_gate_factor = (g0**0.5) / std

        rope_cfg = (config.rope_parameters or {}).get(layer_type, {})
        self.rotary_emb = DoryRotaryEmbedding(
            head_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_theta=float(rope_cfg.get("rope_theta", 10_000.0)),
            partial_rotary_factor=float(rope_cfg.get("partial_rotary_factor", 1.0)),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        pass_idx: int,
        seq_ids: tuple[int, ...],
        query_start_loc: torch.Tensor,
        token_to_seq: torch.Tensor,
        kv_cache: KVStateAccessor,
        deterministic: bool = True,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        gate = self.g_proj(hidden_states)

        num_tokens = q.shape[0]
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        k = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        v = v.view(num_tokens, self.num_kv_heads, self.head_dim)

        q, k = self.rotary_emb(positions, q, k)

        # Post-RoPE nGPT qk-norm matching vLLM DoryAttention.
        sqk = (self.sqk.float() * self._sqk_factor).view(
            1, self.num_heads, self.head_dim
        )
        q_norm = justnorm(q, backend=self.ops_backend).float()
        q = (sqk.square() * q_norm).to(q.dtype)
        k = justnorm(k, backend=self.ops_backend)

        kv_view = kv_cache.get_layer_kv_view(
            physical_layer=self.layer_idx,
            pass_idx=pass_idx,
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

        sg = (self.s_gate.float() * self._s_gate_factor).square()
        out = (out.float() * torch.sigmoid(gate.float() * sg)).to(out.dtype)
        out = justnorm(out, backend=self.ops_backend)
        return self.o_proj(out)


class DoryMLP(nn.Module):
    """SwiGLU MLP with nGPT suv scaling and justnorm."""

    def __init__(self, config: DoryConfig, ops_backend: OpsBackend = "torch") -> None:
        super().__init__()
        self.ops_backend = ops_backend
        self.ffn = config.intermediate_size
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * self.ffn, bias=False)
        self.down_proj = nn.Linear(self.ffn, config.hidden_size, bias=False)
        std = config.initializer_range
        self.suv_gate = nn.Parameter(torch.full((self.ffn,), std))
        self.suv_up = nn.Parameter(torch.full((self.ffn,), std))
        self._suv_factor = config.hidden_size**0.5

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        m = self.gate_up_proj(hidden_states)
        g, u = m.chunk(2, dim=-1)
        g = (g.float() * (self.suv_gate.float() * self._suv_factor)).to(g.dtype)
        u = (u.float() * (self.suv_up.float() * self._suv_factor)).to(u.dtype)
        m = (F.silu(g.float()) * u.float()).to(m.dtype)
        m = justnorm(m, backend=self.ops_backend)
        return self.down_proj(m)


class DoryDecoderLayer(nn.Module):
    """One Dory physical layer: single sublayer (Attention or MLP) + slerp residual."""

    def __init__(
        self,
        config: DoryConfig,
        layer_idx: int,
        ops_backend: OpsBackend = "torch",
        attention_backend: AttentionBackend = "torch",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ops_backend = ops_backend
        self.attention_backend: AttentionBackend = attention_backend
        self.is_attention = config.layer_types[layer_idx] != "mlp"
        self._alpha_scale = config.ngpt_alpha_init / config.initializer_range
        std = config.initializer_range
        if self.is_attention:
            self.mixer = DoryAttention(config, layer_idx, ops_backend=ops_backend)
            self.attn_alpha = nn.Parameter(torch.full((config.hidden_size,), std))
        else:
            self.mixer = DoryMLP(config, ops_backend=ops_backend)
            self.mlp_alpha = nn.Parameter(torch.full((config.hidden_size,), std))

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        pass_idx: int,
        seq_ids: tuple[int, ...],
        query_start_loc: torch.Tensor,
        token_to_seq: torch.Tensor,
        kv_cache: KVStateAccessor,
        deterministic: bool = True,
    ) -> torch.Tensor:
        residual = hidden_states
        if self.is_attention:
            out = self.mixer(
                positions=positions,
                hidden_states=hidden_states,
                pass_idx=pass_idx,
                seq_ids=seq_ids,
                query_start_loc=query_start_loc,
                token_to_seq=token_to_seq,
                kv_cache=kv_cache,
                deterministic=deterministic,
            )
            return slerp_alpha(
                residual,
                out,
                self.attn_alpha,
                self._alpha_scale,
                backend=self.ops_backend,
            )
        out = self.mixer(hidden_states)
        return slerp_alpha(
            residual,
            out,
            self.mlp_alpha,
            self._alpha_scale,
            backend=self.ops_backend,
        )


class DoryBackbone(nn.Module):
    """Container matching HF/vLLM Dory parameter naming (backbone.embeddings, backbone.layers.*)."""

    def __init__(self, config: DoryConfig, ops_backend: OpsBackend = "torch") -> None:
        super().__init__()
        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                DoryDecoderLayer(config, i, ops_backend=ops_backend)
                for i in range(config.num_hidden_layers)
            ]
        )


class DoryLoopCarry(LoopCarry):
    """Dory cross-pass carry holding both recurrent state and fixed prelude input_h."""

    def __init__(
        self,
        state: torch.Tensor,
        input_h: torch.Tensor,
        ops_backend: OpsBackend = "torch",
    ) -> None:
        self.state = state
        self.input_h = input_h
        self.ops_backend = ops_backend

    def compact(self, keep_indices: torch.Tensor) -> DoryLoopCarry:
        return DoryLoopCarry(
            state=compact_rows(self.state, keep_indices, backend=self.ops_backend),
            input_h=compact_rows(self.input_h, keep_indices, backend=self.ops_backend),
            ops_backend=self.ops_backend,
        )

    def extract_output(self, done_indices: torch.Tensor) -> torch.Tensor:
        return compact_rows(self.state, done_indices, backend=self.ops_backend)


class DoryForCausalLM(LoopModel):
    """Three-stage Dory1.0 LoopModel implementation."""

    def __init__(
        self,
        config: DoryConfig,
        ops_backend: OpsBackend = "torch",
        attention_backend: AttentionBackend = "torch",
    ) -> None:
        super().__init__()
        self.config = config
        self.ops_backend: OpsBackend = ops_backend
        self.attention_backend: AttentionBackend = attention_backend
        self.backbone = DoryBackbone(config, ops_backend=ops_backend)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.logit_scale = nn.Parameter(
            torch.full((config.vocab_size,), config.initializer_range)
        )
        self.set_attention_backend(attention_backend)

    def set_ops_backend(self, backend: OpsBackend) -> None:
        """Switch operator backend ('torch' or 'triton') across all layers in-place."""
        self.ops_backend = backend
        for layer in self.backbone.layers:
            layer.ops_backend = backend
            layer.mixer.ops_backend = backend

    def set_attention_backend(self, backend: AttentionBackend) -> None:
        """Switch attention backend ('torch' or 'triton') across all attention layers."""
        self.attention_backend = backend
        for layer in self.backbone.layers:
            if layer.is_attention:
                layer.mixer.attention_backend = backend

    def get_state_plan(self) -> ModelStatePlan:
        c = self.config
        n_in = c.n_input_layers
        n_rec = c.n_recurrent_layers
        assert n_rec is not None

        specs: list[LayerStateSpec] = []
        for idx, ltype in enumerate(c.layer_types):
            if ltype == "mlp":
                continue
            if idx < n_in:
                stage: Literal["prelude", "core", "coda"] = "prelude"
                kv_mode: Literal["per_loop", "last_loop"] = "per_loop"
            elif idx < n_in + n_rec:
                stage = "core"
                kv_mode = c.recurrent_kv_cache_mode
            else:
                stage = "coda"
                kv_mode = "per_loop"
            state_kind = (
                StateKind.KV_SWA
                if ltype == "sliding_attention"
                else StateKind.KV_FULL
            )
            specs.append(
                LayerStateSpec(
                    physical_layer=idx,
                    stage=stage,
                    state_kind=state_kind,
                    num_kv_heads=c.num_key_value_heads,
                    head_dim=c.head_dim,
                    sliding_window=(
                        c.sliding_window if state_kind == StateKind.KV_SWA else None
                    ),
                    kv_mode=kv_mode,
                )
            )

        assert c.max_recurrent_loops is not None
        return ModelStatePlan(
            num_physical_layers=c.num_hidden_layers,
            default_loops=c.n_recurrent_loops,
            max_loops=c.max_recurrent_loops,
            hidden_size=c.hidden_size,
            vocab_size=c.vocab_size,
            layer_specs=tuple(specs),
            max_position_embeddings=c.max_position_embeddings,
        )

    def forward_prelude(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        batch: ForwardBatch,
        kv_cache: KVStateAccessor,
    ) -> DoryLoopCarry:
        h = self.backbone.embeddings(input_ids)
        for layer in self.backbone.layers[: self.config.n_input_layers]:
            h = layer(
                positions=positions,
                hidden_states=h,
                pass_idx=0,
                seq_ids=batch.seq_ids,
                query_start_loc=batch.query_start_loc,
                token_to_seq=batch.token_to_seq,
                kv_cache=kv_cache,
                deterministic=batch.deterministic,
            )
        return DoryLoopCarry(state=h, input_h=h, ops_backend=self.ops_backend)

    def forward_core_pass(
        self,
        pass_idx: int,
        carry: LoopCarry,
        pass_ctx: PassContext,
        kv_cache: KVStateAccessor,
    ) -> DoryLoopCarry:
        assert isinstance(carry, DoryLoopCarry)
        n_in = self.config.n_input_layers
        n_rec = self.config.n_recurrent_layers
        assert n_rec is not None

        h = justnorm(carry.state + carry.input_h, backend=self.ops_backend)
        for layer in self.backbone.layers[n_in : n_in + n_rec]:
            h = layer(
                positions=pass_ctx.positions,
                hidden_states=h,
                pass_idx=pass_idx,
                seq_ids=pass_ctx.seq_ids,
                query_start_loc=pass_ctx.query_start_loc,
                token_to_seq=pass_ctx.token_to_seq,
                kv_cache=kv_cache,
                deterministic=pass_ctx.deterministic,
            )
        next_state = justnorm(h, backend=self.ops_backend)
        return DoryLoopCarry(
            state=next_state, input_h=carry.input_h, ops_backend=self.ops_backend
        )

    def forward_coda(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        batch: ForwardBatch,
        kv_cache: KVStateAccessor,
    ) -> torch.Tensor:
        n_in = self.config.n_input_layers
        n_rec = self.config.n_recurrent_layers
        assert n_rec is not None

        h = hidden_states
        for layer in self.backbone.layers[n_in + n_rec :]:
            h = layer(
                positions=positions,
                hidden_states=h,
                pass_idx=0,
                seq_ids=batch.seq_ids,
                query_start_loc=batch.query_start_loc,
                token_to_seq=batch.token_to_seq,
                kv_cache=kv_cache,
                deterministic=batch.deterministic,
            )
        return h

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden_states)
        return logits.float() * (
            self.lm_head.logit_scale.float() / self.config.initializer_range
        )

    def _copy_staged_weights(
        self,
        staged: list[tuple[str, nn.Parameter, slice | None, torch.Tensor]],
    ) -> None:
        """Phase 2 of in-place weight loading: copy validated tensors and sync GPU."""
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

    @staticmethod
    def iter_safetensors_dir(model_dir: str | Path) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield (name, tensor) pairs from a local .safetensors file or directory."""
        path = Path(model_dir)
        files = [path] if path.is_file() else sorted(path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in '{model_dir}'")
        for sf_path in files:
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    yield key, f.get_tensor(key)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        ops_backend: OpsBackend = "triton",
        attention_backend: AttentionBackend = "triton",
        **config_overrides: Any,
    ) -> DoryForCausalLM:
        """Instantiate DoryForCausalLM directly on target device/dtype and load HF safetensors.

        Uses meta-device construction + to_empty() to avoid allocating an intermediate FP32 copy
        in host RAM (critical for 4B BF16 models on 12 GB single-GPU workstations).
        """
        config = DoryConfig.from_pretrained(model_dir, **config_overrides)
        target_device = torch.device(device)
        with torch.device("meta"):
            model = cls(
                config=config,
                ops_backend=ops_backend,
                attention_backend=attention_backend,
            )
        # Cast meta tensors to target dtype BEFORE to_empty() so GPU never allocates an FP32 copy.
        model = model.to(dtype=dtype)
        model = model.to_empty(device=target_device)
        model.load_weights_inplace(
            cls.iter_safetensors_dir(model_dir), require_complete=True
        )
        model.eval()
        return model

    @torch.no_grad()
    def load_weights_inplace(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        require_complete: bool = True,
    ) -> set[str]:
        """Two-stage in-place weight loader preserving parameter data_ptr() addresses.

        Phase 1 validates every parameter name, shape, and stacked shard completeness
        (q/k/v_proj and gate/up_proj) BEFORE mutating any GPU byte.
        Phase 2 copies all staged tensors in-place and synchronizes CUDA.
        """
        c = self.config
        q_size = c.num_attention_heads * c.head_dim
        kv_size = c.num_key_value_heads * c.head_dim
        ffn_size = c.intermediate_size

        shard_specs: list[tuple[str, str, int, int]] = [
            # (target_module, shard_name, row_start, row_len)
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

        # Phase 1: full validation and staging with zero GPU writes.
        for name, weight in weights:
            matched_shard = False
            for target_mod, shard_name, row_start, row_len in shard_specs:
                marker = f".{shard_name}."
                if marker not in name:
                    continue
                target_name = name.replace(marker, f".{target_mod}.")
                if target_name not in params:
                    raise ValueError(
                        f"Unknown mapped Dory weight '{name}' -> '{target_name}'"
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
                raise ValueError(f"Unknown Dory weight parameter '{name}'")
            if name in covered_full or name in covered_shards:
                raise ValueError(f"Duplicate or conflicting weight for '{name}'")
            param = params[name]
            if tuple(weight.shape) != tuple(param.shape):
                raise ValueError(
                    f"Weight '{name}' shape {tuple(weight.shape)} != expected {tuple(param.shape)}"
                )
            covered_full.add(name)
            staged.append((name, param, None, weight))

        # Every partially-sharded stacked target must provide all of its shards.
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
                    f"Incomplete Dory weight update: missing {len(missing_params)} params "
                    f"(e.g. {sorted(missing_params)[:3]})"
                )

        # Phase 2: apply validated in-place copies and synchronize GPU.
        # Wrap any Phase 2 failure in WeightCopyError so the engine quarantines the replica.
        try:
            self._copy_staged_weights(staged)
        except Exception as exc:
            raise WeightCopyError(
                f"GPU weight copy failed mid-update: {exc}"
            ) from exc
        return loaded
