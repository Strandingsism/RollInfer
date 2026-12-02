"""Component 3: LoopModelRunner executing Prelude -> Core (early-exit) -> Coda."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from rollinfer.kernels.dory_ops import OpsBackend
from rollinfer.kernels.loop_ops import scatter_rows
from rollinfer.models.base import LoopModel, SingleTensorCarry
from rollinfer.runner.cuda_graph import CUDAGraphConfig, SegmentedDecodeCUDAGraph
from rollinfer.runner.forward_batch import ForwardBatch, KVStateAccessor, PassContext


@dataclass
class ForwardOutput:
    """Pure model forward output strictly decoupled from token sampling."""

    logits: torch.Tensor  # [B, vocab_size] float32


class LoopModelRunner:
    """Executes three-stage LoopModel forward passes with per-pass early exit."""

    def __init__(
        self,
        model: LoopModel,
        device: torch.device,
        dtype: torch.dtype,
        ops_backend: OpsBackend = "torch",
        cuda_graph_config: CUDAGraphConfig | None = None,
    ) -> None:
        self.model = model.to(device=device, dtype=dtype)
        self.model.eval()
        self.device = device
        self.dtype = dtype
        self.ops_backend = ops_backend
        self.state_plan = self.model.get_state_plan()
        self._has_core = self.state_plan.has_core
        self._cuda_graph: SegmentedDecodeCUDAGraph | None = (
            SegmentedDecodeCUDAGraph(
                model=self.model,
                config=cuda_graph_config,
                device=device,
                dtype=dtype,
                ops_backend=ops_backend,
            )
            if cuda_graph_config is not None and cuda_graph_config.enabled
            else None
        )

    @property
    def has_cuda_graph_enabled(self) -> bool:
        return self._cuda_graph is not None

    @property
    def cuda_graph_capture_count(self) -> int:
        return self._cuda_graph.capture_count if self._cuda_graph is not None else 0

    def capture_cuda_graphs(self, state_pool) -> None:
        """Capture segmented Decode CUDA Graphs against a pre-allocated StatePool."""
        if self._cuda_graph is not None:
            self._cuda_graph.capture(state_pool)

    def release_cuda_graphs(self) -> None:
        """Release all captured CUDA Graphs and static pools prior to sleep/offload."""
        if self._cuda_graph is not None:
            self._cuda_graph.release()

    @torch.inference_mode()
    def forward(
        self,
        batch: ForwardBatch,
        kv_cache: KVStateAccessor,
    ) -> ForwardOutput:
        """Run Prelude -> Core (heterogeneous early-exit) -> Coda -> FP32 logits."""
        if self._cuda_graph is not None and self._cuda_graph.can_execute(
            batch, kv_cache
        ):
            logits = self._cuda_graph.execute_decode(batch, kv_cache)  # type: ignore[arg-type]
            return ForwardOutput(logits=logits)
        batch_ctx = (
            kv_cache.forward_batch_context(batch)
            if hasattr(kv_cache, "forward_batch_context")
            else nullcontext()
        )
        with batch_ctx:
            return self._forward_eager(batch, kv_cache)

    def _forward_eager(
        self,
        batch: ForwardBatch,
        kv_cache: KVStateAccessor,
    ) -> ForwardOutput:
        num_tokens = batch.input_ids.shape[0]
        hidden_size = self.state_plan.hidden_size

        carry = self.model.forward_prelude(
            input_ids=batch.input_ids,
            positions=batch.positions,
            batch=batch,
            kv_cache=kv_cache,
        )

        # Fast path for standard non-looped Dense models declaring has_core=False.
        if not self._has_core:
            if isinstance(carry, SingleTensorCarry):
                hidden = carry.hidden_states
            else:
                all_idx = torch.arange(num_tokens, dtype=torch.int64, device=self.device)
                hidden = carry.extract_output(all_idx)
            coda_out = self.model.forward_coda(
                hidden_states=hidden,
                positions=batch.positions,
                batch=batch,
                kv_cache=kv_cache,
            )
            selected = coda_out.index_select(0, batch.logits_indices.long())
            logits = self.model.compute_logits(selected)
            return ForwardOutput(logits=logits)

        # Preallocate buffer that reassembles every token's post-Core hidden state
        # in the original batch order before running Coda.
        coda_inputs = torch.empty(
            (num_tokens, hidden_size), dtype=self.dtype, device=self.device
        )

        active_seq_ids = list(batch.seq_ids)
        if batch.seq_q_lens_cpu is not None:
            active_seq_q_lens = list(batch.seq_q_lens_cpu)
            q_starts = [0]
            for ql in active_seq_q_lens:
                q_starts.append(q_starts[-1] + ql)
        else:
            q_starts = batch.query_start_loc.tolist()
            active_seq_q_lens = [
                q_starts[i + 1] - q_starts[i] for i in range(len(active_seq_ids))
            ]
        active_seq_budgets = (
            list(batch.loop_budgets_cpu)
            if batch.loop_budgets_cpu is not None
            else batch.loop_budgets.tolist()
        )
        active_orig_ranges = [
            (q_starts[i], q_starts[i + 1]) for i in range(len(active_seq_ids))
        ]

        active_positions = batch.positions
        active_query_start_loc = batch.query_start_loc
        active_token_to_seq = batch.token_to_seq

        for pass_idx in range(batch.max_loops_in_batch):
            pass_ctx = PassContext(
                pass_idx=pass_idx,
                mode=batch.mode,
                seq_ids=tuple(active_seq_ids),
                positions=active_positions,
                query_start_loc=active_query_start_loc,
                token_to_seq=active_token_to_seq,
                deterministic=batch.deterministic,
            )
            carry = self.model.forward_core_pass(
                pass_idx=pass_idx,
                carry=carry,
                pass_ctx=pass_ctx,
                kv_cache=kv_cache,
            )

            completed_loops = pass_idx + 1
            done_local: list[int] = []
            done_orig: list[int] = []
            keep_local: list[int] = []

            next_seq_ids: list[int] = []
            next_seq_q_lens: list[int] = []
            next_seq_budgets: list[int] = []
            next_orig_ranges: list[tuple[int, int]] = []

            local_cursor = 0
            for sid, q_len, budget, orig_range in zip(
                active_seq_ids,
                active_seq_q_lens,
                active_seq_budgets,
                active_orig_ranges,
                strict=True,
            ):
                local_end = local_cursor + q_len
                if budget == completed_loops:
                    done_local.extend(range(local_cursor, local_end))
                    done_orig.extend(range(orig_range[0], orig_range[1]))
                else:
                    keep_local.extend(range(local_cursor, local_end))
                    next_seq_ids.append(sid)
                    next_seq_q_lens.append(q_len)
                    next_seq_budgets.append(budget)
                    next_orig_ranges.append(orig_range)
                local_cursor = local_end

            if done_local:
                done_local_t = torch.tensor(
                    done_local, dtype=torch.int64, device=self.device
                )
                done_orig_t = torch.tensor(
                    done_orig, dtype=torch.int64, device=self.device
                )
                done_hidden = carry.extract_output(done_local_t)
                scatter_rows(
                    coda_inputs,
                    done_hidden,
                    done_orig_t,
                    backend=self.ops_backend,
                )

            if not next_seq_ids:
                break

            if done_local:
                # Only compact tensors and rebuild CSR views when at least one sequence exited.
                keep_local_t = torch.tensor(
                    keep_local, dtype=torch.int64, device=self.device
                )
                carry = carry.compact(keep_local_t)
                active_positions = active_positions.index_select(0, keep_local_t)

                new_q_starts = [0]
                new_tok_to_seq: list[int] = []
                running = 0
                for new_idx, q_len in enumerate(next_seq_q_lens):
                    running += q_len
                    new_q_starts.append(running)
                    new_tok_to_seq.extend([new_idx] * q_len)

                active_query_start_loc = torch.tensor(
                    new_q_starts, dtype=torch.int32, device=self.device
                )
                active_token_to_seq = torch.tensor(
                    new_tok_to_seq, dtype=torch.int32, device=self.device
                )
                active_seq_ids = next_seq_ids
                active_seq_q_lens = next_seq_q_lens
                active_seq_budgets = next_seq_budgets
                active_orig_ranges = next_orig_ranges

        coda_out = self.model.forward_coda(
            hidden_states=coda_inputs,
            positions=batch.positions,
            batch=batch,
            kv_cache=kv_cache,
        )
        selected = coda_out.index_select(0, batch.logits_indices.long())
        logits = self.model.compute_logits(selected)
        return ForwardOutput(logits=logits)

    def update_weights_inplace(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        return self.model.load_weights_inplace(weights)
