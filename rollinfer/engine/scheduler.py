"""RL and Loop-aware trajectory scheduler with atomic n=G fork and Staleness preemption."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from rollinfer.engine.prefix_tree import SegmentedPrefixTree
from rollinfer.engine.state_pool import OutOfPagesError, StatePool
from rollinfer.protocol.control import PauseMode
from rollinfer.protocol.tito import (
    BranchOutput,
    FinishReason,
    GenerateReq,
    GenerateResp,
    SamplingParams,
    TokenVersionSpan,
)
from rollinfer.runner.forward_batch import BatchMode, ForwardBatch
from rollinfer.runner.model_runner import LoopModelRunner
from rollinfer.runner.sampler import SampleSpec, Sampler


@dataclass
class BranchTracker:
    """Runtime bookkeeping for one active or retracted rollout branch."""

    seq_id: int | None
    req_id: str
    rollout_id: str
    branch_index: int
    group_id: str | None
    rollout_start_ts: float
    group_bucket_ts: float
    enqueue_seq: int
    loop_budget: int
    max_new_tokens: int
    stop_token_ids: tuple[int, ...]
    sampling_params: SamplingParams
    return_model_logprobs: bool
    deterministic: bool
    base_seed: int | None

    # Full token history = prompt + output_token_ids. Note: the last sampled token has NOT
    # passed through forward() yet, so KV committed_len == len(all_token_ids) - 1 while decoding.
    all_token_ids: list[int]
    output_token_ids: list[int]
    sampling_logprobs: list[float]
    model_logprobs: list[float] | None
    token_versions: list[TokenVersionSpan]
    pending_input_token: int
    top_logprob_k: int = 0
    top_logprob_ids_buf: bytearray | None = None
    top_logprob_vals_buf: bytearray | None = None
    support_complete_buf: bytearray | None = None


@dataclass
class RequestTracker:
    """Tracks one GenerateReq (n=1 or n=G) until all branches reach a terminal state."""

    req: GenerateReq
    enqueue_seq: int
    group_bucket_ts: float
    loop_budget: int
    active_branch_ids: set[int] = field(default_factory=set)
    retracted_branches: dict[int, BranchTracker] = field(default_factory=dict)
    completed_branches: dict[int, BranchOutput] = field(default_factory=dict)
    error_msg: str | None = None

    def is_done(self) -> bool:
        return (
            len(self.completed_branches) == self.req.n
            and not self.active_branch_ids
            and not self.retracted_branches
        )

    def build_response(self) -> GenerateResp:
        branches = [self.completed_branches[i] for i in range(self.req.n)]
        return GenerateResp(
            req_id=self.req.req_id,
            group_id=self.req.group_id,
            branches=branches,
            shared_prefix_routing_trace=None,
            error_msg=self.error_msg,
        )


@dataclass
class _WaitingItem:
    """Queued item: either a fresh GenerateReq or a single retracted BranchTracker."""

    req_tracker: RequestTracker
    branch_tracker: BranchTracker | None = None  # None for fresh GenerateReq

    @property
    def sort_key(self) -> tuple[float, float, int, int]:
        if self.branch_tracker is not None:
            b = self.branch_tracker
            return (b.rollout_start_ts, b.group_bucket_ts, b.enqueue_seq, b.branch_index)
        rt = self.req_tracker
        return (rt.req.rollout_start_ts, rt.group_bucket_ts, rt.enqueue_seq, -1)


def _encode_top_logprob_batch(
    ids_list: list[torch.Tensor | None] | None,
    vals_list: list[torch.Tensor | None] | None,
    sup_list: list[bool | None] | None,
    num_rows: int,
) -> list[tuple[int, bytes, bytes, int] | None]:
    """Serialize all active rows' top-K candidates with at most 2 batched GPU->CPU transfers."""
    encoded: list[tuple[int, bytes, bytes, int] | None] = [None] * num_rows
    if ids_list is None or vals_list is None:
        return encoded

    active_rows: list[int] = []
    id_chunks: list[torch.Tensor] = []
    val_chunks: list[torch.Tensor] = []
    row_ks: list[int] = []
    for row_idx in range(num_rows):
        ids_t = ids_list[row_idx]
        vals_t = vals_list[row_idx]
        if ids_t is not None and vals_t is not None:
            active_rows.append(row_idx)
            id_chunks.append(ids_t)
            val_chunks.append(vals_t)
            row_ks.append(int(ids_t.shape[0]))

    if not active_rows:
        return encoded

    # Flatten across rows (supports both homogeneous and heterogeneous K) for 2 fixed D2H copies.
    flat_ids_np = np.ascontiguousarray(
        torch.cat(id_chunks, dim=0).detach().cpu().numpy(), dtype="<i4"
    )
    flat_vals_np = np.ascontiguousarray(
        torch.cat(val_chunks, dim=0).detach().cpu().numpy(), dtype="<f4"
    )
    offset = 0
    for row_idx, k in zip(active_rows, row_ks, strict=True):
        end = offset + k
        sup_flag = (
            1
            if (sup_list is not None and sup_list[row_idx])
            else 0
        )
        encoded[row_idx] = (
            k,
            flat_ids_np[offset:end].tobytes(),
            flat_vals_np[offset:end].tobytes(),
            sup_flag,
        )
        offset = end
    return encoded


def _append_version_span(
    spans: list[TokenVersionSpan], policy_version: int
) -> None:
    if spans and spans[-1].policy_version == policy_version:
        spans[-1].length += 1
    else:
        start = spans[-1].start_offset + spans[-1].length if spans else 0
        spans.append(
            TokenVersionSpan(
                start_offset=start, length=1, policy_version=policy_version
            )
        )


class RolloutScheduler:
    """Staleness & Loop-aware scheduler orchestrating Prefill/Decode, atomic fork, and Pause."""

    def __init__(
        self,
        runner: LoopModelRunner,
        sampler: Sampler,
        state_pool: StatePool,
        prefix_tree: SegmentedPrefixTree,
        max_prefill_batch_size: int = 8,
        max_decode_batch_size: int = 64,
        max_decode_steps_before_prefill: int = 4,
        keep_lease_on_finish: bool = True,
        lease_ttl_sec: float = 300.0,
        oom_preempt_mode: PauseMode = PauseMode.PREEMPT_RETURN,
    ) -> None:
        self.runner = runner
        self.sampler = sampler
        self.state_pool = state_pool
        self.prefix_tree = prefix_tree
        self.max_prefill_batch_size = max_prefill_batch_size
        self.max_decode_batch_size = max_decode_batch_size
        self.max_decode_steps_before_prefill = max_decode_steps_before_prefill
        self.keep_lease_on_finish = keep_lease_on_finish
        self.lease_ttl_sec = lease_ttl_sec
        self.oom_preempt_mode = oom_preempt_mode

        self._next_seq_id = 1
        self._next_enqueue_seq = 1
        self._decode_steps_since_prefill = 0

        self._waiting: list[_WaitingItem] = []
        self._requests: dict[str, RequestTracker] = {}
        self._active_branches: dict[int, BranchTracker] = {}
        self._group_earliest_ts: dict[str, float] = {}

    @property
    def num_waiting(self) -> int:
        return len(self._waiting)

    @property
    def num_running_branches(self) -> int:
        return len(self._active_branches)

    @property
    def num_active_requests(self) -> int:
        return len(self._requests)

    def has_work(self) -> bool:
        return bool(self._waiting or self._active_branches)

    def _alloc_seq_id(self) -> int:
        sid = self._next_seq_id
        self._next_seq_id += 1
        return sid

    def enqueue(self, req: GenerateReq) -> None:
        """Validate and add a new TITO request to the Staleness-sorted waiting queue."""
        req.validate()
        if req.req_id in self._requests:
            raise ValueError(f"Duplicate req_id '{req.req_id}'")
        vocab_size = self.runner.state_plan.vocab_size
        for pos, tok in enumerate(req.token_ids):
            if tok < 0 or tok >= vocab_size:
                raise ValueError(
                    f"token_ids[{pos}]={tok} out of valid range [0, {vocab_size})"
                )
        max_pos = self.runner.state_plan.max_position_embeddings
        if len(req.token_ids) > max_pos:
            raise ValueError(
                f"Prompt length {len(req.token_ids)} exceeds "
                f"max_position_embeddings={max_pos}"
            )
        loop_budget = (
            req.loop_budget
            if req.loop_budget is not None
            else self.runner.state_plan.default_loops
        )
        if loop_budget < 1 or loop_budget > self.runner.state_plan.max_loops:
            raise ValueError(
                f"loop_budget={loop_budget} out of range "
                f"[1, {self.runner.state_plan.max_loops}]"
            )

        if req.group_id is not None:
            prev = self._group_earliest_ts.get(req.group_id)
            bucket_ts = (
                req.rollout_start_ts if prev is None else min(prev, req.rollout_start_ts)
            )
            self._group_earliest_ts[req.group_id] = bucket_ts
        else:
            bucket_ts = req.rollout_start_ts

        tracker = RequestTracker(
            req=req,
            enqueue_seq=self._next_enqueue_seq,
            group_bucket_ts=bucket_ts,
            loop_budget=loop_budget,
        )
        self._next_enqueue_seq += 1
        self._requests[req.req_id] = tracker
        self._waiting.append(_WaitingItem(req_tracker=tracker))

    def _finalize_request_if_done(
        self, req_tracker: RequestTracker
    ) -> GenerateResp | None:
        if not req_tracker.is_done():
            return None
        self._requests.pop(req_tracker.req.req_id, None)
        return req_tracker.build_response()

    def _make_branch_output(
        self, b: BranchTracker, finish_reason: FinishReason
    ) -> BranchOutput:
        num_out = len(b.output_token_ids)
        if b.top_logprob_k > 0 and num_out > 0:
            assert (
                b.top_logprob_ids_buf is not None
                and b.top_logprob_vals_buf is not None
                and b.support_complete_buf is not None
            )
            top_k = b.top_logprob_k
            top_ids: bytes | None = bytes(b.top_logprob_ids_buf)
            top_vals: bytes | None = bytes(b.top_logprob_vals_buf)
            sup_bytes: bytes | None = bytes(b.support_complete_buf)
            assert len(top_ids) == num_out * top_k * 4
            assert len(top_vals) == num_out * top_k * 4
            assert len(sup_bytes) == num_out
        else:
            top_k = 0
            top_ids = None
            top_vals = None
            sup_bytes = None
        return BranchOutput(
            rollout_id=b.rollout_id,
            output_token_ids=list(b.output_token_ids),
            sampling_logprobs=list(b.sampling_logprobs),
            model_logprobs=(
                list(b.model_logprobs) if b.model_logprobs is not None else None
            ),
            token_versions=[
                TokenVersionSpan(
                    start_offset=s.start_offset,
                    length=s.length,
                    policy_version=s.policy_version,
                )
                for s in b.token_versions
            ],
            finish_reason=finish_reason,
            branch_routing_trace=None,
            top_logprob_k=top_k,
            top_logprob_ids=top_ids,
            top_logprob_vals=top_vals,
            support_complete=sup_bytes,
        )

    def _finish_active_branch(
        self,
        branch: BranchTracker,
        finish_reason: FinishReason,
        commit_kv: bool,
        error_msg: str | None = None,
    ) -> GenerateResp | None:
        assert branch.seq_id is not None
        seq_id = branch.seq_id
        self._active_branches.pop(seq_id, None)
        req_tracker = self._requests[branch.req_id]
        req_tracker.active_branch_ids.discard(seq_id)
        if error_msg is not None and req_tracker.error_msg is None:
            req_tracker.error_msg = error_msg

        if commit_kv:
            state = self.state_pool.get_active_seq(seq_id)
            # Only commit tokens whose KV was actually written on GPU (<= committed_len).
            committed_tokens = branch.all_token_ids[: state.committed_len]
            if committed_tokens:
                self.prefix_tree.commit_and_release_branch(
                    seq_id=seq_id,
                    full_token_ids=committed_tokens,
                    keep_lease=(
                        self.keep_lease_on_finish
                        and finish_reason in (FinishReason.STOP, FinishReason.LENGTH)
                    ),
                    rollout_start_ts=branch.rollout_start_ts,
                    lease_ttl_sec=self.lease_ttl_sec,
                )
            else:
                self.prefix_tree.release_branch_without_commit(seq_id)
        else:
            self.prefix_tree.release_branch_without_commit(seq_id)

        branch.seq_id = None
        req_tracker.completed_branches[branch.branch_index] = self._make_branch_output(
            branch, finish_reason
        )
        return self._finalize_request_if_done(req_tracker)

    def _retract_active_branch(self, branch: BranchTracker) -> None:
        """Freeze an active branch back into waiting_queue (for RETRACT_RESUME)."""
        assert branch.seq_id is not None
        seq_id = branch.seq_id
        self._active_branches.pop(seq_id, None)
        req_tracker = self._requests[branch.req_id]
        req_tracker.active_branch_ids.discard(seq_id)

        self.prefix_tree.release_branch_without_commit(seq_id)
        branch.seq_id = None
        req_tracker.retracted_branches[branch.branch_index] = branch
        self._waiting.append(
            _WaitingItem(req_tracker=req_tracker, branch_tracker=branch)
        )

    def _preempt_single_branch(
        self, branch: BranchTracker, mode: PauseMode
    ) -> list[GenerateResp]:
        if mode == PauseMode.RETRACT_RESUME:
            self._retract_active_branch(branch)
            return []
        resp = self._finish_active_branch(
            branch, finish_reason=FinishReason.PREEMPTED, commit_kv=False
        )
        return [resp] if resp is not None else []

    def _pick_preemption_victim(self) -> BranchTracker:
        """Pick the youngest active branch (largest rollout_start_ts) to protect old trajectories."""
        return max(
            self._active_branches.values(),
            key=lambda b: (
                b.rollout_start_ts,
                -len(b.output_token_ids),
                b.seq_id if b.seq_id is not None else -1,
            ),
        )

    def _select_decode_candidates(self) -> list[BranchTracker]:
        """Select up to max_decode_batch_size oldest active branches."""
        ordered = sorted(
            self._active_branches.values(),
            key=lambda b: (
                b.rollout_start_ts,
                b.group_bucket_ts,
                b.seq_id if b.seq_id is not None else -1,
            ),
        )
        return ordered[: self.max_decode_batch_size]

    def step(self) -> tuple[bool, list[GenerateResp]]:
        """Execute at most one GPU step (Prefill or Decode).

        Returns (did_gpu_step, newly_completed_responses).
        """
        if not self.has_work():
            return False, []

        should_prefill = bool(self._waiting) and (
            not self._active_branches
            or self._decode_steps_since_prefill >= self.max_decode_steps_before_prefill
        )
        if should_prefill:
            did_step, resps = self._run_prefill_step()
            if did_step or resps:
                self._decode_steps_since_prefill = 0
                return did_step, resps
            # Could not admit Prefill under current KV pressure -> fall through to Decode.

        if self._active_branches:
            did_step, resps = self._run_decode_step()
            if did_step:
                self._decode_steps_since_prefill += 1
            return did_step, resps

        return False, []

    def _run_prefill_step(self) -> tuple[bool, list[GenerateResp]]:
        finished: list[GenerateResp] = []
        self._waiting.sort(key=lambda item: item.sort_key)

        staged: list[tuple[_WaitingItem, int, list[int], int]] = []
        remaining_waiting: list[_WaitingItem] = []

        idx = 0
        while idx < len(self._waiting):
            item = self._waiting[idx]
            idx += 1

            # Fast path: max_new_tokens == 0 finishes immediately without touching KV cache.
            if (
                item.branch_tracker is None
                and item.req_tracker.req.sampling_params.max_new_tokens == 0
            ):
                req = item.req_tracker.req
                for bi, rid in enumerate(req.rollout_ids):
                    item.req_tracker.completed_branches[bi] = BranchOutput(
                        rollout_id=rid,
                        output_token_ids=[],
                        sampling_logprobs=[],
                        model_logprobs=[] if req.return_model_logprobs else None,
                        token_versions=[],
                        finish_reason=FinishReason.LENGTH,
                        branch_routing_trace=None,
                    )
                resp = self._finalize_request_if_done(item.req_tracker)
                if resp is not None:
                    finished.append(resp)
                continue

            if len(staged) >= self.max_prefill_batch_size:
                remaining_waiting.append(item)
                continue

            if item.branch_tracker is not None:
                tokens = item.branch_tracker.all_token_ids
                rollout_id = item.branch_tracker.rollout_id
                budget = item.branch_tracker.loop_budget
                # Guard resumed retracted branches against exceeding max_position_embeddings.
                max_pos = self.runner.state_plan.max_position_embeddings
                if len(tokens) > max_pos:
                    b = item.branch_tracker
                    item.req_tracker.retracted_branches.pop(b.branch_index, None)
                    err_msg = (
                        f"Retracted branch length {len(tokens)} exceeds "
                        f"max_position_embeddings={max_pos}"
                    )
                    item.req_tracker.error_msg = item.req_tracker.error_msg or err_msg
                    item.req_tracker.completed_branches[b.branch_index] = (
                        self._make_branch_output(b, FinishReason.ERROR)
                    )
                    resp = self._finalize_request_if_done(item.req_tracker)
                    if resp is not None:
                        finished.append(resp)
                    continue
            else:
                tokens = item.req_tracker.req.token_ids
                rollout_id = item.req_tracker.req.rollout_ids[0]
                budget = item.req_tracker.loop_budget

            seq_id = self._alloc_seq_id()
            bound = False
            try:
                match, _ = self.prefix_tree.match_and_create_branch(
                    seq_id=seq_id,
                    rollout_id=rollout_id,
                    token_ids=tokens,
                    loop_budget=budget,
                    copy_mode="cow",
                )
                bound = True
                self.prefix_tree.prepare_step(
                    seq_id=seq_id,
                    new_total_len=len(tokens),
                    earliest_query_pos=match.recompute_start_pos,
                )
            except OutOfPagesError:
                if bound:
                    self.prefix_tree.release_branch_without_commit(seq_id)
                if staged:
                    # Run already-staged Prefill items; keep this item queued for next step.
                    remaining_waiting.append(item)
                    remaining_waiting.extend(self._waiting[idx:])
                    break
                if self._active_branches:
                    # Wait for active Decode branches to free KV pages.
                    remaining_waiting.append(item)
                    remaining_waiting.extend(self._waiting[idx:])
                    break
                # Empty engine + eviction already tried -> request exceeds engine KV capacity!
                err_msg = "KV cache capacity exceeded for single prefill request"
                if item.branch_tracker is not None:
                    b = item.branch_tracker
                    item.req_tracker.retracted_branches.pop(b.branch_index, None)
                    item.req_tracker.error_msg = item.req_tracker.error_msg or err_msg
                    item.req_tracker.completed_branches[b.branch_index] = (
                        self._make_branch_output(b, FinishReason.ERROR)
                    )
                    resp = self._finalize_request_if_done(item.req_tracker)
                    if resp is not None:
                        finished.append(resp)
                else:
                    req = item.req_tracker.req
                    item.req_tracker.error_msg = err_msg
                    for bi, rid in enumerate(req.rollout_ids):
                        item.req_tracker.completed_branches[bi] = BranchOutput(
                            rollout_id=rid,
                            output_token_ids=[],
                            sampling_logprobs=[],
                            model_logprobs=[] if req.return_model_logprobs else None,
                            token_versions=[],
                            finish_reason=FinishReason.ERROR,
                            branch_routing_trace=None,
                        )
                    resp = self._finalize_request_if_done(item.req_tracker)
                    if resp is not None:
                        finished.append(resp)
                continue

            # Once safely pinned by active seq_id, release any prior external tool-wait lease.
            if item.branch_tracker is not None:
                item.req_tracker.retracted_branches.pop(
                    item.branch_tracker.branch_index, None
                )
                self.prefix_tree.release_lease(item.branch_tracker.rollout_id)
            else:
                req = item.req_tracker.req
                if req.parent_rollout_id is not None:
                    self.prefix_tree.release_lease(req.parent_rollout_id)
                for rid in req.rollout_ids:
                    self.prefix_tree.release_lease(rid)

            staged.append((item, seq_id, match.recompute_tokens, match.recompute_start_pos))

        self._waiting = remaining_waiting

        if not staged:
            return False, finished

        try:
            batch = ForwardBatch.from_sequences(
                mode=BatchMode.PREFILL,
                seq_ids=[sid for _, sid, _, _ in staged],
                token_ids_per_seq=[toks for _, _, toks, _ in staged],
                start_positions=[spos for _, _, _, spos in staged],
                loop_budgets=[
                    (
                        item.branch_tracker.loop_budget
                        if item.branch_tracker is not None
                        else item.req_tracker.loop_budget
                    )
                    for item, _, _, _ in staged
                ],
                device=self.runner.device,
                deterministic=all(
                    (
                        item.branch_tracker.deterministic
                        if item.branch_tracker is not None
                        else item.req_tracker.req.deterministic
                    )
                    for item, _, _, _ in staged
                ),
            )
            fwd_out = self.runner.forward(batch, self.state_pool)
        except Exception:
            # Release every staged Prefill sequence's KV pages and restore retracted branches
            # back into waiting_queue so their parent RequestTracker is never orphaned.
            for item, sid, _, _ in staged:
                if self.state_pool.has_active_seq(sid):
                    self.prefix_tree.release_branch_without_commit(sid)
                if item.branch_tracker is not None:
                    b = item.branch_tracker
                    b.seq_id = None
                    item.req_tracker.retracted_branches[b.branch_index] = b
                    self._waiting.append(item)
                else:
                    self._requests.pop(item.req_tracker.req.req_id, None)
            raise

        for _, sid, _, _ in staged:
            self.state_pool.mark_step_committed(sid)

        sample_specs: list[SampleSpec] = []
        for item, _, _, _ in staged:
            if item.branch_tracker is not None:
                b = item.branch_tracker
                p = SamplingParams(
                    max_new_tokens=b.max_new_tokens,
                    temperature=b.sampling_params.temperature,
                    top_p=b.sampling_params.top_p,
                    top_k=b.sampling_params.top_k,
                    stop_token_ids=list(b.stop_token_ids),
                    seeds=[b.base_seed] if b.base_seed is not None else None,
                    return_top_logprobs=b.sampling_params.return_top_logprobs,
                )
                sample_specs.append(
                    SampleSpec(
                        params=p,
                        num_samples=1,
                        return_model_logprobs=b.return_model_logprobs,
                        gen_step=len(b.output_token_ids),
                    )
                )
            else:
                req = item.req_tracker.req
                sample_specs.append(
                    SampleSpec(
                        params=req.sampling_params,
                        num_samples=req.n,
                        return_model_logprobs=req.return_model_logprobs,
                        gen_step=0,
                    )
                )

        samp_out = self.sampler.sample(fwd_out.logits, sample_specs)
        cur_ver = self.prefix_tree.current_policy_version
        encoded_top_lps = _encode_top_logprob_batch(
            samp_out.top_logprob_ids,
            samp_out.top_logprob_vals,
            samp_out.support_complete,
            num_rows=len(staged),
        )

        for row_idx, (item, parent_sid, _, _) in enumerate(staged):
            toks_t = samp_out.token_ids[row_idx].tolist()
            samp_lps = samp_out.sampling_logprobs[row_idx].tolist()
            mod_lps_t = samp_out.model_logprobs[row_idx]
            mod_lps = mod_lps_t.tolist() if mod_lps_t is not None else None
            row_top_lp = encoded_top_lps[row_idx]

            if item.branch_tracker is not None:
                # Resumed retracted branch: append sampled token and either finish or enter Decode.
                b = item.branch_tracker
                tok = int(toks_t[0])
                b.all_token_ids.append(tok)
                b.output_token_ids.append(tok)
                b.sampling_logprobs.append(float(samp_lps[0]))
                if b.model_logprobs is not None and mod_lps is not None:
                    b.model_logprobs.append(float(mod_lps[0]))
                if row_top_lp is not None:
                    top_k, ids_b, vals_b, sup_b = row_top_lp
                    assert (
                        b.top_logprob_ids_buf is not None
                        and b.top_logprob_vals_buf is not None
                        and b.support_complete_buf is not None
                    )
                    assert b.top_logprob_k == top_k
                    b.top_logprob_ids_buf.extend(ids_b)
                    b.top_logprob_vals_buf.extend(vals_b)
                    b.support_complete_buf.append(sup_b)
                _append_version_span(b.token_versions, cur_ver)
                b.pending_input_token = tok
                b.seq_id = parent_sid

                self._active_branches[parent_sid] = b
                item.req_tracker.active_branch_ids.add(parent_sid)

                finish_reason = self._check_finish_reason(
                    tok, len(b.output_token_ids), b.max_new_tokens, b.stop_token_ids
                )
                if finish_reason is not None:
                    resp = self._finish_active_branch(b, finish_reason, commit_kv=True)
                    if resp is not None:
                        finished.append(resp)
                continue

            # Fresh GenerateReq (n=1 or n=G atomic fork).
            req = item.req_tracker.req
            sp = req.sampling_params
            stop_tuple = tuple(sp.stop_token_ids)
            survivors: list[tuple[int, int, float, float | None]] = []

            for bi in range(req.n):
                tok = int(toks_t[bi])
                slp = float(samp_lps[bi])
                mlp = float(mod_lps[bi]) if mod_lps is not None else None
                finish_reason = self._check_finish_reason(
                    tok, 1, sp.max_new_tokens, stop_tuple
                )
                if finish_reason is not None:
                    item.req_tracker.completed_branches[bi] = BranchOutput(
                        rollout_id=req.rollout_ids[bi],
                        output_token_ids=[tok],
                        sampling_logprobs=[slp],
                        model_logprobs=[mlp] if mlp is not None else None,
                        token_versions=[
                            TokenVersionSpan(
                                start_offset=0, length=1, policy_version=cur_ver
                            )
                        ],
                        finish_reason=finish_reason,
                        branch_routing_trace=None,
                        top_logprob_k=row_top_lp[0] if row_top_lp is not None else 0,
                        top_logprob_ids=(
                            row_top_lp[1] if row_top_lp is not None else None
                        ),
                        top_logprob_vals=(
                            row_top_lp[2] if row_top_lp is not None else None
                        ),
                        support_complete=(
                            bytes([row_top_lp[3]]) if row_top_lp is not None else None
                        ),
                    )
                else:
                    survivors.append((bi, tok, slp, mlp))

            if not survivors:
                self.prefix_tree.commit_and_release_branch(
                    seq_id=parent_sid,
                    full_token_ids=req.token_ids,
                    keep_lease=self.keep_lease_on_finish,
                    rollout_start_ts=req.rollout_start_ts,
                    lease_ttl_sec=self.lease_ttl_sec,
                )
                resp = self._finalize_request_if_done(item.req_tracker)
                if resp is not None:
                    finished.append(resp)
                continue

            if len(survivors) == 1:
                # Single-survivor zero-copy fast path: reuse parent_sid and sync rollout_id!
                bi, tok, slp, mlp = survivors[0]
                surv_rollout_id = req.rollout_ids[bi]
                self.state_pool.set_active_rollout_id(parent_sid, surv_rollout_id)
                b = self._build_new_branch_tracker(
                    seq_id=parent_sid,
                    req_tracker=item.req_tracker,
                    branch_index=bi,
                    first_token=tok,
                    first_samp_lp=slp,
                    first_mod_lp=mlp,
                    policy_version=cur_ver,
                    first_top_lp=row_top_lp,
                )
                self._active_branches[parent_sid] = b
                item.req_tracker.active_branch_ids.add(parent_sid)
                continue

            # Multiple survivors (G_active >= 2): atomic fork from committed parent prompt.
            child_sids = [self._alloc_seq_id() for _ in survivors]
            child_rids = [req.rollout_ids[bi] for bi, _, _, _ in survivors]
            try:
                self.prefix_tree.fork_branch(
                    parent_seq_id=parent_sid,
                    child_seq_ids=child_sids,
                    child_rollout_ids=child_rids,
                    copy_mode="eager",
                )
            except OutOfPagesError:
                # Fallback to CoW fork (zero new page allocations; cannot OOM).
                self.prefix_tree.fork_branch(
                    parent_seq_id=parent_sid,
                    child_seq_ids=child_sids,
                    child_rollout_ids=child_rids,
                    copy_mode="cow",
                )

            # Commit shared prompt node into prefix tree and release parent handle.
            self.prefix_tree.commit_and_release_branch(
                seq_id=parent_sid,
                full_token_ids=req.token_ids,
                keep_lease=False,
            )

            for child_sid, (bi, tok, slp, mlp) in zip(
                child_sids, survivors, strict=True
            ):
                b = self._build_new_branch_tracker(
                    seq_id=child_sid,
                    req_tracker=item.req_tracker,
                    branch_index=bi,
                    first_token=tok,
                    first_samp_lp=slp,
                    first_mod_lp=mlp,
                    policy_version=cur_ver,
                    first_top_lp=row_top_lp,
                )
                self._active_branches[child_sid] = b
                item.req_tracker.active_branch_ids.add(child_sid)

        return True, finished

    def _build_new_branch_tracker(
        self,
        seq_id: int,
        req_tracker: RequestTracker,
        branch_index: int,
        first_token: int,
        first_samp_lp: float,
        first_mod_lp: float | None,
        policy_version: int,
        first_top_lp: tuple[int, bytes, bytes, int] | None = None,
    ) -> BranchTracker:
        req = req_tracker.req
        sp = req.sampling_params
        base_seed = sp.seeds[branch_index] if sp.seeds is not None else None
        return BranchTracker(
            seq_id=seq_id,
            req_id=req.req_id,
            rollout_id=req.rollout_ids[branch_index],
            branch_index=branch_index,
            group_id=req.group_id,
            rollout_start_ts=req.rollout_start_ts,
            group_bucket_ts=req_tracker.group_bucket_ts,
            enqueue_seq=req_tracker.enqueue_seq,
            loop_budget=req_tracker.loop_budget,
            max_new_tokens=sp.max_new_tokens,
            stop_token_ids=tuple(sp.stop_token_ids),
            sampling_params=sp,
            return_model_logprobs=req.return_model_logprobs,
            deterministic=req.deterministic,
            base_seed=base_seed,
            all_token_ids=list(req.token_ids) + [first_token],
            output_token_ids=[first_token],
            sampling_logprobs=[first_samp_lp],
            model_logprobs=[first_mod_lp] if req.return_model_logprobs else None,
            token_versions=[
                TokenVersionSpan(
                    start_offset=0, length=1, policy_version=policy_version
                )
            ],
            pending_input_token=first_token,
            top_logprob_k=first_top_lp[0] if first_top_lp is not None else 0,
            top_logprob_ids_buf=(
                bytearray(first_top_lp[1]) if first_top_lp is not None else None
            ),
            top_logprob_vals_buf=(
                bytearray(first_top_lp[2]) if first_top_lp is not None else None
            ),
            support_complete_buf=(
                bytearray([first_top_lp[3]]) if first_top_lp is not None else None
            ),
        )

    @staticmethod
    def _check_finish_reason(
        token_id: int,
        num_generated: int,
        max_new_tokens: int,
        stop_token_ids: tuple[int, ...],
    ) -> FinishReason | None:
        if token_id in stop_token_ids:
            return FinishReason.STOP
        if num_generated >= max_new_tokens:
            return FinishReason.LENGTH
        return None

    def _run_decode_step(self) -> tuple[bool, list[GenerateResp]]:
        finished: list[GenerateResp] = []

        max_pos = self.runner.state_plan.max_position_embeddings

        while self._active_branches:
            # Terminate any branch whose next Decode position would reach max_position_embeddings
            # BEFORE calling prepare_step() or forward().
            pos_overflow = [
                b
                for b in list(self._active_branches.values())
                if b.seq_id is not None
                and self.state_pool.get_active_seq(b.seq_id).committed_len >= max_pos
            ]
            if pos_overflow:
                for b in pos_overflow:
                    assert b.seq_id is not None
                    cur_len = self.state_pool.get_active_seq(b.seq_id).committed_len
                    resp = self._finish_active_branch(
                        b,
                        finish_reason=FinishReason.ERROR,
                        commit_kv=True,
                        error_msg=(
                            f"Next decode position {cur_len} exceeds "
                            f"max_position_embeddings={max_pos}"
                        ),
                    )
                    if resp is not None:
                        finished.append(resp)
                if not self._active_branches:
                    return False, finished

            candidates = self._select_decode_candidates()
            prepared_ids: list[int] = []
            start_positions: list[int] = []
            oom_hit = False

            for b in candidates:
                assert b.seq_id is not None
                state = self.state_pool.get_active_seq(b.seq_id)
                cur_committed = state.committed_len
                try:
                    self.prefix_tree.prepare_step(
                        seq_id=b.seq_id,
                        new_total_len=cur_committed + 1,
                        earliest_query_pos=cur_committed,
                    )
                    prepared_ids.append(b.seq_id)
                    start_positions.append(cur_committed)
                except OutOfPagesError:
                    oom_hit = True
                    break

            if oom_hit:
                # Abort all already-prepared reservations in this candidate batch first so
                # retrying prepare_step() never hits uncommitted reservation errors.
                for sid in prepared_ids:
                    self.state_pool.abort_step_reservation(sid)

                if len(self._active_branches) == 1:
                    only_branch = next(iter(self._active_branches.values()))
                    resp = self._finish_active_branch(
                        only_branch,
                        finish_reason=FinishReason.ERROR,
                        commit_kv=False,
                        error_msg="KV cache capacity exceeded for single decode sequence",
                    )
                    if resp is not None:
                        finished.append(resp)
                    return False, finished

                victim = self._pick_preemption_victim()
                finished.extend(
                    self._preempt_single_branch(victim, mode=self.oom_preempt_mode)
                )
                continue

            try:
                batch = ForwardBatch.from_sequences(
                    mode=BatchMode.DECODE,
                    seq_ids=[b.seq_id for b in candidates if b.seq_id is not None],
                    token_ids_per_seq=[[b.pending_input_token] for b in candidates],
                    start_positions=start_positions,
                    loop_budgets=[b.loop_budget for b in candidates],
                    device=self.runner.device,
                    deterministic=all(b.deterministic for b in candidates),
                )
                fwd_out = self.runner.forward(batch, self.state_pool)
            except Exception:
                # Revert uncommitted Decode reservations on forward failure so active branches
                # remain cleanly at committed_len == reserved_len with zero leaked pages.
                for sid in prepared_ids:
                    if self.state_pool.has_active_seq(sid):
                        self.state_pool.abort_step_reservation(sid)
                raise

            for sid in prepared_ids:
                self.state_pool.mark_step_committed(sid)

            sample_specs: list[SampleSpec] = []
            for b in candidates:
                p = SamplingParams(
                    max_new_tokens=b.max_new_tokens,
                    temperature=b.sampling_params.temperature,
                    top_p=b.sampling_params.top_p,
                    top_k=b.sampling_params.top_k,
                    stop_token_ids=list(b.stop_token_ids),
                    seeds=[b.base_seed] if b.base_seed is not None else None,
                    return_top_logprobs=b.sampling_params.return_top_logprobs,
                )
                sample_specs.append(
                    SampleSpec(
                        params=p,
                        num_samples=1,
                        return_model_logprobs=b.return_model_logprobs,
                        gen_step=len(b.output_token_ids),
                    )
                )

            samp_out = self.sampler.sample(fwd_out.logits, sample_specs)
            cur_ver = self.prefix_tree.current_policy_version

            # Single batched D2H transfer across all Decode branches (replaces 2*B .item() syncs).
            all_toks = torch.cat(samp_out.token_ids, dim=0).tolist()
            all_slps = torch.cat(samp_out.sampling_logprobs, dim=0).tolist()
            need_mlp = any(m is not None for m in samp_out.model_logprobs)
            all_mlps = (
                [
                    float(m[0].item()) if m is not None else None
                    for m in samp_out.model_logprobs
                ]
                if need_mlp
                else None
            )
            encoded_top_lps = _encode_top_logprob_batch(
                samp_out.top_logprob_ids,
                samp_out.top_logprob_vals,
                samp_out.support_complete,
                num_rows=len(candidates),
            )

            for row_idx, b in enumerate(candidates):
                tok = int(all_toks[row_idx])
                slp = float(all_slps[row_idx])
                mlp = all_mlps[row_idx] if all_mlps is not None else None

                b.all_token_ids.append(tok)
                b.output_token_ids.append(tok)
                b.sampling_logprobs.append(slp)
                if b.model_logprobs is not None and mlp is not None:
                    b.model_logprobs.append(mlp)
                row_top_lp = encoded_top_lps[row_idx]
                if row_top_lp is not None:
                    top_k, ids_b, vals_b, sup_b = row_top_lp
                    assert (
                        b.top_logprob_ids_buf is not None
                        and b.top_logprob_vals_buf is not None
                        and b.support_complete_buf is not None
                    )
                    assert b.top_logprob_k == top_k
                    b.top_logprob_ids_buf.extend(ids_b)
                    b.top_logprob_vals_buf.extend(vals_b)
                    b.support_complete_buf.append(sup_b)
                _append_version_span(b.token_versions, cur_ver)
                b.pending_input_token = tok

                finish_reason = self._check_finish_reason(
                    tok, len(b.output_token_ids), b.max_new_tokens, b.stop_token_ids
                )
                if finish_reason is not None:
                    resp = self._finish_active_branch(b, finish_reason, commit_kv=True)
                    if resp is not None:
                        finished.append(resp)

            return True, finished

        return False, finished

    def pause_all(
        self, mode: PauseMode = PauseMode.PREEMPT_RETURN, preempt_waiting: bool = False
    ) -> list[GenerateResp]:
        """Pause at 1-token step boundary, releasing all active GPU KV pages immediately."""
        emitted: list[GenerateResp] = []
        active_snapshot = list(self._active_branches.values())

        if mode == PauseMode.PREEMPT_RETURN:
            for b in active_snapshot:
                resp = self._finish_active_branch(
                    b, finish_reason=FinishReason.PREEMPTED, commit_kv=False
                )
                if resp is not None:
                    emitted.append(resp)
            # Also preempt any previously retracted branches belonging to partial requests.
            remaining_waiting: list[_WaitingItem] = []
            for item in self._waiting:
                if item.branch_tracker is not None:
                    b = item.branch_tracker
                    item.req_tracker.retracted_branches.pop(b.branch_index, None)
                    item.req_tracker.completed_branches[b.branch_index] = (
                        self._make_branch_output(b, FinishReason.PREEMPTED)
                    )
                    resp = self._finalize_request_if_done(item.req_tracker)
                    if resp is not None:
                        emitted.append(resp)
                elif preempt_waiting:
                    req = item.req_tracker.req
                    for bi, rid in enumerate(req.rollout_ids):
                        item.req_tracker.completed_branches[bi] = BranchOutput(
                            rollout_id=rid,
                            output_token_ids=[],
                            sampling_logprobs=[],
                            model_logprobs=[] if req.return_model_logprobs else None,
                            token_versions=[],
                            finish_reason=FinishReason.PREEMPTED,
                            branch_routing_trace=None,
                        )
                    resp = self._finalize_request_if_done(item.req_tracker)
                    if resp is not None:
                        emitted.append(resp)
                else:
                    remaining_waiting.append(item)
            self._waiting = remaining_waiting
        else:
            # RETRACT_RESUME: freeze every active branch back into waiting_queue by branch_index.
            for b in active_snapshot:
                self._retract_active_branch(b)

        return emitted
