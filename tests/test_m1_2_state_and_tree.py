"""M1-2 GPU tests: 3D StatePool, SegmentedPrefixTree, SWA eviction, and OOM rollback."""

from __future__ import annotations

import time

import pytest
import torch

from rollinfer.engine import (
    EVICTED_PAGE_ID,
    OutOfPagesError,
    PoolKey,
    SegmentedPrefixTree,
    StatePool,
)
from rollinfer.kernels.attention import paged_attention
from rollinfer.models.base import StateKind
from rollinfer.models.dory import DoryConfig, DoryForCausalLM
from rollinfer.runner.forward_batch import (
    BatchMode,
    ForwardBatch,
    LayerKVView,
    SimpleKVCache,
)
from rollinfer.runner.model_runner import LoopModelRunner


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_dory_config(
    kv_mode: str = "per_loop",
    sliding_window: int = 4,
    max_loops: int = 4,
) -> DoryConfig:
    return DoryConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=8,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        sliding_window=sliding_window,
        layer_types=[
            "sliding_attention",  # 0: prelude SWA
            "mlp",  # 1: prelude MLP
            "sliding_attention",  # 2: core SWA
            "mlp",  # 3: core MLP
            "full_attention",  # 4: core Full
            "mlp",  # 5: core MLP
            "full_attention",  # 6: coda Full
            "mlp",  # 7: coda MLP
        ],
        n_input_layers=2,
        n_recurrent_layers=4,
        n_output_layers=2,
        n_recurrent_loops=2,
        max_recurrent_loops=max_loops,
        recurrent_kv_cache_mode=kv_mode,  # type: ignore[arg-type]
    )


def _init_dory(
    config: DoryConfig,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 42,
) -> DoryForCausalLM:
    backend = "triton" if device.type == "cuda" else "torch"
    torch.manual_seed(seed)
    model = DoryForCausalLM(config, ops_backend=backend).to(device=device, dtype=dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                torch.nn.init.normal_(param, mean=0.0, std=0.05)
            elif "alpha" in name or "sqk" in name or "s_gate" in name or "suv" in name:
                param.fill_(config.initializer_range)
                param.add_(torch.randn_like(param) * (config.initializer_range * 0.25))
            elif "logit_scale" in name:
                param.fill_(config.initializer_range)
                param.add_(torch.randn_like(param) * (config.initializer_range * 0.1))
    model.eval()
    return model


def _solo_simple_kv_run(
    runner: LoopModelRunner,
    prompt: list[int],
    decode_tokens: list[int],
    loop_budget: int,
    page_size: int = 4,
) -> list[torch.Tensor]:
    """Run a single standalone sequence using M1-1 SimpleKVCache as golden reference."""
    kv = SimpleKVCache(
        runner.state_plan,
        num_pages_per_pool=32,
        page_size=page_size,
        device=runner.device,
        dtype=runner.dtype,
    )
    kv.reserve_seq(0, len(prompt), loop_budget=loop_budget)
    outs = [
        runner.forward(
            ForwardBatch.from_sequences(
                mode=BatchMode.PREFILL,
                seq_ids=[0],
                token_ids_per_seq=[prompt],
                start_positions=[0],
                loop_budgets=[loop_budget],
                device=runner.device,
            ),
            kv,
        ).logits
    ]
    pos = len(prompt)
    for tok in decode_tokens:
        kv.reserve_seq(0, pos + 1, loop_budget=loop_budget)
        outs.append(
            runner.forward(
                ForwardBatch.from_sequences(
                    mode=BatchMode.DECODE,
                    seq_ids=[0],
                    token_ids_per_seq=[[tok]],
                    start_positions=[pos],
                    loop_budgets=[loop_budget],
                    device=runner.device,
                ),
                kv,
            ).logits
        )
        pos += 1
    return outs


@pytest.mark.parametrize("copy_mode", ["cow", "eager"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_n8_atomic_fork_cow_and_eager_alignment(
    copy_mode: str, dtype: torch.dtype
) -> None:
    """Criterion 1: whole-page zero-copy sharing + CoW/eager tail copy + decode parity."""
    device = _device()
    cfg = _make_dory_config(kv_mode="per_loop", sliding_window=64)
    model = _init_dory(cfg, device=device, dtype=dtype, seed=501)
    backend = "triton" if device.type == "cuda" else "torch"
    runner = LoopModelRunner(model, device=device, dtype=dtype, ops_backend=backend)

    page_size = 4
    pool = StatePool(
        runner.state_plan,
        num_pages_per_pool=64,
        page_size=page_size,
        device=device,
        dtype=dtype,
    )
    assert not pool.has_routing_table
    assert not pool.has_boundary_states
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=1)

    # L=10 with P=4 -> 2 full pages (0..7) + 2 tail tokens (8..9).
    prompt = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    loop_budget = 2
    match = tree.match_prefix(prompt, loop_budget=loop_budget)
    assert match.effective_prefix_len == 0

    parent_state = tree.create_branch_from_match(
        seq_id=0, rollout_id="parent", match=match
    )
    tree.prepare_step(seq_id=0, new_total_len=len(prompt))
    parent_logits = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[0],
            token_ids_per_seq=[prompt],
            start_positions=[0],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    ).logits
    pool.mark_step_committed(seq_id=0)

    # Atomic n=8 fork at committed_len=10.
    child_ids = list(range(1, 9))
    child_rollouts = [f"r-{i}" for i in range(8)]
    children = tree.fork_branch(
        parent_seq_id=0,
        child_seq_ids=child_ids,
        child_rollout_ids=child_rollouts,
        copy_mode=copy_mode,  # type: ignore[arg-type]
    )

    # Verify zero-copy full-page sharing & exact refcounts across every active pool.
    for pk in pool.pools_for_loop_budget(loop_budget):
        p_full_0, p_full_1, p_tail = parent_state.pool_pages[pk]
        assert pool.refcount(pk, p_full_0) == 9  # 1 parent + 8 children
        assert pool.refcount(pk, p_full_1) == 9
        child_tails = [c.pool_pages[pk][2] for c in children]
        for c in children:
            assert c.pool_pages[pk][:2] == [p_full_0, p_full_1]
        if copy_mode == "cow":
            assert all(t == p_tail for t in child_tails)
            assert all(c.tail_cow[pk] for c in children)
            assert pool.refcount(pk, p_tail) == 9
        else:
            assert len(set(child_tails)) == 8
            assert p_tail not in child_tails
            assert all(not c.tail_cow[pk] for c in children)
            assert pool.refcount(pk, p_tail) == 1

    # Commit parent prompt into tree and release parent active handle.
    tree.commit_and_release_branch(seq_id=0, full_token_ids=prompt)

    # Run 5 Decode steps across all 8 children with distinct tokens per branch.
    branch_decode_tokens = [[50 + b * 10 + s for s in range(5)] for b in range(8)]
    batched_logits_per_step: list[torch.Tensor] = []

    for step in range(5):
        pos = len(prompt) + step
        for cid in child_ids:
            tree.prepare_step(seq_id=cid, new_total_len=pos + 1)
        if step == 0 and copy_mode == "cow":
            # First write must have triggered CoW copy into 8 distinct private tail pages.
            for pk in pool.pools_for_loop_budget(loop_budget):
                tails = [pool.get_active_seq(cid).pool_pages[pk][2] for cid in child_ids]
                assert len(set(tails)) == 8
                assert all(not pool.get_active_seq(cid).tail_cow[pk] for cid in child_ids)

        step_toks = [[branch_decode_tokens[b][step]] for b in range(8)]
        out = runner.forward(
            ForwardBatch.from_sequences(
                mode=BatchMode.DECODE,
                seq_ids=child_ids,
                token_ids_per_seq=step_toks,
                start_positions=[pos] * 8,
                loop_budgets=[loop_budget] * 8,
                device=device,
            ),
            pool,
        ).logits
        for cid in child_ids:
            pool.mark_step_committed(cid)
        batched_logits_per_step.append(out)

    # Compare every branch against completely standalone solo SimpleKVCache runs.
    tol = 1e-4 if dtype == torch.float32 else 3e-2
    for b in range(8):
        solo = _solo_simple_kv_run(
            runner, prompt, branch_decode_tokens[b], loop_budget=loop_budget, page_size=page_size
        )
        assert torch.allclose(parent_logits, solo[0], atol=tol, rtol=tol)
        for step in range(5):
            assert torch.allclose(
                batched_logits_per_step[step][b : b + 1],
                solo[step + 1],
                atol=tol,
                rtol=tol,
            ), (
                f"Fork branch={b} step={step} ({copy_mode}, {dtype}) mismatch: "
                f"max_diff={(batched_logits_per_step[step][b:b+1] - solo[step+1]).abs().max().item()}"
            )

    # Commit all branches, clear tree, and verify zero page leaks.
    for b, cid in enumerate(child_ids):
        tree.commit_and_release_branch(cid, prompt + branch_decode_tokens[b])
    tree.clear_all_unlocked()
    pool.verify_integrity()
    for pk in pool.pool_keys:
        assert pool.free_page_count(pk) == pool.get_pool_meta(pk).num_pages


def test_mid_page_split_and_multi_turn_deep_tree_invariant() -> None:
    """Criterion 2: mid-page split() + 3-turn deep branching keeps full pages before tail."""
    device = _device()
    cfg = _make_dory_config(kv_mode="per_loop", sliding_window=64)
    model = _init_dory(cfg, device=device, dtype=torch.float32, seed=502)
    backend = "triton" if device.type == "cuda" else "torch"
    runner = LoopModelRunner(model, device=device, dtype=torch.float32, ops_backend=backend)

    page_size = 4
    pool = StatePool(
        runner.state_plan, num_pages_per_pool=48, page_size=page_size, device=device, dtype=torch.float32
    )
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=0)
    loop_budget = 2

    def _run_from_match(seq_id: int, tokens: list[int], copy_mode: str = "cow") -> torch.Tensor:
        m = tree.match_prefix(tokens, loop_budget=loop_budget)
        tree.create_branch_from_match(
            seq_id=seq_id, rollout_id=f"r-{seq_id}", match=m, copy_mode=copy_mode  # type: ignore[arg-type]
        )
        tree.prepare_step(seq_id=seq_id, new_total_len=len(tokens))
        logits = runner.forward(
            ForwardBatch.from_sequences(
                mode=BatchMode.PREFILL,
                seq_ids=[seq_id],
                token_ids_per_seq=[m.recompute_tokens],
                start_positions=[m.recompute_start_pos],
                loop_budgets=[loop_budget],
                device=device,
            ),
            pool,
        ).logits
        pool.mark_step_committed(seq_id)
        return logits

    # Turn 1: full sequence length 11 (pages 0, 1, partial 2).
    turn1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    _run_from_match(1, turn1)
    tree.commit_and_release_branch(1, turn1)

    # Turn 2: diverges mid-page at pos=6 (6 % 4 == 2), extends to length 12 (fills page 1 and page 2).
    turn2 = [1, 2, 3, 4, 5, 6, 70, 71, 72, 73, 74, 75]
    m2 = tree.match_prefix(turn2, loop_budget=loop_budget)
    assert m2.effective_prefix_len == 6
    logits_t2 = _run_from_match(2, turn2, copy_mode="cow")
    solo_t2 = _solo_simple_kv_run(runner, turn2, [], loop_budget=loop_budget, page_size=page_size)
    assert torch.allclose(logits_t2, solo_t2[0], atol=1e-5, rtol=1e-5)
    tree.commit_and_release_branch(2, turn2)

    # Turn 3: builds on top of Turn 2 (matches all 12 tokens -> full pages 0, 1, 2!) and extends to 15.
    turn3 = turn2 + [80, 81, 82]
    m3 = tree.match_prefix(turn3, loop_budget=loop_budget)
    assert m3.effective_prefix_len == 12
    logits_t3 = _run_from_match(3, turn3, copy_mode="cow")
    # Also run 2 decode steps on Turn 3 to verify continuity.
    dec_t3 = [90, 91]
    t3_outs = [logits_t3]
    for step, tok in enumerate(dec_t3):
        pos = len(turn3) + step
        tree.prepare_step(3, new_total_len=pos + 1)
        out = runner.forward(
            ForwardBatch.from_sequences(
                mode=BatchMode.DECODE,
                seq_ids=[3],
                token_ids_per_seq=[[tok]],
                start_positions=[pos],
                loop_budgets=[loop_budget],
                device=device,
            ),
            pool,
        ).logits
        pool.mark_step_committed(3)
        t3_outs.append(out)
    tree.commit_and_release_branch(3, turn3 + dec_t3)

    solo_t3 = _solo_simple_kv_run(runner, turn3, dec_t3, loop_budget=loop_budget, page_size=page_size)
    for step_idx, (got, exp) in enumerate(zip(t3_outs, solo_t3, strict=True)):
        assert torch.allclose(got, exp, atol=1e-5, rtol=1e-5), f"Turn 3 mismatch at step {step_idx}"

    # Verify Turn 1 sibling branch [0..10] + [120] is still uncorrupted after Turn 2's mid-page split.
    turn1_ext = turn1 + [120]
    m1_ext = tree.match_prefix(turn1_ext, loop_budget=loop_budget)
    assert m1_ext.effective_prefix_len == 11
    logits_t1_ext = _run_from_match(4, turn1_ext, copy_mode="cow")
    solo_t1_ext = _solo_simple_kv_run(runner, turn1_ext, [], loop_budget=loop_budget, page_size=page_size)
    assert torch.allclose(logits_t1_ext, solo_t1_ext[0], atol=1e-5, rtol=1e-5)
    tree.release_branch_without_commit(4)

    tree.clear_all_unlocked()
    pool.verify_integrity()
    for pk in pool.pool_keys:
        assert pool.free_page_count(pk) == pool.get_pool_meta(pk).num_pages


def test_root_isolation_and_per_loop_vs_last_loop_full_hit() -> None:
    """Criterion 3: (version, kv_mode, loop_budget) root isolation + per_loop 1-token rollback."""
    device = _device()
    cfg_per = _make_dory_config(kv_mode="per_loop", sliding_window=64)
    model_per = _init_dory(cfg_per, device=device, dtype=torch.float32, seed=503)
    backend = "triton" if device.type == "cuda" else "torch"
    runner_per = LoopModelRunner(model_per, device=device, dtype=torch.float32, ops_backend=backend)
    pool_per = StatePool(
        runner_per.state_plan, num_pages_per_pool=48, page_size=4, device=device, dtype=torch.float32
    )
    tree_per = SegmentedPrefixTree(pool_per, kv_mode="per_loop", current_policy_version=0)

    prompt = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

    # 1. Insert prompt under loop_budget=4 (v0).
    m4 = tree_per.match_prefix(prompt, loop_budget=4)
    assert m4.effective_prefix_len == 0
    tree_per.create_branch_from_match(1, "r4", m4)
    tree_per.prepare_step(1, len(prompt))
    logits_4 = runner_per.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[1],
            token_ids_per_seq=[prompt],
            start_positions=[0],
            loop_budgets=[4],
            device=device,
        ),
        pool_per,
    ).logits
    pool_per.mark_step_committed(1)
    tree_per.commit_and_release_branch(1, prompt)

    # 2. Same prompt under loop_budget=2 (v0) MUST NOT hit the 4-loop Coda KV root!
    m2_cold = tree_per.match_prefix(prompt, loop_budget=2)
    assert m2_cold.matched_len == 0
    assert m2_cold.effective_prefix_len == 0

    tree_per.create_branch_from_match(2, "r2", m2_cold)
    tree_per.prepare_step(2, len(prompt))
    logits_2 = runner_per.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[2],
            token_ids_per_seq=[prompt],
            start_positions=[0],
            loop_budgets=[2],
            device=device,
        ),
        pool_per,
    ).logits
    pool_per.mark_step_committed(2)
    tree_per.commit_and_release_branch(2, prompt)

    # 3. 100% hit on BOTH loop_budget=2 and loop_budget=4 coexist cleanly and roll back 1 token!
    for budget, expected_logits, seq_id in [(2, logits_2, 3), (4, logits_4, 4)]:
        m_hit = tree_per.match_prefix(prompt, loop_budget=budget)
        assert m_hit.matched_len == len(prompt)
        assert m_hit.effective_prefix_len == len(prompt) - 1
        assert m_hit.recompute_start_pos == len(prompt) - 1
        assert m_hit.recompute_tokens == [prompt[-1]]

        tree_per.create_branch_from_match(seq_id, f"hit-{budget}", m_hit, copy_mode="cow")
        tree_per.prepare_step(seq_id, len(prompt))
        hit_logits = runner_per.forward(
            ForwardBatch.from_sequences(
                mode=BatchMode.PREFILL,
                seq_ids=[seq_id],
                token_ids_per_seq=[m_hit.recompute_tokens],
                start_positions=[m_hit.recompute_start_pos],
                loop_budgets=[budget],
                device=device,
            ),
            pool_per,
        ).logits
        pool_per.mark_step_committed(seq_id)
        assert torch.allclose(hit_logits, expected_logits, atol=1e-5, rtol=1e-5), (
            f"100%-hit 1-token rollback mismatch for budget={budget}: "
            f"max_diff={(hit_logits - expected_logits).abs().max().item()}"
        )
        tree_per.release_branch_without_commit(seq_id)

    # 4. Version bump isolates v1 from v0 prefixes.
    tree_per.bump_policy_version(1, evict_stale_immediately=False)
    m_v1 = tree_per.match_prefix(prompt, loop_budget=2)
    assert m_v1.matched_len == 0
    assert m_v1.effective_prefix_len == 0

    tree_per.clear_all_unlocked()
    pool_per.verify_integrity()

    # 5. last_loop mode MUST NOT perform 1-token rollback prefix hit in M1-2 v1.
    cfg_last = _make_dory_config(kv_mode="last_loop", sliding_window=64)
    model_last = _init_dory(cfg_last, device=device, dtype=torch.float32, seed=503)
    runner_last = LoopModelRunner(model_last, device=device, dtype=torch.float32, ops_backend=backend)
    pool_last = StatePool(
        runner_last.state_plan, num_pages_per_pool=24, page_size=4, device=device, dtype=torch.float32
    )
    tree_last = SegmentedPrefixTree(pool_last, kv_mode="last_loop", current_policy_version=0)

    m_last_0 = tree_last.match_prefix(prompt, loop_budget=2)
    tree_last.create_branch_from_match(10, "last-0", m_last_0)
    tree_last.prepare_step(10, len(prompt))
    runner_last.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[10],
            token_ids_per_seq=[prompt],
            start_positions=[0],
            loop_budgets=[2],
            device=device,
        ),
        pool_last,
    )
    pool_last.mark_step_committed(10)
    tree_last.commit_and_release_branch(10, prompt)

    m_last_1 = tree_last.match_prefix(prompt, loop_budget=2)
    assert m_last_1.matched_len == 0
    assert m_last_1.effective_prefix_len == 0
    assert m_last_1.recompute_tokens == prompt

    tree_last.clear_all_unlocked()
    pool_last.verify_integrity()


def test_swa_window_retention_prefix_readability_and_minus_one_guard() -> None:
    """Criterion 4: SWA retains earliest-query window pages, rejects evicted prefixes, guards -1."""
    device = _device()
    page_size = 4
    sliding_window = 4
    cfg = _make_dory_config(kv_mode="per_loop", sliding_window=sliding_window)
    model = _init_dory(cfg, device=device, dtype=torch.float32, seed=504)
    backend = "triton" if device.type == "cuda" else "torch"
    runner = LoopModelRunner(model, device=device, dtype=torch.float32, ops_backend=backend)

    # Give KV_SWA pools only 4 pages while KV_FULL has 32 pages to force real SWA recycling!
    pool_caps: dict[PoolKey, int] = {}
    for spec in runner.state_plan.layer_specs:
        n_passes = runner.state_plan.max_loops if spec.stage == "core" else 1
        for p in range(n_passes):
            pk: PoolKey = (spec.state_kind, spec.stage, p)
            pool_caps[pk] = 4 if spec.state_kind == StateKind.KV_SWA else 32

    pool = StatePool(
        runner.state_plan,
        num_pages_per_pool=pool_caps,
        page_size=page_size,
        device=device,
        dtype=torch.float32,
    )
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=0)
    loop_budget = 2

    # Chunk 1: positions 0..7 (8 tokens -> pages 0 and 1).
    tokens_0_11 = list(range(10, 22))  # 12 tokens
    m0 = tree.match_prefix(tokens_0_11[:8], loop_budget=loop_budget)
    tree.create_branch_from_match(1, "swa-seq", m0)
    tree.prepare_step(1, new_total_len=8, earliest_query_pos=0)
    runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[1],
            token_ids_per_seq=[tokens_0_11[:8]],
            start_positions=[0],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    )
    pool.mark_step_committed(1)

    # Chunk 2: positions 8..11 (P=4, W=4 -> earliest_query_pos=8 needs keys 5..7 on page 1!).
    # Page 0 (0..3) must be evicted (-1) in KV_SWA pools, while page 1 (4..7) MUST stay valid!
    tree.prepare_step(1, new_total_len=12, earliest_query_pos=8)
    state_1 = pool.get_active_seq(1)
    for pk in pool.pools_for_loop_budget(loop_budget):
        if pk[0] == StateKind.KV_SWA:
            assert state_1.pool_pages[pk][0] == EVICTED_PAGE_ID
            assert state_1.pool_pages[pk][1] >= 0
            assert state_1.pool_pages[pk][2] >= 0
        else:
            assert all(pid >= 0 for pid in state_1.pool_pages[pk])

    logits_chunk2 = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[1],
            token_ids_per_seq=[tokens_0_11[8:12]],
            start_positions=[8],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    ).logits
    pool.mark_step_committed(1)

    solo_12 = _solo_simple_kv_run(
        runner, tokens_0_11, [], loop_budget=loop_budget, page_size=page_size
    )
    assert torch.allclose(logits_chunk2, solo_12[0], atol=1e-5, rtol=1e-5)

    # Commit [0..11] (whose SWA page 0 is EVICTED_PAGE_ID, pages 1 & 2 intact) into the tree.
    tree.commit_and_release_branch(1, tokens_0_11)

    # Prefix readability checks against the committed tree with SWA page 0 evicted:
    # Case A: appending pos 12 needs SWA keys 9..11 (page 2 only) -> full hit 12!
    m_pos12 = tree.match_prefix(tokens_0_11 + [99], loop_budget=loop_budget)
    assert m_pos12.effective_prefix_len == 12

    # Case B: diverging at pos 8 needs SWA keys 5..7 (page 1 only) -> hit 8!
    m_pos8 = tree.match_prefix(tokens_0_11[:8] + [88], loop_budget=loop_budget)
    assert m_pos8.effective_prefix_len == 8
    tree.create_branch_from_match(2, "swa-div8", m_pos8, copy_mode="cow")
    tree.prepare_step(2, new_total_len=9, earliest_query_pos=8)
    logits_div8 = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[2],
            token_ids_per_seq=[[88]],
            start_positions=[8],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    ).logits
    pool.mark_step_committed(2)
    solo_div8 = _solo_simple_kv_run(
        runner, tokens_0_11[:8] + [88], [], loop_budget=loop_budget, page_size=page_size
    )
    assert torch.allclose(logits_div8, solo_div8[0], atol=1e-5, rtol=1e-5)
    tree.release_branch_without_commit(2)

    # Case C: diverging at pos 6 needs SWA keys 3..5 (pages 0 & 1), but page 0 is -1 -> falls back to 0!
    m_pos6 = tree.match_prefix(tokens_0_11[:6] + [77], loop_budget=loop_budget)
    assert m_pos6.matched_len == 6
    assert m_pos6.effective_prefix_len == 0

    # Long 20-token decode test on the tiny 4-page SWA pool proves continuous SWA page recycling.
    tree.clear_all_unlocked()
    long_prompt = [1, 2, 3, 4]
    long_dec = list(range(50, 66))  # 4 + 16 = 20 tokens > 4*4=16 capacity without SWA recycling!
    m_long = tree.match_prefix(long_prompt, loop_budget=loop_budget)
    tree.create_branch_from_match(3, "long-swa", m_long)
    tree.prepare_step(3, new_total_len=4, earliest_query_pos=0)
    runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[3],
            token_ids_per_seq=[long_prompt],
            start_positions=[0],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    )
    pool.mark_step_committed(3)
    last_logits = None
    for idx, tok in enumerate(long_dec):
        pos = 4 + idx
        tree.prepare_step(3, new_total_len=pos + 1, earliest_query_pos=pos)
        last_logits = runner.forward(
            ForwardBatch.from_sequences(
                mode=BatchMode.DECODE,
                seq_ids=[3],
                token_ids_per_seq=[[tok]],
                start_positions=[pos],
                loop_budgets=[loop_budget],
                device=device,
            ),
            pool,
        ).logits
        pool.mark_step_committed(3)
    solo_long = _solo_simple_kv_run(
        runner, long_prompt, long_dec, loop_budget=loop_budget, page_size=page_size
    )
    assert last_logits is not None
    assert torch.allclose(last_logits, solo_long[-1], atol=1e-5, rtol=1e-5)
    tree.release_branch_without_commit(3)
    pool.verify_integrity()

    # Explicit -1 guard in paged_attention: tampering a readable page entry raises RuntimeError.
    k_buf = torch.zeros((2, 4, 2, 32), device=device, dtype=torch.float32)
    v_buf = torch.zeros((2, 4, 2, 32), device=device, dtype=torch.float32)
    bad_view = LayerKVView(
        k_cache=k_buf,
        v_cache=v_buf,
        page_size=4,
        page_table=torch.tensor([[-1, -1, 0]], dtype=torch.int32, device=device),
        slot_mapping=torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([12], dtype=torch.int32, device=device),
    )
    q = torch.randn((4, 4, 32), device=device, dtype=torch.float32)
    q_pos = torch.tensor([8, 9, 10, 11], dtype=torch.int64, device=device)
    q_starts = torch.tensor([0, 4], dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="evicted KV page \\(-1\\)"):
        paged_attention(q, q_pos, bad_view, q_starts, scale=1.0, sliding_window=4)


def test_committed_vs_reserved_and_transactional_oom_rollback() -> None:
    """Criterion 5a: uncommitted guard + n=8 fork & CoW OOM full transactional rollback."""
    device = _device()
    cfg = _make_dory_config(kv_mode="per_loop", sliding_window=64)
    model = _init_dory(cfg, device=device, dtype=torch.float32, seed=505)
    backend = "triton" if device.type == "cuda" else "torch"
    runner = LoopModelRunner(model, device=device, dtype=torch.float32, ops_backend=backend)

    # Bottleneck ONE specific pool so eager n=8 fork succeeds for children 0..3 then OOMs on child 4!
    # Parent (L=10, P=4) needs 3 pages -> capacity 7 leaves 4 free tail pages (< 8 needed).
    tight_pool: PoolKey = (StateKind.KV_FULL, "core", 1)
    pool_caps: dict[PoolKey, int] = {}
    for spec in runner.state_plan.layer_specs:
        n_passes = runner.state_plan.max_loops if spec.stage == "core" else 1
        for p in range(n_passes):
            pk: PoolKey = (spec.state_kind, spec.stage, p)
            pool_caps[pk] = 7 if pk == tight_pool else 32

    pool = StatePool(
        runner.state_plan, num_pages_per_pool=pool_caps, page_size=4, device=device, dtype=torch.float32
    )
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=0)
    loop_budget = 2
    prompt = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]  # L=10 -> 3 pages

    m = tree.match_prefix(prompt, loop_budget=loop_budget)
    tree.create_branch_from_match(0, "parent", m)
    tree.prepare_step(0, new_total_len=len(prompt))

    # Before mark_step_committed, fork and commit MUST fail!
    with pytest.raises(RuntimeError, match="uncommitted reservation"):
        tree.fork_branch(0, [1], ["c1"])
    with pytest.raises(RuntimeError, match="uncommitted reservation"):
        tree.commit_and_release_branch(0, prompt)

    runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[0],
            token_ids_per_seq=[prompt],
            start_positions=[0],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    )
    pool.mark_step_committed(0)

    # Trying to commit an uncommitted newly sampled token (len=11 != committed_len=10) MUST fail!
    with pytest.raises(ValueError, match="committed_len"):
        tree.commit_and_release_branch(0, prompt + [99])

    # Snapshot exact pool & parent state before attempting OOM-doomed n=8 eager fork.
    snap_free = {pk: pool.free_page_count(pk) for pk in pool.pool_keys}
    snap_rc = {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys}
    snap_parent_pages = {
        pk: list(pages) for pk, pages in pool.get_active_seq(0).pool_pages.items()
    }

    with pytest.raises(OutOfPagesError):
        tree.fork_branch(
            parent_seq_id=0,
            child_seq_ids=list(range(1, 9)),
            child_rollout_ids=[f"c-{i}" for i in range(8)],
            copy_mode="eager",
        )

    # Every pool's refcounts, free pages, active seqs, and parent pages MUST be identical to snapshot!
    pool.verify_integrity()
    assert {pk: pool.free_page_count(pk) for pk in pool.pool_keys} == snap_free
    assert {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys} == snap_rc
    assert {
        pk: list(pages) for pk, pages in pool.get_active_seq(0).pool_pages.items()
    } == snap_parent_pages
    for cid in range(1, 9):
        assert not pool.has_active_seq(cid)

    # Parent branch must continue decoding normally after the failed fork!
    next_tok = 77
    tree.prepare_step(0, new_total_len=len(prompt) + 1)
    parent_dec_logits = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.DECODE,
            seq_ids=[0],
            token_ids_per_seq=[[next_tok]],
            start_positions=[len(prompt)],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    ).logits
    pool.mark_step_committed(0)
    solo = _solo_simple_kv_run(runner, prompt, [next_tok], loop_budget=loop_budget, page_size=4)
    assert torch.allclose(parent_dec_logits, solo[1], atol=1e-5, rtol=1e-5)

    # Also test CoW prepare_step OOM rollback: fill the tight pool completely, then CoW extend fails cleanly.
    tree.commit_and_release_branch(0, prompt + [next_tok])
    # Allocate remaining free pages in tight_pool manually to force CoW OOM.
    held = []
    while pool.free_page_count(tight_pool) > 0:
        held.append(pool.alloc_page(tight_pool, policy_version=0))

    m_cow = tree.match_prefix(prompt + [next_tok, 88], loop_budget=loop_budget)
    assert m_cow.effective_prefix_len == len(prompt) + 1
    tree.create_branch_from_match(10, "cow-oom", m_cow, copy_mode="cow")
    cow_snap_free = {pk: pool.free_page_count(pk) for pk in pool.pool_keys}
    cow_snap_rc = {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys}

    with pytest.raises(OutOfPagesError):
        tree.prepare_step(10, new_total_len=len(prompt) + 2)

    pool.verify_integrity()
    assert {pk: pool.free_page_count(pk) for pk in pool.pool_keys} == cow_snap_free
    assert {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys} == cow_snap_rc
    assert pool.get_active_seq(10).committed_len == len(prompt) + 1
    assert pool.get_active_seq(10).reserved_len == len(prompt) + 1
    assert pool.get_active_seq(10).tail_cow[tight_pool] is True

    # Release everything and verify zero leak.
    tree.release_branch_without_commit(10)
    for pid in held:
        pool.dec_ref(tight_pool, pid)
    tree.clear_all_unlocked()
    pool.verify_integrity()
    for pk in pool.pool_keys:
        assert pool.free_page_count(pk) == pool.get_pool_meta(pk).num_pages


def test_three_tier_rl_eviction_order_and_zero_leak() -> None:
    """Criterion 5b: stale unleased -> LRU unleased -> youngest leased (rollout_start_ts)."""
    device = _device()
    cfg = _make_dory_config(kv_mode="per_loop", sliding_window=64)
    model = _init_dory(cfg, device=device, dtype=torch.float32, seed=506)
    pool = StatePool(
        model.get_state_plan(), num_pages_per_pool=16, page_size=4, device=device, dtype=torch.float32
    )
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=0)
    loop_budget = 2
    target_pk: PoolKey = (StateKind.KV_FULL, "core", 0)

    def _insert_leaf(
        seq_id: int,
        rollout_id: str,
        tokens: list[int],
        keep_lease: bool,
        start_ts: float,
    ) -> None:
        m = tree.match_prefix(tokens, loop_budget=loop_budget)
        tree.create_branch_from_match(seq_id, rollout_id, m)
        tree.prepare_step(seq_id, new_total_len=len(tokens))
        pool.mark_step_committed(seq_id)
        tree.commit_and_release_branch(
            seq_id,
            tokens,
            keep_lease=keep_lease,
            rollout_start_ts=start_ts,
            lease_ttl_sec=600.0,
        )

    # Leaf A: stale v0, unleased (2 pages).
    leaf_a = [1, 1, 1, 1, 1]
    _insert_leaf(1, "rA", leaf_a, keep_lease=False, start_ts=10.0)

    tree.bump_policy_version(1, evict_stale_immediately=False)

    # Leaf B: current v1, unleased (oldest LRU).
    leaf_b = [2, 2, 2, 2, 2]
    _insert_leaf(2, "rB", leaf_b, keep_lease=False, start_ts=20.0)
    time.sleep(0.002)

    # Leaf C: current v1, leased, OLD multi-turn rollout (start_ts=100.0 -> protected longest!).
    leaf_c = [3, 3, 3, 3, 3]
    _insert_leaf(3, "rC", leaf_c, keep_lease=True, start_ts=100.0)

    # Leaf D: current v1, leased, YOUNG rollout (start_ts=500.0 -> evicted before C under OOM).
    leaf_d = [4, 4, 4, 4, 4]
    _insert_leaf(4, "rD", leaf_d, keep_lease=True, start_ts=500.0)

    # 1st eviction (2 pages) must evict Tier 0 Leaf A (stale v0).
    assert tree.evict(target_pk, target_free_pages=1) == 2
    assert tree.match_prefix(leaf_a, loop_budget=loop_budget, policy_version=0).matched_len == 0
    assert tree.match_prefix(leaf_b, loop_budget=loop_budget, policy_version=1).matched_len == 5

    # 2nd eviction must evict Tier 1 Leaf B (unleased v1 LRU).
    assert tree.evict(target_pk, target_free_pages=1) == 2
    assert tree.match_prefix(leaf_b, loop_budget=loop_budget, policy_version=1).matched_len == 0
    assert tree.match_prefix(leaf_d, loop_budget=loop_budget, policy_version=1).matched_len == 5

    # 3rd eviction (hard OOM among leased leaves) must evict Leaf D (youngest start_ts=500) before Leaf C (100)!
    assert tree.evict(target_pk, target_free_pages=1) == 2
    assert tree.match_prefix(leaf_d, loop_budget=loop_budget, policy_version=1).matched_len == 0
    assert tree.match_prefix(leaf_c, loop_budget=loop_budget, policy_version=1).matched_len == 5

    # 4th eviction evicts Leaf C; afterwards every pool must be 100% free with zero leaks.
    assert tree.evict(target_pk, target_free_pages=1) == 2
    assert tree.match_prefix(leaf_c, loop_budget=loop_budget, policy_version=1).matched_len == 0
    pool.verify_integrity()
    for pk in pool.pool_keys:
        assert pool.free_page_count(pk) == pool.get_pool_meta(pk).num_pages


def test_regression_eager_bind_does_not_evict_own_source_prefix() -> None:
    """Regression 1: eager tail-page allocation under 2-page pressure never evicts its source."""
    device = _device()
    cfg = _make_dory_config(kv_mode="per_loop", sliding_window=64)
    model = _init_dory(cfg, device=device, dtype=torch.float32, seed=601)
    pool = StatePool(
        model.get_state_plan(),
        num_pages_per_pool=2,
        page_size=4,
        device=device,
        dtype=torch.float32,
    )
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=0)
    loop_budget = 2
    prefix = [1, 2, 3, 4, 5, 6]  # 6 tokens occupies both pages (page 0 full + page 1 tail)

    m0, _ = tree.match_and_create_branch(0, "r0", prefix, loop_budget=loop_budget)
    assert m0.effective_prefix_len == 0
    tree.prepare_step(0, new_total_len=len(prefix))
    pool.mark_step_committed(0)
    node = tree.commit_and_release_branch(0, prefix)
    assert node.lock_ref == 0

    snap_free = {pk: pool.free_page_count(pk) for pk in pool.pool_keys}
    snap_rc = {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys}

    # Attempting eager bind needs a 3rd page -> must fail cleanly with OutOfPagesError,
    # keeping source prefix intact (still reusable for 6 tokens) with lock_ref == 0.
    m_hit = tree.match_prefix(prefix + [7], loop_budget=loop_budget)
    assert m_hit.effective_prefix_len == 6
    with pytest.raises(OutOfPagesError):
        tree.create_branch_from_match(1, "r1", m_hit, copy_mode="eager")

    pool.verify_integrity()
    assert not pool.has_active_seq(1)
    assert node.lock_ref == 0
    assert {pk: pool.free_page_count(pk) for pk in pool.pool_keys} == snap_free
    assert {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys} == snap_rc

    m_after = tree.match_prefix(prefix + [8], loop_budget=loop_budget)
    assert m_after.effective_prefix_len == 6

    tree.clear_all_unlocked()
    pool.verify_integrity()
    for pk in pool.pool_keys:
        assert pool.free_page_count(pk) == pool.get_pool_meta(pk).num_pages


def test_regression_stale_match_after_intervening_split_and_atomic_bind() -> None:
    """Regression 2: matching A(len=3) and B(len=5) then binding B before A must not crash."""
    device = _device()
    cfg = _make_dory_config(kv_mode="per_loop", sliding_window=64)
    model = _init_dory(cfg, device=device, dtype=torch.float32, seed=602)
    backend = "triton" if device.type == "cuda" else "torch"
    runner = LoopModelRunner(model, device=device, dtype=torch.float32, ops_backend=backend)
    pool = StatePool(
        runner.state_plan, num_pages_per_pool=32, page_size=4, device=device, dtype=torch.float32
    )
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=0)
    loop_budget = 2

    base = [10, 20, 30, 40, 50, 60]
    m0, _ = tree.match_and_create_branch(0, "base", base, loop_budget=loop_budget)
    tree.prepare_step(0, new_total_len=len(base))
    runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[0],
            token_ids_per_seq=[m0.recompute_tokens],
            start_positions=[0],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    )
    pool.mark_step_committed(0)
    tree.commit_and_release_branch(0, base)

    req_a = [10, 20, 30, 99]  # matches 3
    req_b = [10, 20, 30, 40, 50, 88]  # matches 5

    # Match both first, then bind B (splitting at 5) BEFORE binding A (splitting at 3).
    m_a = tree.match_prefix(req_a, loop_budget=loop_budget)
    m_b = tree.match_prefix(req_b, loop_budget=loop_budget)
    assert m_a.effective_prefix_len == 3
    assert m_b.effective_prefix_len == 5

    tree.create_branch_from_match(2, "rB", m_b, copy_mode="cow")
    tree.create_branch_from_match(1, "rA", m_a, copy_mode="cow")

    tree.prepare_step(1, new_total_len=len(req_a))
    tree.prepare_step(2, new_total_len=len(req_b))
    logits_ab = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[1, 2],
            token_ids_per_seq=[m_a.recompute_tokens, m_b.recompute_tokens],
            start_positions=[m_a.recompute_start_pos, m_b.recompute_start_pos],
            loop_budgets=[loop_budget, loop_budget],
            device=device,
        ),
        pool,
    ).logits
    pool.mark_step_committed(1)
    pool.mark_step_committed(2)

    solo_a = _solo_simple_kv_run(runner, req_a, [], loop_budget=loop_budget, page_size=4)[0]
    solo_b = _solo_simple_kv_run(runner, req_b, [], loop_budget=loop_budget, page_size=4)[0]
    assert torch.allclose(logits_ab[0:1], solo_a, atol=1e-4, rtol=1e-4)
    assert torch.allclose(logits_ab[1:2], solo_b, atol=1e-4, rtol=1e-4)

    tree.commit_and_release_branch(2, req_b)
    tree.commit_and_release_branch(1, req_a)
    tree.clear_all_unlocked()
    pool.verify_integrity()
    for pk in pool.pool_keys:
        assert pool.free_page_count(pk) == pool.get_pool_meta(pk).num_pages


def test_regression_prepare_step_oom_rolls_back_swa_and_duplicate_seq_id_no_leak() -> None:
    """Regression 3: Full-pool OOM preserves SWA page table & free_pages; duplicate seq_id leaks 0."""
    device = _device()
    cfg = _make_dory_config(kv_mode="per_loop", sliding_window=4)
    model = _init_dory(cfg, device=device, dtype=torch.float32, seed=603)
    plan = model.get_state_plan()

    # Give KV_FULL pools only 2 pages (enough for 8 tokens, OOM at 12), KV_SWA plenty of pages.
    pool_caps: dict[PoolKey, int] = {}
    for spec in plan.layer_specs:
        n_passes = plan.max_loops if spec.stage == "core" else 1
        for p in range(n_passes):
            pk: PoolKey = (spec.state_kind, spec.stage, p)
            pool_caps[pk] = 2 if spec.state_kind == StateKind.KV_FULL else 16

    pool = StatePool(
        plan, num_pages_per_pool=pool_caps, page_size=4, device=device, dtype=torch.float32
    )
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=0)
    loop_budget = 2

    # 1. Commit 8 tokens (pages [0, 1] in both SWA and FULL), then fail extending to 12.
    toks_8 = [1, 2, 3, 4, 5, 6, 7, 8]
    tree.match_and_create_branch(1, "s1", toks_8, loop_budget=loop_budget)
    tree.prepare_step(1, new_total_len=8, earliest_query_pos=0)
    pool.mark_step_committed(1)

    snap_free = {pk: pool.free_page_count(pk) for pk in pool.pool_keys}
    snap_rc = {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys}
    snap_pages = {
        pk: list(pages) for pk, pages in pool.get_active_seq(1).pool_pages.items()
    }

    with pytest.raises(OutOfPagesError):
        tree.prepare_step(1, new_total_len=12, earliest_query_pos=8)

    # SWA page tables, free_pages, and refcounts must remain bit-for-bit unchanged after OOM!
    pool.verify_integrity()
    assert {pk: pool.free_page_count(pk) for pk in pool.pool_keys} == snap_free
    assert {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys} == snap_rc
    assert {
        pk: list(pages) for pk, pages in pool.get_active_seq(1).pool_pages.items()
    } == snap_pages
    for pk, pages in pool.get_active_seq(1).pool_pages.items():
        if pk[0] == StateKind.KV_SWA:
            assert pages[0] != EVICTED_PAGE_ID

    # 2. Duplicate seq_id must fail upfront before pinning or incrementing any page refcount.
    node = tree.commit_and_release_branch(1, toks_8)
    m_hit = tree.match_prefix(toks_8 + [9], loop_budget=loop_budget)
    tree.create_branch_from_match(2, "s2", m_hit, copy_mode="cow")
    assert node.lock_ref == 1

    dup_snap_rc = {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys}
    with pytest.raises(ValueError, match="already registered"):
        tree.create_branch_from_match(2, "s2-dup", m_hit, copy_mode="cow")
    with pytest.raises(ValueError, match="already registered"):
        tree.match_and_create_branch(2, "s2-dup2", toks_8 + [9], loop_budget=loop_budget)

    assert node.lock_ref == 1
    assert {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys} == dup_snap_rc

    tree.release_branch_without_commit(2)
    assert node.lock_ref == 0
    tree.clear_all_unlocked()
    pool.verify_integrity()
    for pk in pool.pool_keys:
        assert pool.free_page_count(pk) == pool.get_pool_meta(pk).num_pages


def test_regression_recomputed_swa_pages_backfill_existing_tree_path() -> None:
    """Regression 4: recomputed SWA pages on a short prefix backfill evicted (-1) tree slots."""
    device = _device()
    cfg = _make_dory_config(kv_mode="per_loop", sliding_window=4)
    model = _init_dory(cfg, device=device, dtype=torch.float32, seed=604)
    backend = "triton" if device.type == "cuda" else "torch"
    runner = LoopModelRunner(model, device=device, dtype=torch.float32, ops_backend=backend)
    pool = StatePool(
        runner.state_plan, num_pages_per_pool=32, page_size=4, device=device, dtype=torch.float32
    )
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=0)
    loop_budget = 2

    # 1. Run 12-token sequence in two chunks so SWA page 0 (0..3) is evicted before commit.
    long_toks = list(range(10, 22))
    tree.match_and_create_branch(1, "long", long_toks[:8], loop_budget=loop_budget)
    tree.prepare_step(1, new_total_len=8, earliest_query_pos=0)
    runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[1],
            token_ids_per_seq=[long_toks[:8]],
            start_positions=[0],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    )
    pool.mark_step_committed(1)

    tree.prepare_step(1, new_total_len=12, earliest_query_pos=8)
    runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[1],
            token_ids_per_seq=[long_toks[8:12]],
            start_positions=[8],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    )
    pool.mark_step_committed(1)
    tree.commit_and_release_branch(1, long_toks)

    # Confirm short 4-token prefix initially cannot reuse SWA page 0 (matched=4, effective=0).
    short_4 = long_toks[:4]
    m_before = tree.match_prefix(short_4, loop_budget=loop_budget)
    assert m_before.matched_len == 4
    assert m_before.effective_prefix_len == 0

    # 2. Recompute short_4 from scratch and commit -> must backfill SWA page 0 in tree!
    tree.create_branch_from_match(2, "short-recompute", m_before)
    tree.prepare_step(2, new_total_len=4, earliest_query_pos=0)
    logits_short = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[2],
            token_ids_per_seq=[short_4],
            start_positions=[0],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    ).logits
    pool.mark_step_committed(2)
    tree.commit_and_release_branch(2, short_4)

    # 3. Subsequent queries for short_4 (100% hit -> eff=3) and short_4 + [99] (eff=4) MUST reuse it!
    m_after_same = tree.match_prefix(short_4, loop_budget=loop_budget)
    assert m_after_same.matched_len == 4
    assert m_after_same.effective_prefix_len == 3

    ext_5 = short_4 + [99]
    m_after_ext, _ = tree.match_and_create_branch(3, "short-hit", ext_5, loop_budget=loop_budget)
    assert m_after_ext.effective_prefix_len == 4
    tree.prepare_step(3, new_total_len=5, earliest_query_pos=4)
    logits_ext = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[3],
            token_ids_per_seq=[[99]],
            start_positions=[4],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    ).logits
    pool.mark_step_committed(3)
    solo_ext = _solo_simple_kv_run(runner, ext_5, [], loop_budget=loop_budget, page_size=4)[0]
    solo_short = _solo_simple_kv_run(runner, short_4, [], loop_budget=loop_budget, page_size=4)[0]
    assert torch.allclose(logits_short, solo_short, atol=1e-5, rtol=1e-5)
    assert torch.allclose(logits_ext, solo_ext, atol=1e-5, rtol=1e-5)

    tree.release_branch_without_commit(3)
    tree.clear_all_unlocked()
    pool.verify_integrity()
    for pk in pool.pool_keys:
        assert pool.free_page_count(pk) == pool.get_pool_meta(pk).num_pages


def test_regression_swa_self_recycle_beats_leased_tree_eviction() -> None:
    """Regression 5: expired exclusive SWA page is recycled before evicting leased tree nodes."""
    device = _device()
    cfg = _make_dory_config(kv_mode="per_loop", sliding_window=4)
    model = _init_dory(cfg, device=device, dtype=torch.float32, seed=605)
    backend = "triton" if device.type == "cuda" else "torch"
    runner = LoopModelRunner(model, device=device, dtype=torch.float32, ops_backend=backend)
    plan = runner.state_plan

    # KV_SWA has capacity 3: 1 page for leased prefix + 2 pages for active seq (0 free pages left).
    pool_caps: dict[PoolKey, int] = {}
    for spec in plan.layer_specs:
        n_passes = plan.max_loops if spec.stage == "core" else 1
        for p in range(n_passes):
            pk: PoolKey = (spec.state_kind, spec.stage, p)
            pool_caps[pk] = 3 if spec.state_kind == StateKind.KV_SWA else 32

    pool = StatePool(
        plan, num_pages_per_pool=pool_caps, page_size=4, device=device, dtype=torch.float32
    )
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=0)
    loop_budget = 2

    # 1. Cache a 2-token leased prefix (occupies 1 SWA page).
    leased_prefix = [90, 91]
    tree.match_and_create_branch(1, "leased-r", leased_prefix, loop_budget=loop_budget)
    tree.prepare_step(1, new_total_len=2, earliest_query_pos=0)
    pool.mark_step_committed(1)
    tree.commit_and_release_branch(
        1, leased_prefix, keep_lease=True, rollout_start_ts=10.0, lease_ttl_sec=600.0
    )

    # 2. Run active seq 2 for 8 tokens (occupies remaining 2 SWA pages -> 0 free SWA pages).
    seq2_toks = list(range(10, 22))  # 12 tokens total
    tree.match_and_create_branch(2, "active-r", seq2_toks[:8], loop_budget=loop_budget)
    tree.prepare_step(2, new_total_len=8, earliest_query_pos=0)
    runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[2],
            token_ids_per_seq=[seq2_toks[:8]],
            start_positions=[0],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    )
    pool.mark_step_committed(2)

    for pk in pool.pools_for_loop_budget(loop_budget):
        if pk[0] == StateKind.KV_SWA:
            assert pool.free_page_count(pk) == 0

    # 3. Extend seq 2 from 8 -> 12 (earliest_query_pos=8): seq 2's page 0 is expired & exclusive
    # and MUST be recycled BEFORE evicting the leased 2-token prefix!
    tree.prepare_step(2, new_total_len=12, earliest_query_pos=8)
    logits_12 = runner.forward(
        ForwardBatch.from_sequences(
            mode=BatchMode.PREFILL,
            seq_ids=[2],
            token_ids_per_seq=[seq2_toks[8:12]],
            start_positions=[8],
            loop_budgets=[loop_budget],
            device=device,
        ),
        pool,
    ).logits
    pool.mark_step_committed(2)

    # Leased 2-token prefix must remain completely intact (matched_len == 2, effective == 2)!
    m_leased = tree.match_prefix(leased_prefix + [92], loop_budget=loop_budget)
    assert m_leased.matched_len == 2
    assert m_leased.effective_prefix_len == 2

    # Numerically confirm the recycled SWA page produced exact logits.
    solo_12 = _solo_simple_kv_run(
        runner, seq2_toks, [], loop_budget=loop_budget, page_size=4
    )[0]
    assert torch.allclose(logits_12, solo_12, atol=1e-5, rtol=1e-5)

    tree.release_branch_without_commit(2)
    tree.clear_all_unlocked()
    pool.verify_integrity()
    for pk in pool.pool_keys:
        assert pool.free_page_count(pk) == pool.get_pool_meta(pk).num_pages


def test_regression_mid_node_eager_bind_oom_preserves_full_cached_prefix() -> None:
    """Regression 6: failed mid-node eager bind must neither split nor shorten the 6-token cache."""
    device = _device()
    cfg = _make_dory_config(kv_mode="per_loop", sliding_window=64)
    model = _init_dory(cfg, device=device, dtype=torch.float32, seed=606)
    pool = StatePool(
        model.get_state_plan(),
        num_pages_per_pool=2,
        page_size=4,
        device=device,
        dtype=torch.float32,
    )
    tree = SegmentedPrefixTree(pool, kv_mode="per_loop", current_policy_version=0)
    loop_budget = 2

    prefix_6 = [1, 2, 3, 4, 5, 6]
    tree.match_and_create_branch(0, "p0", prefix_6, loop_budget=loop_budget)
    tree.prepare_step(0, new_total_len=6)
    pool.mark_step_committed(0)
    node = tree.commit_and_release_branch(0, prefix_6)
    assert node.end_pos == 6
    assert node.lock_ref == 0

    snap_free = {pk: pool.free_page_count(pk) for pk in pool.pool_keys}
    snap_rc = {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys}

    # Fork from token 5 (mid-node < 6) with eager copy under 2-page cap -> must fail cleanly
    # WITHOUT splitting node or shrinking the cached 6-token prefix down to 5!
    m_mid = tree.match_prefix([1, 2, 3, 4, 5, 99], loop_budget=loop_budget)
    assert m_mid.effective_prefix_len == 5
    with pytest.raises(OutOfPagesError):
        tree.create_branch_from_match(1, "mid-fail", m_mid, copy_mode="eager")

    pool.verify_integrity()
    assert not pool.has_active_seq(1)
    assert node.end_pos == 6
    assert node.children == {}
    assert node.lock_ref == 0
    assert {pk: pool.free_page_count(pk) for pk in pool.pool_keys} == snap_free
    assert {pk: list(pool.get_pool_meta(pk).refcounts) for pk in pool.pool_keys} == snap_rc

    # Full 6-token prefix must STILL be reusable!
    m_after = tree.match_prefix(prefix_6 + [7], loop_budget=loop_budget)
    assert m_after.matched_len == 6
    assert m_after.effective_prefix_len == 6

    tree.clear_all_unlocked()
    pool.verify_integrity()
    for pk in pool.pool_keys:
        assert pool.free_page_count(pk) == pool.get_pool_meta(pk).num_pages
