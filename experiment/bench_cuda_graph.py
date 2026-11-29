"""Benchmark full Decode step latency: Eager vs 3-stage segmented CUDA Graph on RTX 5070 Ti.

Measures end-to-end Decode step time including host page-table updates, early-exit bucket
down-shifting, active-row compaction/scatter, and GPU graph replay.
"""

from __future__ import annotations

import time

import torch

from rollinfer.engine import SegmentedPrefixTree, StatePool
from rollinfer.models.dory import DoryConfig, DoryForCausalLM
from rollinfer.runner.cuda_graph import CUDAGraphConfig
from rollinfer.runner.forward_batch import BatchMode, ForwardBatch
from rollinfer.runner.model_runner import LoopModelRunner


def _bench_case(
    name: str,
    config: DoryConfig,
    budgets: list[int],
    prompt_len: int = 32,
    warmup: int = 10,
    iters: int = 40,
) -> tuple[float, float]:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch_size = len(budgets)

    torch.manual_seed(42)
    model_eager = DoryForCausalLM(
        config, ops_backend="triton", attention_backend="triton"
    ).to(device=device, dtype=dtype)
    model_eager.eval()
    model_graph = DoryForCausalLM(
        config, ops_backend="triton", attention_backend="triton"
    ).to(device=device, dtype=dtype)
    model_graph.load_state_dict(model_eager.state_dict())
    model_graph.eval()

    cg_cfg = CUDAGraphConfig(
        enabled=True, batch_buckets=(1, 2, 4, 8), max_pages_per_seq=32, warmup_iters=2
    )
    runner_eager = LoopModelRunner(
        model_eager, device=device, dtype=dtype, ops_backend="triton"
    )
    runner_graph = LoopModelRunner(
        model_graph,
        device=device,
        dtype=dtype,
        ops_backend="triton",
        cuda_graph_config=cg_cfg,
    )

    page_size = 16
    pool_eager = StatePool(
        runner_eager.state_plan, 64, page_size=page_size, device=device, dtype=dtype
    )
    pool_graph = StatePool(
        runner_graph.state_plan,
        64,
        page_size=page_size,
        device=device,
        dtype=dtype,
        max_graph_batch_size=cg_cfg.max_bucket,
    )
    runner_graph.capture_cuda_graphs(pool_graph)

    tree_eager = SegmentedPrefixTree(pool_eager, kv_mode="per_loop")
    tree_graph = SegmentedPrefixTree(pool_graph, kv_mode="per_loop")

    prompts = [[(i + j) % config.vocab_size for j in range(prompt_len)] for i in range(batch_size)]
    for sid, (p, b) in enumerate(zip(prompts, budgets, strict=True)):
        for tree in (tree_eager, tree_graph):
            tree.match_and_create_branch(sid, f"b-{sid}", p, loop_budget=b)
            tree.prepare_step(sid, new_total_len=len(p), earliest_query_pos=0)

    prefill_batch = ForwardBatch.from_sequences(
        mode=BatchMode.PREFILL,
        seq_ids=list(range(batch_size)),
        token_ids_per_seq=prompts,
        start_positions=[0] * batch_size,
        loop_budgets=budgets,
        device=device,
    )
    runner_eager.forward(prefill_batch, pool_eager)
    runner_graph.forward(prefill_batch, pool_graph)
    for sid in range(batch_size):
        pool_eager.mark_step_committed(sid)
        pool_graph.mark_step_committed(sid)
        tree_eager.prepare_step(sid, prompt_len + 1, earliest_query_pos=prompt_len)
        tree_graph.prepare_step(sid, prompt_len + 1, earliest_query_pos=prompt_len)

    dec_batch = ForwardBatch.from_sequences(
        mode=BatchMode.DECODE,
        seq_ids=list(range(batch_size)),
        token_ids_per_seq=[[7] for _ in range(batch_size)],
        start_positions=[prompt_len] * batch_size,
        loop_budgets=budgets,
        device=device,
    )

    def _measure(runner: LoopModelRunner, pool: StatePool) -> float:
        for _ in range(warmup):
            runner.forward(dec_batch, pool)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            runner.forward(dec_batch, pool)
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0 / iters

    eager_ms = _measure(runner_eager, pool_eager)
    graph_ms = _measure(runner_graph, pool_graph)
    print(
        f"[{name}] Eager: {eager_ms:.2f} ms/step | Segmented CUDA Graph: {graph_ms:.2f} ms/step "
        f"| Speedup: {eager_ms / graph_ms:.2f}x (captured_graphs={runner_graph.cuda_graph_capture_count})"
    )
    return eager_ms, graph_ms


def main() -> None:
    # 36-layer Dory topology matching Dory1.0-4B layer depth (8 input + 20 recurrent + 8 output).
    cfg = DoryConfig(
        vocab_size=2048,
        hidden_size=512,
        num_hidden_layers=36,
        intermediate_size=1536,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        sliding_window=128,
        n_input_layers=8,
        n_recurrent_layers=20,
        n_output_layers=8,
        n_recurrent_loops=2,
        max_recurrent_loops=4,
        recurrent_kv_cache_mode="per_loop",
    )
    _bench_case("36L Homogeneous B=4 loops=[2,2,2,2]", cfg, [2, 2, 2, 2])
    _bench_case("36L Early-Exit B=4 loops=[1,2,2,4]", cfg, [1, 2, 2, 4])
    _bench_case("36L Padded B=3(cap=4) loops=[1,2,4]", cfg, [1, 2, 4])


if __name__ == "__main__":
    main()
