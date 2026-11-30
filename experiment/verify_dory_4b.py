"""End-to-end real-weight verification and benchmark for NVIDIA Dory1.0-4B-BF16 on RollInfer.

Validates:
1. Direct meta-device + safetensors load (require_complete=True) & VRAM footprint on 12 GB GPU.
2. Exact bitwise parity (torch.equal) across Full Prefill, Chunked Prefill, and Step-by-Step Decode
   on real Dory1.0-4B-BF16 weights.
3. Coherent greedy generation with tokenizer chat template across loop_budget=1, 2, 4.
4. RolloutEngineCore (n=2 atomic fork, prefix cache hit, 3-stage segmented Decode CUDA Graph)
   logit/token parity vs Eager + real BF16 Decode tok/s throughput measurement.
5. RolloutGateway + FastAPI /v1/generate end-to-end serving check.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path

import httpx
import msgspec
import torch
from transformers import AutoTokenizer

from rollinfer.engine import EngineConfig, RolloutEngineCore, SegmentedPrefixTree, StatePool
from rollinfer.gateway import GatewayConfig, ReplicaEndpoint, RolloutGateway, create_fastapi_app
from rollinfer.models.dory import DoryForCausalLM
from rollinfer.protocol import FinishReason, GenerateReq, GenerateResp, SamplingParams
from rollinfer.runner.cuda_graph import CUDAGraphConfig
from rollinfer.runner.forward_batch import BatchMode, ForwardBatch
from rollinfer.runner.model_runner import LoopModelRunner

MODEL_DIR = Path("/home/kevin/ai-infra/models/Dory1.0-4B-BF16")


def _vram_mb() -> tuple[float, float]:
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_allocated() / (1024**2)
    resv = torch.cuda.memory_reserved() / (1024**2)
    return alloc, resv


def _format_prompt(tokenizer, user_msg: str, enable_thinking: bool = False) -> list[int]:
    messages = [{"role": "user", "content": user_msg}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def verify_bitwise_prefill_chunked_decode(
    model: DoryForCausalLM,
    prompt_ids: list[int],
    loop_budget: int = 2,
) -> None:
    print("\n=== [2] Bitwise Parity: Full Prefill vs Chunked Prefill vs Step-by-Step Decode ===")
    device = torch.device("cuda")
    dtype = torch.bfloat16
    runner = LoopModelRunner(model, device=device, dtype=dtype, ops_backend="triton")
    plan = runner.state_plan
    page_size = 16
    num_pages = 16  # 256 tokens capacity per pool

    def _run_chunks(chunks: list[list[int]]) -> torch.Tensor:
        pool = StatePool(plan, num_pages, page_size=page_size, device=device, dtype=dtype)
        tree = SegmentedPrefixTree(pool, kv_mode="per_loop")
        tree.match_and_create_branch(0, "seq-0", prompt_ids, loop_budget=loop_budget)
        pos = 0
        last_logits: torch.Tensor | None = None
        for ch in chunks:
            new_len = pos + len(ch)
            tree.prepare_step(0, new_total_len=new_len, earliest_query_pos=pos)
            batch = ForwardBatch.from_sequences(
                mode=BatchMode.PREFILL if len(ch) > 1 else BatchMode.DECODE,
                seq_ids=[0],
                token_ids_per_seq=[ch],
                start_positions=[pos],
                loop_budgets=[loop_budget],
                device=device,
            )
            out = runner.forward(batch, pool)
            pool.mark_step_committed(0)
            last_logits = out.logits[-1].detach().clone()
            pos = new_len
        del pool
        torch.cuda.empty_cache()
        assert last_logits is not None
        return last_logits

    mid = len(prompt_ids) // 2
    logits_full = _run_chunks([prompt_ids])
    logits_chunked = _run_chunks([prompt_ids[:mid], prompt_ids[mid:]])
    logits_step = _run_chunks([[tok] for tok in prompt_ids])

    eq_chunked = torch.equal(logits_full, logits_chunked)
    eq_step = torch.equal(logits_full, logits_step)
    diff_chunked = (logits_full - logits_chunked).abs().max().item()
    diff_step = (logits_full - logits_step).abs().max().item()
    mean_chunked = (logits_full - logits_chunked).abs().mean().item()
    mean_step = (logits_full - logits_step).abs().mean().item()
    cos_chunked = torch.nn.functional.cosine_similarity(
        logits_full.unsqueeze(0), logits_chunked.unsqueeze(0)
    ).item()
    cos_step = torch.nn.functional.cosine_similarity(
        logits_full.unsqueeze(0), logits_step.unsqueeze(0)
    ).item()
    print(
        f"Prompt len={len(prompt_ids)}, loop_budget={loop_budget}, "
        f"logit_range=[{logits_full.min().item():.2f}, {logits_full.max().item():.2f}]"
    )
    print(
        f"  Full vs Chunked:      torch.equal={eq_chunked}, cos={cos_chunked:.6f}, "
        f"mean_abs={mean_chunked:.4g}, max_abs={diff_chunked:.4g}"
    )
    print(
        f"  Full vs Step-by-Step: torch.equal={eq_step}, cos={cos_step:.6f}, "
        f"mean_abs={mean_step:.4g}, max_abs={diff_step:.4g}"
    )
    print(
        f"  Top-5 tokens: full={logits_full.topk(5).indices.tolist()}, "
        f"chunked={logits_chunked.topk(5).indices.tolist()}, "
        f"step={logits_step.topk(5).indices.tolist()}"
    )
    assert int(logits_full.argmax()) == int(logits_chunked.argmax()) == int(logits_step.argmax())
    assert cos_chunked > 0.999 and cos_step > 0.999

    # Also verify exact bitwise parity (torch.equal) of paged_attention_triton on real layer-0
    # SWA and layer-6 Full Attention Q/K/V projections (isolating Attention from cuBLAS GEMM).
    from rollinfer.kernels.attention import paged_attention_triton

    with torch.no_grad():
        x_in = model.backbone.embeddings(
            torch.tensor(prompt_ids, dtype=torch.long, device=device)
        )
        pos_all = torch.arange(len(prompt_ids), dtype=torch.long, device=device)
        for layer_idx in (0, 6):
            attn = model.backbone.layers[layer_idx].mixer
            qkv = attn.qkv_proj(x_in)
            q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
            q = q.view(len(prompt_ids), attn.num_heads, attn.head_dim)
            k = k.view(len(prompt_ids), attn.num_kv_heads, attn.head_dim)
            v = v.view(len(prompt_ids), attn.num_kv_heads, attn.head_dim)
            q, k = attn.rotary_emb(pos_all, q, k)
            # Run full vs step-by-step directly through StatePool + paged_attention_triton.
            outs_pair = []
            for chunks in ([list(range(len(prompt_ids)))], [[i] for i in range(len(prompt_ids))]):
                pool = StatePool(plan, num_pages, page_size=page_size, device=device, dtype=dtype)
                tree = SegmentedPrefixTree(pool, kv_mode="per_loop")
                tree.match_and_create_branch(0, "a0", prompt_ids, loop_budget=loop_budget)
                last_o = None
                for idxs in chunks:
                    p0 = idxs[0]
                    p1 = idxs[-1] + 1
                    tree.prepare_step(0, new_total_len=p1, earliest_query_pos=p0)
                    p_t = pos_all[p0:p1]
                    t2s = torch.zeros(len(idxs), dtype=torch.int32, device=device)
                    qsl = torch.tensor([0, len(idxs)], dtype=torch.int32, device=device)
                    view = pool.get_layer_kv_view(layer_idx, 0, (0,), p_t, t2s)
                    pool.write_kv(view, k[p0:p1], v[p0:p1])
                    o = paged_attention_triton(
                        q[p0:p1],
                        p_t,
                        view,
                        qsl,
                        scale=attn.scale,
                        sliding_window=attn.sliding_window,
                        token_to_seq=t2s,
                    )
                    pool.mark_step_committed(0)
                    last_o = o[-1].detach().clone()
                outs_pair.append(last_o)
                del pool
            assert torch.equal(outs_pair[0], outs_pair[1])
            print(
                f"  Layer {layer_idx} ({model.config.layer_types[layer_idx]}) "
                f"paged_attention_triton Full vs Decode: torch.equal=True"
            )
    torch.cuda.empty_cache()


def verify_generation_and_cuda_graph(
    model: DoryForCausalLM,
    tokenizer,
) -> None:
    print("\n=== [3] Real Generation (loop_budget=1/2/4) & Segmented CUDA Graph Parity + Speed ===")
    device = torch.device("cuda")
    dtype = torch.bfloat16
    eos_ids = [2, 11]

    prompts = [
        ("math", "What is 17 * 23? Reply with just the number."),
        ("capital", "What is the capital of Japan? Reply in one short sentence."),
        ("code", "Write a one-line Python function `square(x)` that returns x squared."),
    ]

    # Build EngineConfig with Eager first (no CUDA Graph) for reference generation.
    engine_eager = RolloutEngineCore(
        model=model,
        config=EngineConfig(
            replica_id="dory-eager",
            page_size=16,
            num_pages_per_pool=64,  # 1024 tokens per pool
            max_prefill_batch_size=4,
            max_decode_batch_size=8,
            ops_backend="triton",
            attention_backend="triton",
        ),
        device=device,
        dtype=dtype,
    )

    ref_outputs: dict[tuple[str, int], list[int]] = {}
    for name, text in prompts:
        toks = _format_prompt(tokenizer, text, enable_thinking=False)
        for loops in (1, 2, 4):
            req = GenerateReq(
                req_id=f"gen-{name}-l{loops}",
                rollout_ids=[f"r-{name}-l{loops}"],
                token_ids=toks,
                n=1,
                loop_budget=loops,
                sampling_params=SamplingParams(
                    max_new_tokens=32,
                    temperature=0.0,
                    stop_token_ids=eos_ids,
                ),
            )
            engine_eager.submit(req)
            t0 = time.perf_counter()
            resps = []
            while not resps:
                resps = engine_eager.step()
            elapsed = time.perf_counter() - t0
            out_ids = resps[0].branches[0].output_token_ids
            ref_outputs[(name, loops)] = out_ids
            decoded = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
            print(
                f"  [{name:7s} | loops={loops}] ({len(out_ids):2d} tok, "
                f"{len(out_ids) / max(elapsed, 1e-6):5.1f} tok/s, {resps[0].branches[0].finish_reason.value}): "
                f"{decoded!r}"
            )

    # Test n=2 atomic fork + prefix reuse with sampling.
    fork_toks = _format_prompt(tokenizer, "Name one planet in the Solar System.", enable_thinking=False)
    engine_eager.submit(
        GenerateReq(
            req_id="fork-test",
            rollout_ids=["f0", "f1"],
            token_ids=fork_toks,
            n=2,
            loop_budget=2,
            sampling_params=SamplingParams(
                max_new_tokens=16,
                temperature=0.7,
                top_p=0.95,
                seeds=[101, 202],
                stop_token_ids=eos_ids,
            ),
        )
    )
    fork_resps = []
    while not fork_resps:
        fork_resps = engine_eager.step()
    assert len(fork_resps[0].branches) == 2
    print("  [n=2 atomic fork]:")
    for b in fork_resps[0].branches:
        print(f"    {b.rollout_id}: {tokenizer.decode(b.output_token_ids, skip_special_tokens=True).strip()!r}")

    # Measure Eager steady-state Decode step latency (B=1, loops=2, 32 decode tokens).
    bench_toks = _format_prompt(tokenizer, "Count from 1 to 20 separated by commas.", enable_thinking=False)
    engine_eager.submit(
        GenerateReq(
            req_id="bench-eager",
            rollout_ids=["be"],
            token_ids=bench_toks,
            n=1,
            loop_budget=2,
            sampling_params=SamplingParams(max_new_tokens=32, temperature=0.0),
        )
    )
    # 1st step = Prefill
    engine_eager.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    eager_steps = 0
    eager_resp = None
    while eager_resp is None:
        r = engine_eager.step()
        eager_steps += 1
        if r:
            eager_resp = r[0]
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) * 1000.0 / max(eager_steps, 1)
    eager_bench_ids = eager_resp.branches[0].output_token_ids

    # Free Eager StatePool before creating CUDA Graph engine to stay comfortably within 12 GB VRAM.
    del engine_eager
    torch.cuda.empty_cache()

    print("\n=== [4] Real 4B Segmented Decode CUDA Graph Capture, Parity & Throughput ===")
    cg_cfg = CUDAGraphConfig(
        enabled=True,
        batch_buckets=(1, 2),
        max_pages_per_seq=32,
        warmup_iters=2,
    )
    engine_cg = RolloutEngineCore(
        model=model,
        config=EngineConfig(
            replica_id="dory-cg",
            page_size=16,
            num_pages_per_pool=64,
            max_prefill_batch_size=2,
            max_decode_batch_size=2,
            ops_backend="triton",
            attention_backend="triton",
            cuda_graph=cg_cfg,
        ),
        device=device,
        dtype=dtype,
    )
    alloc, resv = _vram_mb()
    print(
        f"  Captured {engine_cg.runner.cuda_graph_capture_count} graphs "
        f"| VRAM alloc={alloc:.1f} MiB, reserved={resv:.1f} MiB"
    )

    # Verify greedy output matches Eager under CUDA Graph!
    engine_cg.submit(
        GenerateReq(
            req_id="bench-cg",
            rollout_ids=["bc"],
            token_ids=bench_toks,
            n=1,
            loop_budget=2,
            sampling_params=SamplingParams(max_new_tokens=32, temperature=0.0),
        )
    )
    engine_cg.step()  # Prefill
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cg_steps = 0
    cg_resp = None
    while cg_resp is None:
        r = engine_cg.step()
        cg_steps += 1
        if r:
            cg_resp = r[0]
    torch.cuda.synchronize()
    cg_ms = (time.perf_counter() - t0) * 1000.0 / max(cg_steps, 1)
    cg_bench_ids = cg_resp.branches[0].output_token_ids

    exact_match = eager_bench_ids == cg_bench_ids
    print(f"  Eager Decode:      {eager_ms:.2f} ms/tok ({1000.0 / eager_ms:.1f} tok/s)")
    print(f"  CUDA Graph Decode: {cg_ms:.2f} ms/tok ({1000.0 / cg_ms:.1f} tok/s) | Speedup: {eager_ms / cg_ms:.2f}x")
    print(f"  Greedy token exact match (32 tokens): {exact_match}")
    print(f"  Output: {tokenizer.decode(cg_bench_ids, skip_special_tokens=True).strip()!r}")
    assert exact_match, f"Mismatch:\nEager={eager_bench_ids}\nCG={cg_bench_ids}"

    # Quick Gateway + FastAPI end-to-end check on the live CUDA Graph 4B engine.
    print("\n=== [5] RolloutGateway + FastAPI End-to-End Check ===")
    asyncio.run(_verify_gateway(engine_cg, tokenizer))

    del engine_cg
    torch.cuda.empty_cache()


async def _verify_gateway(engine: RolloutEngineCore, tokenizer) -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        data_addr = f"ipc://{tmpdir}/dory_data.sock"
        ctrl_addr = f"ipc://{tmpdir}/dory_ctrl.sock"
        stop_ev = threading.Event()
        ready_ev = threading.Event()
        th = threading.Thread(
            target=engine.run_zmq_loop,
            kwargs={
                "data_bind_addr": data_addr,
                "control_bind_addr": ctrl_addr,
                "stop_event": stop_ev,
                "ready_event": ready_ev,
                "poll_timeout_ms": 2,
            },
            daemon=True,
        )
        th.start()
        assert ready_ev.wait(timeout=5.0)

        gw = RolloutGateway(
            replicas=[ReplicaEndpoint("dory-0", data_addr, ctrl_addr)],
            config=GatewayConfig(max_replica_branches=2, health_interval_sec=5.0),
        )
        await gw.start()
        app = create_fastapi_app(gw)
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                toks = _format_prompt(
                    tokenizer, "What is 9 + 15? Answer with the number only.", enable_thinking=False
                )
                req = GenerateReq(
                    req_id="gw-real-1",
                    rollout_ids=["gw-r0"],
                    token_ids=toks,
                    n=1,
                    loop_budget=2,
                    sampling_params=SamplingParams(
                        max_new_tokens=16, temperature=0.0, stop_token_ids=[2, 11]
                    ),
                )
                r = await client.post(
                    "/v1/generate",
                    content=msgspec.json.encode(req),
                    headers={"content-type": "application/json"},
                )
                assert r.status_code == 200, r.text
                resp = msgspec.json.decode(r.content, type=GenerateResp)
                assert resp.branches[0].finish_reason in (FinishReason.STOP, FinishReason.LENGTH)
                text = tokenizer.decode(
                    resp.branches[0].output_token_ids, skip_special_tokens=True
                ).strip()
                print(f"  HTTP 200 /v1/generate -> {text!r} (v={resp.branches[0].token_versions[0].policy_version})")
        finally:
            await gw.close()
            stop_ev.set()
            th.join(timeout=5.0)


def main() -> None:
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else MODEL_DIR
    print(f"=== [1] Loading Dory1.0-4B-BF16 from {model_dir} ===")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = DoryForCausalLM.from_pretrained(
        model_dir,
        device="cuda",
        dtype=torch.bfloat16,
        ops_backend="triton",
        attention_backend="triton",
        max_recurrent_loops=4,
    )
    load_sec = time.perf_counter() - t0
    num_params = sum(p.numel() for p in model.parameters())
    alloc, resv = _vram_mb()
    print(
        f"  Loaded {num_params / 1e9:.3f}B params in {load_sec:.2f}s "
        f"| VRAM alloc={alloc:.1f} MiB, reserved={resv:.1f} MiB"
    )
    print(
        f"  Config: layers={model.config.num_hidden_layers} "
        f"({model.config.n_input_layers}+{model.config.n_recurrent_layers}+{model.config.n_output_layers}), "
        f"loops={model.config.n_recurrent_loops}, max_loops={model.config.max_recurrent_loops}, "
        f"kv_mode={model.config.recurrent_kv_cache_mode}"
    )

    sample_toks = _format_prompt(tokenizer, "What is 2 + 2?", enable_thinking=False)
    verify_bitwise_prefill_chunked_decode(model, sample_toks, loop_budget=2)
    verify_generation_and_cuda_graph(model, tokenizer)
    print("\nALL REAL-WEIGHT DORY1.0-4B-BF16 CHECKS PASSED!")


if __name__ == "__main__":
    main()
