"""Apples-to-apples benchmark: RollInfer vs vLLM on local NVIDIA Dory1.0-4B-BF16.

Runs each engine in its own isolated subprocess/venv so both get the full 12 GB GPU
with zero memory contention:
  - RollInfer: /home/kevin/ai-infra/RollInfer/.venv/bin/python
  - vLLM:      /home/kevin/ai-infra/.bench-vllm/bin/python

Usage:
  uv run python experiment/bench_dory_vs_vllm.py --engine both
  uv run python experiment/bench_dory_vs_vllm.py --engine rollinfer --out /tmp/ri.json
  /home/kevin/ai-infra/.bench-vllm/bin/python experiment/bench_dory_vs_vllm.py --engine vllm --out /tmp/vllm.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MODEL_DIR = Path("/home/kevin/ai-infra/models/Dory1.0-4B-BF16")
ROLLINFER_PYTHON = Path("/home/kevin/ai-infra/RollInfer/.venv/bin/python")
VLLM_PYTHON = Path("/home/kevin/ai-infra/.bench-vllm/bin/python")

PARITY_PROMPTS = [
    ("math", "What is 17 * 23? Reply with just the number."),
    ("capital", "What is the capital of Japan? Reply in one short sentence."),
    ("code", "Write a one-line Python function `square(x)` that returns x squared."),
    ("count", "Count from 1 to 15 separated by commas."),
]
EOS_IDS = [2, 11]


def _make_fixed_len_prompt(tokenizer, target_len: int, seed_offset: int = 0) -> list[int]:
    """Build a deterministic natural-language token sequence of exact length target_len."""
    base = (
        f"Context ID {seed_offset}. Summarize the key principles of distributed systems, "
        "including consensus, fault tolerance, state machine replication, pipelined execution, "
        "paged attention memory management, and deterministic floating point reductions. "
    )
    toks = tokenizer.encode(base * 40, add_special_tokens=False)
    prefix = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
    suffix = tokenizer.encode(
        "\nReply concisely.<|im_end|>\n<|im_start|>assistant\n<think></think>",
        add_special_tokens=False,
    )
    body_len = max(1, target_len - len(prefix) - len(suffix))
    return (prefix + toks[:body_len] + suffix)[:target_len]


def _format_chat(tokenizer, msg: str) -> list[int]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def run_rollinfer_bench(loops: int = 2, kv_mode: str = "per_loop") -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    from rollinfer.engine import EngineConfig, RolloutEngineCore
    from rollinfer.models.dory import DoryForCausalLM
    from rollinfer.protocol import GenerateReq, SamplingParams
    from rollinfer.runner.cuda_graph import CUDAGraphConfig

    device = torch.device("cuda")
    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    model = DoryForCausalLM.from_pretrained(
        MODEL_DIR,
        device=device,
        dtype=dtype,
        ops_backend="triton",
        attention_backend="triton",
        max_recurrent_loops=4,
        recurrent_kv_cache_mode=kv_mode,
    )
    load_sec = time.perf_counter() - t_load0

    cg_cfg = CUDAGraphConfig(
        enabled=True,
        batch_buckets=(1, 2, 4, 8),
        max_pages_per_seq=64,
        warmup_iters=2,
    )
    t_init0 = time.perf_counter()
    engine = RolloutEngineCore(
        model=model,
        config=EngineConfig(
            replica_id="rollinfer-dory",
            page_size=16,
            num_pages_per_pool=128,  # 2048 tokens/pool
            max_prefill_batch_size=8,
            max_decode_batch_size=8,
            ops_backend="triton",
            attention_backend="triton",
            keep_lease_on_finish=True,
            cuda_graph=cg_cfg,
        ),
        device=device,
        dtype=dtype,
    )
    init_sec = time.perf_counter() - t_init0

    def _run_batch(reqs: list[GenerateReq]) -> tuple[list[Any], float, int]:
        for r in reqs:
            engine.submit(r)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        done: dict[str, Any] = {}
        steps = 0
        while len(done) < len(reqs):
            resps = engine.step()
            steps += 1
            for resp in resps:
                done[resp.req_id] = resp
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return [done[r.req_id] for r in reqs], dt, steps

    # Warmup
    warm_toks = _format_chat(tokenizer, "Hello")
    _run_batch(
        [
            GenerateReq(
                req_id="warm-0",
                rollout_ids=["w0"],
                token_ids=warm_toks,
                n=1,
                loop_budget=loops,
                sampling_params=SamplingParams(max_new_tokens=4, temperature=0.0),
            )
        ]
    )

    # 1. Greedy parity outputs
    parity: dict[str, dict[str, Any]] = {}
    for name, text in PARITY_PROMPTS:
        toks = _format_chat(tokenizer, text)
        resps, _, _ = _run_batch(
            [
                GenerateReq(
                    req_id=f"par-{name}",
                    rollout_ids=[f"pr-{name}"],
                    token_ids=toks,
                    n=1,
                    loop_budget=loops,
                    sampling_params=SamplingParams(
                        max_new_tokens=48, temperature=0.0, stop_token_ids=EOS_IDS
                    ),
                )
            ]
        )
        out_ids = resps[0].branches[0].output_token_ids
        parity[name] = {
            "token_ids": out_ids,
            "text": tokenizer.decode(out_ids, skip_special_tokens=True).strip(),
        }

    # 2. TTFT (cold unique prompt -> 1 token) across L=64, 256, 512
    ttft_ms: dict[str, float] = {}
    for plen in (64, 256, 512):
        times = []
        for rep in range(3):
            toks = _make_fixed_len_prompt(tokenizer, plen, seed_offset=1000 + plen * 10 + rep)
            _, dt, _ = _run_batch(
                [
                    GenerateReq(
                        req_id=f"ttft-{plen}-{rep}",
                        rollout_ids=[f"t-{plen}-{rep}"],
                        token_ids=toks,
                        n=1,
                        loop_budget=loops,
                        sampling_params=SamplingParams(max_new_tokens=1, temperature=0.0),
                    )
                ]
            )
            times.append(dt * 1000.0)
        ttft_ms[str(plen)] = round(sum(times) / len(times), 2)

    # 3. Steady-state Decode throughput (B=1, 2, 4; prompt_len=128; gen_len=64, no EOS stop)
    decode_bench: dict[str, dict[str, float]] = {}
    for bsz in (1, 2, 4):
        reqs = [
            GenerateReq(
                req_id=f"dec-b{bsz}-{i}",
                rollout_ids=[f"db{bsz}-{i}"],
                token_ids=_make_fixed_len_prompt(tokenizer, 128, seed_offset=2000 + bsz * 10 + i),
                n=1,
                loop_budget=loops,
                sampling_params=SamplingParams(max_new_tokens=64, temperature=0.0),
            )
            for i in range(bsz)
        ]
        # Submit all, time Prefill separately from Decode steps
        for r in reqs:
            engine.submit(r)
        torch.cuda.synchronize()
        t_all0 = time.perf_counter()
        # Step 1 runs Prefill for all bsz sequences (max_prefill_batch_size=8)
        resps_acc: dict[str, Any] = {}
        for resp in engine.step():
            resps_acc[resp.req_id] = resp
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        dec_steps = 0
        while len(resps_acc) < bsz:
            resps = engine.step()
            dec_steps += 1
            for resp in resps:
                resps_acc[resp.req_id] = resp
        torch.cuda.synchronize()
        t_end = time.perf_counter()

        total_ms = (t_end - t_all0) * 1000.0
        dec_ms = (t_end - t_dec0) * 1000.0
        total_out_toks = sum(len(resps_acc[r.req_id].branches[0].output_token_ids) for r in reqs)
        dec_toks = max(1, bsz * dec_steps)
        decode_bench[f"B={bsz}"] = {
            "total_ms": round(total_ms, 2),
            "e2e_tok_s": round(total_out_toks / (total_ms / 1000.0), 2),
            "decode_ms_per_step": round(dec_ms / max(dec_steps, 1), 2),
            "decode_tok_s": round(dec_toks / (dec_ms / 1000.0), 2),
        }

    # 4. Shared-prefix n=4 atomic fork (prompt_len=256, n=4, gen_len=64)
    shared_toks = _make_fixed_len_prompt(tokenizer, 256, seed_offset=5000)
    resps_fork, dt_fork, _ = _run_batch(
        [
            GenerateReq(
                req_id="fork-n4",
                rollout_ids=[f"fn4-{i}" for i in range(4)],
                token_ids=shared_toks,
                n=4,
                loop_budget=loops,
                sampling_params=SamplingParams(
                    max_new_tokens=64,
                    temperature=0.8,
                    top_p=0.95,
                    seeds=[11, 22, 33, 44],
                ),
            )
        ]
    )
    fork_out_toks = sum(len(b.output_token_ids) for b in resps_fork[0].branches)
    fork_bench = {
        "total_ms": round(dt_fork * 1000.0, 2),
        "e2e_tok_s": round(fork_out_toks / dt_fork, 2),
    }

    # 5. Heterogeneous loop_budget=[1, 1, 2, 2, 4, 4] mixed in a SINGLE batch (gen_len=64)
    het_budgets = [1, 1, 2, 2, 4, 4]
    het_reqs = [
        GenerateReq(
            req_id=f"het-{i}",
            rollout_ids=[f"hr-{i}"],
            token_ids=_make_fixed_len_prompt(tokenizer, 128, seed_offset=7000 + i),
            n=1,
            loop_budget=b,
            sampling_params=SamplingParams(max_new_tokens=64, temperature=0.0),
        )
        for i, b in enumerate(het_budgets)
    ]
    resps_het, dt_het, _ = _run_batch(het_reqs)
    het_toks = sum(len(r.branches[0].output_token_ids) for r in resps_het)
    het_bench = {
        "budgets": het_budgets,
        "total_ms": round(dt_het * 1000.0, 2),
        "e2e_tok_s": round(het_toks / dt_het, 2),
    }

    # 6. Uniform loop_budget=4 reference (B=6, gen_len=64) for comparing with vLLM's fixed-4-loop fallback
    uni4_reqs = [
        GenerateReq(
            req_id=f"uni4-{i}",
            rollout_ids=[f"u4-{i}"],
            token_ids=_make_fixed_len_prompt(tokenizer, 128, seed_offset=8000 + i),
            n=1,
            loop_budget=4,
            sampling_params=SamplingParams(max_new_tokens=64, temperature=0.0),
        )
        for i in range(6)
    ]
    resps_u4, dt_u4, _ = _run_batch(uni4_reqs)
    u4_toks = sum(len(r.branches[0].output_token_ids) for r in resps_u4)
    uni4_bench = {
        "total_ms": round(dt_u4 * 1000.0, 2),
        "e2e_tok_s": round(u4_toks / dt_u4, 2),
    }

    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    peak_resv_mb = round(torch.cuda.max_memory_reserved() / (1024**2), 1)

    return {
        "engine": "RollInfer",
        "loops": loops,
        "kv_mode": kv_mode,
        "load_sec": round(load_sec, 2),
        "init_and_graph_sec": round(init_sec, 2),
        "captured_graphs": engine.runner.cuda_graph_capture_count,
        "peak_alloc_mib": peak_alloc_mb,
        "peak_reserved_mib": peak_resv_mb,
        "parity": parity,
        "ttft_ms": ttft_ms,
        "decode": decode_bench,
        "fork_n4": fork_bench,
        "heterogeneous_1_2_4_b6": het_bench,
        "uniform_4_b6": uni4_bench,
    }


def run_vllm_bench(loops: int = 2, kv_mode: str = "per_loop", only_uni4: bool = False) -> dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams as VllmSamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.perf_counter()
    llm = LLM(
        model=str(MODEL_DIR),
        dtype="bfloat16",
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=16,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
        hf_overrides={
            "n_recurrent_loops": loops,
            "recurrent_kv_cache_mode": kv_mode,
        },
    )
    init_sec = time.perf_counter() - t0
    tokenizer = llm.get_tokenizer()

    # Warmup
    warm_toks = _format_chat(tokenizer, "Hello")
    llm.generate(
        [TokensPrompt(prompt_token_ids=warm_toks)],
        VllmSamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True),
        use_tqdm=False,
    )

    if only_uni4:
        uni4_prompts = [
            TokensPrompt(
                prompt_token_ids=_make_fixed_len_prompt(tokenizer, 128, seed_offset=8000 + i)
            )
            for i in range(6)
        ]
        torch.cuda.synchronize()
        tu0 = time.perf_counter()
        outs_u4 = llm.generate(
            uni4_prompts,
            VllmSamplingParams(max_tokens=64, temperature=0.0, ignore_eos=True),
            use_tqdm=False,
        )
        torch.cuda.synchronize()
        dt_u4 = time.perf_counter() - tu0
        u4_toks = sum(len(o.outputs[0].token_ids) for o in outs_u4)
        return {
            "total_ms": round(dt_u4 * 1000.0, 2),
            "e2e_tok_s": round(u4_toks / dt_u4, 2),
        }

    # 1. Greedy parity outputs
    parity: dict[str, dict[str, Any]] = {}
    for name, text in PARITY_PROMPTS:
        toks = _format_chat(tokenizer, text)
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=toks)],
            VllmSamplingParams(max_tokens=48, temperature=0.0, stop_token_ids=EOS_IDS),
            use_tqdm=False,
        )
        out_ids = list(outs[0].outputs[0].token_ids)
        parity[name] = {
            "token_ids": out_ids,
            "text": tokenizer.decode(out_ids, skip_special_tokens=True).strip(),
        }

    # 2. TTFT (cold unique prompt -> 1 token) across L=64, 256, 512
    ttft_ms: dict[str, float] = {}
    for plen in (64, 256, 512):
        times = []
        for rep in range(3):
            toks = _make_fixed_len_prompt(tokenizer, plen, seed_offset=1000 + plen * 10 + rep)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            llm.generate(
                [TokensPrompt(prompt_token_ids=toks)],
                VllmSamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True),
                use_tqdm=False,
            )
            torch.cuda.synchronize()
            times.append((time.perf_counter() - ts) * 1000.0)
        ttft_ms[str(plen)] = round(sum(times) / len(times), 2)

    # 3. Steady-state Decode throughput (B=1, 2, 4; prompt_len=128; gen_len=64, ignore_eos=True)
    decode_bench: dict[str, dict[str, float]] = {}
    for bsz in (1, 2, 4):
        prompts = [
            TokensPrompt(
                prompt_token_ids=_make_fixed_len_prompt(
                    tokenizer, 128, seed_offset=2000 + bsz * 10 + i
                )
            )
            for i in range(bsz)
        ]
        # Measure 1-token prefill latency for same batch shape to derive pure decode ms/step
        prompts_1 = [
            TokensPrompt(
                prompt_token_ids=_make_fixed_len_prompt(
                    tokenizer, 128, seed_offset=3000 + bsz * 10 + i
                )
            )
            for i in range(bsz)
        ]
        torch.cuda.synchronize()
        tp0 = time.perf_counter()
        llm.generate(
            prompts_1,
            VllmSamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True),
            use_tqdm=False,
        )
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - tp0) * 1000.0

        torch.cuda.synchronize()
        t_all0 = time.perf_counter()
        outs = llm.generate(
            prompts,
            VllmSamplingParams(max_tokens=64, temperature=0.0, ignore_eos=True),
            use_tqdm=False,
        )
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t_all0) * 1000.0
        total_out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        est_dec_ms = max(1.0, total_ms - prefill_ms)
        decode_bench[f"B={bsz}"] = {
            "total_ms": round(total_ms, 2),
            "e2e_tok_s": round(total_out_toks / (total_ms / 1000.0), 2),
            "decode_ms_per_step": round(est_dec_ms / 63.0, 2),
            "decode_tok_s": round((bsz * 63) / (est_dec_ms / 1000.0), 2),
        }

    # 4. Shared-prefix n=4 group rollout (prompt_len=256, n=4, gen_len=64)
    shared_toks = _make_fixed_len_prompt(tokenizer, 256, seed_offset=5000)
    torch.cuda.synchronize()
    tf0 = time.perf_counter()
    outs_fork = llm.generate(
        [TokensPrompt(prompt_token_ids=shared_toks)],
        VllmSamplingParams(
            n=4, max_tokens=64, temperature=0.8, top_p=0.95, ignore_eos=True
        ),
        use_tqdm=False,
    )
    torch.cuda.synchronize()
    dt_fork = time.perf_counter() - tf0
    fork_out_toks = sum(len(o.token_ids) for o in outs_fork[0].outputs)
    fork_bench = {
        "total_ms": round(dt_fork * 1000.0, 2),
        "e2e_tok_s": round(fork_out_toks / dt_fork, 2),
    }

    import vllm as vllm_pkg

    return {
        "engine": f"vLLM {vllm_pkg.__version__}",
        "loops": loops,
        "kv_mode": kv_mode,
        "init_and_graph_sec": round(init_sec, 2),
        "parity": parity,
        "ttft_ms": ttft_ms,
        "decode": decode_bench,
        "fork_n4": fork_bench,
        "uniform_4_b6": {},
    }


def _print_comparison(ri: dict[str, Any], vl: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print(f"Dory1.0-4B-BF16 Benchmark: RollInfer vs {vl['engine']} (loops={ri['loops']}, kv={ri['kv_mode']})")
    print("=" * 78)

    print("\n[1] Greedy Output Parity (temperature=0.0):")
    for name, _ in PARITY_PROMPTS:
        ri_t = ri["parity"][name]["text"]
        vl_t = vl["parity"][name]["text"]
        same_toks = ri["parity"][name]["token_ids"] == vl["parity"][name]["token_ids"]
        print(f"  {name:8s} | exact_token_match={same_toks}")
        print(f"    RollInfer: {ri_t!r}")
        print(f"    vLLM:      {vl_t!r}")

    print("\n[2] Cold TTFT (ms, lower is better):")
    print(f"  {'Prompt Len':>10s} | {'RollInfer (ms)':>15s} | {'vLLM (ms)':>12s} | {'Ratio (RI/vLLM)':>15s}")
    for plen in ("64", "256", "512"):
        r_v = ri["ttft_ms"][plen]
        v_v = vl["ttft_ms"][plen]
        print(f"  {plen:>10s} | {r_v:15.2f} | {v_v:12.2f} | {r_v / max(v_v, 1e-6):14.2f}x")

    print("\n[3] Decode Throughput (prompt=128, gen=64, loops=2):")
    print(
        f"  {'Batch':>6s} | {'RI ms/step':>10s} | {'RI tok/s':>10s} | "
        f"{'vLLM ms/step':>12s} | {'vLLM tok/s':>10s} | {'RI / vLLM':>10s}"
    )
    for bkey in ("B=1", "B=2", "B=4"):
        rd = ri["decode"][bkey]
        vd = vl["decode"][bkey]
        ratio = rd["decode_tok_s"] / max(vd["decode_tok_s"], 1e-6)
        print(
            f"  {bkey:>6s} | {rd['decode_ms_per_step']:10.2f} | {rd['decode_tok_s']:10.1f} | "
            f"{vd['decode_ms_per_step']:12.2f} | {vd['decode_tok_s']:10.1f} | {ratio:9.2f}x"
        )

    print("\n[4] Shared-Prefix n=4 Group Rollout (prompt=256, n=4, gen=64):")
    print(
        f"  RollInfer: {ri['fork_n4']['total_ms']:.2f} ms ({ri['fork_n4']['e2e_tok_s']:.1f} tok/s)"
    )
    print(
        f"  vLLM:      {vl['fork_n4']['total_ms']:.2f} ms ({vl['fork_n4']['e2e_tok_s']:.1f} tok/s)"
    )

    print("\n[5] Mixed Heterogeneous loop_budget=[1,1,2,2,4,4] (B=6, prompt=128, gen=64):")
    print(
        f"  RollInfer (early-exit mixed batch): "
        f"{ri['heterogeneous_1_2_4_b6']['total_ms']:.2f} ms "
        f"({ri['heterogeneous_1_2_4_b6']['e2e_tok_s']:.1f} tok/s)"
    )
    print(
        f"  RollInfer (uniform loops=4):        "
        f"{ri['uniform_4_b6']['total_ms']:.2f} ms "
        f"({ri['uniform_4_b6']['e2e_tok_s']:.1f} tok/s)"
    )
    if vl.get("uniform_4_b6"):
        print(
            f"  vLLM (fixed loops=4 fallback):      "
            f"{vl['uniform_4_b6']['total_ms']:.2f} ms "
            f"({vl['uniform_4_b6']['e2e_tok_s']:.1f} tok/s)"
        )
    print(
        f"\n[6] Init Time: RollInfer load={ri['load_sec']}s + graph={ri['init_and_graph_sec']}s "
        f"(peak alloc={ri['peak_alloc_mib']} MiB, resv={ri['peak_reserved_mib']} MiB) | "
        f"vLLM init={vl['init_and_graph_sec']}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("rollinfer", "vllm", "both"), default="both")
    parser.add_argument("--loops", type=int, default=2)
    parser.add_argument("--kv-mode", choices=("per_loop", "last_loop"), default="per_loop")
    parser.add_argument("--only-uni4", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.engine == "rollinfer":
        res = run_rollinfer_bench(loops=args.loops, kv_mode=args.kv_mode)
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        else:
            print(json.dumps(res, indent=2))
        return

    if args.engine == "vllm":
        res = run_vllm_bench(
            loops=args.loops, kv_mode=args.kv_mode, only_uni4=args.only_uni4
        )
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        else:
            print(json.dumps(res, indent=2))
        return

    script = Path(__file__).resolve()
    ri_json = Path("/tmp/bench_dory_rollinfer.json")
    vl_json = Path("/tmp/bench_dory_vllm.json")
    for p in (ri_json, vl_json):
        if p.exists():
            p.unlink()

    print(">>> Running RollInfer benchmark in isolated subprocess...")
    subprocess.run(
        [
            str(ROLLINFER_PYTHON),
            str(script),
            "--engine",
            "rollinfer",
            "--loops",
            str(args.loops),
            "--kv-mode",
            args.kv_mode,
            "--out",
            str(ri_json),
        ],
        check=True,
    )
    print(">>> Running vLLM benchmark in isolated subprocess...")
    subprocess.run(
        [
            str(VLLM_PYTHON),
            str(script),
            "--engine",
            "vllm",
            "--loops",
            str(args.loops),
            "--kv-mode",
            args.kv_mode,
            "--out",
            str(vl_json),
        ],
        check=True,
    )
    ri = json.loads(ri_json.read_text(encoding="utf-8"))
    vl = json.loads(vl_json.read_text(encoding="utf-8"))
    _print_comparison(ri, vl)


if __name__ == "__main__":
    main()
