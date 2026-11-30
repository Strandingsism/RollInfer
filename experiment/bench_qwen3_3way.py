"""Three-way apples-to-apples benchmark: RollInfer vs vLLM vs SGLang on Qwen3-0.6B (BF16).

Each engine runs in its own isolated subprocess/venv so every engine gets the full GPU:
  - RollInfer: /home/kevin/ai-infra/RollInfer/.venv/bin/python
  - vLLM:      /home/kevin/ai-infra/.bench-vllm/bin/python
  - SGLang:    /home/kevin/ai-infra/.bench-sglang/bin/python
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

MODEL_DIR = Path("/home/kevin/ai-infra/models/Qwen3-0.6B")
ROLLINFER_PYTHON = Path("/home/kevin/ai-infra/RollInfer/.venv/bin/python")
VLLM_PYTHON = Path("/home/kevin/ai-infra/.bench-vllm/bin/python")
SGLANG_PYTHON = Path("/home/kevin/ai-infra/.bench-sglang/bin/python")

PARITY_PROMPTS = [
    ("math", "What is 17 * 23? Reply with just the number."),
    ("capital", "What is the capital of Japan? Reply in one short sentence."),
    ("code", "Write a one-line Python function `square(x)` that returns x squared."),
    ("count", "Count from 1 to 15 separated by commas."),
]
EOS_IDS = [151645, 151643]


def _format_chat(tokenizer, msg: str) -> list[int]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def _make_fixed_len_prompt(tokenizer, target_len: int, seed_offset: int = 0) -> list[int]:
    base = (
        f"Context ID {seed_offset}. Summarize the key principles of distributed systems, "
        "including consensus, fault tolerance, state machine replication, pipelined execution, "
        "paged attention memory management, and deterministic floating point reductions. "
    )
    toks = tokenizer.encode(base * 40, add_special_tokens=False)
    prefix = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
    suffix = tokenizer.encode(
        "\nReply concisely.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )
    body_len = max(1, target_len - len(prefix) - len(suffix))
    return (prefix + toks[:body_len] + suffix)[:target_len]


def _make_shared_prefix_suffix(
    tokenizer, prefix_len: int, suffix_len: int, seed_offset: int
) -> list[int]:
    shared_base = (
        "Shared system context for reinforcement learning rollout tree benchmark. "
        "Analyze the problem step by step and verify every intermediate calculation carefully. "
    )
    shared = tokenizer.encode(shared_base * 60, add_special_tokens=False)[:prefix_len]
    uniq_base = (
        f" Branch question #{seed_offset}: compute the exact result for variant {seed_offset * 17} "
        "and state the answer clearly. "
    )
    uniq = tokenizer.encode(uniq_base * 10, add_special_tokens=False)[:suffix_len]
    return shared + uniq


def run_rollinfer_bench() -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    from rollinfer.engine import EngineConfig, RolloutEngineCore
    from rollinfer.models import load_model_from_pretrained
    from rollinfer.protocol import GenerateReq, SamplingParams
    from rollinfer.runner.cuda_graph import CUDAGraphConfig

    device = torch.device("cuda")
    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = load_model_from_pretrained(
        MODEL_DIR,
        device=device,
        dtype=dtype,
        ops_backend="triton",
        attention_backend="triton",
    )
    cg_cfg = CUDAGraphConfig(
        enabled=True,
        batch_buckets=(1, 2, 4, 8, 16),
        max_pages_per_seq=128,
        warmup_iters=2,
    )
    engine = RolloutEngineCore(
        model=model,
        config=EngineConfig(
            replica_id="rollinfer-qwen3",
            page_size=16,
            num_pages_per_pool=512,  # 8192 tokens/pool
            max_prefill_batch_size=16,
            max_decode_batch_size=16,
            ops_backend="triton",
            attention_backend="triton",
            keep_lease_on_finish=True,
            cuda_graph=cg_cfg,
        ),
        device=device,
        dtype=dtype,
    )
    init_sec = time.perf_counter() - t0

    def _run_batch(reqs: list[GenerateReq]) -> tuple[list[Any], float, float, int]:
        for r in reqs:
            engine.submit(r)
        torch.cuda.synchronize()
        t_all0 = time.perf_counter()
        done: dict[str, Any] = {}
        # Step 1 prefills all requests (max_prefill_batch_size=16 >= max batch 16)
        for resp in engine.step():
            done[resp.req_id] = resp
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        dec_steps = 0
        while len(done) < len(reqs):
            resps = engine.step()
            dec_steps += 1
            for resp in resps:
                done[resp.req_id] = resp
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        return [done[r.req_id] for r in reqs], (t_end - t_all0), (t_end - t_dec0), dec_steps

    # Warmup (both greedy and stochastic top_p so no cold sampling JIT skews n=8)
    warm = _format_chat(tokenizer, "Hello")
    _run_batch(
        [
            GenerateReq(
                req_id="warm",
                rollout_ids=["w0"],
                token_ids=warm,
                n=1,
                sampling_params=SamplingParams(max_new_tokens=4, temperature=0.0),
            )
        ]
    )
    _run_batch(
        [
            GenerateReq(
                req_id="warm-p",
                rollout_ids=["wp0", "wp1"],
                token_ids=warm,
                n=2,
                sampling_params=SamplingParams(
                    max_new_tokens=2, temperature=0.8, top_p=0.95, seeds=[1, 2]
                ),
            )
        ]
    )

    # 1. Greedy parity
    parity: dict[str, dict[str, Any]] = {}
    for name, text in PARITY_PROMPTS:
        toks = _format_chat(tokenizer, text)
        resps, _, _, _ = _run_batch(
            [
                GenerateReq(
                    req_id=f"par-{name}",
                    rollout_ids=[f"p-{name}"],
                    token_ids=toks,
                    n=1,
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

    # 2. Cold TTFT (L=64, 256, 512)
    ttft_ms: dict[str, float] = {}
    for plen in (64, 256, 512):
        times = []
        for rep in range(5):
            toks = _make_fixed_len_prompt(tokenizer, plen, seed_offset=1000 + plen * 10 + rep)
            _, dt, _, _ = _run_batch(
                [
                    GenerateReq(
                        req_id=f"ttft-{plen}-{rep}",
                        rollout_ids=[f"t-{plen}-{rep}"],
                        token_ids=toks,
                        n=1,
                        sampling_params=SamplingParams(max_new_tokens=1, temperature=0.0),
                    )
                ]
            )
            times.append(dt * 1000.0)
        ttft_ms[str(plen)] = round(sum(times) / len(times), 2)

    # 3. Decode throughput (B=1, 4, 8, 16; prompt=128, gen=64)
    decode_bench: dict[str, dict[str, float]] = {}
    for bsz in (1, 4, 8, 16):
        reqs = [
            GenerateReq(
                req_id=f"dec-b{bsz}-{i}",
                rollout_ids=[f"db{bsz}-{i}"],
                token_ids=_make_fixed_len_prompt(tokenizer, 128, seed_offset=2000 + bsz * 100 + i),
                n=1,
                sampling_params=SamplingParams(max_new_tokens=64, temperature=0.0),
            )
            for i in range(bsz)
        ]
        resps, dt_all, dt_dec, dec_steps = _run_batch(reqs)
        total_out = sum(len(r.branches[0].output_token_ids) for r in resps)
        decode_bench[f"B={bsz}"] = {
            "total_ms": round(dt_all * 1000.0, 2),
            "e2e_tok_s": round(total_out / dt_all, 1),
            "decode_ms_per_step": round(dt_dec * 1000.0 / max(dec_steps, 1), 2),
            "decode_tok_s": round((bsz * dec_steps) / max(dt_dec, 1e-6), 1),
        }

    # 4. Shared-prefix n=8 atomic fork (prompt=256, n=8, gen=64)
    shared_toks = _make_fixed_len_prompt(tokenizer, 256, seed_offset=5000)
    resps_fork, dt_fork, _, _ = _run_batch(
        [
            GenerateReq(
                req_id="fork-n8",
                rollout_ids=[f"fn8-{i}" for i in range(8)],
                token_ids=shared_toks,
                n=8,
                sampling_params=SamplingParams(
                    max_new_tokens=64,
                    temperature=0.8,
                    top_p=0.95,
                    seeds=list(range(10, 18)),
                ),
            )
        ]
    )
    fork_toks = sum(len(b.output_token_ids) for b in resps_fork[0].branches)
    fork_bench = {
        "total_ms": round(dt_fork * 1000.0, 2),
        "e2e_tok_s": round(fork_toks / dt_fork, 1),
    }

    # 5. Warm prefix cache hit (shared 512 + unique 32, B=4, gen=32)
    seed_toks = _make_shared_prefix_suffix(tokenizer, 512, 32, seed_offset=0)
    _run_batch(
        [
            GenerateReq(
                req_id="pfx-seed",
                rollout_ids=["ps0"],
                token_ids=seed_toks,
                n=1,
                sampling_params=SamplingParams(max_new_tokens=1, temperature=0.0),
            )
        ]
    )
    warm_reqs = [
        GenerateReq(
            req_id=f"pfx-hit-{i}",
            rollout_ids=[f"ph-{i}"],
            token_ids=_make_shared_prefix_suffix(tokenizer, 512, 32, seed_offset=i + 1),
            n=1,
            sampling_params=SamplingParams(max_new_tokens=32, temperature=0.0),
        )
        for i in range(4)
    ]
    resps_pfx, dt_pfx, _, _ = _run_batch(warm_reqs)
    pfx_toks = sum(len(r.branches[0].output_token_ids) for r in resps_pfx)
    prefix_hit_bench = {
        "total_ms": round(dt_pfx * 1000.0, 2),
        "e2e_tok_s": round(pfx_toks / dt_pfx, 1),
    }

    return {
        "engine": "RollInfer",
        "init_sec": round(init_sec, 2),
        "captured_graphs": engine.runner.cuda_graph_capture_count,
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 1),
        "parity": parity,
        "ttft_ms": ttft_ms,
        "decode": decode_bench,
        "fork_n8": fork_bench,
        "prefix_hit_b4": prefix_hit_bench,
    }


def run_vllm_bench() -> dict[str, Any]:
    import torch
    import vllm as vllm_pkg
    from vllm import LLM, SamplingParams as VllmSamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.perf_counter()
    llm = LLM(
        model=str(MODEL_DIR),
        dtype="bfloat16",
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=32,
        gpu_memory_utilization=0.75,
        enable_prefix_caching=True,
    )
    init_sec = time.perf_counter() - t0
    tokenizer = llm.get_tokenizer()

    # Warmup (greedy + top_p)
    warm = _format_chat(tokenizer, "Hello")
    llm.generate(
        [TokensPrompt(prompt_token_ids=warm)],
        VllmSamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True),
        use_tqdm=False,
    )
    llm.generate(
        [TokensPrompt(prompt_token_ids=warm)],
        VllmSamplingParams(n=2, max_tokens=2, temperature=0.8, top_p=0.95, ignore_eos=True),
        use_tqdm=False,
    )

    # 1. Greedy parity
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

    # 2. Cold TTFT
    ttft_ms: dict[str, float] = {}
    for plen in (64, 256, 512):
        times = []
        for rep in range(5):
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

    # 3. Decode throughput (B=1, 4, 8, 16)
    decode_bench: dict[str, dict[str, float]] = {}
    for bsz in (1, 4, 8, 16):
        prompts_1 = [
            TokensPrompt(
                prompt_token_ids=_make_fixed_len_prompt(
                    tokenizer, 128, seed_offset=3000 + bsz * 100 + i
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

        prompts = [
            TokensPrompt(
                prompt_token_ids=_make_fixed_len_prompt(
                    tokenizer, 128, seed_offset=2000 + bsz * 100 + i
                )
            )
            for i in range(bsz)
        ]
        torch.cuda.synchronize()
        ta0 = time.perf_counter()
        outs = llm.generate(
            prompts,
            VllmSamplingParams(max_tokens=64, temperature=0.0, ignore_eos=True),
            use_tqdm=False,
        )
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - ta0) * 1000.0
        total_out = sum(len(o.outputs[0].token_ids) for o in outs)
        dec_ms = max(1.0, total_ms - prefill_ms)
        decode_bench[f"B={bsz}"] = {
            "total_ms": round(total_ms, 2),
            "e2e_tok_s": round(total_out / (total_ms / 1000.0), 1),
            "decode_ms_per_step": round(dec_ms / 63.0, 2),
            "decode_tok_s": round((bsz * 63) / (dec_ms / 1000.0), 1),
        }

    # 4. Shared-prefix n=8
    shared_toks = _make_fixed_len_prompt(tokenizer, 256, seed_offset=5000)
    torch.cuda.synchronize()
    tf0 = time.perf_counter()
    outs_fork = llm.generate(
        [TokensPrompt(prompt_token_ids=shared_toks)],
        VllmSamplingParams(n=8, max_tokens=64, temperature=0.8, top_p=0.95, ignore_eos=True),
        use_tqdm=False,
    )
    torch.cuda.synchronize()
    dt_fork = time.perf_counter() - tf0
    fork_toks = sum(len(o.token_ids) for o in outs_fork[0].outputs)
    fork_bench = {
        "total_ms": round(dt_fork * 1000.0, 2),
        "e2e_tok_s": round(fork_toks / dt_fork, 1),
    }

    # 5. Warm prefix cache hit (shared 512 + unique 32, B=4, gen=32)
    seed_toks = _make_shared_prefix_suffix(tokenizer, 512, 32, seed_offset=0)
    llm.generate(
        [TokensPrompt(prompt_token_ids=seed_toks)],
        VllmSamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True),
        use_tqdm=False,
    )
    warm_prompts = [
        TokensPrompt(
            prompt_token_ids=_make_shared_prefix_suffix(tokenizer, 512, 32, seed_offset=i + 1)
        )
        for i in range(4)
    ]
    torch.cuda.synchronize()
    tw0 = time.perf_counter()
    outs_pfx = llm.generate(
        warm_prompts,
        VllmSamplingParams(max_tokens=32, temperature=0.0, ignore_eos=True),
        use_tqdm=False,
    )
    torch.cuda.synchronize()
    dt_pfx = time.perf_counter() - tw0
    pfx_toks = sum(len(o.outputs[0].token_ids) for o in outs_pfx)
    prefix_hit_bench = {
        "total_ms": round(dt_pfx * 1000.0, 2),
        "e2e_tok_s": round(pfx_toks / dt_pfx, 1),
    }

    return {
        "engine": f"vLLM {vllm_pkg.__version__}",
        "init_sec": round(init_sec, 2),
        "parity": parity,
        "ttft_ms": ttft_ms,
        "decode": decode_bench,
        "fork_n8": fork_bench,
        "prefix_hit_b4": prefix_hit_bench,
    }


def run_sglang_bench() -> dict[str, Any]:
    import sglang as sgl
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    t0 = time.perf_counter()
    engine = sgl.Engine(
        model_path=str(MODEL_DIR),
        dtype="bfloat16",
        context_length=2048,
        mem_fraction_static=0.70,
        log_level="error",
    )
    init_sec = time.perf_counter() - t0

    try:
        # Warmup (greedy + top_p so FlashInfer sampling JIT does not skew n=8)
        warm = _format_chat(tokenizer, "Hello")
        engine.generate(
            input_ids=[warm],
            sampling_params={"max_new_tokens": 4, "temperature": 0.0, "ignore_eos": True},
        )
        engine.generate(
            input_ids=[warm],
            sampling_params={
                "n": 2,
                "max_new_tokens": 2,
                "temperature": 0.8,
                "top_p": 0.95,
                "ignore_eos": True,
            },
        )

        # 1. Greedy parity
        parity: dict[str, dict[str, Any]] = {}
        for name, text in PARITY_PROMPTS:
            toks = _format_chat(tokenizer, text)
            outs = engine.generate(
                input_ids=[toks],
                sampling_params={
                    "max_new_tokens": 48,
                    "temperature": 0.0,
                    "stop_token_ids": EOS_IDS,
                },
            )
            out_item = outs[0] if isinstance(outs, list) else outs
            out_ids = list(out_item.get("output_ids", []))
            out_text = (
                tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                if out_ids
                else str(out_item.get("text", "")).strip()
            )
            parity[name] = {
                "token_ids": out_ids,
                "text": out_text,
            }

        # 2. Cold TTFT
        ttft_ms: dict[str, float] = {}
        for plen in (64, 256, 512):
            times = []
            for rep in range(5):
                toks = _make_fixed_len_prompt(
                    tokenizer, plen, seed_offset=1000 + plen * 10 + rep
                )
                torch.cuda.synchronize()
                ts = time.perf_counter()
                engine.generate(
                    input_ids=[toks],
                    sampling_params={
                        "max_new_tokens": 1,
                        "temperature": 0.0,
                        "ignore_eos": True,
                    },
                )
                torch.cuda.synchronize()
                times.append((time.perf_counter() - ts) * 1000.0)
            ttft_ms[str(plen)] = round(sum(times) / len(times), 2)

        # 3. Decode throughput (B=1, 4, 8, 16)
        decode_bench: dict[str, dict[str, float]] = {}
        for bsz in (1, 4, 8, 16):
            prompts_1 = [
                _make_fixed_len_prompt(tokenizer, 128, seed_offset=3000 + bsz * 100 + i)
                for i in range(bsz)
            ]
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            engine.generate(
                input_ids=prompts_1,
                sampling_params={
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "ignore_eos": True,
                },
            )
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - tp0) * 1000.0

            prompts = [
                _make_fixed_len_prompt(tokenizer, 128, seed_offset=2000 + bsz * 100 + i)
                for i in range(bsz)
            ]
            torch.cuda.synchronize()
            ta0 = time.perf_counter()
            outs = engine.generate(
                input_ids=prompts,
                sampling_params={
                    "max_new_tokens": 64,
                    "temperature": 0.0,
                    "ignore_eos": True,
                },
            )
            torch.cuda.synchronize()
            total_ms = (time.perf_counter() - ta0) * 1000.0
            total_out = sum(int(o["meta_info"]["completion_tokens"]) for o in outs)
            dec_ms = max(1.0, total_ms - prefill_ms)
            decode_bench[f"B={bsz}"] = {
                "total_ms": round(total_ms, 2),
                "e2e_tok_s": round(total_out / (total_ms / 1000.0), 1),
                "decode_ms_per_step": round(dec_ms / 63.0, 2),
                "decode_tok_s": round((bsz * 63) / (dec_ms / 1000.0), 1),
            }

        # 4. Shared-prefix n=8 (SGLang SamplingParams n=8)
        shared_toks = _make_fixed_len_prompt(tokenizer, 256, seed_offset=5000)
        torch.cuda.synchronize()
        tf0 = time.perf_counter()
        outs_fork = engine.generate(
            input_ids=[shared_toks],
            sampling_params={
                "n": 8,
                "max_new_tokens": 64,
                "temperature": 0.8,
                "top_p": 0.95,
                "ignore_eos": True,
            },
        )
        torch.cuda.synchronize()
        dt_fork = time.perf_counter() - tf0
        fork_toks = sum(int(o["meta_info"]["completion_tokens"]) for o in outs_fork)
        fork_bench = {
            "total_ms": round(dt_fork * 1000.0, 2),
            "e2e_tok_s": round(fork_toks / dt_fork, 1),
        }

        # 5. Warm prefix cache hit (shared 512 + unique 32, B=4, gen=32)
        seed_toks = _make_shared_prefix_suffix(tokenizer, 512, 32, seed_offset=0)
        engine.generate(
            input_ids=[seed_toks],
            sampling_params={"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
        )
        warm_prompts = [
            _make_shared_prefix_suffix(tokenizer, 512, 32, seed_offset=i + 1)
            for i in range(4)
        ]
        torch.cuda.synchronize()
        tw0 = time.perf_counter()
        outs_pfx = engine.generate(
            input_ids=warm_prompts,
            sampling_params={"max_new_tokens": 32, "temperature": 0.0, "ignore_eos": True},
        )
        torch.cuda.synchronize()
        dt_pfx = time.perf_counter() - tw0
        pfx_toks = sum(int(o["meta_info"]["completion_tokens"]) for o in outs_pfx)
        prefix_hit_bench = {
            "total_ms": round(dt_pfx * 1000.0, 2),
            "e2e_tok_s": round(pfx_toks / dt_pfx, 1),
        }
    finally:
        engine.shutdown()

    return {
        "engine": f"SGLang {sgl.__version__}",
        "init_sec": round(init_sec, 2),
        "parity": parity,
        "ttft_ms": ttft_ms,
        "decode": decode_bench,
        "fork_n8": fork_bench,
        "prefix_hit_b4": prefix_hit_bench,
    }


def _print_comparison(ri: dict[str, Any], vl: dict[str, Any], sg: dict[str, Any]) -> None:
    print("\n" + "=" * 92)
    print(f"Qwen3-0.6B (BF16) 3-Way Benchmark: RollInfer vs {vl['engine']} vs {sg['engine']}")
    print("=" * 92)

    print("\n[1] Greedy Output Parity (temperature=0.0):")
    for name, _ in PARITY_PROMPTS:
        rt = ri["parity"][name]["text"]
        vt = vl["parity"][name]["text"]
        st = sg["parity"][name]["text"]
        print(f"  {name:8s} | RI==vLLM:{rt == vt} | RI==SGLang:{rt == st}")
        if not (rt == vt == st):
            print(f"    RollInfer: {rt!r}")
            print(f"    vLLM:      {vt!r}")
            print(f"    SGLang:    {st!r}")
        else:
            print(f"    All match: {rt!r}")

    print("\n[2] Cold TTFT (ms, lower is better):")
    print(f"  {'Prompt Len':>10s} | {'RollInfer':>12s} | {'vLLM':>12s} | {'SGLang':>12s}")
    for plen in ("64", "256", "512"):
        print(
            f"  {plen:>10s} | {ri['ttft_ms'][plen]:10.2f}ms | "
            f"{vl['ttft_ms'][plen]:10.2f}ms | {sg['ttft_ms'][plen]:10.2f}ms"
        )

    print("\n[3] Decode Throughput (prompt=128, gen=64):")
    print(
        f"  {'Batch':>6s} | {'RI ms/step (tok/s)':>22s} | "
        f"{'vLLM ms/step (tok/s)':>22s} | {'SGLang ms/step (tok/s)':>22s}"
    )
    for bkey in ("B=1", "B=4", "B=8", "B=16"):
        rd, vd, sd = ri["decode"][bkey], vl["decode"][bkey], sg["decode"][bkey]
        print(
            f"  {bkey:>6s} | "
            f"{rd['decode_ms_per_step']:6.2f}ms ({rd['decode_tok_s']:7.1f}) | "
            f"{vd['decode_ms_per_step']:6.2f}ms ({vd['decode_tok_s']:7.1f}) | "
            f"{sd['decode_ms_per_step']:6.2f}ms ({sd['decode_tok_s']:7.1f})"
        )

    print("\n[4] Shared-Prefix n=8 Group Rollout (prompt=256, n=8, gen=64):")
    print(f"  RollInfer: {ri['fork_n8']['total_ms']:8.2f} ms ({ri['fork_n8']['e2e_tok_s']:7.1f} tok/s)")
    print(f"  vLLM:      {vl['fork_n8']['total_ms']:8.2f} ms ({vl['fork_n8']['e2e_tok_s']:7.1f} tok/s)")
    print(f"  SGLang:    {sg['fork_n8']['total_ms']:8.2f} ms ({sg['fork_n8']['e2e_tok_s']:7.1f} tok/s)")

    print("\n[5] Warm Prefix Cache Hit (shared=512 + suffix=32, B=4, gen=32):")
    print(
        f"  RollInfer: {ri['prefix_hit_b4']['total_ms']:8.2f} ms "
        f"({ri['prefix_hit_b4']['e2e_tok_s']:7.1f} tok/s)"
    )
    print(
        f"  vLLM:      {vl['prefix_hit_b4']['total_ms']:8.2f} ms "
        f"({vl['prefix_hit_b4']['e2e_tok_s']:7.1f} tok/s)"
    )
    print(
        f"  SGLang:    {sg['prefix_hit_b4']['total_ms']:8.2f} ms "
        f"({sg['prefix_hit_b4']['e2e_tok_s']:7.1f} tok/s)"
    )

    print(
        f"\n[6] Init Time: RollInfer={ri['init_sec']}s (graphs={ri['captured_graphs']}, "
        f"peak_resv={ri['peak_reserved_mib']} MiB) | vLLM={vl['init_sec']}s | SGLang={sg['init_sec']}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--engine", choices=("rollinfer", "vllm", "sglang", "all"), default="all"
    )
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.engine == "rollinfer":
        res = run_rollinfer_bench()
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        else:
            print(json.dumps(res, indent=2))
        return
    if args.engine == "vllm":
        res = run_vllm_bench()
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        else:
            print(json.dumps(res, indent=2))
        return
    if args.engine == "sglang":
        res = run_sglang_bench()
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        else:
            print(json.dumps(res, indent=2))
        return

    script = Path(__file__).resolve()
    ri_p = Path("/tmp/bench_qwen3_ri.json")
    vl_p = Path("/tmp/bench_qwen3_vl.json")
    sg_p = Path("/tmp/bench_qwen3_sg.json")
    for p in (ri_p, vl_p, sg_p):
        if p.exists():
            p.unlink()

    for label, py_exe, eng, out_p in (
        ("RollInfer", ROLLINFER_PYTHON, "rollinfer", ri_p),
        ("vLLM", VLLM_PYTHON, "vllm", vl_p),
        ("SGLang", SGLANG_PYTHON, "sglang", sg_p),
    ):
        print(f">>> Running {label} Qwen3-0.6B benchmark...")
        subprocess.run(
            [str(py_exe), str(script), "--engine", eng, "--out", str(out_p)],
            check=True,
        )

    _print_comparison(
        json.loads(ri_p.read_text(encoding="utf-8")),
        json.loads(vl_p.read_text(encoding="utf-8")),
        json.loads(sg_p.read_text(encoding="utf-8")),
    )


if __name__ == "__main__":
    main()
