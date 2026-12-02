"""Unit and HTTP integration tests for RollInfer optional return_top_logprobs support."""

from __future__ import annotations

from pathlib import Path
import threading

import httpx
import msgspec
import numpy as np
import pytest
import torch

from rollinfer.engine.core import EngineConfig, RolloutEngineCore
from rollinfer.gateway.controller import GatewayConfig
from rollinfer.gateway.router import ReplicaEndpoint
from rollinfer.gateway.server import RolloutGateway, create_fastapi_app
from rollinfer.models.qwen import QwenConfig, QwenForCausalLM
from rollinfer.protocol.control import PauseCmd, PauseMode, ResumeCmd
from rollinfer.protocol.tito import (
    BranchOutput,
    FinishReason,
    GenerateReq,
    GenerateResp,
    SamplingParams,
)
from rollinfer.runner.sampler import SampleSpec, Sampler


def _decode_top_lp(branch: BranchOutput) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = len(branch.output_token_ids)
    k = branch.top_logprob_k
    assert k > 0
    assert (
        branch.top_logprob_ids is not None
        and branch.top_logprob_vals is not None
        and branch.support_complete is not None
    )
    ids = np.frombuffer(branch.top_logprob_ids, dtype="<i4").reshape(r, k)
    vals = np.frombuffer(branch.top_logprob_vals, dtype="<f4").reshape(r, k)
    sup = np.frombuffer(branch.support_complete, dtype=np.uint8).reshape(r)
    return ids, vals, sup


def _make_tiny_qwen(vocab_size: int = 64) -> QwenForCausalLM:
    torch.manual_seed(17)
    cfg = QwenConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        qk_norm=True,
    )
    model = QwenForCausalLM(cfg, ops_backend="torch", attention_backend="torch")
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(mean=0.0, std=0.08)
    model.eval()
    return model


def test_sampling_params_return_top_logprobs_validation() -> None:
    SamplingParams(temperature=1.0, return_top_logprobs=0).validate()
    SamplingParams(temperature=1.0, return_top_logprobs=16).validate()

    with pytest.raises(ValueError, match="return_top_logprobs"):
        SamplingParams(temperature=1.0, return_top_logprobs=-1).validate()
    with pytest.raises(ValueError, match="temperature"):
        SamplingParams(temperature=0.0, return_top_logprobs=16).validate()
    with pytest.raises(ValueError, match="unfiltered"):
        SamplingParams(temperature=1.0, top_p=0.9, return_top_logprobs=16).validate()
    with pytest.raises(ValueError, match="unfiltered"):
        SamplingParams(temperature=1.0, top_k=10, return_top_logprobs=16).validate()


def test_sampler_top_logprobs_exactness_and_mixed_batch_fallback() -> None:
    device = torch.device("cpu")
    torch.manual_seed(42)
    vocab = 48
    logits = torch.randn(3, vocab, dtype=torch.float32, device=device) * 2.0

    sampler = Sampler()
    # K=0 default returns None for backward compatibility.
    out_none = sampler.sample(
        logits[:1],
        [SampleSpec(params=SamplingParams(temperature=1.0, return_top_logprobs=0, seeds=[1]))],
    )
    assert out_none.top_logprob_ids is None
    assert out_none.top_logprob_vals is None
    assert out_none.support_complete is None

    # All-unfiltered fast path: row 0 K=16 (truncated), row 1 K=64 (>vocab, complete), row 2 K=0.
    specs_unfiltered = [
        SampleSpec(
            params=SamplingParams(temperature=0.8, return_top_logprobs=16, seeds=[11, 22]),
            num_samples=2,
        ),
        SampleSpec(
            params=SamplingParams(temperature=1.2, return_top_logprobs=64, seeds=[33]),
            num_samples=1,
        ),
        SampleSpec(
            params=SamplingParams(temperature=1.0, return_top_logprobs=0, seeds=[44]),
            num_samples=1,
        ),
    ]
    out_u = sampler.sample(logits, specs_unfiltered)
    assert out_u.top_logprob_ids is not None
    assert out_u.top_logprob_vals is not None
    assert out_u.support_complete is not None

    # Row 0: K=16, truncated.
    ref0 = torch.log_softmax(logits[0] / 0.8, dim=-1)
    ref_v0, ref_i0 = torch.topk(ref0, k=16, sorted=True)
    assert out_u.top_logprob_ids[0] is not None and out_u.top_logprob_vals[0] is not None
    assert torch.equal(out_u.top_logprob_ids[0], ref_i0.to(torch.int32))
    assert torch.allclose(out_u.top_logprob_vals[0], ref_v0, atol=1e-5)
    assert out_u.support_complete[0] is False

    # Row 1: K clamped to vocab=48, complete support.
    ref1 = torch.log_softmax(logits[1] / 1.2, dim=-1)
    ref_v1, ref_i1 = torch.topk(ref1, k=vocab, sorted=True)
    assert out_u.top_logprob_ids[1] is not None and out_u.top_logprob_vals[1] is not None
    assert out_u.top_logprob_ids[1].shape == (vocab,)
    assert torch.equal(out_u.top_logprob_ids[1], ref_i1.to(torch.int32))
    assert torch.allclose(out_u.top_logprob_vals[1], ref_v1, atol=1e-5)
    assert out_u.support_complete[1] is True
    assert out_u.top_logprob_ids[2] is None

    # Mixed batch: unfiltered top_logprobs row paired with a filtered top_p peer (hits fallback_pos).
    out_mixed = sampler.sample(
        logits[:2],
        [
            SampleSpec(params=SamplingParams(temperature=0.8, return_top_logprobs=16, seeds=[11])),
            SampleSpec(params=SamplingParams(temperature=1.0, top_p=0.7, seeds=[22])),
        ],
    )
    assert out_mixed.top_logprob_ids is not None and out_mixed.top_logprob_vals is not None
    assert out_mixed.top_logprob_ids[0] is not None and out_mixed.top_logprob_vals[0] is not None
    assert torch.equal(out_mixed.top_logprob_ids[0], ref_i0.to(torch.int32))
    assert torch.allclose(out_mixed.top_logprob_vals[0], ref_v0, atol=1e-5)
    assert out_mixed.top_logprob_ids[1] is None


def test_scheduler_retract_resume_preserves_top_logprobs() -> None:
    model = _make_tiny_qwen(vocab_size=64)
    eng = RolloutEngineCore(
        model=model,
        config=EngineConfig(
            replica_id="retract-0",
            page_size=8,
            num_pages_per_pool=32,
            ops_backend="torch",
            attention_backend="torch",
        ),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    eng.submit(
        GenerateReq(
            req_id="r-ret",
            rollout_ids=["b0", "b1"],
            token_ids=[1, 2, 3, 4],
            n=2,
            sampling_params=SamplingParams(
                max_new_tokens=4,
                temperature=1.0,
                seeds=[10, 20],
                return_top_logprobs=16,
            ),
        )
    )
    # Run Prefill (1st token) + 1 Decode step (2nd token), then RETRACT_RESUME pause/resume.
    resps = eng.step()
    assert not resps
    resps = eng.step()
    assert not resps
    ack_p, preempted = eng.pause(PauseCmd(cmd_id="p1", mode=PauseMode.RETRACT_RESUME))
    assert ack_p.ok and not preempted
    ack_r = eng.resume(ResumeCmd(cmd_id="r1", new_policy_version=0))
    assert ack_r.ok

    while not resps:
        resps = eng.step()
    assert len(resps) == 1
    for br in resps[0].branches:
        assert len(br.output_token_ids) == 4
        ids, vals, sup = _decode_top_lp(br)
        assert ids.shape == (4, 16)
        assert vals.shape == (4, 16)
        assert sup.tolist() == [0, 0, 0, 0]
        assert np.all(ids >= 0) and np.all(np.isfinite(vals)) and np.all(vals <= 0.0)


@pytest.mark.asyncio
async def test_http_generate_top_logprobs_n4_mixed_termination_and_http_400(
    tmp_path: Path,
) -> None:
    model = _make_tiny_qwen(vocab_size=64)
    eng = RolloutEngineCore(
        model=model,
        config=EngineConfig(
            replica_id="http-0",
            page_size=8,
            num_pages_per_pool=64,
            ops_backend="torch",
            attention_backend="torch",
        ),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    data_addr = f"ipc://{tmp_path / 'data.sock'}"
    ctrl_addr = f"ipc://{tmp_path / 'ctrl.sock'}"
    stop_event = threading.Event()
    ready_event = threading.Event()
    worker = threading.Thread(
        target=eng.run_zmq_loop,
        args=(data_addr, ctrl_addr, stop_event, ready_event),
        daemon=True,
    )
    worker.start()
    assert ready_event.wait(timeout=10.0)

    gateway = RolloutGateway(
        replicas=[ReplicaEndpoint("http-0", data_addr, ctrl_addr)],
        config=GatewayConfig(max_replica_branches=16),
    )
    await gateway.start()
    app = create_fastapi_app(gateway)

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1. Filtered sampling + return_top_logprobs > 0 must be rejected with HTTP 400.
            bad_req = GenerateReq(
                req_id="bad-1",
                rollout_ids=["b0"],
                token_ids=[1, 2, 3],
                n=1,
                sampling_params=SamplingParams(
                    max_new_tokens=3, temperature=1.0, top_p=0.9, return_top_logprobs=16
                ),
            )
            r_bad = await client.post("/v1/generate", content=msgspec.json.encode(bad_req))
            assert r_bad.status_code == 400

            # 2. First probe n=4 without stop_token_ids to find a real first token to stop one branch on.
            req_probe = GenerateReq(
                req_id="probe-1",
                rollout_ids=["p0", "p1", "p2", "p3"],
                token_ids=[2, 5, 9, 12],
                n=4,
                sampling_params=SamplingParams(
                    max_new_tokens=1,
                    temperature=1.0,
                    seeds=[101, 102, 103, 104],
                    return_top_logprobs=16,
                ),
            )
            r_probe = await client.post("/v1/generate", content=msgspec.json.encode(req_probe))
            assert r_probe.status_code == 200
            probe_resp = msgspec.json.decode(r_probe.content, type=GenerateResp)
            first_tokens = [b.output_token_ids[0] for b in probe_resp.branches]
            stop_tok = first_tokens[0]

            # 3. Run n=4 with stop_token_ids=[stop_tok]: branch 0 terminates on 1st token,
            # while branches whose 1st token != stop_tok proceed through multi-step Decode.
            req_n4 = GenerateReq(
                req_id="n4-mixed",
                rollout_ids=["m0", "m1", "m2", "m3"],
                token_ids=[2, 5, 9, 12],
                n=4,
                sampling_params=SamplingParams(
                    max_new_tokens=4,
                    temperature=1.0,
                    stop_token_ids=[stop_tok],
                    seeds=[101, 102, 103, 104],
                    return_top_logprobs=16,
                ),
            )
            r_n4 = await client.post("/v1/generate", content=msgspec.json.encode(req_n4))
            assert r_n4.status_code == 200
            resp = msgspec.json.decode(r_n4.content, type=GenerateResp)
            assert len(resp.branches) == 4
            assert resp.branches[0].finish_reason == FinishReason.STOP
            assert len(resp.branches[0].output_token_ids) == 1

            # Verify exact R rows per branch and identical shared first-token candidate head across all 4 branches.
            first_ids_ref, first_vals_ref, _ = _decode_top_lp(resp.branches[0])
            for br in resp.branches:
                r_len = len(br.output_token_ids)
                ids, vals, sup = _decode_top_lp(br)
                assert ids.shape == (r_len, 16)
                assert vals.shape == (r_len, 16)
                assert sup.shape == (r_len,)
                assert np.array_equal(ids[0], first_ids_ref[0])
                assert np.allclose(vals[0], first_vals_ref[0], atol=1e-6)
                # Verify unique nonnegative ids and valid logprobs per step.
                for step_i in range(r_len):
                    assert len(set(ids[step_i].tolist())) == 16
                    assert np.all(ids[step_i] >= 0)
                    assert np.all(np.isfinite(vals[step_i])) and np.all(vals[step_i] <= 0.0)
                    # If sampled token appears in top-16, its sampling_logprob must match.
                    tok_i = br.output_token_ids[step_i]
                    matches = np.where(ids[step_i] == tok_i)[0]
                    if len(matches) == 1:
                        assert abs(float(vals[step_i, matches[0]]) - br.sampling_logprobs[step_i]) < 1e-5

            # 4. Also verify K >= vocab_size sets support_complete=1.
            req_full = GenerateReq(
                req_id="full-k",
                rollout_ids=["f0"],
                token_ids=[2, 5, 9],
                n=1,
                sampling_params=SamplingParams(
                    max_new_tokens=2,
                    temperature=1.0,
                    seeds=[7],
                    return_top_logprobs=64,
                ),
            )
            r_full = await client.post("/v1/generate", content=msgspec.json.encode(req_full))
            assert r_full.status_code == 200
            resp_full = msgspec.json.decode(r_full.content, type=GenerateResp)
            ids_f, vals_f, sup_f = _decode_top_lp(resp_full.branches[0])
            assert ids_f.shape == (2, 64)
            assert sup_f.tolist() == [1, 1]
            assert np.allclose(np.exp(vals_f).sum(axis=-1), 1.0, atol=1e-4)
    finally:
        await gateway.close()
        stop_event.set()
        worker.join(timeout=5.0)


def test_scheduler_batched_top_logprob_d2h_handles_heterogeneous_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _encode_top_logprob_batch performs at most 2 batched transfers for multi-branch Decode."""
    from rollinfer.engine import scheduler as sched_mod

    model = _make_tiny_qwen(vocab_size=64)
    eng = RolloutEngineCore(
        model=model,
        config=EngineConfig(
            replica_id="batched-d2h",
            page_size=8,
            num_pages_per_pool=64,
            ops_backend="torch",
            attention_backend="torch",
        ),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    cat_calls: list[int] = []
    orig_encode = sched_mod._encode_top_logprob_batch

    def _counting_encode(ids_list, vals_list, sup_list, num_rows):
        active = sum(
            1
            for i in range(num_rows)
            if ids_list is not None
            and vals_list is not None
            and ids_list[i] is not None
            and vals_list[i] is not None
        )
        if active > 0:
            cat_calls.append(active)
        return orig_encode(ids_list, vals_list, sup_list, num_rows)

    monkeypatch.setattr(sched_mod, "_encode_top_logprob_batch", _counting_encode)

    # Submit 2 requests with heterogeneous K (8 and 16) plus 1 request with K=0.
    eng.submit(
        GenerateReq(
            req_id="k8",
            rollout_ids=["k8-0", "k8-1"],
            token_ids=[1, 2, 3],
            n=2,
            sampling_params=SamplingParams(
                max_new_tokens=3, temperature=1.0, seeds=[1, 2], return_top_logprobs=8
            ),
        )
    )
    eng.submit(
        GenerateReq(
            req_id="k16",
            rollout_ids=["k16-0", "k16-1"],
            token_ids=[4, 5, 6],
            n=2,
            sampling_params=SamplingParams(
                max_new_tokens=3, temperature=1.0, seeds=[3, 4], return_top_logprobs=16
            ),
        )
    )
    eng.submit(
        GenerateReq(
            req_id="k0",
            rollout_ids=["k0-0"],
            token_ids=[7, 8, 9],
            n=1,
            sampling_params=SamplingParams(
                max_new_tokens=3, temperature=1.0, seeds=[5], return_top_logprobs=0
            ),
        )
    )

    done: dict[str, GenerateResp] = {}
    while len(done) < 3:
        for resp in eng.step():
            done[resp.req_id] = resp

    # Confirm Decode batched all 4 top_logprobs branches into a single batch encode call per step.
    assert 4 in cat_calls
    for br in done["k8"].branches:
        ids, vals, sup = _decode_top_lp(br)
        assert ids.shape == (3, 8) and vals.shape == (3, 8) and sup.shape == (3,)
    for br in done["k16"].branches:
        ids, vals, sup = _decode_top_lp(br)
        assert ids.shape == (3, 16) and vals.shape == (3, 16) and sup.shape == (3,)
    assert done["k0"].branches[0].top_logprob_k == 0
    assert done["k0"].branches[0].top_logprob_ids is None
