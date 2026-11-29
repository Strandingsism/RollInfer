"""Unit tests for RollInfer TITO and Control msgspec protocols."""

import msgspec
import pytest

from rollinfer.protocol import (
    BranchOutput,
    ControlAck,
    ControlCmd,
    FinishReason,
    GenerateReq,
    GenerateResp,
    HealthSnapshot,
    PauseCmd,
    PauseMode,
    ReplicaState,
    ResumeCmd,
    SamplingParams,
    TokenVersionSpan,
    UpdateWeightsCmd,
)


def test_tito_req_resp_roundtrip() -> None:
    req = GenerateReq(
        req_id="req-1",
        rollout_ids=["r-0", "r-1", "r-2", "r-3"],
        token_ids=[1, 2, 3, 4],
        n=4,
        parent_rollout_id="r-parent",
        group_id="g-1",
        rollout_start_ts=1234.5,
        sampling_params=SamplingParams(
            max_new_tokens=64,
            temperature=0.8,
            top_p=0.95,
            top_k=50,
            seeds=[10, 11, 12, 13],
        ),
        loop_budget=2,
        return_routing_trace=True,
        return_model_logprobs=True,
    )
    req.validate()

    encoded = msgspec.msgpack.encode(req)
    decoded = msgspec.msgpack.decode(encoded, type=GenerateReq)
    assert decoded == req

    resp = GenerateResp(
        req_id="req-1",
        group_id="g-1",
        shared_prefix_routing_trace=b"\x01\x02\x03\x04",
        branches=[
            BranchOutput(
                rollout_id="r-0",
                output_token_ids=[5, 6],
                sampling_logprobs=[0.0, -1.2],
                model_logprobs=[-0.4076, -1.1],
                token_versions=[TokenVersionSpan(start_offset=0, length=2, policy_version=3)],
                finish_reason=FinishReason.STOP,
                branch_routing_trace=b"\x05\x06",
            )
        ],
    )
    resp_dec = msgspec.msgpack.decode(msgspec.msgpack.encode(resp), type=GenerateResp)
    assert resp_dec == resp


def test_tito_req_validation_errors() -> None:
    bad_req = GenerateReq(
        req_id="bad",
        rollout_ids=["r-0"],
        token_ids=[1, 2],
        n=2,
    )
    with pytest.raises(ValueError, match="len\\(rollout_ids\\)"):
        bad_req.validate()

    bad_seeds = GenerateReq(
        req_id="bad-seeds",
        rollout_ids=["r-0", "r-1"],
        token_ids=[1, 2],
        n=2,
        sampling_params=SamplingParams(seeds=[1]),
    )
    with pytest.raises(ValueError, match="len\\(seeds\\)"):
        bad_seeds.validate()


def test_control_cmds_tagged_union_roundtrip() -> None:
    cmds: list[ControlCmd] = [
        PauseCmd(cmd_id="c1", mode=PauseMode.PREEMPT_RETURN),
        UpdateWeightsCmd(cmd_id="c2", target_policy_version=5, source_uri="ipc://w5"),
        ResumeCmd(cmd_id="c3", new_policy_version=5),
    ]
    for cmd in cmds:
        raw = msgspec.msgpack.encode(cmd)
        out = msgspec.msgpack.decode(raw, type=ControlCmd)
        assert out == cmd

    ack = ControlAck(
        cmd_id="c1",
        replica_id="rep-0",
        ok=True,
        state=ReplicaState.PAUSING,
        policy_version=4,
    )
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(ack), type=ControlAck) == ack

    snap = HealthSnapshot(
        replica_id="rep-0",
        state=ReplicaState.READY,
        policy_version=4,
        last_step_id=42,
        running_reqs=8,
        waiting_reqs=2,
        kv_usage_ratio=0.65,
        timestamp=999.0,
    )
    assert (
        msgspec.msgpack.decode(msgspec.msgpack.encode(snap), type=HealthSnapshot)
        == snap
    )
