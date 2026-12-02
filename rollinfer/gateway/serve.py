"""Standalone CLI launcher for RolloutEngineCore + RolloutGateway HTTP server."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from pathlib import Path
import tempfile
import threading

import torch
import uvicorn

from rollinfer.engine.core import EngineConfig, RolloutEngineCore
from rollinfer.gateway.controller import GatewayConfig
from rollinfer.gateway.router import ReplicaEndpoint
from rollinfer.gateway.server import RolloutGateway, create_fastapi_app
from rollinfer.models import load_model_from_pretrained
from rollinfer.runner.cuda_graph import CUDAGraphConfig


def _parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype '{name}', expected one of {sorted(mapping)}")
    return mapping[key]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch a standalone RollInfer EngineCore + RolloutGateway HTTP server."
    )
    parser.add_argument("--model-dir", type=str, required=True, help="Local HF model directory")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--replica-id", type=str, default="replica-0")
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--num-pages", type=int, default=256)
    parser.add_argument("--max-decode-batch-size", type=int, default=64)
    parser.add_argument("--ops-backend", type=str, default="triton", choices=("torch", "triton"))
    parser.add_argument(
        "--attention-backend", type=str, default="triton", choices=("torch", "triton")
    )
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--ipc-dir", type=str, default=None)
    parser.add_argument("--log-level", type=str, default="warning")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    device = torch.device(args.device)
    dtype = _parse_dtype(args.dtype)
    ops_backend = args.ops_backend if device.type == "cuda" else "torch"
    attn_backend = args.attention_backend if device.type == "cuda" else "torch"

    model = load_model_from_pretrained(
        args.model_dir,
        device=device,
        dtype=dtype,
        ops_backend=ops_backend,
        attention_backend=attn_backend,
    )
    cg_cfg = (
        CUDAGraphConfig(enabled=False)
        if args.disable_cuda_graph or device.type != "cuda"
        else CUDAGraphConfig(enabled=True, batch_buckets=(1, 2, 4, 8), max_pages_per_seq=64)
    )
    eng_cfg = EngineConfig(
        replica_id=args.replica_id,
        page_size=args.page_size,
        num_pages_per_pool=args.num_pages,
        max_decode_batch_size=args.max_decode_batch_size,
        ops_backend=ops_backend,  # type: ignore[arg-type]
        attention_backend=attn_backend,  # type: ignore[arg-type]
        cuda_graph=cg_cfg,
    )
    engine = RolloutEngineCore(model=model, config=eng_cfg, device=device, dtype=dtype)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="rollinfer_ipc_") if args.ipc_dir is None else None
    ipc_root = Path(args.ipc_dir) if args.ipc_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]
    ipc_root.mkdir(parents=True, exist_ok=True)
    data_addr = f"ipc://{ipc_root / f'{args.replica_id}_data.sock'}"
    ctrl_addr = f"ipc://{ipc_root / f'{args.replica_id}_ctrl.sock'}"

    stop_event = threading.Event()
    ready_event = threading.Event()
    worker = threading.Thread(
        target=engine.run_zmq_loop,
        args=(data_addr, ctrl_addr, stop_event, ready_event),
        daemon=True,
    )
    worker.start()
    if not ready_event.wait(timeout=30.0):
        raise RuntimeError("Timed out waiting for RolloutEngineCore ZMQ loop to bind")

    gateway = RolloutGateway(
        replicas=[
            ReplicaEndpoint(
                replica_id=args.replica_id,
                data_addr=data_addr,
                control_addr=ctrl_addr,
            )
        ],
        config=GatewayConfig(max_replica_branches=args.max_decode_batch_size),
    )

    @asynccontextmanager
    async def lifespan(_app):
        await gateway.start()
        try:
            yield
        finally:
            await gateway.close()
            stop_event.set()
            worker.join(timeout=5.0)
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    app = create_fastapi_app(gateway)
    app.router.lifespan_context = lifespan
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
