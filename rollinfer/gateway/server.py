"""External interfaces for RolloutGateway: in-process Python async API and FastAPI HTTP."""

from __future__ import annotations

import msgspec
from fastapi import FastAPI, Request, Response

from rollinfer.gateway.controller import (
    GatewayConfig,
    ReplicaController,
    SleepWakeReport,
    WeightSyncReport,
)
from rollinfer.gateway.queue import QueueFullError
from rollinfer.gateway.router import ReplicaEndpoint
from rollinfer.protocol.control import PauseMode
from rollinfer.protocol.tito import GenerateReq, GenerateResp


class SyncWeightsHttpReq(msgspec.Struct, kw_only=True):
    target_policy_version: int
    source_uri: str
    pause_mode: PauseMode = PauseMode.PREEMPT_RETURN
    preempt_waiting: bool = True
    resume: bool = True


class SleepHttpReq(msgspec.Struct, kw_only=True):
    tags: list[str]
    pause_mode: PauseMode = PauseMode.PREEMPT_RETURN
    preempt_waiting: bool = True


class WakeHttpReq(msgspec.Struct, kw_only=True):
    tags: list[str]
    resume: bool = True


class RolloutGateway:
    """High-level CPU Gateway facade supporting both in-process Python calls and HTTP serving."""

    def __init__(
        self,
        replicas: list[ReplicaEndpoint],
        config: GatewayConfig | None = None,
    ) -> None:
        self.controller = ReplicaController(replicas=replicas, config=config)

    @property
    def policy_version(self) -> int:
        return self.controller.policy_version

    @property
    def staged_policy_version(self) -> int | None:
        return self.controller.staged_policy_version

    @property
    def dispatch_locked(self) -> bool:
        return self.controller.dispatch_locked

    async def start(self) -> None:
        await self.controller.start()

    async def close(self) -> None:
        await self.controller.close()

    async def generate(
        self, req: GenerateReq, queue_timeout_sec: float | None = None
    ) -> GenerateResp:
        return await self.controller.generate(req, queue_timeout_sec=queue_timeout_sec)

    async def sync_weights(
        self,
        target_version: int,
        source_uri: str,
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
        resume: bool = True,
    ) -> WeightSyncReport:
        return await self.controller.sync_weights(
            target_version=target_version,
            source_uri=source_uri,
            pause_mode=pause_mode,
            preempt_waiting=preempt_waiting,
            resume=resume,
        )

    async def sleep(
        self,
        tags: list[str],
        pause_mode: PauseMode = PauseMode.PREEMPT_RETURN,
        preempt_waiting: bool = True,
    ) -> SleepWakeReport:
        return await self.controller.sleep(
            tags=tags,
            pause_mode=pause_mode,
            preempt_waiting=preempt_waiting,
        )

    async def wake(
        self,
        tags: list[str],
        resume: bool = True,
    ) -> SleepWakeReport:
        return await self.controller.wake(tags=tags, resume=resume)

    async def run_health_check_once(self, now: float | None = None) -> None:
        await self.controller.run_health_check_once(now=now)

    def get_health(self) -> dict[str, object]:
        return self.controller.get_health_summary()


def create_fastapi_app(gateway: RolloutGateway) -> FastAPI:
    """Create FastAPI async HTTP server exposing TITO generate, control plane, and health."""
    app = FastAPI(title="RollInfer RolloutGateway", version="0.1.0")

    @app.post("/v1/generate")
    async def handle_generate(request: Request) -> Response:
        body = await request.body()
        try:
            req = msgspec.json.decode(body, type=GenerateReq)
            resp = await gateway.generate(req)
        except (msgspec.ValidationError, ValueError) as exc:
            return Response(
                content=msgspec.json.encode({"error": str(exc)}),
                status_code=400,
                media_type="application/json",
            )
        except QueueFullError as exc:
            return Response(
                content=msgspec.json.encode({"error": str(exc)}),
                status_code=429,
                media_type="application/json",
            )
        except TimeoutError as exc:
            return Response(
                content=msgspec.json.encode({"error": str(exc)}),
                status_code=504,
                media_type="application/json",
            )
        return Response(
            content=msgspec.json.encode(resp),
            status_code=200,
            media_type="application/json",
        )

    @app.post("/v1/control/update_weights")
    async def handle_update_weights(request: Request) -> Response:
        body = await request.body()
        try:
            payload = msgspec.json.decode(body, type=SyncWeightsHttpReq)
        except msgspec.ValidationError as exc:
            return Response(
                content=msgspec.json.encode({"error": str(exc)}),
                status_code=400,
                media_type="application/json",
            )
        report = await gateway.sync_weights(
            target_version=payload.target_policy_version,
            source_uri=payload.source_uri,
            pause_mode=payload.pause_mode,
            preempt_waiting=payload.preempt_waiting,
            resume=payload.resume,
        )
        if report.ok:
            status = 200
        elif (
            report.error_msg is not None
            and not report.failed_replicas
            and "strictly greater" in report.error_msg
        ):
            status = 409
        else:
            status = 503
        return Response(
            content=msgspec.json.encode(report),
            status_code=status,
            media_type="application/json",
        )

    @app.post("/v1/control/sleep")
    async def handle_sleep(request: Request) -> Response:
        body = await request.body()
        try:
            payload = msgspec.json.decode(body, type=SleepHttpReq)
        except msgspec.ValidationError as exc:
            return Response(
                content=msgspec.json.encode({"error": str(exc)}),
                status_code=400,
                media_type="application/json",
            )
        report = await gateway.sleep(
            tags=payload.tags,
            pause_mode=payload.pause_mode,
            preempt_waiting=payload.preempt_waiting,
        )
        if report.ok:
            status = 200
        elif report.error_msg is not None and "Invalid sleep tags" in report.error_msg:
            status = 400
        else:
            status = 503
        return Response(
            content=msgspec.json.encode(report),
            status_code=status,
            media_type="application/json",
        )

    @app.post("/v1/control/wake")
    async def handle_wake(request: Request) -> Response:
        body = await request.body()
        try:
            payload = msgspec.json.decode(body, type=WakeHttpReq)
        except msgspec.ValidationError as exc:
            return Response(
                content=msgspec.json.encode({"error": str(exc)}),
                status_code=400,
                media_type="application/json",
            )
        report = await gateway.wake(tags=payload.tags, resume=payload.resume)
        if report.ok:
            status = 200
        elif report.error_msg is not None and "Invalid wake tags" in report.error_msg:
            status = 400
        else:
            status = 503
        return Response(
            content=msgspec.json.encode(report),
            status_code=status,
            media_type="application/json",
        )

    @app.get("/v1/health")
    async def handle_health() -> dict[str, object]:
        return gateway.get_health()

    return app
