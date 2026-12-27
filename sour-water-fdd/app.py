"""Read-only batch scoring API and diagnostic review dashboard."""
from __future__ import annotations

import base64
import binascii
import hmac
import json
import os
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cli import read
from data import InputError, MAX_BYTES, read_csv
from model import Artifact, digest, score

ROOT = Path(__file__).resolve().parent
LOCAL_HOSTS = {"127.0.0.1", "localhost", "testserver", "[::1]"}


def create_app(*, model_path=None, password=None, allowed_hosts=None):
    configured = model_path or os.environ.get("SWS_MODEL_PATH")
    path = Path(configured) if configured else ROOT / "artifacts/model.json"
    password = os.environ.get("SWS_HTTP_PASSWORD", "") if password is None else password
    allowed_hosts = allowed_hosts or os.environ.get("SWS_ALLOWED_HOSTS", "localhost,127.0.0.1,[::1]").split(",")
    allowed_hosts = [host.strip() for host in allowed_hosts]
    if any(not host or "*" in host for host in allowed_hosts):
        raise RuntimeError("Use explicit host names")
    if set(allowed_hosts) - LOCAL_HOSTS and len(password) < 16:
        raise RuntimeError("Nonlocal hosts require SWS_HTTP_PASSWORD of at least 16 characters")
    limit = BoundedSemaphore(2)

    @asynccontextmanager
    async def lifespan(application):
        payload = read(path)
        application.state.artifact = Artifact.model_validate_json(payload)
        application.state.version = digest(payload)
        application.state.bundled_demo = (not configured and application.state.artifact.source == "synthetic")
        yield

    application = FastAPI(title="Sour Water Fault Diagnostics", version="1.0.0", lifespan=lifespan,
                          docs_url=None, redoc_url=None)
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    @application.middleware("http")
    async def access(request, call_next):
        if password and request.url.path != "/healthz":
            credentials = request.headers.get("authorization", "")
            method, _, value = credentials.partition(" ")
            try:
                token = base64.b64decode(value, validate=True) if method.lower() == "basic" else b""
            except (ValueError, binascii.Error):
                token = b""
            if not hmac.compare_digest(token, b"review:" + password.encode()):
                return JSONResponse({"detail": "Authentication required"}, status_code=401,
                                    headers={"WWW-Authenticate": 'Basic realm="Sour water diagnostics", charset="UTF-8"',
                                             "Cache-Control": "no-store"})
        response = await call_next(request)
        response.headers.update({
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        })
        return response

    @application.get("/healthz")
    def health():
        return {"status": "ready"}

    @application.get("/api/v1/model")
    def model():
        artifact = application.state.artifact
        return {
            "source": artifact.source, "version": application.state.version,
            "profile": artifact.profile.model_dump(), "bundled_demo": application.state.bundled_demo,
            "operationally_validated": False, "notes": artifact.notes,
            "groups": [
                {"unit": base.unit, "mode": base.mode, "training_windows": base.train_windows,
                 "calibration_windows": base.calibration_windows, "fault_labels": [s.label for s in base.signatures]}
                for base in artifact.baselines
            ],
        }

    def replay(payload):
        artifact = application.state.artifact
        rows = read_csv(payload, artifact.profile)
        results = list(score(rows, artifact))
        return {
            "model_source": artifact.source, "model_version": application.state.version,
            "counts": dict(Counter(row["status"] for row in results)), "rows": results,
        }

    @application.get("/api/v1/demo")
    def demo():
        if not application.state.bundled_demo:
            raise HTTPException(404, "Bundled demo unavailable for this model")
        if not limit.acquire(blocking=False):
            raise HTTPException(429, "Replay slots are busy")
        try:
            return replay(read(ROOT / "artifacts/demo.csv"))
        finally:
            limit.release()

    @application.get("/api/v1/demo/evaluation")
    def demo_evaluation():
        if not application.state.bundled_demo:
            raise HTTPException(404, "Bundled demo unavailable for this model")
        return json.loads(read(ROOT / "artifacts/evaluation.json"))

    @application.post(
        "/api/v1/replay",
        openapi_extra={"requestBody": {"required": True, "content": {
            "text/csv": {"schema": {"type": "string", "format": "binary"}}
        }}},
    )
    async def upload(request: Request, synthetic_replay: bool = False):
        if application.state.artifact.source == "synthetic" and not synthetic_replay:
            raise HTTPException(409, "Load a site candidate model or explicitly opt into synthetic replay")
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "text/csv":
            raise HTTPException(415, "Use Content-Type: text/csv")
        if not limit.acquire(blocking=False):
            raise HTTPException(429, "Replay slots are busy")
        try:
            buffer = bytearray()
            async for chunk in request.stream():
                if len(buffer) + len(chunk) > MAX_BYTES:
                    raise HTTPException(413, "Upload exceeds 16 MiB")
                buffer.extend(chunk)
            try:
                return await run_in_threadpool(replay, bytes(buffer))
            except InputError as error:
                raise HTTPException(422, str(error)) from error
        finally:
            limit.release()

    @application.get("/")
    def home():
        return FileResponse(ROOT / "static/index.html")

    application.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    return application


app = create_app()
