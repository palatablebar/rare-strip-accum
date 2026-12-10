"""Pure-stdlib ThreadingHTTPServer API for rare-earth extraction numeric alignment."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .extract_ckpt_store.contracts import OptimisticLockError
from .mixer_stage_intake.contracts import StageSample
from .pipeline import RareStripPipeline


class RareStripRouter:
    """Stateless HTTP request dispatcher bound to a RareStripPipeline instance."""

    ROUTES: tuple[dict[str, str], ...] = (
        {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule version check"},
        {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
        {
            "method": "POST",
            "path": "/api/v1/extract/stages",
            "summary": "Ingest, align, gate, and commit a stage sample batch",
        },
        {
            "method": "GET",
            "path": "/api/v1/extract/state",
            "summary": "Inspect live fixed-point state, emulsion gate, and O/A setpoints",
        },
        {
            "method": "GET",
            "path": "/api/v1/extract/audit",
            "summary": "Query idempotent stage commit history and rule versions",
        },
        {
            "method": "POST",
            "path": "/api/v1/extract/rollback",
            "summary": "Roll back active rule version or retract a committed batch",
        },
    )

    def __init__(self, pipeline: RareStripPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP call and return (status_code, json_dict)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                state = self._pipeline.get_state_summary()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "rare-strip-accum",
                    "rule_version": state["rule_version"],
                    "revision": state["revision"],
                }

            if upper_method == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(self.ROUTES)}

            if upper_method == "GET" and path == "/api/v1/extract/state":
                return HTTPStatus.OK, self._pipeline.get_state_summary()

            if upper_method == "GET" and path == "/api/v1/extract/audit":
                limit_raw = query.get("limit", ["50"])[0]
                limit = max(1, min(200, int(limit_raw)))
                return HTTPStatus.OK, self._pipeline.get_audit_log(limit=limit)

            if upper_method == "POST" and path == "/api/v1/extract/stages":
                payload = self._parse_json_object(body)
                return self._handle_submit_stages(payload)

            if upper_method == "POST" and path == "/api/v1/extract/rollback":
                payload = self._parse_json_object(body)
                return self._handle_rollback(payload)

            return HTTPStatus.NOT_FOUND, {
                "error": "not_found",
                "message": f"Route not found: {upper_method} {path}",
            }
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)}
        except LookupError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "not_found", "message": str(exc)}
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "message": str(exc)}

    def _handle_submit_stages(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            raise ValueError("batch_key is required")
        raw_samples = payload.get("samples")
        if not isinstance(raw_samples, list):
            raise ValueError("samples must be a JSON list")
        samples = [StageSample.from_dict(item) for item in raw_samples]
        watermark = payload.get("watermark_ms")
        watermark_ms = int(watermark) if watermark is not None else None
        force_flush = bool(payload.get("force_flush", False))

        # Optional segment-level concurrent shard reduction. When shard_count > 1 the
        # samples are treated as one segment: shards are reduced (optionally in a thread
        # pool), merged by exact integer addition, gated once, and stepped once, giving
        # the same setpoints as a single whole-batch submission.
        shard_count = int(payload.get("shard_count", 1) or 1)
        concurrent_shards = bool(payload.get("concurrent_shards", False))
        if shard_count > 1:
            # A segment submission is one canonical correction window: merge the shards
            # and flush a single deterministic step.
            result = self._pipeline.submit_segment(
                batch_key,
                samples,
                watermark_ms=watermark_ms,
                shard_count=shard_count,
                concurrent=concurrent_shards,
                force_flush=True,
            )
            return HTTPStatus.OK, result

        result = self._pipeline.submit_stage_batch(
            batch_key=batch_key,
            samples=samples,
            watermark_ms=watermark_ms,
            force_flush=force_flush,
        )
        return HTTPStatus.OK, result

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action", "version_rollback")).strip().lower()
        if action == "retract":
            batch_key = str(payload.get("batch_key", "")).strip()
            if not batch_key:
                raise ValueError("batch_key is required when action='retract'")
            return HTTPStatus.OK, self._pipeline.retract_stage_batch(batch_key)

        target_version = str(payload.get("target_version", "")).strip()
        if not target_version:
            raise ValueError("target_version is required for version rollback")
        return HTTPStatus.OK, self._pipeline.rollback_version(target_version)

    def _parse_json_object(self, body: bytes | None) -> dict[str, Any]:
        if not body:
            raise ValueError("JSON request body is required")
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON body must be an object")
        return decoded


def create_http_server(
    pipeline: RareStripPipeline,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Build a ThreadingHTTPServer bound to the given RareStripPipeline."""
    router = RareStripRouter(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, payload = router.dispatch("GET", self.path, None)
            self._send_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch("POST", self.path, raw_body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return ThreadingHTTPServer((host, port), _Handler)
