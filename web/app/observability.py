"""
ASGI observability middleware: trace-id propagation, request timing, and
Prometheus metrics.

Implemented as pure ASGI (not BaseHTTPMiddleware) so streaming SSE responses
are passed through without buffering.
"""
import logging
import time
import uuid

from starlette.datastructures import Headers

from app.logging import set_trace_id
from app.observability.metrics import (
    dec_in_flight,
    inc_in_flight,
    record_http_request,
)

logger = logging.getLogger("web.access")


class ObservabilityMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        trace_id = headers.get("x-trace-id") or uuid.uuid4().hex
        set_trace_id(trace_id)
        inc_in_flight()
        started = time.perf_counter()
        status = {"code": 500}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                raw_headers = list(message.get("headers") or [])
                raw_headers.append((b"x-trace-id", trace_id.encode()))
                message["headers"] = raw_headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            route = scope.get("route")
            path = getattr(route, "path", None) or scope.get("path", "")
            method = scope.get("method", "GET")
            record_http_request(method, path, status["code"], duration_ms)
            dec_in_flight()
            logger.info(
                "http_request",
                extra={
                    "http_method": method,
                    "http_path": path,
                    "http_status": status["code"],
                    "duration_ms": round(duration_ms, 2),
                    "trace_id": trace_id,
                },
            )
            set_trace_id(None)
