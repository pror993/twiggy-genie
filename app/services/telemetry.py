"""Structured JSON telemetry logging and in-memory usage/credit metering.

Security rule: every event uses an explicit allowlist of non-sensitive fields.
Never log Authorization headers, API keys, passwords, emails, addresses,
coordinates, raw user messages, raw tool arguments, or raw tool outputs.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("twiggy.telemetry")

_GUARDRAIL_ERROR_CODES = frozenset(
    {
        "ALLERGEN_VIOLATION",
        "DIET_VIOLATION",
        "RESTAURANT_CLOSED",
        "ADDRESS_REQUIRED",
        "CART_CHANGED_AFTER_PREVIEW",
        "CONFIRMATION_ADDRESS_CHANGED",
        "CONFIRMATION_EXPIRED",
        "CONFIRMATION_ALREADY_USED",
        "CONFIRMATION_NOT_FOUND",
        "HIGH_VALUE_CONFIRMATION_REQUIRED",
        "ORDER_NOT_CANCELLABLE",
    }
)


def emit_event(event: str, **fields: Any) -> None:
    """Emit a single-line structured JSON log record for an allowlisted event."""
    payload = {"event": event, **fields}
    logger.info(json.dumps(payload, separators=(",", ":"), sort_keys=True))


@dataclass
class _ToolStats:
    calls: int = 0
    errors: int = 0
    total_latency_ms: float = 0.0
    error_codes: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def to_dict(self) -> dict[str, Any]:
        avg_ms = round(self.total_latency_ms / self.calls, 1) if self.calls else 0.0
        return {
            "calls": self.calls,
            "errors": self.errors,
            "avg_latency_ms": avg_ms,
            "error_codes": dict(self.error_codes),
        }


@dataclass
class _ModelStats:
    calls: int = 0
    errors: int = 0
    fallbacks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0
    actual_cost_usd: float | None = None
    total_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        avg_ms = round(self.total_latency_ms / self.calls, 1) if self.calls else 0.0
        return {
            "calls": self.calls,
            "errors": self.errors,
            "fallbacks": self.fallbacks,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 8),
            "actual_cost_usd": (
                round(self.actual_cost_usd, 8) if self.actual_cost_usd is not None else None
            ),
            "avg_latency_ms": avg_ms,
        }


@dataclass
class _ScopeBucket:
    llm_calls: int = 0
    llm_errors: int = 0
    fallbacks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0
    actual_cost_usd: float | None = None
    by_model: dict[str, _ModelStats] = field(default_factory=lambda: defaultdict(_ModelStats))
    by_tool: dict[str, _ToolStats] = field(default_factory=lambda: defaultdict(_ToolStats))
    guardrails: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_calls": self.llm_calls,
            "llm_errors": self.llm_errors,
            "fallbacks": self.fallbacks,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 8),
            "actual_cost_usd": (
                round(self.actual_cost_usd, 8) if self.actual_cost_usd is not None else None
            ),
            "by_model": {k: v.to_dict() for k, v in sorted(self.by_model.items())},
            "by_tool": {k: v.to_dict() for k, v in sorted(self.by_tool.items())},
            "guardrails": dict(sorted(self.guardrails.items())),
        }


class UsageMeter:
    """Thread-safe in-memory meter for HTTP, LLM, MCP tool, and guardrail telemetry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_total = 0
        self._http_by_status: dict[str, int] = defaultdict(int)
        self._http_by_route: dict[str, int] = defaultdict(int)
        self._http_latency_ms = 0.0
        self._global = _ScopeBucket()
        self._by_user: dict[str, _ScopeBucket] = defaultdict(_ScopeBucket)

    def record_http(
        self,
        *,
        method: str,
        route: str,
        status_code: int,
        latency_ms: float,
        is_stream: bool = False,
    ) -> None:
        rounded_ms = round(latency_ms, 1)
        with self._lock:
            self._http_total += 1
            self._http_by_status[str(status_code)] += 1
            self._http_by_route[f"{method} {route}"] += 1
            self._http_latency_ms += rounded_ms
        emit_event(
            "http_request",
            method=method,
            route=route,
            status_code=status_code,
            latency_ms=rounded_ms,
            is_stream=is_stream,
        )

    def record_llm_call(
        self,
        *,
        provider: str,
        model: str,
        model_alias: str,
        latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
        estimated_cost_usd: float,
        actual_cost_usd: float | None = None,
        fallback_used: bool = False,
        outcome: str = "ok",
        error_type: str | None = None,
        user_id: UUID | str | None = None,
    ) -> None:
        rounded_ms = round(latency_ms, 1)
        model_key = model or model_alias or "unknown"
        is_error = outcome != "ok"

        def _apply(bucket: _ScopeBucket) -> None:
            bucket.llm_calls += 1
            if is_error:
                bucket.llm_errors += 1
            if fallback_used:
                bucket.fallbacks += 1
            bucket.input_tokens += input_tokens
            bucket.output_tokens += output_tokens
            bucket.cached_tokens += cached_tokens
            bucket.reasoning_tokens += reasoning_tokens
            bucket.estimated_cost_usd += estimated_cost_usd
            if actual_cost_usd is not None:
                bucket.actual_cost_usd = (bucket.actual_cost_usd or 0.0) + actual_cost_usd

            ms = bucket.by_model[model_key]
            ms.calls += 1
            if is_error:
                ms.errors += 1
            if fallback_used:
                ms.fallbacks += 1
            ms.input_tokens += input_tokens
            ms.output_tokens += output_tokens
            ms.cached_tokens += cached_tokens
            ms.reasoning_tokens += reasoning_tokens
            ms.estimated_cost_usd += estimated_cost_usd
            if actual_cost_usd is not None:
                ms.actual_cost_usd = (ms.actual_cost_usd or 0.0) + actual_cost_usd
            ms.total_latency_ms += rounded_ms

        with self._lock:
            _apply(self._global)
            if user_id is not None:
                _apply(self._by_user[str(user_id)])

        emit_event(
            "llm_call",
            provider=provider,
            model=model_key,
            model_alias=model_alias,
            outcome=outcome,
            error_type=error_type,
            latency_ms=rounded_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
            estimated_cost_usd=round(estimated_cost_usd, 8),
            actual_cost_usd=round(actual_cost_usd, 8) if actual_cost_usd is not None else None,
            fallback_used=fallback_used,
        )

    def record_mcp_tool(
        self,
        *,
        tool: str,
        ok: bool,
        latency_ms: float,
        error_code: str | None = None,
        user_id: UUID | str | None = None,
    ) -> None:
        rounded_ms = round(latency_ms, 1)

        def _apply(bucket: _ScopeBucket) -> None:
            ts = bucket.by_tool[tool]
            ts.calls += 1
            ts.total_latency_ms += rounded_ms
            if not ok:
                ts.errors += 1
                code = error_code or "ERROR"
                ts.error_codes[code] += 1
                if code in _GUARDRAIL_ERROR_CODES:
                    bucket.guardrails[f"mcp_service:{code}"] += 1

        with self._lock:
            _apply(self._global)
            if user_id is not None:
                _apply(self._by_user[str(user_id)])

        emit_event(
            "mcp_tool_call",
            tool=tool,
            ok=ok,
            error_code=error_code,
            latency_ms=rounded_ms,
        )

    def record_guardrail(
        self,
        *,
        layer: str,
        code: str,
        turn_id: int | None = None,
        user_id: UUID | str | None = None,
    ) -> None:
        key = f"{layer}:{code}"
        with self._lock:
            self._global.guardrails[key] += 1
            if user_id is not None:
                self._by_user[str(user_id)].guardrails[key] += 1
        emit_event("guardrail_block", layer=layer, code=code, turn_id=turn_id)

    def user_snapshot(self, user_id: UUID | str) -> dict[str, Any]:
        with self._lock:
            bucket = self._by_user.get(str(user_id))
            if bucket is None:
                return _ScopeBucket().to_dict()
            return bucket.to_dict()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_http = (
                round(self._http_latency_ms / self._http_total, 1) if self._http_total else 0.0
            )
            return {
                "http": {
                    "total": self._http_total,
                    "avg_latency_ms": avg_http,
                    "by_status": dict(sorted(self._http_by_status.items())),
                    "by_route": dict(sorted(self._http_by_route.items())),
                },
                "totals": self._global.to_dict(),
                "users_seen": len(self._by_user),
            }


def _resolve_route_label(scope: Scope) -> str:
    route = scope.get("route")
    route_path = getattr(route, "path", None)
    if isinstance(route_path, str) and route_path:
        return route_path
    path = scope.get("path", "")
    if path == "/mcp" or path.startswith("/mcp/"):
        return "/mcp"
    return "/unmatched"


class RequestTelemetryMiddleware:
    """Pure ASGI HTTP request telemetry middleware safe for SSE/Streamable HTTP."""

    def __init__(self, app: ASGIApp, *, meter: UsageMeter) -> None:
        self._app = app
        self._meter = meter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        t0 = time.perf_counter()
        status_code = 500
        is_stream = False

        async def _send_wrapper(message: Message) -> None:
            nonlocal status_code, is_stream
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 500))
                for raw_name, raw_val in message.get("headers", ()):
                    if raw_name.lower() == b"content-type":
                        is_stream = b"text/event-stream" in raw_val.lower()
                        break
            await send(message)

        try:
            await self._app(scope, receive, _send_wrapper)
        finally:
            self._meter.record_http(
                method=method,
                route=_resolve_route_label(scope),
                status_code=status_code,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                is_stream=is_stream,
            )
