"""Structured JSON telemetry logging and in-memory usage/credit metering.

Security rule: callers of `emit_event` pass only non-sensitive fields.
Never log Authorization headers, API keys, passwords, emails, addresses,
coordinates, raw user messages, raw tool arguments, or raw tool outputs.
"""

from __future__ import annotations

import json
import logging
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
    """Emit a single-line structured JSON log record ."""
    payload = {"event": event, **fields}
    logger.info(json.dumps(payload, separators=(",", ":"), sort_keys=True))


def _round_cost(cost_usd: float | None) -> float | None:
    return round(cost_usd, 8) if cost_usd is not None else None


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
class _LLMStats:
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

    def add(self, other: _LLMStats) -> None:
        self.calls += other.calls
        self.errors += other.errors
        self.fallbacks += other.fallbacks
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cached_tokens += other.cached_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.estimated_cost_usd += other.estimated_cost_usd
        if other.actual_cost_usd is not None:
            self.actual_cost_usd = (self.actual_cost_usd or 0.0) + other.actual_cost_usd
        self.total_latency_ms += other.total_latency_ms

    def usage_dict(self) -> dict[str, Any]:
        return {
            "fallbacks": self.fallbacks,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 8),
            "actual_cost_usd": _round_cost(self.actual_cost_usd),
        }

    def to_dict(self) -> dict[str, Any]:
        avg_ms = round(self.total_latency_ms / self.calls, 1) if self.calls else 0.0
        return {
            "calls": self.calls,
            "errors": self.errors,
            **self.usage_dict(),
            "avg_latency_ms": avg_ms,
        }


@dataclass
class _UserUsage:
    llm: _LLMStats = field(default_factory=_LLMStats)
    by_model: dict[str, _LLMStats] = field(default_factory=lambda: defaultdict(_LLMStats))
    by_tool: dict[str, _ToolStats] = field(default_factory=lambda: defaultdict(_ToolStats))
    guardrails: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_calls": self.llm.calls,
            "llm_errors": self.llm.errors,
            **self.llm.usage_dict(),
            "by_model": {k: v.to_dict() for k, v in sorted(self.by_model.items())},
            "by_tool": {k: v.to_dict() for k, v in sorted(self.by_tool.items())},
            "guardrails": dict(sorted(self.guardrails.items())),
        }


class UsageMeter:
    """In-memory per-user meter for LLM, MCP tool, and guardrail usage.

    Only touched from the event loop and never awaits mid-update, so it needs no lock.
    """

    def __init__(self) -> None:
        self._by_user: dict[UUID, _UserUsage] = defaultdict(_UserUsage)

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
        user_id: UUID | None = None,
    ) -> None:
        rounded_ms = round(latency_ms, 1)
        if user_id is not None:
            call = _LLMStats(
                calls=1,
                errors=int(outcome != "ok"),
                fallbacks=int(fallback_used),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached_tokens,
                reasoning_tokens=reasoning_tokens,
                estimated_cost_usd=estimated_cost_usd,
                actual_cost_usd=actual_cost_usd,
                total_latency_ms=rounded_ms,
            )
            usage = self._by_user[user_id]
            usage.llm.add(call)
            usage.by_model[model].add(call)
        emit_event(
            "llm_call",
            provider=provider,
            model=model,
            model_alias=model_alias,
            outcome=outcome,
            error_type=error_type,
            latency_ms=rounded_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
            estimated_cost_usd=round(estimated_cost_usd, 8),
            actual_cost_usd=_round_cost(actual_cost_usd),
            fallback_used=fallback_used,
        )

    def record_mcp_tool(
        self,
        *,
        tool: str,
        latency_ms: float,
        user_id: UUID,
        error_code: str | None = None,
    ) -> None:
        """Record one tool call; a missing error_code means it succeeded."""
        rounded_ms = round(latency_ms, 1)
        usage = self._by_user[user_id]
        stats = usage.by_tool[tool]
        stats.calls += 1
        stats.total_latency_ms += rounded_ms
        if error_code is not None:
            stats.errors += 1
            stats.error_codes[error_code] += 1
            if error_code in _GUARDRAIL_ERROR_CODES:
                usage.guardrails[f"mcp_service:{error_code}"] += 1
        emit_event(
            "mcp_tool_call",
            tool=tool,
            ok=error_code is None,
            error_code=error_code,
            latency_ms=rounded_ms,
        )

    def record_guardrail(self, *, layer: str, code: str, turn_id: int, user_id: UUID) -> None:
        self._by_user[user_id].guardrails[f"{layer}:{code}"] += 1
        emit_event("guardrail_block", layer=layer, code=code, turn_id=turn_id)

    def user_snapshot(self, user_id: UUID) -> dict[str, Any]:
        return self._by_user.get(user_id, _UserUsage()).to_dict()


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

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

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
            emit_event(
                "http_request",
                method=method,
                route=_resolve_route_label(scope),
                status_code=status_code,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                is_stream=is_stream,
            )
