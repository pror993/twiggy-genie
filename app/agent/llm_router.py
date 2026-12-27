"""Adaptive multi-provider LLM router with EWMA latency tracking and circuit breaker."""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from app.agent.llm_specs import ModelSpec, create_chat_model, estimate_cost_usd

logger = logging.getLogger(__name__)

RoutingMode = Literal["priority", "fastest"]

_RETRYABLE_TYPE_NAMES = (
    "ratelimit",
    "timeout",
    "connection",
    "serviceunavailable",
    "overloaded",
    "internalservererror",
    "badgateway",
)
_RETRYABLE_MESSAGES = (
    "rate limit",
    "too many requests",
    "resource exhausted",
    "timed out",
    "timeout",
    "overloaded",
    "service unavailable",
    "bad gateway",
)


@dataclass
class ProviderHealth:
    ewma_latency_ms: float | None = None
    cooldown_until: float = 0.0


@dataclass
class LLMCallTelemetry:
    name: str = ""
    provider: str = ""
    model: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0
    actual_cost_usd: float | None = None
    fallback_used: bool = False
    outcome: Literal["ok", "error"] = "ok"
    error_type: str | None = None


class NoAvailableModelError(RuntimeError):
    """Raised when no LLM provider is configured or all healthy candidates fail."""


class InvalidModelOverrideError(ValueError):
    """Raised when a caller requests a model_override outside the server allowlist."""


def extract_text(content: Any) -> str:
    """Extract plain text from string or Gemini-style list[dict] content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type", "text") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _is_retryable_provider_error(exc: Exception) -> bool:
    """Classify 408/429/5xx, timeout, and transient connection errors for fallback/cooldown."""
    response_status = getattr(getattr(exc, "response", None), "status_code", None)
    for code in (getattr(exc, "status_code", None), response_status):
        if isinstance(code, int) and (code in (408, 429) or 500 <= code < 600):
            return True
    type_name = type(exc).__name__.lower()
    message = str(exc).lower()
    return any(k in type_name for k in _RETRYABLE_TYPE_NAMES) or any(
        k in message for k in _RETRYABLE_MESSAGES
    )


def _extract_served_model(chunk: AIMessageChunk) -> str | None:
    """Read the served model ID from an individual chunk's response_metadata."""
    raw = chunk.response_metadata.get("model_name") or chunk.response_metadata.get("model")
    return raw.strip() or None if isinstance(raw, str) else None


def _is_served_fallback(configured_model: str, served_model: str | None) -> bool:
    if not served_model or served_model == configured_model:
        return False
    return not served_model.startswith((f"{configured_model}-", f"{configured_model}:"))


def _session_kwargs(spec: ModelSpec, session_id: str | None) -> dict[str, Any]:
    """Return OpenRouter's sticky-session option, merged into a copy of the spec's extra_body.

    langchain-openai merges call kwargs shallowly, so passing session_id alone would drop
    the configured models/provider/reasoning options.
    """
    if spec.provider != "openrouter" or not session_id:
        return {}
    return {"extra_body": {**(spec.extra_body or {}), "session_id": session_id[:256]}}


@dataclass
class _StreamUsage:
    """Usage folded over one stream; chunks report cumulative counts, so the maximum wins."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    actual_cost_usd: float | None = None
    served_model: str | None = None

    def add(self, chunk: AIMessageChunk) -> None:
        # Read the model per chunk: AIMessageChunk.__add__ concatenates model names.
        self.served_model = _extract_served_model(chunk) or self.served_model
        usage = chunk.usage_metadata or {}
        # Providers that skip usage_metadata report OpenAI-style counts in response_metadata.
        raw = chunk.response_metadata.get("token_usage") or {}
        self.input_tokens = max(
            self.input_tokens, usage.get("input_tokens") or raw.get("prompt_tokens") or 0
        )
        self.output_tokens = max(
            self.output_tokens, usage.get("output_tokens") or raw.get("completion_tokens") or 0
        )
        self.cached_tokens = max(
            self.cached_tokens, (usage.get("input_token_details") or {}).get("cache_read") or 0
        )
        self.reasoning_tokens = max(
            self.reasoning_tokens, (usage.get("output_token_details") or {}).get("reasoning") or 0
        )
        if raw.get("cost") is not None:
            self.actual_cost_usd = float(raw["cost"])


class LLMRouter:
    """Adaptive router supporting `priority` and `fastest` modes with cooldown fallback."""

    def __init__(
        self,
        specs: Sequence[ModelSpec],
        *,
        mode: RoutingMode = "priority",
        cooldown_seconds: float = 60.0,
        timeout_seconds: float = 25.0,
        ewma_alpha: float = 0.3,
        clock: Callable[[], float] = time.monotonic,
        model_factory: Callable[[ModelSpec, float], BaseChatModel] | None = None,
        on_call: Callable[[LLMCallTelemetry, UUID | None], None] | None = None,
    ) -> None:
        seen_names: set[str] = set()
        for spec in specs:
            if spec.name in seen_names:
                raise ValueError(f"Duplicate model name: {spec.name!r}")
            seen_names.add(spec.name)

        self._specs = list(specs)
        self._by_name = {s.name: s for s in self._specs}
        self._mode = mode
        self._cooldown_seconds = cooldown_seconds
        self._timeout_seconds = timeout_seconds
        self._ewma_alpha = ewma_alpha
        self._clock = clock
        self._model_factory = model_factory or create_chat_model
        self._on_call = on_call
        self._model_cache: dict[str, BaseChatModel] = {}
        self._health: dict[str, ProviderHealth] = {s.name: ProviderHealth() for s in self._specs}

    @property
    def configured_models(self) -> list[str]:
        return [s.name for s in self._specs]

    def preview_next_model(self, model_override: str | None = None) -> str:
        """Return the name of the first candidate model that would be tried right now."""
        if not self._specs:
            return ""
        return self._ordered_candidates(model_override=model_override)[0].name

    def _ordered_candidates(self, model_override: str | None = None) -> list[ModelSpec]:
        if not self._specs:
            raise NoAvailableModelError(
                "No LLM provider configured. Set LLM_MODELS_JSON or a provider API key in .env."
            )
        if model_override is not None:
            selected = self._by_name.get(model_override)
            if selected is None:
                allowed = ", ".join(self._by_name.keys())
                raise InvalidModelOverrideError(
                    f"Unknown model_override {model_override!r}. Configured: {allowed}."
                )
            return [selected]

        now = self._clock()
        healthy = [s for s in self._specs if self._health[s.name].cooldown_until <= now]
        if not healthy:
            # If every provider is cooling down, probe the one expiring soonest first.
            return sorted(self._specs, key=lambda s: self._health[s.name].cooldown_until)

        if self._mode == "priority":
            return healthy

        # Fastest mode: sort by lowest EWMA latency; unmeasured healthy providers get 0.0 so
        # each provider is probed once before traffic locks onto one.
        return sorted(
            healthy,
            key=lambda s: self._health[s.name].ewma_latency_ms or 0.0,
        )

    def _record_success(self, name: str, latency_ms: float) -> None:
        health = self._health[name]
        if health.ewma_latency_ms is None:
            health.ewma_latency_ms = latency_ms
        else:
            health.ewma_latency_ms = (
                self._ewma_alpha * latency_ms + (1.0 - self._ewma_alpha) * health.ewma_latency_ms
            )
        health.cooldown_until = 0.0

    def _record_failure(self, name: str) -> None:
        self._health[name].cooldown_until = self._clock() + self._cooldown_seconds

    def _build_runnable(self, spec: ModelSpec, tools: Sequence[BaseTool]) -> Runnable:
        llm = self._model_cache.get(spec.name)
        if llm is None:
            llm = self._model_factory(spec, self._timeout_seconds)
            self._model_cache[spec.name] = llm
        return llm.bind_tools(list(tools)) if tools else llm

    def _record_call(self, telemetry: LLMCallTelemetry, user_id: UUID | None) -> None:
        if self._on_call is not None:
            self._on_call(telemetry, user_id)

    async def stream_turn(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[BaseTool],
        *,
        model_override: str | None = None,
        session_id: str | None = None,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        user_id: UUID | None = None,
    ) -> tuple[AIMessageChunk, LLMCallTelemetry]:
        """Stream one LLM call, falling back to the next healthy provider before first output."""
        last_error: Exception | None = None
        for idx, spec in enumerate(self._ordered_candidates(model_override)):
            usage = _StreamUsage()
            message: AIMessageChunk | None = None
            emitted_any = False
            t0 = self._clock()
            try:
                stream = self._build_runnable(spec, tools).astream(
                    list(messages), **_session_kwargs(spec, session_id)
                )
                async for chunk in stream:
                    usage.add(chunk)
                    message = chunk if message is None else message + chunk
                    text = extract_text(chunk.content)
                    emitted_any = emitted_any or bool(text or chunk.tool_call_chunks)
                    if text and on_text_delta is not None:
                        await on_text_delta(text)
            except Exception as exc:
                self._record_call(
                    LLMCallTelemetry(
                        name=spec.name,
                        provider=spec.provider,
                        model=usage.served_model or spec.model,
                        latency_ms=round((self._clock() - t0) * 1000.0, 1),
                        fallback_used=idx > 0,
                        outcome="error",
                        error_type=type(exc).__name__,
                    ),
                    user_id,
                )
                retryable = _is_retryable_provider_error(exc)
                if retryable and model_override is None:
                    self._record_failure(spec.name)
                if emitted_any or not retryable:
                    raise
                logger.warning("LLM provider %s failed before first token.", spec.name)
                last_error = exc
                continue

            latency_ms = (self._clock() - t0) * 1000.0
            self._record_success(spec.name, latency_ms)
            telemetry = LLMCallTelemetry(
                name=spec.name,
                provider=spec.provider,
                model=usage.served_model or spec.model,
                latency_ms=round(latency_ms, 1),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cached_tokens=usage.cached_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                estimated_cost_usd=estimate_cost_usd(
                    spec,
                    usage.input_tokens,
                    usage.output_tokens,
                    served_model=usage.served_model,
                ),
                actual_cost_usd=usage.actual_cost_usd,
                fallback_used=idx > 0 or _is_served_fallback(spec.model, usage.served_model),
            )
            self._record_call(telemetry, user_id)
            return message or AIMessageChunk(content=""), telemetry

        raise NoAvailableModelError("All configured LLM providers failed.") from last_error
