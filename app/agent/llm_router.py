"""Adaptive multi-provider LLM router with EWMA latency tracking and circuit breaker.

Supports Gemini (`langchain-google-genai`) and OpenAI/Groq/OpenRouter/any
OpenAI-compatible endpoint (`langchain-openai`) without `litellm`.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, SecretStr

from app.config import Settings

logger = logging.getLogger(__name__)

RoutingMode = Literal["priority", "fastest"]


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_APP_TITLE = "Twiggy Genie"
OPENROUTER_MAX_MODELS = 3

# Pricing table (USD per 1M input/output tokens) used for telemetry & fallback re-pricing.
MODEL_COST_TABLE_PER_1M: dict[str, tuple[float, float]] = {
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "google/gemini-3-flash-preview": (0.50, 3.00),
    "openai/gpt-5-mini": (0.25, 2.00),
}


class ModelSpec(BaseModel):
    """Configured provider/model entry for the adaptive router."""

    name: str = Field(min_length=1)
    provider: Literal["gemini", "openai", "groq", "openrouter", "openai_compatible"]
    model: str = Field(min_length=1)
    api_key: SecretStr = Field(min_length=1)
    base_url: str | None = None
    input_cost_per_1m: float = Field(default=0.0, ge=0.0)
    output_cost_per_1m: float = Field(default=0.0, ge=0.0)
    default_headers: dict[str, str] | None = None
    extra_body: dict[str, Any] | None = None


@dataclass
class ProviderHealth:
    ewma_latency_ms: float | None = None
    cooldown_until: float = 0.0
    failures: int = 0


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
    attempts: list[str] = field(default_factory=list)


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
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and (status_code in (408, 429) or 500 <= status_code < 600):
        return True
    response = getattr(exc, "response", None)
    resp_status = getattr(response, "status_code", None)
    if isinstance(resp_status, int) and (resp_status in (408, 429) or 500 <= resp_status < 600):
        return True
    name = type(exc).__name__.lower()
    if any(
        k in name
        for k in (
            "ratelimit",
            "timeout",
            "connection",
            "serviceunavailable",
            "overloaded",
            "internalservererror",
            "badgateway",
            "gatewaytimeout",
        )
    ):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "rate limit",
            "too many requests",
            "resource exhausted",
            "timed out",
            "timeout",
            "overloaded",
            "service unavailable",
            "bad gateway",
            "gateway timeout",
        )
    )


def lookup_model_cost_per_1m(
    model_name: str | None,
    *,
    fallback: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Look up (input, output) USD per 1M tokens for exact or dated OpenRouter model IDs."""
    if not model_name:
        return fallback
    exact = MODEL_COST_TABLE_PER_1M.get(model_name)
    if exact is not None:
        return exact
    for slug, rates in MODEL_COST_TABLE_PER_1M.items():
        if model_name.startswith((f"{slug}-", f"{slug}:")):
            return rates
    return fallback


def estimate_cost_usd(
    spec: ModelSpec,
    input_tokens: int,
    output_tokens: int,
    *,
    served_model: str | None = None,
) -> float:
    in_rate, out_rate = lookup_model_cost_per_1m(
        served_model,
        fallback=(spec.input_cost_per_1m, spec.output_cost_per_1m),
    )
    in_cost = (input_tokens / 1_000_000.0) * in_rate
    out_cost = (output_tokens / 1_000_000.0) * out_rate
    return round(in_cost + out_cost, 8)


def build_openrouter_models_list(primary_model: str, fallback_models: Sequence[str]) -> list[str]:
    """Build ordered, deduplicated OpenRouter `models` list (enforcing max 3 entries)."""
    ordered: list[str] = []
    for raw in (primary_model, *fallback_models):
        cleaned = raw.strip()
        if cleaned and cleaned not in ordered:
            ordered.append(cleaned)
    if not ordered:
        raise ValueError("At least one OpenRouter model must be configured.")
    if len(ordered) > OPENROUTER_MAX_MODELS:
        raise ValueError(
            f"OpenRouter allows at most {OPENROUTER_MAX_MODELS} models in `models`; got {ordered}."
        )
    return ordered


def build_openrouter_extra_body(
    primary_model: str,
    fallback_models: Sequence[str],
) -> dict[str, Any]:
    """Build OpenRouter Chat Completions extra_body with fallback, latency, and reasoning."""
    return {
        # Ordered fallback list; do NOT add a separate "fallbacks" key (OpenRouter returns 400).
        "models": build_openrouter_models_list(primary_model, fallback_models),
        # Default partition preserves primary model priority during evals; do NOT append :nitro.
        "provider": {
            "sort": "latency",
            "allow_fallbacks": True,
            "preferred_max_latency": {"p90": 3},
        },
        # Kept inside extra_body (not top-level ChatOpenAI reasoning=...) so langchain-openai
        # stays on Chat Completions rather than switching to the Responses API.
        "reasoning": {
            "effort": "low",
            "exclude": True,
        },
    }


def _extract_served_model(message: Any) -> str | None:
    """Read served model ID from an individual chunk/message response_metadata."""
    resp_meta = getattr(message, "response_metadata", None) or {}
    if not isinstance(resp_meta, dict):
        return None
    raw = resp_meta.get("model_name") or resp_meta.get("model")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _is_served_fallback(configured_model: str, served_model: str | None) -> bool:
    if not served_model or served_model == configured_model:
        return False
    return not served_model.startswith((f"{configured_model}-", f"{configured_model}:"))


def load_model_specs(settings: Settings) -> list[ModelSpec]:
    """Load configured ModelSpecs from LLM_MODELS_JSON or individual provider API keys."""
    if settings.llm_models_json.strip():
        raw = json.loads(settings.llm_models_json)
        if not isinstance(raw, list):
            raise ValueError("LLM_MODELS_JSON must be a JSON array of model definitions.")
        return [ModelSpec.model_validate(item) for item in raw]

    specs: list[ModelSpec] = []
    gemini_key = settings.gemini_api_key or settings.google_api_key
    if gemini_key is not None and gemini_key.get_secret_value().strip():
        specs.append(
            ModelSpec(
                name="gemini-flash",
                provider="gemini",
                model="gemini-2.5-flash",
                api_key=gemini_key.get_secret_value(),
                input_cost_per_1m=0.30,
                output_cost_per_1m=2.50,
            )
        )
    if settings.groq_api_key is not None and settings.groq_api_key.get_secret_value().strip():
        specs.append(
            ModelSpec(
                name="groq-llama",
                provider="groq",
                model="llama-3.3-70b-versatile",
                api_key=settings.groq_api_key.get_secret_value(),
                base_url="https://api.groq.com/openai/v1",
                input_cost_per_1m=0.59,
                output_cost_per_1m=0.79,
            )
        )
    if (
        settings.openrouter_api_key is not None
        and settings.openrouter_api_key.get_secret_value().strip()
    ):
        primary_model = settings.openrouter_primary_model.strip()
        fallback_models = settings.openrouter_fallback_models_list
        in_cost, out_cost = lookup_model_cost_per_1m(primary_model)
        specs.append(
            ModelSpec(
                name="openrouter-primary",
                provider="openrouter",
                model=primary_model,
                api_key=settings.openrouter_api_key.get_secret_value(),
                base_url=OPENROUTER_BASE_URL,
                input_cost_per_1m=in_cost,
                output_cost_per_1m=out_cost,
                default_headers={"X-Title": OPENROUTER_APP_TITLE},
                extra_body=build_openrouter_extra_body(primary_model, fallback_models),
            )
        )
    if settings.openai_api_key is not None and settings.openai_api_key.get_secret_value().strip():
        specs.append(
            ModelSpec(
                name="openai-mini",
                provider="openai",
                model="gpt-4o-mini",
                api_key=settings.openai_api_key.get_secret_value(),
                input_cost_per_1m=0.15,
                output_cost_per_1m=0.60,
            )
        )
    return specs


def _default_model_factory(spec: ModelSpec, timeout_seconds: float) -> BaseChatModel:
    if spec.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=spec.model,
            google_api_key=spec.api_key.get_secret_value(),
            temperature=0,
            timeout=timeout_seconds,
            max_retries=0,
        )

    from langchain_openai import ChatOpenAI

    kwargs: dict[str, Any] = {
        "model": spec.model,
        "api_key": spec.api_key.get_secret_value(),
        "temperature": 0,
        "timeout": timeout_seconds,
        "max_retries": 0,
        "streaming": True,
        "stream_usage": True,
    }
    if spec.base_url:
        kwargs["base_url"] = spec.base_url
    if spec.default_headers:
        kwargs["default_headers"] = dict(spec.default_headers)
    if spec.extra_body:
        kwargs["extra_body"] = copy.deepcopy(spec.extra_body)
    return ChatOpenAI(**kwargs)


def _extract_usage_details(message: Any) -> tuple[int, int, int, int, float | None]:
    """Extract (in_tokens, out_tokens, cached_tokens, reasoning_tokens, cost_usd)."""
    in_tok = out_tok = cached_tok = reasoning_tok = 0
    cost_usd: float | None = None

    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        in_det = usage.get("input_token_details") or {}
        if isinstance(in_det, dict):
            cached_tok = int(in_det.get("cache_read") or in_det.get("cached_tokens") or 0)
        out_det = usage.get("output_token_details") or {}
        if isinstance(out_det, dict):
            reasoning_tok = int(out_det.get("reasoning") or out_det.get("reasoning_tokens") or 0)

    resp_meta = getattr(message, "response_metadata", None) or {}
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(token_usage, dict):
            if in_tok == 0 and out_tok == 0:
                in_tok = int(
                    token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0
                )
                out_tok = int(
                    token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0
                )
            raw_cost = token_usage.get("cost")
            if isinstance(raw_cost, int | float):
                cost_usd = float(raw_cost)
    return in_tok, out_tok, cached_tok, reasoning_tok, cost_usd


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
        on_call: Callable[..., Any] | None = None,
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
        self._model_factory = model_factory or _default_model_factory
        self._on_call = on_call
        self._model_cache: dict[str, BaseChatModel] = {}
        self._health: dict[str, ProviderHealth] = {s.name: ProviderHealth() for s in self._specs}

    @property
    def configured_models(self) -> list[str]:
        return [s.name for s in self._specs]

    @property
    def mode(self) -> RoutingMode:
        return self._mode

    def health_snapshot(self) -> dict[str, ProviderHealth]:
        return {k: replace(v) for k, v in self._health.items()}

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
            key=lambda s: (
                0.0
                if self._health[s.name].ewma_latency_ms is None
                else self._health[s.name].ewma_latency_ms
            ),
        )

    def _record_success(self, name: str, latency_ms: float) -> None:
        health = self._health[name]
        if health.ewma_latency_ms is None:
            health.ewma_latency_ms = latency_ms
        else:
            health.ewma_latency_ms = (
                self._ewma_alpha * latency_ms
                + (1.0 - self._ewma_alpha) * health.ewma_latency_ms
            )
        health.failures = 0
        health.cooldown_until = 0.0

    def _record_failure(self, name: str) -> None:
        health = self._health[name]
        health.failures += 1
        health.cooldown_until = self._clock() + self._cooldown_seconds

    def _build_runnable(
        self,
        spec: ModelSpec,
        tools: Sequence[BaseTool],
    ) -> Any:
        llm = self._model_cache.get(spec.name)
        if llm is None:
            llm = self._model_factory(spec, self._timeout_seconds)
            self._model_cache[spec.name] = llm
        if tools:
            return llm.bind_tools(list(tools))
        return llm

    async def stream_turn(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[BaseTool],
        *,
        model_override: str | None = None,
        session_id: str | None = None,
        on_text_delta: Callable[[str], Any] | None = None,
        user_id: Any | None = None,
    ) -> tuple[AIMessageChunk, LLMCallTelemetry]:
        """Stream one LLM call, falling back to next healthy provider before first output."""
        candidates = self._ordered_candidates(model_override=model_override)
        last_error: Exception | None = None
        attempts: list[str] = []

        for idx, spec in enumerate(candidates):
            attempts.append(spec.name)
            runnable = self._build_runnable(spec, tools)
            t0 = self._clock()
            emitted_any = False
            aggregated: AIMessageChunk | None = None
            non_chunk_msg: Any = None
            max_in_tok = 0
            max_out_tok = 0
            max_cached_tok = 0
            max_reasoning_tok = 0
            actual_cost_usd: float | None = None
            served_model: str | None = None

            try:
                # Merge OpenRouter session_id into a deep copy of extra_body so langchain-openai's
                # shallow kwargs merge never wipes models/provider/reasoning.
                invoke_kwargs: dict[str, Any] = {}
                if spec.provider == "openrouter" and session_id:
                    merged_extra = copy.deepcopy(spec.extra_body) if spec.extra_body else {}
                    merged_extra["session_id"] = session_id[:256]
                    invoke_kwargs["extra_body"] = merged_extra
                stream: AsyncIterator[Any] = runnable.astream(list(messages), **invoke_kwargs)
                async for chunk in stream:
                    # Capture model_name per chunk BEFORE AIMessageChunk.__add__ concatenates it.
                    chunk_model = _extract_served_model(chunk)
                    if chunk_model is not None:
                        served_model = chunk_model

                    c_in, c_out, c_cached, c_reas, c_cost = _extract_usage_details(chunk)
                    if c_in > max_in_tok:
                        max_in_tok = c_in
                    if c_out > max_out_tok:
                        max_out_tok = c_out
                    if c_cached > max_cached_tok:
                        max_cached_tok = c_cached
                    if c_reas > max_reasoning_tok:
                        max_reasoning_tok = c_reas
                    if c_cost is not None:
                        actual_cost_usd = c_cost

                    if isinstance(chunk, AIMessageChunk):
                        aggregated = chunk if aggregated is None else (aggregated + chunk)
                        text = extract_text(chunk.content)
                        if text:
                            emitted_any = True
                            if on_text_delta is not None:
                                maybe = on_text_delta(text)
                                if hasattr(maybe, "__await__"):
                                    await maybe
                        if chunk.tool_call_chunks:
                            emitted_any = True
                    else:
                        text = extract_text(getattr(chunk, "content", ""))
                        if text:
                            emitted_any = True
                            if on_text_delta is not None:
                                maybe = on_text_delta(text)
                                if hasattr(maybe, "__await__"):
                                    await maybe
                        if aggregated is None:
                            non_chunk_msg = chunk

                latency_ms = (self._clock() - t0) * 1000.0
                self._record_success(spec.name, latency_ms)
                if aggregated is not None:
                    final_msg = aggregated
                elif non_chunk_msg is not None:
                    final_msg = non_chunk_msg
                else:
                    final_msg = AIMessageChunk(content="")
                if max_in_tok > 0 or max_out_tok > 0:
                    in_tok, out_tok = max_in_tok, max_out_tok
                    cached_tok, reasoning_tok = max_cached_tok, max_reasoning_tok
                else:
                    in_tok, out_tok, cached_tok, reasoning_tok, final_cost = (
                        _extract_usage_details(final_msg)
                    )
                    if actual_cost_usd is None:
                        actual_cost_usd = final_cost
                if served_model is None:
                    served_model = _extract_served_model(final_msg)
                actual_model = served_model or spec.model
                telemetry = LLMCallTelemetry(
                    name=spec.name,
                    provider=spec.provider,
                    model=actual_model,
                    latency_ms=round(latency_ms, 1),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_tokens=cached_tok,
                    reasoning_tokens=reasoning_tok,
                    estimated_cost_usd=estimate_cost_usd(
                        spec,
                        in_tok,
                        out_tok,
                        served_model=served_model,
                    ),
                    actual_cost_usd=actual_cost_usd,
                    fallback_used=(idx > 0) or _is_served_fallback(spec.model, served_model),
                    outcome="ok",
                    attempts=list(attempts),
                )
                if self._on_call is not None:
                    self._on_call(telemetry, user_id)
                return final_msg, telemetry
            except Exception as exc:
                latency_ms = (self._clock() - t0) * 1000.0
                last_error = exc
                retryable = _is_retryable_provider_error(exc)
                if retryable and model_override is None:
                    self._record_failure(spec.name)
                if self._on_call is not None:
                    self._on_call(
                        LLMCallTelemetry(
                            name=spec.name,
                            provider=spec.provider,
                            model=served_model or spec.model,
                            latency_ms=round(latency_ms, 1),
                            fallback_used=idx > 0,
                            outcome="error",
                            error_type=type(exc).__name__,
                            attempts=list(attempts),
                        ),
                        user_id,
                    )
                if emitted_any or not retryable or idx == len(candidates) - 1:
                    raise
                logger.warning(
                    "LLM provider %s failed before first token; falling back.",
                    spec.name,
                    exc_info=False,
                )

        raise NoAvailableModelError(f"All LLM providers failed: {last_error}") from last_error
