"""LLM provider configuration: model specs, pricing, OpenRouter options, and client creation."""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field, SecretStr

from app.config import Settings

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


def _secret(value: SecretStr | None) -> str:
    return value.get_secret_value().strip() if value is not None else ""


def load_model_specs(settings: Settings) -> list[ModelSpec]:
    """Load configured ModelSpecs from LLM_MODELS_JSON or individual provider API keys."""
    if settings.llm_models_json.strip():
        raw = json.loads(settings.llm_models_json)
        if not isinstance(raw, list):
            raise ValueError("LLM_MODELS_JSON must be a JSON array of model definitions.")
        return [ModelSpec.model_validate(item) for item in raw]

    specs: list[ModelSpec] = []
    if gemini_key := _secret(settings.gemini_api_key) or _secret(settings.google_api_key):
        specs.append(
            ModelSpec(
                name="gemini-flash",
                provider="gemini",
                model="gemini-2.5-flash",
                api_key=gemini_key,
                input_cost_per_1m=0.30,
                output_cost_per_1m=2.50,
            )
        )
    if groq_key := _secret(settings.groq_api_key):
        specs.append(
            ModelSpec(
                name="groq-llama",
                provider="groq",
                model="llama-3.3-70b-versatile",
                api_key=groq_key,
                base_url="https://api.groq.com/openai/v1",
                input_cost_per_1m=0.59,
                output_cost_per_1m=0.79,
            )
        )
    if openrouter_key := _secret(settings.openrouter_api_key):
        primary_model = settings.openrouter_primary_model.strip()
        in_cost, out_cost = lookup_model_cost_per_1m(primary_model)
        specs.append(
            ModelSpec(
                name="openrouter-primary",
                provider="openrouter",
                model=primary_model,
                api_key=openrouter_key,
                base_url=OPENROUTER_BASE_URL,
                input_cost_per_1m=in_cost,
                output_cost_per_1m=out_cost,
                default_headers={"X-Title": OPENROUTER_APP_TITLE},
                extra_body=build_openrouter_extra_body(
                    primary_model, settings.openrouter_fallback_models_list
                ),
            )
        )
    if openai_key := _secret(settings.openai_api_key):
        specs.append(
            ModelSpec(
                name="openai-mini",
                provider="openai",
                model="gpt-4o-mini",
                api_key=openai_key,
                input_cost_per_1m=0.15,
                output_cost_per_1m=0.60,
            )
        )
    return specs


def create_chat_model(spec: ModelSpec, timeout_seconds: float) -> BaseChatModel:
    """Create the LangChain client, importing only the provider package that is needed."""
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
