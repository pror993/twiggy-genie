"""Fast offline tests for the adaptive multi-provider LLM router."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage

from app.agent.llm_router import (
    InvalidModelOverrideError,
    LLMRouter,
    ModelSpec,
    _default_model_factory,
    _is_retryable_provider_error,
    build_openrouter_extra_body,
    extract_text,
    load_model_specs,
)
from app.config import Settings


class _RateLimitError(Exception):
    status_code = 429


class _ScriptedFakeLLM:
    def __init__(self, script) -> None:
        self._script = script

    def bind_tools(self, _tools):
        return self

    async def astream(self, _messages) -> AsyncIterator[AIMessageChunk]:
        async for chunk in self._script():
            yield chunk


def _specs() -> list[ModelSpec]:
    return [
        ModelSpec(
            name="p1",
            provider="gemini",
            model="gemini-2.5-flash",
            api_key="k1",
            input_cost_per_1m=1.0,
            output_cost_per_1m=2.0,
        ),
        ModelSpec(
            name="p2",
            provider="groq",
            model="llama-3.3-70b-versatile",
            api_key="k2",
            base_url="https://api.groq.com/openai/v1",
            input_cost_per_1m=0.5,
            output_cost_per_1m=1.0,
        ),
    ]


def test_load_model_specs_json_and_env_keys() -> None:
    raw_specs = [
        {
            "name": s.name,
            "provider": s.provider,
            "model": s.model,
            "api_key": s.api_key.get_secret_value(),
            "base_url": s.base_url,
            "input_cost_per_1m": s.input_cost_per_1m,
            "output_cost_per_1m": s.output_cost_per_1m,
        }
        for s in _specs()
    ]
    assert "k1" not in repr(_specs()[0])
    s_json = Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        supabase_url="https://example.supabase.co",
        supabase_publishable_key="pub",
        supabase_secret_key="sec",
        llm_models_json=json.dumps(raw_specs),
    )
    loaded = load_model_specs(s_json)
    assert [s.name for s in loaded] == ["p1", "p2"]

    s_env = Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        supabase_url="https://example.supabase.co",
        supabase_publishable_key="pub",
        supabase_secret_key="sec",
        gemini_api_key="g-key",
        groq_api_key="gr-key",
    )
    loaded_env = load_model_specs(s_env)
    assert [s.provider for s in loaded_env] == ["gemini", "groq"]


def test_priority_fallback_on_429_and_circuit_breaker_cooldown() -> None:
    now = [100.0]
    calls: list[str] = []

    def _factory(spec: ModelSpec, _timeout: float):
        async def _p1():
            calls.append("p1")
            if now[0] < 160.0:
                raise _RateLimitError("429 rate limit")
            yield AIMessageChunk(
                content="p1 recovered",
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            )

        async def _p2():
            calls.append("p2")
            yield AIMessageChunk(
                content="from p2",
                usage_metadata={"input_tokens": 200, "output_tokens": 100, "total_tokens": 300},
            )

        return _ScriptedFakeLLM(_p1 if spec.name == "p1" else _p2)

    router = LLMRouter(
        _specs(),
        mode="priority",
        cooldown_seconds=60.0,
        clock=lambda: now[0],
        model_factory=_factory,
    )

    async def _run() -> None:
        msg1, tel1 = await router.stream_turn([HumanMessage(content="hi")], [])
        assert msg1.content == "from p2"
        assert tel1.name == "p2"
        assert tel1.fallback_used is True
        assert tel1.input_tokens == 200 and tel1.output_tokens == 100
        assert tel1.estimated_cost_usd == pytest.approx(0.0002)
        assert calls == ["p1", "p2"]

        # During cooldown, p1 is skipped completely.
        calls.clear()
        msg2, tel2 = await router.stream_turn([HumanMessage(content="hi")], [])
        assert msg2.content == "from p2"
        assert tel2.fallback_used is False
        assert calls == ["p2"]

        # After cooldown expires, p1 is probed again and recovers.
        now[0] = 161.0
        calls.clear()
        msg3, tel3 = await router.stream_turn([HumanMessage(content="hi")], [])
        assert msg3.content == "p1 recovered"
        assert tel3.name == "p1"
        assert calls == ["p1"]

    asyncio.run(_run())


def test_no_fallback_after_first_emitted_token() -> None:
    calls: list[str] = []

    def _factory(spec: ModelSpec, _timeout: float):
        async def _p1():
            calls.append("p1")
            yield AIMessageChunk(content="partial ")
            raise _RateLimitError("429 mid-stream")

        async def _p2():
            calls.append("p2")
            yield AIMessageChunk(content="should not run")

        return _ScriptedFakeLLM(_p1 if spec.name == "p1" else _p2)

    router = LLMRouter(_specs(), mode="priority", model_factory=_factory)

    async def _run() -> None:
        with pytest.raises(_RateLimitError):
            await router.stream_turn([HumanMessage(content="hi")], [])
        assert calls == ["p1"]

    asyncio.run(_run())


def test_fastest_mode_ewma_switching_and_model_override() -> None:
    now = [0.0]
    latencies = {"p1": 0.4, "p2": 0.05}
    calls: list[str] = []

    def _factory(spec: ModelSpec, _timeout: float):
        async def _run_model():
            calls.append(spec.name)
            now[0] += latencies[spec.name]
            yield AIMessageChunk(content=f"ok:{spec.name}")

        return _ScriptedFakeLLM(_run_model)

    router = LLMRouter(_specs(), mode="fastest", clock=lambda: now[0], model_factory=_factory)

    async def _run() -> None:
        # First call probes p1 (400ms); second probes unmeasured p2 (50ms).
        await router.stream_turn([HumanMessage(content="1")], [])
        await router.stream_turn([HumanMessage(content="2")], [])
        calls.clear()

        # Third call locks onto faster p2.
        _, tel = await router.stream_turn([HumanMessage(content="3")], [])
        assert tel.name == "p2"
        assert calls == ["p2"]

        # Explicit allowlisted override selects p1.
        calls.clear()
        _, tel_ov = await router.stream_turn(
            [HumanMessage(content="4")], [], model_override="p1"
        )
        assert tel_ov.name == "p1"
        assert calls == ["p1"]

        # Unknown model override rejected.
        with pytest.raises(InvalidModelOverrideError):
            await router.stream_turn([HumanMessage(content="5")], [], model_override="bad-model")

    asyncio.run(_run())


def test_router_audit_fixes_blocks_usage_retry_override_and_snapshot() -> None:
    # Duplicate model names rejected.
    with pytest.raises(ValueError, match="Duplicate model name"):
        LLMRouter([_specs()[0], _specs()[0]])

    # Bare digits in unrelated messages are NOT retryable; explicit signals are.
    assert _is_retryable_provider_error(RuntimeError("token count 4290 exceeded limit")) is False
    assert _is_retryable_provider_error(RuntimeError("HTTP 502 error in prompt text")) is False
    assert _is_retryable_provider_error(_RateLimitError("too many requests")) is True
    assert _is_retryable_provider_error(RuntimeError("service unavailable")) is True

    # Gemini list[dict] text extraction.
    assert extract_text([{"type": "text", "text": "Hi "}, {"type": "image"}, "Genie"]) == "Hi Genie"

    # Cumulative usage_metadata is NOT double-counted, and deltas stream from list[dict] blocks.
    deltas: list[str] = []
    override_fail = [False]

    def _factory(spec: ModelSpec, _timeout: float):
        async def _stream():
            if override_fail[0] and spec.name == "p1":
                raise _RateLimitError("429")
            yield AIMessageChunk(
                content=[{"type": "text", "text": "Hello "}],
                usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
            )
            yield AIMessageChunk(
                content=[{"type": "text", "text": "world"}],
                usage_metadata={"input_tokens": 100, "output_tokens": 25, "total_tokens": 125},
            )

        return _ScriptedFakeLLM(_stream)

    router = LLMRouter(_specs(), mode="priority", model_factory=_factory)

    async def _run() -> None:
        _, tel = await router.stream_turn(
            [HumanMessage(content="hi")],
            [],
            on_text_delta=lambda txt: deltas.append(txt),
        )
        assert "".join(deltas) == "Hello world"
        assert tel.input_tokens == 100
        assert tel.output_tokens == 25

        # Model override failure must NOT put provider into global cooldown.
        override_fail[0] = True
        with pytest.raises(_RateLimitError):
            await router.stream_turn([HumanMessage(content="hi")], [], model_override="p1")
        assert router.health_snapshot()["p1"].failures == 0
        assert router.preview_next_model() == "p1"

        # Mutating health_snapshot() copy must not alter internal router state.
        snap = router.health_snapshot()
        snap["p1"].failures = 99
        assert router.health_snapshot()["p1"].failures == 0

    asyncio.run(_run())


def test_openrouter_config_extra_body_headers_and_served_model_pricing() -> None:
    s_or = Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        supabase_url="https://example.supabase.co",
        supabase_publishable_key="pub",
        supabase_secret_key="sec",
        openrouter_api_key="or-key",
    )
    loaded = load_model_specs(s_or)
    assert len(loaded) == 1
    spec = loaded[0]
    assert spec.provider == "openrouter"
    assert spec.base_url == "https://openrouter.ai/api/v1"
    assert spec.model == "anthropic/claude-haiku-5.5"
    assert (spec.input_cost_per_1m, spec.output_cost_per_1m) == (0.10, 0.50)
    assert spec.default_headers == {"X-Title": "Twiggy Genie"}
    assert spec.extra_body == {
        "models": [
            "anthropic/claude-haiku-5.5",
            "google/gemini-3-flash-preview",
            "openai/gpt-5-mini",
        ],
        "provider": {
            "sort": "latency",
            "allow_fallbacks": True,
            "preferred_max_latency": {"p90": 3},
        },
        "reasoning": {
            "effort": "low",
            "exclude": True,
        },
    }
    assert "fallbacks" not in spec.extra_body
    assert "partition" not in spec.extra_body["provider"]
    assert all(":nitro" not in m for m in spec.extra_body["models"])

    # OpenRouter rejects >3 models in `models`.
    with pytest.raises(ValueError, match="at most 3"):
        build_openrouter_extra_body(
            "anthropic/claude-haiku-5.5",
            ["google/gemini-3-flash-preview", "openai/gpt-5-mini", "openai/gpt-4o-mini"],
        )

    # _default_model_factory forwards default_headers & extra_body and stays on Chat Completions.
    chat_llm = _default_model_factory(spec, 15.0)
    assert chat_llm.default_headers == {"X-Title": "Twiggy Genie"}
    assert chat_llm.extra_body == spec.extra_body
    assert chat_llm.use_responses_api is not True
    assert chat_llm.reasoning is None

    # Served fallback model captured per chunk (not concatenated) and re-priced accurately.
    def _factory(_spec: ModelSpec, _timeout: float):
        async def _stream():
            yield AIMessageChunk(
                content="Hi ",
                response_metadata={"model_name": "openai/gpt-5-mini"},
            )
            yield AIMessageChunk(
                content="there",
                response_metadata={"model_name": "openai/gpt-5-mini"},
                usage_metadata={
                    "input_tokens": 1_000_000,
                    "output_tokens": 100_000,
                    "total_tokens": 1_100_000,
                },
            )

        return _ScriptedFakeLLM(_stream)

    router = LLMRouter([spec], mode="priority", model_factory=_factory)

    async def _run() -> None:
        _, tel = await router.stream_turn([HumanMessage(content="hi")], [])
        assert tel.model == "openai/gpt-5-mini"
        assert tel.fallback_used is True
        # 1M * $0.25 + 0.1M * $2.00 = $0.45 (NOT Haiku 5.5's $0.15).
        assert tel.estimated_cost_usd == pytest.approx(0.45)

    asyncio.run(_run())

    # Verify Gemini 3 Flash Preview pricing table entry as well.
    def _factory_gem(_spec: ModelSpec, _timeout: float):
        async def _stream():
            yield AIMessageChunk(
                content="ok",
                response_metadata={"model_name": "google/gemini-3-flash-preview"},
                usage_metadata={
                    "input_tokens": 1_000_000,
                    "output_tokens": 1_000_000,
                    "total_tokens": 2_000_000,
                },
            )

        return _ScriptedFakeLLM(_stream)

    router_gem = LLMRouter([spec], mode="priority", model_factory=_factory_gem)

    async def _run_gem() -> None:
        _, tel = await router_gem.stream_turn([HumanMessage(content="hi")], [])
        assert tel.model == "google/gemini-3-flash-preview"
        assert tel.fallback_used is True
        # 1M * $0.50 + 1M * $3.00 = $3.50.
        assert tel.estimated_cost_usd == pytest.approx(3.50)

    asyncio.run(_run_gem())

    # OpenRouter session_id merges into a copy of extra_body without wiping models/provider.
    captured_kwargs: list[dict] = []

    class _CapturingLLM:
        def bind_tools(self, _tools):
            return self

        async def astream(self, _messages, **kwargs):
            captured_kwargs.append(kwargs)
            yield AIMessageChunk(content="ok")

    router_sid = LLMRouter([spec], mode="priority", model_factory=lambda _s, _t: _CapturingLLM())

    async def _run_sid() -> None:
        await router_sid.stream_turn([HumanMessage(content="hi")], [], session_id="thr-123")
        assert captured_kwargs[0]["extra_body"]["session_id"] == "thr-123"
        assert captured_kwargs[0]["extra_body"]["models"] == spec.extra_body["models"]
        assert "session_id" not in spec.extra_body

    asyncio.run(_run_sid())
