"""LangGraph StateGraph for Genie: llm -> policy_gate -> tools -> llm."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from app.agent.llm_router import LLMCallTelemetry, LLMRouter, extract_text
from app.agent.policy import (
    UNSAFE_PARALLEL_CHECKOUT,
    PolicyBlock,
    cleared_confirmation_state,
    evaluate_place_order,
    has_unsafe_parallel_checkout,
    looks_like_order_preview,
    next_confirmation_state,
)
from app.agent.prompts import (
    STATIC_SYSTEM_PROMPT,
    build_live_state_message,
    compact_old_tool_message,
    format_tool_payload_for_llm,
)
from app.agent.threads import ThreadAccessError
from app.schemas.auth import AuthUser
from app.schemas.commerce import CartResponse
from app.services.memory import DishAffinity
from app.services.telemetry import UsageMeter, emit_event

logger = logging.getLogger(__name__)

MAX_AGENT_STEPS = 8


class GenieState(TypedDict, total=False):
    owner_id: str
    messages: Annotated[list[BaseMessage], add_messages]
    turn_id: int
    preview_turn_id: int | None
    preview_presented: bool
    pending_confirmation_id: str | None
    pending_total_inr: int | None
    pending_high_value: bool
    high_value_notice_turn_id: int | None
    tainted_by_catalog: bool
    approved_tool_calls: list[dict[str, Any]]
    steps: int


@dataclass
class TurnRuntime:
    """Per-turn non-checkpointed runtime context passed via RunnableConfig."""

    user: AuthUser
    # Cart when the user sent the message. Do not refresh it mid-turn: the prompt shows it before
    # the request, so an updated cart makes the model think its own add_to_cart had no effect.
    cart: CartResponse
    affinities: Sequence[DishAffinity]
    tools: list[BaseTool]
    router: LLMRouter
    model_override: str | None
    event_queue: asyncio.Queue[dict[str, Any] | None]
    tool_calls_count: int = 0
    telemetry_calls: list[LLMCallTelemetry] = field(default_factory=list)

    async def emit(self, event: str, data: dict[str, Any]) -> None:
        await self.event_queue.put({"event": event, "data": data})


def _summarize_tool_result(tool_name: str, parsed: dict[str, Any]) -> str:
    if not parsed["ok"]:
        return f"{tool_name} blocked: {parsed.get('error_code', 'ERROR')}"
    if tool_name == "search_restaurants":
        return f"Found {parsed.get('total_count', 0)} matching restaurant(s)"
    if tool_name == "get_menu":
        return f"Loaded {len(parsed.get('dishes', []))} dish(es)"
    if tool_name in ("add_to_cart", "view_cart"):
        return f"Cart: {len(parsed.get('items', []))} line(s), ₹{parsed.get('total_inr', 0)}"
    if tool_name == "preview_order":
        return f"Preview ready: ₹{parsed.get('total_inr', 0)}"
    if tool_name == "place_order":
        return f"Order placed: {parsed.get('order_id', '')}"
    if tool_name in ("track_order", "cancel_order"):
        return f"Order status: {parsed.get('status', '')}"
    return f"{tool_name} succeeded"


def _tool_error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error_code": code, "message": message, "details": {}}


def _error_tool_message(tool_call: dict[str, Any], code: str, message: str) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(_tool_error(code, message), separators=(",", ":"), ensure_ascii=False),
        tool_call_id=tool_call["id"],
        name=tool_call["name"],
        status="error",
    )


def _answer_interrupted_tool_calls(history: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Add an error result for each tool call left unanswered by an aborted turn.

    Providers reject a history in which a tool call has no matching result.
    """
    answered = {m.tool_call_id for m in history if isinstance(m, ToolMessage)}
    repaired: list[BaseMessage] = []
    for msg in history:
        repaired.append(msg)
        if isinstance(msg, AIMessage):
            repaired.extend(
                _error_tool_message(
                    tc,
                    "TOOL_CALL_INTERRUPTED",
                    "The turn was interrupted and the outcome is unknown. Check the current "
                    "cart or order state before retrying.",
                )
                for tc in msg.tool_calls
                if tc["id"] not in answered
            )
    return repaired


def _build_prompt_messages(
    history: Sequence[BaseMessage],
    live_state_text: str,
) -> list[BaseMessage]:
    """Keep static rules at [0], compact older catalog ToolMessages, inject live state late."""
    history = _answer_interrupted_tool_calls(history)
    prompt: list[BaseMessage] = [SystemMessage(content=STATIC_SYSTEM_PROMPT)]
    last_human_idx = max(
        (i for i, m in enumerate(history) if isinstance(m, HumanMessage)),
        default=-1,
    )
    for i, msg in enumerate(history):
        if i == last_human_idx:
            prompt.append(HumanMessage(content=live_state_text))
        if i < last_human_idx and isinstance(msg, ToolMessage) and msg.status != "error":
            stub = compact_old_tool_message(msg.name, msg.content)
            if stub is not None:
                msg = msg.model_copy(update={"content": stub})
        prompt.append(msg)
    return prompt


async def _call_tool(tool: BaseTool | None, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Invoke an MCP tool and return its payload, converting failures to error payloads."""
    if tool is None:
        return _tool_error("UNKNOWN_TOOL", f"Unknown tool: {name}")
    try:
        return json.loads(await tool.ainvoke(args))
    except Exception:
        logger.warning("Tool execution error for %s.", name, exc_info=False)
        return _tool_error("TOOL_EXECUTION_ERROR", "Tool call failed.")


async def _emit_tool_events(rt: TurnRuntime, name: str, result: dict[str, Any]) -> None:
    """Emit cart, order, and guardrail events for a tool result."""
    data = {k: v for k, v in result.items() if k != "ok"}
    if not result["ok"]:
        await rt.emit(
            "guardrail_triggered",
            {
                "layer": "mcp_service",
                "code": result.get("error_code", "ERROR"),
                "message": result.get("message", ""),
            },
        )
    elif name == "add_to_cart":
        await rt.emit("cart_updated", data)
    elif name == "place_order":
        await rt.emit("order_placed", data)
        empty_cart = CartResponse.empty(rt.user.default_budget)
        await rt.emit("cart_updated", empty_cart.model_dump(mode="json"))


async def _llm_node(state: GenieState, config: RunnableConfig) -> dict[str, Any]:
    rt: TurnRuntime = config["configurable"]["runtime"]
    steps = state.get("steps", 0)
    is_final_step = steps >= MAX_AGENT_STEPS - 1
    pending_id = state.get("pending_confirmation_id")
    pending_high_value = state.get("pending_high_value", False)
    live_state_text = build_live_state_message(
        rt.user,
        rt.cart,
        rt.affinities,
        pending_confirmation_id=pending_id,
        pending_high_value=pending_high_value,
        tainted_by_catalog=state.get("tainted_by_catalog", False),
    )

    async def _emit_delta(text: str) -> None:
        await rt.emit("text_delta", {"content": text})

    # Withhold tool definitions on the final step so no unanswered tool_calls get checkpointed.
    chunk, telemetry = await rt.router.stream_turn(
        _build_prompt_messages(state["messages"], live_state_text),
        [] if is_final_step else rt.tools,
        model_override=rt.model_override,
        session_id=config["configurable"]["thread_id"],
        on_text_delta=_emit_delta,
        user_id=rt.user.id,
    )
    rt.telemetry_calls.append(telemetry)

    tool_calls = (
        [] if is_final_step else [{**tc, "id": tc["id"] or str(uuid4())} for tc in chunk.tool_calls]
    )
    # Malformed calls (invalid_tool_calls and raw kwargs) are dropped: replaying them next turn
    # would send the provider tool calls that have no result.
    ai_msg = AIMessage(
        content=chunk.content,
        tool_calls=tool_calls,
        additional_kwargs={
            k: v
            for k, v in chunk.additional_kwargs.items()
            if k not in ("tool_calls", "function_call")
        },
        response_metadata=chunk.response_metadata,
        usage_metadata=chunk.usage_metadata,
    )
    update: dict[str, Any] = {
        "messages": [ai_msg],
        "steps": steps + 1,
        "approved_tool_calls": [],
    }
    if (
        not tool_calls
        and pending_id is not None
        and looks_like_order_preview(
            extract_text(chunk.content),
            expected_total_inr=state.get("pending_total_inr"),
            requires_high_value=pending_high_value,
        )
    ):
        update["preview_presented"] = True
        if pending_high_value and state.get("high_value_notice_turn_id") is None:
            update["high_value_notice_turn_id"] = state["turn_id"]
    return update


async def _tools_node(state: GenieState, config: RunnableConfig) -> dict[str, Any]:
    rt: TurnRuntime = config["configurable"]["runtime"]
    tools_by_name = {tool.name: tool for tool in rt.tools}
    confirmation = {
        key: state.get(key, default) for key, default in cleared_confirmation_state().items()
    }
    tool_messages: list[ToolMessage] = []
    for tc in state["approved_tool_calls"]:
        name, args = tc["name"], tc["args"]
        rt.tool_calls_count += 1
        await rt.emit("tool_start", {"tool": name, "args": args})

        t0 = time.perf_counter()
        result = await _call_tool(tools_by_name.get(name), name, args)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        confirmation = next_confirmation_state(confirmation, name, result, state["turn_id"])
        await _emit_tool_events(rt, name, result)
        await rt.emit(
            "tool_result",
            {
                "tool": name,
                "ok": result["ok"],
                "summary": _summarize_tool_result(name, result),
                "data": {k: v for k, v in result.items() if k != "ok"},
                "latency_ms": latency_ms,
            },
        )
        tool_messages.append(
            ToolMessage(
                content=format_tool_payload_for_llm(name, result),
                tool_call_id=tc["id"],
                name=name,
                status="success" if result["ok"] else "error",
            )
        )

    return {
        "messages": tool_messages,
        # Any of the 8 tools may return restaurant metadata or safe_alternatives.
        "tainted_by_catalog": True,
        **confirmation,
        "approved_tool_calls": [],
    }


async def load_transcript(graph: CompiledStateGraph, thread_id: str) -> list[dict[str, str]]:
    """Return the visible conversation: user messages and one assistant reply per turn."""
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    transcript: list[dict[str, str]] = []
    for message in snapshot.values.get("messages", []):
        text = extract_text(message.content)
        if isinstance(message, HumanMessage):
            transcript.append({"role": "user", "content": text})
        elif isinstance(message, AIMessage) and text:
            # A turn that uses tools can hold several assistant messages; merge them.
            if transcript[-1]["role"] == "assistant":
                transcript[-1]["content"] += f"\n\n{text}"
            else:
                transcript.append({"role": "assistant", "content": text})
    return transcript


def build_genie_graph(
    checkpointer: InMemorySaver | None = None,
    *,
    usage_meter: UsageMeter | None = None,
) -> CompiledStateGraph:
    """Compile the Genie graph with a policy gate between the model and its tools."""

    async def _policy_gate_node(state: GenieState, config: RunnableConfig) -> dict[str, Any]:
        rt: TurnRuntime = config["configurable"]["runtime"]
        tool_calls = state["messages"][-1].tool_calls
        turn_id = state["turn_id"]
        unsafe_parallel = has_unsafe_parallel_checkout(tool_calls)

        approved: list[dict[str, Any]] = []
        blocked: list[ToolMessage] = []
        for tc in tool_calls:
            block: PolicyBlock | None = None
            if tc["name"] == "place_order":
                block = (
                    UNSAFE_PARALLEL_CHECKOUT
                    if unsafe_parallel
                    else evaluate_place_order(state, tc["args"], turn_id)
                )
            if block is None:
                approved.append(tc)
                continue
            blocked.append(_error_tool_message(tc, block.code, block.message))
            if usage_meter is not None:
                usage_meter.record_guardrail(
                    layer="policy_gate", code=block.code, turn_id=turn_id, user_id=rt.user.id
                )
            await rt.emit("guardrail_triggered", {"layer": "policy_gate", **block._asdict()})
        return {"approved_tool_calls": approved, "messages": blocked}

    def _route_after_llm(state: GenieState) -> str:
        return "policy_gate" if state["messages"][-1].tool_calls else END

    def _route_after_policy(state: GenieState) -> str:
        return "tools" if state["approved_tool_calls"] else "llm"

    workflow = StateGraph(GenieState)
    workflow.add_node("llm", _llm_node)
    workflow.add_node("policy_gate", _policy_gate_node)
    workflow.add_node("tools", _tools_node)
    workflow.add_edge(START, "llm")
    workflow.add_conditional_edges("llm", _route_after_llm, ["policy_gate", END])
    workflow.add_conditional_edges("policy_gate", _route_after_policy, ["tools", "llm"])
    workflow.add_edge("tools", "llm")
    return workflow.compile(checkpointer=checkpointer or InMemorySaver())


async def run_genie_turn(
    graph: CompiledStateGraph,
    *,
    thread_id: str,
    user_message: str,
    runtime: TurnRuntime,
) -> dict[str, Any]:
    """Run one human turn through the compiled Genie graph, returning final telemetry."""
    owner_id = str(runtime.user.id)
    config: RunnableConfig = {"configurable": {"thread_id": thread_id, "runtime": runtime}}
    previous = (await graph.aget_state(config)).values
    if previous.get("owner_id", owner_id) != owner_id:
        raise ThreadAccessError

    turn_id = previous.get("turn_id", 0) + 1
    inputs: GenieState = {
        "owner_id": owner_id,
        "messages": [HumanMessage(content=user_message)],
        "turn_id": turn_id,
        "steps": 0,
        "approved_tool_calls": [],
    }
    t0 = time.perf_counter()
    await graph.ainvoke(inputs, config=config)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    calls = runtime.telemetry_calls
    actual_costs = [c.actual_cost_usd for c in calls if c.actual_cost_usd is not None]
    telemetry = {
        "turn_id": turn_id,
        "model": calls[-1].model,
        "model_alias": calls[-1].name,
        "provider": calls[-1].provider,
        "tool_calls": runtime.tool_calls_count,
        "latency_ms": latency_ms,
        "input_tokens": sum(c.input_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
        "cached_tokens": sum(c.cached_tokens for c in calls),
        "reasoning_tokens": sum(c.reasoning_tokens for c in calls),
        "estimated_cost_usd": round(sum(c.estimated_cost_usd for c in calls), 8),
        "actual_cost_usd": round(sum(actual_costs), 8) if actual_costs else None,
        "fallback_used": any(c.fallback_used for c in calls),
    }
    emit_event("chat_turn", thread_id=thread_id, **telemetry)
    return telemetry
