"""Explicit LangGraph StateGraph for Genie with Policy Gate and taint tracking.

Uses `InMemorySaver` checkpointer for multi-turn state (single-process MVP);
swap in `AsyncPostgresSaver` for multi-worker / restart-durable production.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.agent.llm_router import LLMCallTelemetry, LLMRouter, extract_text
from app.agent.prompts import (
    STATIC_SYSTEM_PROMPT,
    build_live_state_message,
    compact_old_tool_message,
    format_tool_payload_for_llm,
)
from app.schemas.auth import AuthUser
from app.schemas.commerce import CartResponse
from app.services.memory import DishAffinity
from app.services.telemetry import UsageMeter, emit_event

logger = logging.getLogger(__name__)

MAX_AGENT_STEPS = 8
_CONFIRM_CUE_RE = re.compile(
    r"\b(confirm|place|proceed|go ahead|would you like|shall i|ready)\b|\?",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(r"(₹|rs\.?\s*\d|inr\s*\d)", re.IGNORECASE)
_HV_WARNING_RE = re.compile(
    r"(2,?000|high[- ]value|exceeds?|warning)",
    re.IGNORECASE,
)
_TERMINAL_CONFIRMATION_ERRORS = frozenset(
    {
        "CONFIRMATION_EXPIRED",
        "CONFIRMATION_ALREADY_USED",
        "CONFIRMATION_NOT_FOUND",
        "CART_CHANGED_AFTER_PREVIEW",
        "CONFIRMATION_ADDRESS_CHANGED",
        "RESTAURANT_CLOSED",
        "ALLERGEN_VIOLATION",
        "DIET_VIOLATION",
        "ADDRESS_REQUIRED",
        "CART_EMPTY",
    }
)


class ThreadAccessError(Exception):
    """Raised when a user tries to access an unknown or another user's conversation thread."""


class ThreadBusyError(Exception):
    """Raised when a concurrent turn is already executing on the same thread_id."""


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
    cart: CartResponse
    affinities: Sequence[DishAffinity]
    tools_by_name: dict[str, BaseTool]
    tools: list[BaseTool]
    router: LLMRouter
    model_override: str | None
    event_queue: asyncio.Queue[dict[str, Any] | None]
    tool_calls_count: int = 0
    telemetry_calls: list[LLMCallTelemetry] = field(default_factory=list)


class ThreadRegistry:
    """Bounded LRU/TTL in-memory owner map with per-thread active-turn locking."""

    def __init__(
        self,
        *,
        max_threads: int = 1024,
        ttl_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_threads < 1:
            raise ValueError("max_threads must be >= 1")
        self._max_threads = max_threads
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[str, tuple[UUID, float]] = OrderedDict()
        self._active_turns: set[str] = set()

    def _prune(self, now: float) -> None:
        expired = [
            tid
            for tid, (_owner, last_used) in self._entries.items()
            if tid not in self._active_turns and (now - last_used) >= self._ttl_seconds
        ]
        for tid in expired:
            self._entries.pop(tid, None)
        while len(self._entries) >= self._max_threads:
            evicted = False
            for tid in list(self._entries.keys()):
                if tid not in self._active_turns:
                    self._entries.pop(tid, None)
                    evicted = True
                    break
            if not evicted:
                break

    def claim_or_verify(self, user_id: UUID, thread_id: str | None) -> str:
        """Issue a fresh server UUID or verify an existing server-issued thread's owner."""
        now = self._clock()
        if thread_id is None or not thread_id.strip():
            self._prune(now)
            new_id = str(uuid4())
            self._entries[new_id] = (user_id, now)
            self._entries.move_to_end(new_id)
            return new_id

        clean_id = thread_id.strip()
        entry = self._entries.get(clean_id)
        if entry is None:
            raise ThreadAccessError("Thread not found.")
        owner, last_used = entry
        if clean_id not in self._active_turns and (now - last_used) >= self._ttl_seconds:
            self._entries.pop(clean_id, None)
            raise ThreadAccessError("Thread not found.")
        if owner != user_id:
            raise ThreadAccessError("Thread not found.")
        self._entries[clean_id] = (user_id, now)
        self._entries.move_to_end(clean_id)
        return clean_id

    def try_acquire_turn(self, user_id: UUID, thread_id: str | None) -> str:
        """Claim/verify thread ownership and mark a turn active (409 if already running)."""
        resolved_id = self.claim_or_verify(user_id, thread_id)
        if resolved_id in self._active_turns:
            raise ThreadBusyError("A turn is already in progress for this thread.")
        self._active_turns.add(resolved_id)
        return resolved_id

    def release_turn(self, thread_id: str) -> None:
        self._active_turns.discard(thread_id)
        entry = self._entries.get(thread_id)
        if entry is not None:
            self._entries[thread_id] = (entry[0], self._clock())
            self._entries.move_to_end(thread_id)


def _summarize_tool_result(tool_name: str, parsed: dict[str, Any]) -> str:
    if not parsed.get("ok", False):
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


def _cleared_confirmation_state() -> dict[str, Any]:
    return {
        "pending_confirmation_id": None,
        "pending_total_inr": None,
        "preview_turn_id": None,
        "preview_presented": False,
        "pending_high_value": False,
        "high_value_notice_turn_id": None,
    }


def _looks_like_order_preview(
    text: str,
    *,
    expected_total_inr: int | None,
    requires_high_value: bool,
) -> bool:
    """Require real order-summary details (not 1-word filler) before unlocking place_order."""
    stripped = text.strip()
    if len(stripped) < 12 or len(stripped.split()) < 3:
        return False

    has_confirm_or_currency = bool(
        _CONFIRM_CUE_RE.search(stripped) or _CURRENCY_RE.search(stripped)
    )
    if not has_confirm_or_currency:
        return False

    if expected_total_inr is not None:
        digits = str(expected_total_inr)
        formatted = f"{expected_total_inr:,}"
        total_re = re.compile(rf"(?<!\d)(?:{re.escape(digits)}|{re.escape(formatted)})(?!\d)")
        if not total_re.search(stripped):
            return False
    elif not _CURRENCY_RE.search(stripped):
        return False

    if requires_high_value and not _HV_WARNING_RE.search(stripped):
        return False
    return True


def _build_prompt_messages(
    history: Sequence[BaseMessage],
    live_state_text: str,
) -> list[BaseMessage]:
    """Keep static rules at [0], compact older catalog ToolMessages, inject live state late."""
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
                prompt.append(msg.model_copy(update={"content": stub}))
                continue
        prompt.append(msg)
    if last_human_idx == -1:
        prompt.append(HumanMessage(content=live_state_text))
    return prompt


def _policy_block_message(
    tool_call_id: str,
    code: str,
    message: str,
    *,
    tool_name: str = "place_order",
    details: dict[str, Any] | None = None,
) -> tuple[ToolMessage, dict[str, Any]]:
    payload = {"ok": False, "error_code": code, "message": message, "details": details or {}}
    msg = ToolMessage(
        content=json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
        tool_call_id=tool_call_id,
        name=tool_name,
        status="error",
    )
    event = {
        "event": "guardrail_triggered",
        "data": {"layer": "policy_gate", "code": code, "message": message},
    }
    return msg, event


def build_genie_graph(
    checkpointer: InMemorySaver | None = None,
    *,
    usage_meter: UsageMeter | None = None,
):
    """Compile the explicit LangGraph StateGraph: llm -> policy_gate -> tools -> llm."""
    saver = checkpointer or InMemorySaver()

    async def llm_node(state: GenieState, config: RunnableConfig) -> dict[str, Any]:
        rt: TurnRuntime = config["configurable"]["runtime"]
        thread_id = str(config.get("configurable", {}).get("thread_id", "") or "")
        turn_id = int(state.get("turn_id", 1))
        is_final_step = int(state.get("steps", 0)) >= MAX_AGENT_STEPS - 1
        live_state_text = build_live_state_message(
            rt.user,
            rt.cart,
            rt.affinities,
            pending_confirmation_id=state.get("pending_confirmation_id"),
            pending_high_value=bool(state.get("pending_high_value", False)),
            tainted_by_catalog=bool(state.get("tainted_by_catalog", False)),
        )
        prompt_messages = _build_prompt_messages(state.get("messages", []), live_state_text)

        async def _emit_delta(text: str) -> None:
            await rt.event_queue.put({"event": "text_delta", "data": {"content": text}})

        # Withhold tool definitions on the final step so no unanswered tool_calls get checkpointed.
        step_tools = [] if is_final_step else rt.tools
        chunk, telemetry = await rt.router.stream_turn(
            prompt_messages,
            step_tools,
            model_override=rt.model_override,
            session_id=thread_id or None,
            on_text_delta=_emit_delta,
            user_id=rt.user.id,
        )
        rt.telemetry_calls.append(telemetry)

        raw_tcs = [] if is_final_step else list(getattr(chunk, "tool_calls", None) or [])
        tool_calls = [{**tc, "id": tc.get("id") or str(uuid4())} for tc in raw_tcs]
        addl_kwargs = dict(getattr(chunk, "additional_kwargs", None) or {})
        if is_final_step:
            # Prevent _convert_message_to_dict from replaying unanswered tool_calls next turn.
            addl_kwargs.pop("tool_calls", None)
            addl_kwargs.pop("function_call", None)

        ai_msg = AIMessage(
            content=chunk.content,
            tool_calls=tool_calls,
            invalid_tool_calls=list(getattr(chunk, "invalid_tool_calls", None) or []),
            additional_kwargs=addl_kwargs,
            response_metadata=dict(getattr(chunk, "response_metadata", None) or {}),
            usage_metadata=getattr(chunk, "usage_metadata", None),
        )
        update: dict[str, Any] = {
            "messages": [ai_msg],
            "steps": int(state.get("steps", 0)) + 1,
            "approved_tool_calls": [],
        }
        pending_hv = bool(state.get("pending_high_value", False))
        if (
            not tool_calls
            and state.get("pending_confirmation_id") is not None
            and _looks_like_order_preview(
                extract_text(chunk.content),
                expected_total_inr=state.get("pending_total_inr"),
                requires_high_value=pending_hv,
            )
        ):
            update["preview_presented"] = True
            if pending_hv and state.get("high_value_notice_turn_id") is None:
                update["high_value_notice_turn_id"] = turn_id
        return update

    async def policy_gate_node(state: GenieState, config: RunnableConfig) -> dict[str, Any]:
        """Deterministic Python control-flow gate enforcing checkout & >₹2,000 turn barriers."""
        rt: TurnRuntime = config["configurable"]["runtime"]
        messages = state.get("messages", [])
        if not messages:
            return {"approved_tool_calls": []}
        last = messages[-1]
        tool_calls = list(getattr(last, "tool_calls", None) or [])
        if not tool_calls:
            return {"approved_tool_calls": []}

        turn_id = int(state.get("turn_id", 1))
        preview_turn_id = state.get("preview_turn_id")
        preview_presented = bool(state.get("preview_presented", False))
        pending_conf = state.get("pending_confirmation_id")
        pending_hv = bool(state.get("pending_high_value", False))
        hv_notice_turn = state.get("high_value_notice_turn_id")

        place_order_count = sum(1 for tc in tool_calls if tc.get("name") == "place_order")
        has_unsafe_parallel = place_order_count > 1 or (
            place_order_count == 1
            and any(tc.get("name") in ("preview_order", "add_to_cart") for tc in tool_calls)
        )

        approved: list[dict[str, Any]] = []
        blocked_messages: list[ToolMessage] = []

        async def _record_block(tc_id: str, tool_name: str, code: str, message: str) -> None:
            msg, ev = _policy_block_message(tc_id, code, message, tool_name=tool_name)
            blocked_messages.append(msg)
            if usage_meter is not None:
                usage_meter.record_guardrail(
                    layer="policy_gate",
                    code=code,
                    turn_id=turn_id,
                    user_id=rt.user.id,
                )
            await rt.event_queue.put(ev)

        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("args") or {}
            tc_id = tc.get("id") or str(uuid4())

            if name == "place_order":
                if has_unsafe_parallel:
                    await _record_block(
                        tc_id,
                        name,
                        "POLICY_UNSAFE_PARALLEL_TOOL_CALL",
                        (
                            "place_order cannot be batched with preview_order, add_to_cart, "
                            "or another place_order call."
                        ),
                    )
                    continue

                raw_hv = args.get("high_value_confirmed", False)
                if raw_hv is None:
                    raw_hv = False
                if not isinstance(raw_hv, bool):
                    await _record_block(
                        tc_id,
                        name,
                        "POLICY_INVALID_HIGH_VALUE_FLAG",
                        "high_value_confirmed must be a JSON boolean (true or false).",
                    )
                    continue
                hv_flag = raw_hv is True
                req_conf = args.get("confirmation_id")

                if pending_conf is None or preview_turn_id is None:
                    await _record_block(
                        tc_id,
                        name,
                        "POLICY_PREVIEW_REQUIRED",
                        (
                            "Call preview_order first, show the itemized cart preview to the "
                            "user, and wait for their confirmation in a new turn."
                        ),
                    )
                    continue

                if preview_turn_id >= turn_id:
                    await _record_block(
                        tc_id,
                        name,
                        "POLICY_CHECKOUT_REQUIRES_USER_CONFIRMATION",
                        (
                            "Cannot call place_order in the same turn as preview_order. "
                            "Present the preview and wait for the user's explicit 'yes' next turn."
                        ),
                    )
                    continue

                if not preview_presented:
                    await _record_block(
                        tc_id,
                        name,
                        "POLICY_PREVIEW_NOT_PRESENTED",
                        (
                            "Show the itemized order preview to the user first and wait for "
                            "their confirmation in a new turn before calling place_order."
                        ),
                    )
                    continue

                if req_conf != pending_conf:
                    await _record_block(
                        tc_id,
                        name,
                        "POLICY_CONFIRMATION_MISMATCH",
                        (
                            "confirmation_id does not match the latest preview shown to the user. "
                            "Call preview_order and wait for confirmation."
                        ),
                    )
                    continue

                if pending_hv:
                    if hv_notice_turn is None or hv_notice_turn >= turn_id:
                        await _record_block(
                            tc_id,
                            name,
                            "POLICY_HIGH_VALUE_REQUIRES_USER_CONFIRMATION",
                            (
                                "This order exceeds ₹2,000. Explicitly warn the user and wait "
                                "for a fresh confirmation turn before calling place_order."
                            ),
                        )
                        continue
                    if not hv_flag:
                        await _record_block(
                            tc_id,
                            name,
                            "POLICY_HIGH_VALUE_FLAG_REQUIRED",
                            (
                                "Order exceeds ₹2,000; pass high_value_confirmed=true only after "
                                "the user confirmed the high-value warning."
                            ),
                        )
                        continue

            approved.append(tc)

        update: dict[str, Any] = {"approved_tool_calls": approved}
        if blocked_messages:
            update["messages"] = blocked_messages
        return update

    async def tools_node(state: GenieState, config: RunnableConfig) -> dict[str, Any]:
        rt: TurnRuntime = config["configurable"]["runtime"]
        turn_id = int(state.get("turn_id", 1))
        tainted = bool(state.get("tainted_by_catalog", False))
        conf_state: dict[str, Any] = {
            "preview_turn_id": state.get("preview_turn_id"),
            "preview_presented": bool(state.get("preview_presented", False)),
            "pending_confirmation_id": state.get("pending_confirmation_id"),
            "pending_total_inr": state.get("pending_total_inr"),
            "pending_high_value": bool(state.get("pending_high_value", False)),
            "high_value_notice_turn_id": state.get("high_value_notice_turn_id"),
        }

        tool_messages: list[ToolMessage] = []
        for tc in state.get("approved_tool_calls", []):
            name = tc.get("name", "")
            args = dict(tc.get("args") or {})
            tc_id = tc.get("id") or str(uuid4())
            tool = rt.tools_by_name.get(name)

            rt.tool_calls_count += 1
            await rt.event_queue.put({"event": "tool_start", "data": {"tool": name, "args": args}})

            t0 = time.perf_counter()
            if tool is None:
                parsed: dict[str, Any] = {
                    "ok": False,
                    "error_code": "UNKNOWN_TOOL",
                    "message": f"Unknown tool: {name}",
                    "details": {},
                }
            else:
                try:
                    raw_out = await tool.ainvoke(args)
                    loaded = json.loads(raw_out) if isinstance(raw_out, str) else dict(raw_out)
                    parsed = loaded if isinstance(loaded, dict) else {"ok": True, "result": loaded}
                except Exception:
                    logger.warning("Tool execution error for %s.", name, exc_info=False)
                    parsed = {
                        "ok": False,
                        "error_code": "TOOL_EXECUTION_ERROR",
                        "message": "Tool call failed.",
                        "details": {},
                    }
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            ok = bool(parsed.get("ok", False))
            # All 8 MCP tools may return catalog/restaurant metadata or safe_alternatives.
            tainted = True

            # Update server-tracked confirmation state machine.
            if ok and name == "preview_order":
                conf_state.update(
                    {
                        "pending_confirmation_id": parsed.get("confirmation_id"),
                        "pending_total_inr": (
                            int(parsed["total_inr"])
                            if isinstance(parsed.get("total_inr"), int | float)
                            else None
                        ),
                        "preview_turn_id": turn_id,
                        "preview_presented": False,
                        "pending_high_value": bool(
                            parsed.get("requires_high_value_confirmation", False)
                        ),
                        # Only stamped in llm_node once the assistant actually warns about >₹2,000.
                        "high_value_notice_turn_id": None,
                    }
                )
            elif not ok and name == "preview_order":
                conf_state.update(_cleared_confirmation_state())
            elif ok and name == "add_to_cart":
                # Any cart mutation invalidates prior preview confirmation.
                conf_state.update(_cleared_confirmation_state())
                cart_payload = {k: v for k, v in parsed.items() if k != "ok"}
                try:
                    rt.cart = CartResponse.model_validate(cart_payload)
                except Exception:
                    pass
                await rt.event_queue.put({"event": "cart_updated", "data": cart_payload})
            elif ok and name == "place_order":
                conf_state.update(_cleared_confirmation_state())
                empty_cart_payload = {
                    "restaurant": None,
                    "items": [],
                    "subtotal_inr": 0,
                    "total_inr": 0,
                    "prep_time_minutes": None,
                    "eta_minutes": None,
                    "exceeds_budget": False,
                    "user_budget_inr": rt.user.default_budget,
                    "requires_high_value_confirmation": False,
                }
                rt.cart = CartResponse.model_validate(empty_cart_payload)
                await rt.event_queue.put(
                    {
                        "event": "order_placed",
                        "data": {k: v for k, v in parsed.items() if k != "ok"},
                    }
                )
                await rt.event_queue.put({"event": "cart_updated", "data": empty_cart_payload})
            elif not ok:
                err_code = str(parsed.get("error_code", "ERROR"))
                if name == "place_order" and err_code == "HIGH_VALUE_CONFIRMATION_REQUIRED":
                    conf_state["pending_high_value"] = True
                    conf_state["high_value_notice_turn_id"] = None
                elif name == "place_order" and err_code in _TERMINAL_CONFIRMATION_ERRORS:
                    conf_state.update(_cleared_confirmation_state())
                await rt.event_queue.put(
                    {
                        "event": "guardrail_triggered",
                        "data": {
                            "layer": "mcp_service",
                            "code": err_code,
                            "message": str(parsed.get("message", "")),
                        },
                    }
                )

            await rt.event_queue.put(
                {
                    "event": "tool_result",
                    "data": {
                        "tool": name,
                        "ok": ok,
                        "summary": _summarize_tool_result(name, parsed),
                        "data": {k: v for k, v in parsed.items() if k != "ok"},
                        "latency_ms": latency_ms,
                    },
                }
            )
            tool_messages.append(
                ToolMessage(
                    content=format_tool_payload_for_llm(name, parsed),
                    tool_call_id=tc_id,
                    name=name,
                    status="success" if ok else "error",
                )
            )

        return {
            "messages": tool_messages,
            "tainted_by_catalog": tainted,
            **conf_state,
            "approved_tool_calls": [],
        }

    def route_after_llm(state: GenieState) -> str:
        messages = state.get("messages", [])
        if not messages:
            return END
        last = messages[-1]
        if int(state.get("steps", 0)) >= MAX_AGENT_STEPS:
            return END
        if getattr(last, "tool_calls", None):
            return "policy_gate"
        return END

    def route_after_policy(state: GenieState) -> str:
        if state.get("approved_tool_calls"):
            return "tools"
        return "llm"

    workflow = StateGraph(GenieState)
    workflow.add_node("llm", llm_node)
    workflow.add_node("policy_gate", policy_gate_node)
    workflow.add_node("tools", tools_node)
    workflow.add_edge(START, "llm")
    workflow.add_conditional_edges("llm", route_after_llm, {"policy_gate": "policy_gate", END: END})
    workflow.add_conditional_edges(
        "policy_gate",
        route_after_policy,
        {"tools": "tools", "llm": "llm"},
    )
    workflow.add_edge("tools", "llm")
    return workflow.compile(checkpointer=saver)


async def run_genie_turn(
    graph: Any,
    *,
    thread_id: str,
    user_message: str,
    runtime: TurnRuntime,
) -> dict[str, Any]:
    """Run one human turn through the compiled Genie graph, returning final telemetry."""
    config: RunnableConfig = {"configurable": {"thread_id": thread_id, "runtime": runtime}}
    snapshot = await graph.aget_state(config)
    prev_values = snapshot.values if snapshot and snapshot.values else {}
    prev_owner = prev_values.get("owner_id")
    if prev_owner is not None and prev_owner != str(runtime.user.id):
        raise ThreadAccessError("Thread not found.")

    next_turn_id = int(prev_values.get("turn_id", 0)) + 1

    inputs: GenieState = {
        "owner_id": str(runtime.user.id),
        "messages": [HumanMessage(content=user_message)],
        "turn_id": next_turn_id,
        "steps": 0,
        "approved_tool_calls": [],
    }
    t0 = time.perf_counter()
    await graph.ainvoke(inputs, config=config)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    last_call = runtime.telemetry_calls[-1] if runtime.telemetry_calls else None
    in_tokens = sum(c.input_tokens for c in runtime.telemetry_calls)
    out_tokens = sum(c.output_tokens for c in runtime.telemetry_calls)
    cached_tokens = sum(c.cached_tokens for c in runtime.telemetry_calls)
    reasoning_tokens = sum(c.reasoning_tokens for c in runtime.telemetry_calls)
    total_cost = round(sum(c.estimated_cost_usd for c in runtime.telemetry_calls), 8)
    fallback_used = any(c.fallback_used for c in runtime.telemetry_calls)

    actual_costs = [
        c.actual_cost_usd for c in runtime.telemetry_calls if c.actual_cost_usd is not None
    ]
    actual_cost_usd = round(sum(actual_costs), 8) if actual_costs else None
    result = {
        "turn_id": next_turn_id,
        "model": last_call.model if last_call else "",
        "model_alias": last_call.name if last_call else "",
        "provider": last_call.provider if last_call else "",
        "tool_calls": runtime.tool_calls_count,
        "latency_ms": total_ms,
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
        "estimated_cost_usd": total_cost,
        "actual_cost_usd": actual_cost_usd,
        "fallback_used": fallback_used,
    }
    emit_event(
        "chat_turn",
        thread_id=thread_id,
        turn_id=next_turn_id,
        model=result["model"],
        provider=result["provider"],
        tool_calls=result["tool_calls"],
        latency_ms=total_ms,
        input_tokens=in_tokens,
        output_tokens=out_tokens,
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
        estimated_cost_usd=total_cost,
        actual_cost_usd=actual_cost_usd,
        fallback_used=fallback_used,
    )
    return result
