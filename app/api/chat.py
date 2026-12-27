"""SSE streaming chat endpoint powered by LangGraph Genie + in-process /mcp."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import suppress
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.agent.graph import TurnRuntime, load_transcript, run_genie_turn
from app.agent.llm_router import LLMRouter, NoAvailableModelError
from app.agent.mcp_tools import open_inprocess_mcp_tools, resolve_internal_mcp_url
from app.agent.threads import ThreadAccessError, ThreadBusyError, ThreadRegistry
from app.api.sse import SSEResponse, format_sse
from app.auth.deps import BearerToken, CurrentUser
from app.services.cart import view_cart
from app.services.memory import load_user_preferences
from app.services.telemetry import emit_event

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    thread_id: str | None = Field(default=None, max_length=128)
    model_override: str | None = Field(default=None, max_length=128)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatHistoryResponse(BaseModel):
    thread_id: str
    messages: list[ChatMessage]


async def _chat_turn(
    request: Request,
    payload: ChatRequest,
    user: CurrentUser,
) -> AsyncGenerator[str]:
    """Hold the conversation's turn lock until the response has finished or been aborted."""
    registry: ThreadRegistry = request.app.state.thread_registry
    try:
        thread_id = registry.try_acquire_turn(user.id, payload.thread_id)
    except ThreadAccessError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ThreadBusyError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    try:
        yield thread_id
    finally:
        registry.release_turn(thread_id)


@router.get("/chat/{thread_id}")
async def read_chat_history(
    request: Request,
    thread_id: str,
    user: CurrentUser,
) -> ChatHistoryResponse:
    """Return a thread's visible messages; 404 once the in-memory thread has expired."""
    registry: ThreadRegistry = request.app.state.thread_registry
    try:
        registry.verify(user.id, thread_id)
    except ThreadAccessError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    messages = await load_transcript(request.app.state.genie_graph, thread_id)
    return ChatHistoryResponse(thread_id=thread_id, messages=messages)


@router.post("/chat")
async def chat_stream(
    request: Request,
    payload: ChatRequest,
    user: CurrentUser,
    bearer_token: BearerToken,
    thread_id: Annotated[str, Depends(_chat_turn)],
) -> SSEResponse:
    """Stream a multi-turn Genie ordering conversation over SSE."""
    router_svc: LLMRouter = request.app.state.llm_router
    graph = request.app.state.genie_graph
    pool = request.app.state.db_pool
    mcp_asgi_app = request.app.state.mcp_asgi_app
    mcp_url = resolve_internal_mcp_url(request.app.state.settings)

    if not router_svc.configured_models:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No LLM provider configured.",
        )

    if payload.model_override not in (None, *router_svc.configured_models):
        allowed = ", ".join(router_svc.configured_models)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unknown model_override {payload.model_override!r}. Allowed: {allowed}.",
        )

    # Read before streaming so the turn holds no pooled connection while the model runs.
    async with pool.connection() as conn:
        cart_snapshot = await view_cart(conn, user)
        affinities = await load_user_preferences(conn, user, limit=5)

    state_snap = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    next_turn = state_snap.values.get("turn_id", 0) + 1
    active_model = router_svc.preview_next_model(payload.model_override)

    async def _event_stream() -> AsyncGenerator[str]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _run_turn_task() -> dict[str, Any]:
            try:
                async with open_inprocess_mcp_tools(
                    mcp_asgi_app,
                    bearer_token,
                    mcp_url=mcp_url,
                ) as tools:
                    runtime = TurnRuntime(
                        user=user,
                        cart=cart_snapshot,
                        affinities=affinities,
                        tools=tools,
                        router=router_svc,
                        model_override=payload.model_override,
                        event_queue=queue,
                    )
                    return await run_genie_turn(
                        graph,
                        thread_id=thread_id,
                        user_message=payload.message,
                        runtime=runtime,
                    )
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(_run_turn_task())
        stream_status = "disconnected"
        try:
            yield format_sse(
                "session",
                {"thread_id": thread_id, "turn_id": next_turn, "active_model": active_model},
            )
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=1.0)
                except TimeoutError:
                    if task.done() and queue.empty():
                        break
                    continue
                if item is None:
                    # Wait for task transition to done before reading task.result().
                    await task
                    break
                yield format_sse(item["event"], item["data"])

            if task.done() and not task.cancelled():
                telemetry = task.result()
                stream_status = "ok"
                yield format_sse("telemetry", telemetry)
                yield format_sse(
                    "done",
                    {"thread_id": thread_id, "turn_id": telemetry["turn_id"], "status": "ok"},
                )
        except NoAvailableModelError as exc:
            stream_status = "error"
            yield format_sse("error", {"code": "LLM_UNAVAILABLE", "message": str(exc)})
            yield format_sse(
                "done",
                {"thread_id": thread_id, "turn_id": next_turn, "status": "error"},
            )
        except asyncio.CancelledError:
            stream_status = "cancelled"
            raise
        except Exception:
            stream_status = "error"
            logger.exception("Unhandled error during /api/chat stream.")
            yield format_sse(
                "error",
                {"code": "CHAT_ERROR", "message": "Unable to complete chat turn."},
            )
            yield format_sse(
                "done",
                {"thread_id": thread_id, "turn_id": next_turn, "status": "error"},
            )
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task
            emit_event(
                "chat_stream_end",
                thread_id=thread_id,
                turn_id=next_turn,
                status=stream_status,
            )

    return SSEResponse(_event_stream())
