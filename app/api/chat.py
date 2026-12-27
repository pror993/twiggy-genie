"""SSE streaming chat endpoint powered by LangGraph Genie + in-process /mcp."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agent.graph import (
    ThreadAccessError,
    ThreadBusyError,
    ThreadRegistry,
    TurnRuntime,
    run_genie_turn,
)
from app.agent.llm_router import (
    InvalidModelOverrideError,
    LLMRouter,
    NoAvailableModelError,
)
from app.agent.mcp_tools import open_inprocess_mcp_tools, resolve_internal_mcp_url
from app.auth.deps import get_bearer_user_for_stream
from app.schemas.auth import AuthUser
from app.services.cart import view_cart
from app.services.memory import load_user_preferences
from app.services.telemetry import emit_event

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])

_STREAM_HEADERS = {
    "Cache-Control": "no-store",
    "X-Accel-Buffering": "no",
}


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, max_length=128)
    model_override: str | None = Field(default=None, max_length=128)

    @field_validator("message")
    @classmethod
    def _reject_blank_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank.")
        return stripped


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat")
async def chat_stream(
    request: Request,
    payload: ChatRequest,
    auth: Annotated[tuple[AuthUser, str], Depends(get_bearer_user_for_stream)],
) -> StreamingResponse:
    """Stream a multi-turn Genie ordering conversation over SSE."""
    user, bearer_token = auth
    router_svc: LLMRouter = request.app.state.llm_router
    registry: ThreadRegistry = request.app.state.thread_registry
    graph = request.app.state.genie_graph
    pool = request.app.state.db_pool
    mcp_asgi_app = request.app.state.mcp_asgi_app
    mcp_url = resolve_internal_mcp_url(request.app.state.settings)

    if not router_svc.configured_models:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No LLM provider configured.",
        )

    if payload.model_override is not None:
        if payload.model_override not in router_svc.configured_models:
            allowed = ", ".join(router_svc.configured_models)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unknown model_override {payload.model_override!r}. Allowed: {allowed}.",
            )

    try:
        thread_id = registry.try_acquire_turn(user.id, payload.thread_id)
    except ThreadAccessError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found.",
        ) from exc
    except ThreadBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    try:
        # Short-lived DB read before opening SSE so no Session pooler slot is pinned.
        async with pool.connection() as conn:
            cart_snapshot = await view_cart(conn, user)
            affinities = await load_user_preferences(conn, user, limit=5)

        state_snap = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        prev_turn = int((state_snap.values or {}).get("turn_id", 0)) if state_snap else 0
        next_turn = prev_turn + 1
        active_model = router_svc.preview_next_model(payload.model_override)
    except BaseException:
        registry.release_turn(thread_id)
        raise

    async def _event_stream() -> AsyncIterator[str]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _run_turn_task() -> dict[str, Any]:
            try:
                async with open_inprocess_mcp_tools(
                    mcp_asgi_app,
                    bearer_token,
                    mcp_url=mcp_url,
                    handle_tool_errors=True,
                ) as tools:
                    runtime = TurnRuntime(
                        user=user,
                        cart=cart_snapshot,
                        affinities=affinities,
                        tools=tools,
                        tools_by_name={t.name: t for t in tools},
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

        yield _format_sse(
            "session",
            {
                "thread_id": thread_id,
                "turn_id": next_turn,
                "active_model": active_model,
            },
        )
        task = asyncio.create_task(_run_turn_task())
        stream_status = "disconnected"
        try:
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
                yield _format_sse(item["event"], item["data"])

            if task.done() and not task.cancelled():
                telemetry = task.result()
                stream_status = "ok"
                yield _format_sse("telemetry", telemetry)
                yield _format_sse(
                    "done",
                    {"thread_id": thread_id, "turn_id": telemetry["turn_id"], "status": "ok"},
                )
        except (NoAvailableModelError, InvalidModelOverrideError) as exc:
            stream_status = "error"
            yield _format_sse("error", {"code": "LLM_UNAVAILABLE", "message": str(exc)})
            yield _format_sse(
                "done",
                {"thread_id": thread_id, "turn_id": next_turn, "status": "error"},
            )
        except asyncio.CancelledError:
            stream_status = "cancelled"
            raise
        except Exception:
            stream_status = "error"
            logger.exception("Unhandled error during /api/chat stream.")
            yield _format_sse(
                "error",
                {"code": "CHAT_ERROR", "message": "Unable to complete chat turn."},
            )
            yield _format_sse(
                "done",
                {"thread_id": thread_id, "turn_id": next_turn, "status": "error"},
            )
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task
            elif not task.cancelled():
                with suppress(Exception):
                    _ = task.exception()
            registry.release_turn(thread_id)
            emit_event(
                "chat_stream_end",
                thread_id=thread_id,
                turn_id=next_turn,
                status=stream_status,
            )

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers=_STREAM_HEADERS,
    )
