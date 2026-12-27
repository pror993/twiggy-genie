"""Lean native MCP 2.x Streamable HTTP -> LangChain StructuredTool adapter.

DESIGN NOTE (why not langchain-mcp-adapters):
Our server uses `mcp>=2.4.1,<3` (`MCPServer`, `Client`, `httpx2`).
- `langchain-mcp-adapters>=0.3.2` pins `mcp>=1.24.0,<2.0.0`, forcing a downgrade
  that breaks `app/mcp/server.py` and `tests/test_mcp*.py`.
- `langchain-mcp-adapters==0.3.1` crashes on import with `mcp==2.4.1`
  (`ImportError: cannot import name 'RequestContext' from 'mcp.shared.context'`).
- `langchain[mcp]` pulls in `fastmcp` plus ~80 transitive packages.

This small wrapper uses `mcp.client.streamable_http.streamable_http_client` +
`ClientSession` directly over in-process `httpx2.ASGITransport` with zero extra
dependencies, opening one persistent session per user turn.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, Literal

import httpx2
from langchain_core.tools import StructuredTool
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, Field, create_model
from starlette.types import ASGIApp

from app.config import Settings

logger = logging.getLogger(__name__)

# Must include port so `127.0.0.1:*` satisfies TransportSecuritySettings.
INTERNAL_MCP_URL = "http://127.0.0.1:8000/mcp"


def resolve_internal_mcp_url(settings: Settings) -> str:
    """Derive an in-process /mcp URL whose Host header satisfies MCP_ALLOWED_HOSTS.

    TransportSecurityMiddleware checks exact match against allowed_hosts, or `base:*`
    when a numeric port is present. Only wildcard `:*` entries get `:8000` appended;
    bare hostnames (e.g. `twiggy-genie.fly.dev`) must stay portless to avoid HTTP 421.
    """
    allowed = settings.mcp_allowed_hosts_list
    if not allowed:
        return INTERNAL_MCP_URL

    # Prefer loopback entries when present so internal calls always match local defaults.
    selected = allowed[0]
    for entry in allowed:
        lower = entry.lower()
        if lower.startswith(("127.0.0.1", "localhost", "[::1]")):
            selected = entry
            break

    if selected.endswith(":*"):
        host = selected[:-2]
        if host.startswith("*."):
            host = f"internal.{host[2:]}"
        return f"http://{host}:8000/mcp"

    if selected.startswith("*."):
        host = f"internal.{selected[2:]}"
        return f"http://{host}/mcp"

    return f"http://{selected}/mcp"


def _json_schema_to_python_type(schema: dict[str, Any]) -> Any:
    """Convert a JSON Schema field definition into a Python typing annotation."""
    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        return Literal[tuple(schema["enum"])]  # type: ignore[valid-type]

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        non_null = [s for s in schema["anyOf"] if s.get("type") != "null"]
        has_null = len(non_null) < len(schema["anyOf"])
        if len(non_null) == 1:
            inner = _json_schema_to_python_type(non_null[0])
            return inner | None if has_null else inner
        return Any

    schema_type = schema.get("type")
    if schema_type == "string":
        return str
    if schema_type == "integer":
        return int
    if schema_type == "number":
        return float
    if schema_type == "boolean":
        return bool
    if schema_type == "array":
        item_schema = schema.get("items") or {}
        item_type = _json_schema_to_python_type(item_schema)
        return list[item_type]  # type: ignore[valid-type]
    if schema_type == "object":
        return dict[str, Any]
    return Any


def _build_args_model(tool_name: str, input_schema: dict[str, Any] | None) -> type[BaseModel]:
    schema = input_schema or {}
    properties: dict[str, dict[str, Any]] = schema.get("properties") or {}
    required: set[str] = set(schema.get("required") or ())

    fields: dict[str, Any] = {}
    for field_name, prop_schema in properties.items():
        py_type = _json_schema_to_python_type(prop_schema)
        description = prop_schema.get("description")
        if field_name in required:
            fields[field_name] = (py_type, Field(..., description=description))
        else:
            default = prop_schema.get("default", None)
            # Allow explicit None from LLMs on optional args (stripped before session.call_tool).
            if py_type is not Any and "anyOf" not in prop_schema:
                py_type = py_type | None
            fields[field_name] = (py_type, Field(default=default, description=description))
    return create_model(f"{tool_name}_Args", **fields)


def _extract_result_json(result: Any) -> str:
    is_error = bool(getattr(result, "is_error", False))
    structured = getattr(result, "structured_content", None)

    if is_error:
        if isinstance(structured, dict) and "error_code" in structured:
            return json.dumps(structured, ensure_ascii=False)
        return json.dumps(
            {
                "ok": False,
                "error_code": "MCP_TOOL_ERROR",
                "message": "Tool call failed.",
                "details": {},
            }
        )

    if isinstance(structured, dict):
        return json.dumps(structured, ensure_ascii=False)
    if structured is not None:
        return json.dumps({"ok": True, "result": structured}, ensure_ascii=False)

    content = getattr(result, "content", None) or []
    texts: list[str] = []
    for block in content:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            texts.append(text)
    if texts:
        joined = "\n".join(texts)
        try:
            parsed = json.loads(joined)
        except json.JSONDecodeError:
            return json.dumps({"ok": True, "message": joined}, ensure_ascii=False)
        if isinstance(parsed, dict):
            return json.dumps(parsed, ensure_ascii=False)
        return json.dumps({"ok": True, "result": parsed}, ensure_ascii=False)
    return json.dumps({"ok": True})


async def load_session_tools(
    session: ClientSession,
    *,
    handle_tool_errors: bool = True,
) -> list[StructuredTool]:
    """Load all tools from an active MCP ClientSession as LangChain StructuredTools."""
    listed = await session.list_tools()
    tools: list[StructuredTool] = []

    for mcp_tool in listed.tools:
        args_model = _build_args_model(mcp_tool.name, getattr(mcp_tool, "input_schema", None))

        def _make_coroutine(name: str):
            async def _invoke(**kwargs: Any) -> str:
                # Omit explicit None values so MCP server defaults apply cleanly.
                cleaned = {k: v for k, v in kwargs.items() if v is not None}
                try:
                    res = await session.call_tool(name, cleaned)
                    return _extract_result_json(res)
                except Exception:
                    if not handle_tool_errors:
                        raise
                    logger.warning("MCP tool invocation failed for %s.", name, exc_info=False)
                    return json.dumps(
                        {
                            "ok": False,
                            "error_code": "MCP_TOOL_ERROR",
                            "message": "Tool call failed.",
                            "details": {},
                        }
                    )

            return _invoke

        tools.append(
            StructuredTool.from_function(
                coroutine=_make_coroutine(mcp_tool.name),
                name=mcp_tool.name,
                description=mcp_tool.description or f"MCP tool: {mcp_tool.name}",
                args_schema=args_model,
            )
        )
    return tools


@asynccontextmanager
async def open_inprocess_mcp_tools(
    mcp_asgi_app: ASGIApp,
    bearer_token: str,
    *,
    mcp_url: str = INTERNAL_MCP_URL,
    handle_tool_errors: bool = True,
) -> AsyncIterator[list[StructuredTool]]:
    """Open ONE persistent Streamable HTTP MCP session over in-process ASGITransport."""
    headers = {"Authorization": f"Bearer {bearer_token}"}
    body_exc: BaseException | None = None
    stack = AsyncExitStack()
    try:
        http_client = await stack.enter_async_context(
            httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=mcp_asgi_app),
                headers=headers,
                timeout=30.0,
            )
        )
        read_stream, write_stream = await stack.enter_async_context(
            streamable_http_client(
                mcp_url,
                http_client=http_client,
                terminate_on_close=True,
            )
        )
        session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()
        yield await load_session_tools(session, handle_tool_errors=handle_tool_errors)
    except BaseException as exc:
        body_exc = exc
        raise
    finally:
        try:
            await stack.aclose()
        except Exception:
            # Suppress teardown-only errors (e.g. terminate_on_close DELETE after JWT expiry)
            # without hiding exceptions raised during the turn itself.
            if body_exc is None:
                logger.warning("Suppressed error while closing in-process MCP session.")
