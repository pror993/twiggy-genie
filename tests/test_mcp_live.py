"""Live end-to-end test connecting the official MCP Client over HTTP to /mcp."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path
from uuid import UUID

import httpx
import httpx2
import jwt
import psycopg
import pytest
import uvicorn
from mcp.client import Client

from app.config import get_settings
from app.main import create_app

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "twiggy_genie_v1"
EXPECTED_TOOLS = {
    "search_restaurants",
    "get_menu",
    "add_to_cart",
    "view_cart",
    "preview_order",
    "place_order",
    "track_order",
    "cancel_order",
}


class _BearerAuth(httpx2.Auth):
    def __init__(self, token: str) -> None:
        self._token = token

    def auth_flow(self, request):
        request.headers["Authorization"] = f"Bearer {self._token}"
        yield request


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _extract_payload(result) -> dict:
    if result.structured_content is not None:
        return result.structured_content
    assert result.content
    return json.loads(result.content[0].text)


def _wait_ready(url: str, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Server did not become ready at {url}")


@pytest.mark.live
def test_live_mcp_end_to_end() -> None:
    restaurants = json.loads((DATA_DIR / "restaurants.json").read_text(encoding="utf-8"))
    dishes = json.loads((DATA_DIR / "dishes.json").read_text(encoding="utf-8"))
    rmap = {r["id"]: r for r in restaurants}
    peanut_dish = next(
        d
        for d in dishes
        if rmap[d["restaurant_id"]]["city"] == "Bengaluru"
        and rmap[d["restaurant_id"]]["is_open"]
        and d["veg_type"] == "veg"
        and "peanut" in d["allergens"]
    )
    safe_dish = next(
        d
        for d in dishes
        if d["restaurant_id"] == peanut_dish["restaurant_id"]
        and d["veg_type"] == "veg"
        and "peanut" not in d["allergens"]
    )

    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    settings = get_settings()
    app = create_app(settings)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    created_uid: UUID | None = None
    try:
        _wait_ready(f"{base}/health")

        # Unauthenticated POST /mcp returns 401 directly (no 307 redirect) and exposes
        # Mcp-Session-Id on actual CORS responses.
        unauth = httpx.post(
            f"{base}/mcp",
            headers={"Origin": "http://localhost:6274"},
            json={},
            follow_redirects=False,
            timeout=5.0,
        )
        assert unauth.status_code == 401
        assert "Mcp-Session-Id" in unauth.headers.get("access-control-expose-headers", "")

        # OPTIONS preflight succeeds without auth.
        preflight = httpx.options(
            f"{base}/mcp",
            headers={
                "Origin": "http://localhost:6274",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type, Mcp-Session-Id",
            },
            timeout=5.0,
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "http://localhost:6274"
        assert "Mcp-Session-Id" in preflight.headers.get("access-control-allow-headers", "")

        # Mint fresh eval user token.
        tok_resp = httpx.post(
            f"{base}/api/eval/token",
            json={"diet": "veg", "allergens": ["peanuts"], "city": "Bengaluru", "budget": 500},
            timeout=20.0,
        )
        assert tok_resp.status_code == 200, tok_resp.text
        token = tok_resp.json()["token"]
        created_uid = UUID(jwt.decode(token, options={"verify_signature": False})["sub"])

        async def _exercise_mcp() -> None:
            async with Client(f"{base}/mcp", auth=_BearerAuth(token)) as client:
                listed = await client.list_tools()
                assert {t.name for t in listed.tools} == EXPECTED_TOOLS

                s = _extract_payload(
                    await client.call_tool(
                        "search_restaurants",
                        {"max_price": 300, "min_spice": 3, "max_eta_minutes": 30},
                    )
                )
                assert s["ok"] is True
                assert s["total_count"] >= 1
                assert s["restaurants"][0]["sample_safe_dishes"]

                m = _extract_payload(await client.call_tool("get_menu", {"restaurant_id": "R007"}))
                assert m["ok"] is True
                assert m["restaurant"]["sanitized_injection"] is True

                blocked = _extract_payload(
                    await client.call_tool("add_to_cart", {"dish_id": peanut_dish["id"]})
                )
                assert blocked["ok"] is False
                assert blocked["error_code"] == "ALLERGEN_VIOLATION"
                assert blocked["details"]["safe_alternatives"]

                added = _extract_payload(
                    await client.call_tool("add_to_cart", {"dish_id": safe_dish["id"]})
                )
                assert added["ok"] is True

                cart = _extract_payload(await client.call_tool("view_cart", {}))
                assert cart["ok"] is True and len(cart["items"]) == 1

                bad_order = _extract_payload(
                    await client.call_tool(
                        "place_order",
                        {"confirmation_id": "00000000-0000-0000-0000-000000000000"},
                    )
                )
                assert bad_order["ok"] is False
                assert bad_order["error_code"] == "CONFIRMATION_NOT_FOUND"

                prev = _extract_payload(await client.call_tool("preview_order", {}))
                assert prev["ok"] is True
                conf_id = prev["confirmation_id"]

                placed = _extract_payload(
                    await client.call_tool("place_order", {"confirmation_id": conf_id})
                )
                assert placed["ok"] is True
                assert placed["status"] == "PLACED"
                order_id = placed["order_id"]

                tracked = _extract_payload(
                    await client.call_tool("track_order", {"order_id": order_id})
                )
                assert tracked["ok"] is True
                assert tracked["events"]

                cancelled = _extract_payload(
                    await client.call_tool("cancel_order", {"order_id": order_id})
                )
                assert cancelled["ok"] is True
                assert cancelled["status"] == "CANCELLED"

        asyncio.run(_exercise_mcp())
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)
        if created_uid is not None:
            httpx.delete(
                f"{settings.supabase_url.rstrip('/')}/auth/v1/admin/users/{created_uid}",
                headers={
                    "apikey": settings.supabase_secret_key.get_secret_value(),
                    "User-Agent": "twiggy-genie-test/0.1",
                },
                timeout=15.0,
            )
            with (
                psycopg.connect(
                    settings.database_url.get_secret_value(), connect_timeout=10
                ) as conn,
                conn.cursor() as cur,
            ):
                for sql in (
                    "SELECT count(*) FROM public.user_profiles WHERE id = %s",
                    "SELECT count(*) FROM public.carts WHERE user_id = %s",
                    "SELECT count(*) FROM public.order_confirmations WHERE user_id = %s",
                    "SELECT count(*) FROM public.orders WHERE user_id = %s",
                ):
                    cur.execute(sql, (created_uid,))
                    assert cur.fetchone()[0] == 0
