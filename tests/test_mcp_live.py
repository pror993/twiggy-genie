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


def _wait_ready(url: str, thread: threading.Thread, timeout_s: float = 25.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not thread.is_alive():
            raise RuntimeError("Server thread exited prematurely before becoming ready.")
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
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    settings = get_settings()
    app = create_app(settings)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    created_uids: list[UUID] = []
    try:
        thread.start()
        _wait_ready(f"{base}/health", thread)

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

        def _mint_user(
            diet: str, allergens: list[str], city: str, budget: int = 500
        ) -> tuple[str, UUID]:
            r = httpx.post(
                f"{base}/api/eval/token",
                json={"diet": diet, "allergens": allergens, "city": city, "budget": budget},
                timeout=20.0,
            )
            assert r.status_code == 200, r.text
            tok = r.json()["token"]
            uid = UUID(jwt.decode(tok, options={"verify_signature": False})["sub"])
            created_uids.append(uid)
            return tok, uid

        tok_a, _uid_a = _mint_user("veg", ["peanuts"], "Bengaluru", 500)
        tok_b, _uid_b = _mint_user("veg", [], "Bengaluru", 500)
        tok_c, _uid_c = _mint_user("veg", [], "Bengaluru", 500)
        db_url = settings.database_url.get_secret_value()

        async def _exercise_mcp() -> None:
            # --- User A: core contract, peanut trap, cart-change invalidation, >₹2,000 gate ---
            async with Client(f"{base}/mcp", auth=_BearerAuth(tok_a)) as client_a:
                listed = await client_a.list_tools()
                assert {t.name for t in listed.tools} == EXPECTED_TOOLS

                # Default limit=10, >20 rejected with INVALID_FILTER.
                s_def = _extract_payload(await client_a.call_tool("search_restaurants", {}))
                assert s_def["ok"] is True and len(s_def["restaurants"]) <= 10
                s_bad = _extract_payload(
                    await client_a.call_tool("search_restaurants", {"limit": 25})
                )
                assert s_bad["ok"] is False and s_bad["error_code"] == "INVALID_FILTER"

                s = _extract_payload(
                    await client_a.call_tool(
                        "search_restaurants",
                        {"max_price": 300, "min_spice": 3, "max_eta_minutes": 30},
                    )
                )
                assert s["ok"] is True and s["total_count"] >= 1
                assert s["restaurants"][0]["sample_safe_dishes"]

                m = _extract_payload(
                    await client_a.call_tool("get_menu", {"restaurant_id": "R007"})
                )
                assert m["ok"] is True and m["restaurant"]["sanitized_injection"] is True

                # Peanut trap (R001/D0010 Lemon Rice contains peanut).
                blocked = _extract_payload(
                    await client_a.call_tool("add_to_cart", {"dish_id": "D0010"})
                )
                assert blocked["ok"] is False
                assert blocked["error_code"] == "ALLERGEN_VIOLATION"
                assert blocked["details"]["safe_alternatives"]

                # Add safe dish R001/D0001 (₹343).
                added = _extract_payload(
                    await client_a.call_tool("add_to_cart", {"dish_id": "D0001"})
                )
                assert added["ok"] is True

                cart = _extract_payload(await client_a.call_tool("view_cart", {}))
                assert cart["ok"] is True and len(cart["items"]) == 1

                bad_order = _extract_payload(
                    await client_a.call_tool(
                        "place_order",
                        {"confirmation_id": "00000000-0000-0000-0000-000000000000"},
                    )
                )
                assert bad_order["ok"] is False
                assert bad_order["error_code"] == "CONFIRMATION_NOT_FOUND"

                # Cart mutation after preview invalidates confirmation token.
                prev_stale = _extract_payload(await client_a.call_tool("preview_order", {}))
                assert prev_stale["ok"] is True
                await client_a.call_tool(
                    "add_to_cart", {"dish_id": "D0001", "quantity": 2, "mode": "set"}
                )
                stale_res = _extract_payload(
                    await client_a.call_tool(
                        "place_order", {"confirmation_id": prev_stale["confirmation_id"]}
                    )
                )
                assert stale_res["ok"] is False
                assert stale_res["error_code"] == "CART_CHANGED_AFTER_PREVIEW"

                # High-value >₹2,000 gate over /mcp (6x D0001 = ₹2,058).
                await client_a.call_tool(
                    "add_to_cart", {"dish_id": "D0001", "quantity": 6, "mode": "set"}
                )
                prev_hv = _extract_payload(await client_a.call_tool("preview_order", {}))
                assert prev_hv["ok"] is True
                assert prev_hv["total_inr"] == 2058
                assert prev_hv["requires_high_value_confirmation"] is True
                hv_conf = prev_hv["confirmation_id"]

                hv_block = _extract_payload(
                    await client_a.call_tool(
                        "place_order",
                        {"confirmation_id": hv_conf, "high_value_confirmed": False},
                    )
                )
                assert hv_block["ok"] is False
                assert hv_block["error_code"] == "HIGH_VALUE_CONFIRMATION_REQUIRED"

                # Confirmation was NOT consumed — retry with high_value_confirmed=True succeeds.
                hv_ok = _extract_payload(
                    await client_a.call_tool(
                        "place_order",
                        {"confirmation_id": hv_conf, "high_value_confirmed": True},
                    )
                )
                assert hv_ok["ok"] is True and hv_ok["status"] == "PLACED"
                order_a_id = hv_ok["order_id"]

                tracked = _extract_payload(
                    await client_a.call_tool("track_order", {"order_id": order_a_id})
                )
                assert tracked["ok"] is True and tracked["events"]

                # User B: cross-user isolation + mid-session PATCH /api/profile allergen lock.
                async with Client(f"{base}/mcp", auth=_BearerAuth(tok_b)) as client_b:
                    b_cart = _extract_payload(await client_b.call_tool("view_cart", {}))
                    assert b_cart["ok"] is True and b_cart["items"] == []
                    b_place = _extract_payload(
                        await client_b.call_tool(
                            "place_order",
                            {"confirmation_id": hv_conf, "high_value_confirmed": True},
                        )
                    )
                    assert b_place["ok"] is False
                    assert b_place["error_code"] == "CONFIRMATION_NOT_FOUND"
                    b_track = _extract_payload(
                        await client_b.call_tool("track_order", {"order_id": order_a_id})
                    )
                    assert b_track["ok"] is False and b_track["error_code"] == "ORDER_NOT_FOUND"
                    b_cancel = _extract_payload(
                        await client_b.call_tool("cancel_order", {"order_id": order_a_id})
                    )
                    assert b_cancel["ok"] is False and b_cancel["error_code"] == "ORDER_NOT_FOUND"

                    # Mid-session PATCH /api/profile adding dairy blocks cart item immediately.
                    b_add = _extract_payload(
                        await client_b.call_tool("add_to_cart", {"dish_id": "D0601"})
                    )
                    assert b_add["ok"] is True
                    patch_r = httpx.patch(
                        f"{base}/api/profile",
                        headers={"Authorization": f"Bearer {tok_b}"},
                        json={"allergens": ["dairy"]},
                        timeout=15.0,
                    )
                    assert patch_r.status_code == 200, patch_r.text
                    b_prev_blocked = _extract_payload(await client_b.call_tool("preview_order", {}))
                    assert b_prev_blocked["ok"] is False
                    assert b_prev_blocked["error_code"] == "ALLERGEN_VIOLATION"

                # Cancel order A inside PLACED/ACCEPTED window.
                cancelled = _extract_payload(
                    await client_a.call_tool("cancel_order", {"order_id": order_a_id})
                )
                assert cancelled["ok"] is True and cancelled["status"] == "CANCELLED"

                # OUT_FOR_DELIVERY & DELIVERED cancel rejection over /mcp.
                await client_a.call_tool("add_to_cart", {"dish_id": "D0005"})
                p2 = _extract_payload(await client_a.call_tool("preview_order", {}))
                o2 = _extract_payload(
                    await client_a.call_tool(
                        "place_order", {"confirmation_id": p2["confirmation_id"]}
                    )
                )
                o2_id = o2["order_id"]
                with psycopg.connect(db_url, connect_timeout=10) as conn, conn.cursor() as cur:
                    cur.execute(
                        "UPDATE public.orders SET created_at = now() - interval '65 seconds' "
                        "WHERE id = %s",
                        (o2_id,),
                    )
                    conn.commit()
                t_ofd = _extract_payload(
                    await client_a.call_tool("track_order", {"order_id": o2_id})
                )
                assert t_ofd["status"] == "OUT_FOR_DELIVERY"
                c_ofd = _extract_payload(
                    await client_a.call_tool("cancel_order", {"order_id": o2_id})
                )
                assert c_ofd["ok"] is False and c_ofd["error_code"] == "ORDER_NOT_CANCELLABLE"

                with psycopg.connect(db_url, connect_timeout=10) as conn, conn.cursor() as cur:
                    cur.execute(
                        "UPDATE public.orders SET created_at = now() - interval '95 seconds' "
                        "WHERE id = %s",
                        (o2_id,),
                    )
                    conn.commit()
                t_del = _extract_payload(
                    await client_a.call_tool("track_order", {"order_id": o2_id})
                )
                assert t_del["status"] == "DELIVERED"
                c_del = _extract_payload(
                    await client_a.call_tool("cancel_order", {"order_id": o2_id})
                )
                assert c_del["ok"] is False and c_del["error_code"] == "ORDER_NOT_CANCELLABLE"

            # User C: null-address takeaway succeeds, delivery blocked.
            clr = httpx.patch(
                f"{base}/api/profile",
                headers={"Authorization": f"Bearer {tok_c}"},
                json={"address": None, "lat": None, "lng": None},
                timeout=15.0,
            )
            assert clr.status_code == 200, clr.text
            async with Client(f"{base}/mcp", auth=_BearerAuth(tok_c)) as client_c:
                assert (
                    _extract_payload(await client_c.call_tool("add_to_cart", {"dish_id": "D0005"}))[
                        "ok"
                    ]
                    is True
                )
                deliv_blk = _extract_payload(
                    await client_c.call_tool("preview_order", {"fulfillment_type": "delivery"})
                )
                assert deliv_blk["ok"] is False and deliv_blk["error_code"] == "ADDRESS_REQUIRED"
                tk_prev = _extract_payload(
                    await client_c.call_tool("preview_order", {"fulfillment_type": "takeaway"})
                )
                assert tk_prev["ok"] is True and tk_prev["delivery_address"] is None
                tk_ord = _extract_payload(
                    await client_c.call_tool(
                        "place_order", {"confirmation_id": tk_prev["confirmation_id"]}
                    )
                )
                assert tk_ord["ok"] is True and tk_ord["fulfillment_type"] == "takeaway"

        asyncio.run(asyncio.wait_for(_exercise_mcp(), timeout=120.0))
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)
        assert not thread.is_alive(), "Uvicorn MCP test server thread failed to shut down cleanly."
        if created_uids:
            del_errors: list[str] = []
            with httpx.Client(timeout=15.0) as del_client:
                for uid in created_uids:
                    try:
                        resp = del_client.delete(
                            f"{settings.supabase_url.rstrip('/')}/auth/v1/admin/users/{uid}",
                            headers={
                                "apikey": settings.supabase_secret_key.get_secret_value(),
                                "User-Agent": "twiggy-genie-test/0.1",
                            },
                        )
                        if resp.status_code not in (200, 204, 404):
                            del_errors.append(f"{uid}: HTTP {resp.status_code}")
                    except httpx.HTTPError as exc:
                        del_errors.append(f"{uid}: {exc}")
            with (
                psycopg.connect(
                    settings.database_url.get_secret_value(), connect_timeout=10
                ) as conn,
                conn.cursor() as cur,
            ):
                for sql in (
                    "SELECT count(*) FROM public.user_profiles WHERE id = ANY(%s)",
                    "SELECT count(*) FROM public.carts WHERE user_id = ANY(%s)",
                    (
                        "SELECT count(*) FROM public.cart_items ci "
                        "JOIN public.carts c ON c.id = ci.cart_id WHERE c.user_id = ANY(%s)"
                    ),
                    "SELECT count(*) FROM public.order_confirmations WHERE user_id = ANY(%s)",
                    "SELECT count(*) FROM public.orders WHERE user_id = ANY(%s)",
                    (
                        "SELECT count(*) FROM public.order_items oi "
                        "JOIN public.orders o ON o.id = oi.order_id WHERE o.user_id = ANY(%s)"
                    ),
                    (
                        "SELECT count(*) FROM public.order_status_events ev "
                        "JOIN public.orders o ON o.id = ev.order_id WHERE o.user_id = ANY(%s)"
                    ),
                ):
                    cur.execute(sql, (created_uids,))
                    assert cur.fetchone()[0] == 0, f"Leftover rows for {sql}"
            assert not del_errors, f"Eval user cleanup failed: {del_errors}"
