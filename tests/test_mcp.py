"""Offline tests for /mcp tool schemas, CORS preflight, Bearer auth, and error mapping."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from uuid import uuid4

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient
from helpers import NOW, DummyPool, fake_settings, sample_meta, sample_order, sample_user
from mcp.client import Client

from app import main as main_module
from app.auth.deps import bind_current_user
from app.main import create_app
from app.mcp import server as mcp_server_module
from app.schemas.auth import AuthUser
from app.schemas.commerce import (
    CartResponse,
    MenuResponse,
    OrderPreviewResponse,
    RestaurantSearchResponse,
)
from app.services.guardrails import CommerceError

# Tool name -> a field its success output must declare.
EXPECTED_TOOLS = {
    "search_restaurants": "restaurants",
    "get_menu": "dishes",
    "add_to_cart": "items",
    "view_cart": "items",
    "preview_order": "confirmation_id",
    "place_order": "order_id",
    "track_order": "status",
    "cancel_order": "status",
}
FORBIDDEN_INPUTS = {"user_id", "delivery_address", "at_time"}


def _extract_tool_payload(result) -> dict:
    if result.structured_content is not None:
        return result.structured_content
    assert result.content
    return json.loads(result.content[0].text)


def test_mcp_cors_preflight_and_auth_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    private_key = ec.generate_private_key(ec.SECP256R1())
    public_key = private_key.public_key()
    settings = fake_settings()
    expired_token = jwt.encode(
        {
            "sub": str(uuid4()),
            "aud": "authenticated",
            "iss": settings.supabase_issuer,
            "exp": int(time.time()) - 60,
        },
        private_key,
        algorithm="ES256",
    )

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: DummyPool())
    app = create_app(settings=settings)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        monkeypatch.setattr(
            app.state.jwt_verifier._jwks_client,
            "get_signing_key_from_jwt",
            lambda _token: SimpleNamespace(key=public_key),
        )

        # OPTIONS preflight succeeds without auth.
        opt = client.options(
            "/mcp",
            headers={
                "Origin": "http://localhost:6274",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type, Mcp-Session-Id",
            },
        )
        assert opt.status_code == 200
        assert opt.headers.get("access-control-allow-origin") == "http://localhost:6274"
        assert "Mcp-Session-Id" in opt.headers.get("access-control-allow-headers", "")

        # Missing, malformed, and expired bearer tokens return 401 directly (no 307 redirect);
        # actual responses include Access-Control-Expose-Headers: Mcp-Session-Id.
        r_missing = client.post(
            "/mcp",
            headers={"Origin": "http://localhost:6274"},
            json={},
            follow_redirects=False,
        )
        assert r_missing.status_code == 401
        assert r_missing.headers.get("www-authenticate") == "Bearer"
        assert "Mcp-Session-Id" in r_missing.headers.get("access-control-expose-headers", "")

        r_bad = client.post(
            "/mcp",
            headers={"Authorization": "Bearer not-a-jwt"},
            json={},
            follow_redirects=False,
        )
        assert r_bad.status_code == 401
        assert r_bad.headers.get("www-authenticate") == "Bearer"

        r_exp = client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {expired_token}"},
            json={},
            follow_redirects=False,
        )
        assert r_exp.status_code == 401
        assert r_exp.headers.get("www-authenticate") == "Bearer"


def test_mcp_transport_security_rejects_disallowed_host_421(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = sample_user()

    async def _fake_resolve(
        _token: str,
        *,
        verifier: object,
        pool: object,
        cache: object = None,
        cache_ttl_seconds: float = 20.0,
    ) -> AuthUser:
        return user

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: DummyPool())
    monkeypatch.setattr(mcp_server_module, "resolve_user", _fake_resolve)
    app = create_app(settings=fake_settings())
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        resp = client.post(
            "/mcp",
            headers={
                "Host": "evil.example.com",
                "Authorization": "Bearer valid-stub-token",
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0.1"},
                },
            },
            follow_redirects=False,
        )
    assert resp.status_code == 421


def test_mcp_high_value_confirmation_gate_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = sample_user()
    state = {"consumed": False}

    async def _fake_place(
        _conn,
        got_user,
        confirmation_id,
        high_value_confirmed=False,
        source="mcp",
    ):
        assert got_user.id == user.id
        assert confirmation_id == "conf-hv"
        assert source == "mcp"
        if state["consumed"]:
            raise CommerceError("CONFIRMATION_ALREADY_USED", "Already used.", http_status=409)
        if not high_value_confirmed:
            raise CommerceError(
                "HIGH_VALUE_CONFIRMATION_REQUIRED",
                "Order total ₹2400 exceeds ₹2000.",
                http_status=409,
                details={"total_inr": 2400, "threshold_inr": 2000},
            )
        state["consumed"] = True
        return sample_order(user, order_id="ord-hv", confirmation_id="conf-hv", total_inr=2400)

    async def _fake_load_user(_conn, _uid, email=None):  # noqa: ARG001
        return user

    monkeypatch.setattr(mcp_server_module, "load_auth_user", _fake_load_user)
    monkeypatch.setattr(mcp_server_module.checkout_service, "place_order", _fake_place)
    mcp_server, _ = mcp_server_module.create_mcp_app(
        fake_settings(),
        get_pool=lambda: DummyPool(),  # type: ignore[arg-type,return-value]
        get_verifier=lambda: None,  # type: ignore[arg-type,return-value]
    )

    async def _run() -> None:
        async with Client(mcp_server) as client:
            with bind_current_user(user):
                blocked = _extract_tool_payload(
                    await client.call_tool(
                        "place_order",
                        {"confirmation_id": "conf-hv", "high_value_confirmed": False},
                    )
                )
                assert blocked["ok"] is False
                assert blocked["error_code"] == "HIGH_VALUE_CONFIRMATION_REQUIRED"
                assert state["consumed"] is False

                allowed = _extract_tool_payload(
                    await client.call_tool(
                        "place_order",
                        {"confirmation_id": "conf-hv", "high_value_confirmed": True},
                    )
                )
                assert allowed["ok"] is True
                assert allowed["order_id"] == "ord-hv"
                assert state["consumed"] is True

    asyncio.run(_run())


def test_mcp_exact_tools_schemas_and_structured_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = sample_user()
    meta = sample_meta()

    async def _fake_search(_conn, got_user, **_kwargs):
        assert got_user.id == user.id
        return RestaurantSearchResponse(restaurants=[], total_count=0)

    async def _fake_menu(_conn, got_user, restaurant_id, **_kwargs):
        assert got_user.id == user.id
        assert restaurant_id == "R001"
        return MenuResponse(restaurant=meta, dishes=[])

    async def _fake_add(_conn, got_user, dish_id, **_kwargs):
        assert got_user.id == user.id
        if dish_id == "D_PEANUT":
            raise CommerceError(
                "ALLERGEN_VIOLATION",
                "Dish contains peanut.",
                http_status=422,
                details={"offending_allergens": ["peanut"]},
                safe_alternatives=[{"dish_id": "D_SAFE", "name": "Plain Idli"}],
            )
        return CartResponse(
            restaurant=meta,
            items=[],
            subtotal_inr=100,
            total_inr=100,
            prep_time_minutes=10,
            eta_minutes=20,
            exceeds_budget=False,
            user_budget_inr=500,
            requires_high_value_confirmation=False,
        )

    async def _fake_view(_conn, got_user):
        assert got_user.id == user.id
        return CartResponse.empty(500)

    async def _fake_preview(_conn, got_user, fulfillment_type="delivery"):
        assert got_user.id == user.id
        return OrderPreviewResponse(
            confirmation_id="conf-1",
            expires_at=NOW,
            fulfillment_type=fulfillment_type,
            restaurant=meta,
            items=[],
            subtotal_inr=250,
            total_inr=250,
            prep_time_minutes=10,
            eta_minutes=20,
            delivery_address=got_user.address,
            requires_high_value_confirmation=False,
            exceeds_user_budget=False,
            user_budget_inr=500,
            cart_hash="abc",
        )

    order = sample_order(user)

    async def _fake_place(
        _conn,
        got_user,
        confirmation_id,
        high_value_confirmed=False,
        source="mcp",
    ):
        assert got_user.id == user.id
        assert confirmation_id == "conf-1"
        assert source == "mcp"
        assert high_value_confirmed is False
        return order

    async def _fake_track(_conn, got_user, order_id):
        assert got_user.id == user.id
        assert order_id == "ord-1"
        return order

    async def _fake_cancel(_conn, got_user, order_id, reason=None, source="mcp"):
        assert got_user.id == user.id
        assert order_id == "ord-1"
        assert source == "mcp"
        return order.model_copy(
            update={"status": "CANCELLED", "cancelled_at": NOW, "cancel_reason": reason}
        )

    async def _fake_load_user(_conn, _uid, email=None):  # noqa: ARG001
        return user

    monkeypatch.setattr(mcp_server_module, "load_auth_user", _fake_load_user)
    monkeypatch.setattr(mcp_server_module.catalog_service, "search_restaurants", _fake_search)
    monkeypatch.setattr(mcp_server_module.catalog_service, "get_menu", _fake_menu)
    monkeypatch.setattr(mcp_server_module.cart_service, "add_to_cart", _fake_add)
    monkeypatch.setattr(mcp_server_module.cart_service, "view_cart", _fake_view)
    monkeypatch.setattr(mcp_server_module.checkout_service, "preview_order", _fake_preview)
    monkeypatch.setattr(mcp_server_module.checkout_service, "place_order", _fake_place)
    monkeypatch.setattr(mcp_server_module.orders_service, "track_order", _fake_track)
    monkeypatch.setattr(mcp_server_module.orders_service, "cancel_order", _fake_cancel)

    mcp_server, _ = mcp_server_module.create_mcp_app(
        fake_settings(),
        get_pool=lambda: DummyPool(),  # type: ignore[arg-type,return-value]
        get_verifier=lambda: None,  # type: ignore[arg-type,return-value]
    )

    async def _run() -> None:
        async with Client(mcp_server) as client:
            listed = await client.list_tools()
            names = {tool.name for tool in listed.tools}
            assert names == EXPECTED_TOOLS.keys()

            for tool in listed.tools:
                props = set((tool.input_schema or {}).get("properties", {}).keys())
                leaked = props & FORBIDDEN_INPUTS
                assert not leaked, f"{tool.name} leaked {leaked}"

                # Clients see every success field and the shared error shape, not just "an object".
                schema = tool.output_schema
                assert schema["type"] == "object"
                success, error = (
                    schema["$defs"][option["$ref"].rsplit("/", 1)[-1]] for option in schema["anyOf"]
                )
                assert success["properties"]["ok"]["const"] is True
                assert EXPECTED_TOOLS[tool.name] in success["required"]
                assert error["properties"]["ok"]["const"] is False
                assert {"ok", "error_code", "message", "details"} == set(error["required"])

            with bind_current_user(user):
                s = _extract_tool_payload(await client.call_tool("search_restaurants", {}))
                assert s["ok"] is True

                m = _extract_tool_payload(
                    await client.call_tool("get_menu", {"restaurant_id": "R001"})
                )
                assert m["ok"] is True

                err = _extract_tool_payload(
                    await client.call_tool("add_to_cart", {"dish_id": "D_PEANUT"})
                )
                assert err["ok"] is False
                assert err["error_code"] == "ALLERGEN_VIOLATION"
                assert err["details"]["offending_allergens"] == ["peanut"]
                assert err["details"]["safe_alternatives"][0]["dish_id"] == "D_SAFE"

                ok_add = _extract_tool_payload(
                    await client.call_tool("add_to_cart", {"dish_id": "D_SAFE"})
                )
                assert ok_add["ok"] is True

                v = _extract_tool_payload(await client.call_tool("view_cart", {}))
                assert v["ok"] is True

                prev = _extract_tool_payload(await client.call_tool("preview_order", {}))
                assert prev["ok"] is True and prev["confirmation_id"] == "conf-1"

                ord_res = _extract_tool_payload(
                    await client.call_tool("place_order", {"confirmation_id": "conf-1"})
                )
                assert ord_res["ok"] is True and ord_res["order_id"] == "ord-1"

                trk = _extract_tool_payload(
                    await client.call_tool("track_order", {"order_id": "ord-1"})
                )
                assert trk["ok"] is True and trk["status"] == "PLACED"

                cnc = _extract_tool_payload(
                    await client.call_tool(
                        "cancel_order",
                        {"order_id": "ord-1", "reason": "test"},
                    )
                )
                assert cnc["ok"] is True and cnc["status"] == "CANCELLED"

    asyncio.run(_run())
