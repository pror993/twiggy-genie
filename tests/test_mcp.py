"""Offline tests for /mcp tool schemas, CORS preflight, Bearer auth, and error mapping."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient
from mcp.client import Client

from app import main as main_module
from app.auth.deps import bind_current_user
from app.config import Settings
from app.main import create_app
from app.mcp import server as mcp_server_module
from app.schemas.auth import AuthUser
from app.schemas.commerce import (
    CartResponse,
    MenuResponse,
    OrderPreviewResponse,
    OrderResponse,
    OrderStatusEventResponse,
    RestaurantMeta,
    RestaurantSearchResponse,
)
from app.services.guardrails import CommerceError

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
FORBIDDEN_INPUTS = {"user_id", "delivery_address", "at_time"}


def _fake_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        supabase_url="https://example.supabase.co",
        supabase_publishable_key="sb_publishable_dummy",
        supabase_secret_key="sb_secret_dummy",
    )


class _DummyPool:
    async def open(self, wait: bool = True) -> None:  # noqa: ARG002
        return None

    async def close(self) -> None:
        return None

    @asynccontextmanager
    async def connection(self):
        yield object()


def _test_user() -> AuthUser:
    return AuthUser(
        id=uuid4(),
        city="Bengaluru",
        address="1 MG Road, Bengaluru",
        lat=12.975,
        lng=77.606,
        diet="veg",
        allergens=("peanut",),
        default_budget=500,
        is_eval=True,
    )


def _sample_meta() -> RestaurantMeta:
    return RestaurantMeta(
        id="R001",
        name="Chaat Hub 1",
        city="Bengaluru",
        cuisine="South Indian",
        description="South Indian favourites in Bengaluru, cooked fresh.",
        sanitized_injection=False,
        lat=13.04,
        lng=77.61,
        rating=4.7,
        open_time="10:00",
        close_time="23:00",
        is_open=True,
        price_band=2,
    )


def _extract_tool_payload(result) -> dict:
    if result.structured_content is not None:
        return result.structured_content
    assert result.content
    return json.loads(result.content[0].text)


def test_mcp_cors_preflight_and_auth_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    private_key = ec.generate_private_key(ec.SECP256R1())
    public_key = private_key.public_key()
    settings = _fake_settings()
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

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: _DummyPool())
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
    user = _test_user()

    async def _fake_resolve(
        _token: str,
        *,
        verifier: object,
        pool: object,
        cache: object = None,
        cache_ttl_seconds: float = 20.0,
    ) -> AuthUser:
        return user

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: _DummyPool())
    monkeypatch.setattr(mcp_server_module, "resolve_user_without_pinning", _fake_resolve)
    app = create_app(settings=_fake_settings())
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
    user = _test_user()
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    meta = _sample_meta()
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
        return OrderResponse(
            order_id="ord-hv",
            confirmation_id="conf-hv",
            status="PLACED",
            fulfillment_type="delivery",
            restaurant=meta,
            items=[],
            total_inr=2400,
            prep_time_minutes=15,
            eta_minutes=25,
            delivery_address=user.address,
            delivery_lat=user.lat,
            delivery_lng=user.lng,
            placed_at=now,
            cancelled_at=None,
            cancel_reason=None,
            events=[OrderStatusEventResponse(status="PLACED", source="mcp", created_at=now)],
        )

    async def _fake_load_user(_conn, _uid, email=None):  # noqa: ARG001
        return user

    monkeypatch.setattr(mcp_server_module, "load_auth_user", _fake_load_user)
    monkeypatch.setattr(mcp_server_module.orders_service, "place_order", _fake_place)
    mcp_server, _ = mcp_server_module.create_mcp_app(
        _fake_settings(),
        get_pool=lambda: _DummyPool(),  # type: ignore[arg-type,return-value]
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
    user = _test_user()
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    meta = _sample_meta()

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
        return CartResponse(
            restaurant=None,
            items=[],
            subtotal_inr=0,
            total_inr=0,
            prep_time_minutes=None,
            eta_minutes=None,
            exceeds_budget=False,
            user_budget_inr=500,
            requires_high_value_confirmation=False,
        )

    async def _fake_preview(_conn, got_user, fulfillment_type="delivery"):
        assert got_user.id == user.id
        return OrderPreviewResponse(
            confirmation_id="conf-1",
            expires_at=now,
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

    sample_order = OrderResponse(
        order_id="ord-1",
        confirmation_id="conf-1",
        status="PLACED",
        fulfillment_type="delivery",
        restaurant=meta,
        items=[],
        total_inr=250,
        prep_time_minutes=10,
        eta_minutes=20,
        delivery_address=user.address,
        delivery_lat=user.lat,
        delivery_lng=user.lng,
        placed_at=now,
        cancelled_at=None,
        cancel_reason=None,
        events=[OrderStatusEventResponse(status="PLACED", source="mcp", created_at=now)],
    )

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
        return sample_order

    async def _fake_track(_conn, got_user, order_id):
        assert got_user.id == user.id
        assert order_id == "ord-1"
        return sample_order

    async def _fake_cancel(_conn, got_user, order_id, reason=None, source="mcp"):
        assert got_user.id == user.id
        assert order_id == "ord-1"
        assert source == "mcp"
        return sample_order.model_copy(
            update={"status": "CANCELLED", "cancelled_at": now, "cancel_reason": reason}
        )

    async def _fake_load_user(_conn, _uid, email=None):  # noqa: ARG001
        return user

    monkeypatch.setattr(mcp_server_module, "load_auth_user", _fake_load_user)
    monkeypatch.setattr(mcp_server_module.catalog_service, "search_restaurants", _fake_search)
    monkeypatch.setattr(mcp_server_module.catalog_service, "get_menu", _fake_menu)
    monkeypatch.setattr(mcp_server_module.cart_service, "add_to_cart", _fake_add)
    monkeypatch.setattr(mcp_server_module.cart_service, "view_cart", _fake_view)
    monkeypatch.setattr(mcp_server_module.orders_service, "preview_order", _fake_preview)
    async def _fake_load_user(_conn, _uid, email=None):  # noqa: ARG001
        return user

    monkeypatch.setattr(mcp_server_module, "load_auth_user", _fake_load_user)
    monkeypatch.setattr(mcp_server_module.orders_service, "place_order", _fake_place)
    monkeypatch.setattr(mcp_server_module.orders_service, "track_order", _fake_track)
    monkeypatch.setattr(mcp_server_module.orders_service, "cancel_order", _fake_cancel)

    mcp_server, _ = mcp_server_module.create_mcp_app(
        _fake_settings(),
        get_pool=lambda: _DummyPool(),  # type: ignore[arg-type,return-value]
        get_verifier=lambda: None,  # type: ignore[arg-type,return-value]
    )

    async def _run() -> None:
        async with Client(mcp_server) as client:
            listed = await client.list_tools()
            names = {tool.name for tool in listed.tools}
            assert names == EXPECTED_TOOLS

            for tool in listed.tools:
                props = set((tool.input_schema or {}).get("properties", {}).keys())
                leaked = props & FORBIDDEN_INPUTS
                assert not leaked, f"{tool.name} leaked {leaked}"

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
