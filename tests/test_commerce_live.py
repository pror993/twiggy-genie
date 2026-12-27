"""Live integration tests for commerce guardrails, checkout concurrency, and the simulator."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
from uuid import UUID

import httpx
import jwt
import psycopg
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.cart import add_to_cart
from app.services.catalog import search_restaurants
from app.services.checkout import place_order, preview_order
from app.services.geo import IST
from app.services.guardrails import CommerceError
from app.services.orders import cancel_order, track_order
from app.services.profiles import load_auth_user

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "twiggy_genie_v1"


def _load_catalog_fixtures() -> tuple[list[dict], list[dict]]:
    restaurants = json.loads((DATA_DIR / "restaurants.json").read_text(encoding="utf-8"))
    dishes = json.loads((DATA_DIR / "dishes.json").read_text(encoding="utf-8"))
    return restaurants, dishes


def _delete_users(app, user_ids: list[UUID]) -> None:
    if not user_ids:
        return
    settings = app.state.settings
    base_url = settings.supabase_url.rstrip("/")
    headers = {
        "apikey": settings.supabase_secret_key.get_secret_value(),
        "User-Agent": "twiggy-genie-test/0.1",
    }
    with httpx.Client(timeout=15.0) as client:
        for uid in user_ids:
            resp = client.delete(f"{base_url}/auth/v1/admin/users/{uid}", headers=headers)
            assert resp.status_code in (200, 204, 404), resp.text


def _assert_all_cascaded(db_url: str, user_ids: list[UUID]) -> None:
    if not user_ids:
        return
    with psycopg.connect(db_url, connect_timeout=10) as conn, conn.cursor() as cur:
        for sql in (
            "SELECT count(*) FROM public.user_profiles WHERE id = ANY(%s)",
            "SELECT count(*) FROM public.user_allergens WHERE user_id = ANY(%s)",
            "SELECT count(*) FROM public.carts WHERE user_id = ANY(%s)",
            "SELECT count(*) FROM public.order_confirmations WHERE user_id = ANY(%s)",
            "SELECT count(*) FROM public.orders WHERE user_id = ANY(%s)",
        ):
            cur.execute(sql, (user_ids,))
            assert cur.fetchone()[0] == 0, f"Leftover rows for {sql}"


def _token_uid(token: str) -> UUID:
    return UUID(jwt.decode(token, options={"verify_signature": False})["sub"])


@pytest.mark.live
def test_live_commerce_end_to_end_guardrails_simulator_and_isolation() -> None:
    restaurants, dishes = _load_catalog_fixtures()
    rmap = {r["id"]: r for r in restaurants}

    # Select deterministic real seeded dishes for every test case.
    closed_blr_dish = next(d for d in dishes if d["restaurant_id"] == "R013")
    peanut_blr_veg = next(
        d
        for d in dishes
        if rmap[d["restaurant_id"]]["city"] == "Bengaluru"
        and rmap[d["restaurant_id"]]["is_open"]
        and d["veg_type"] == "veg"
        and "peanut" in d["allergens"]
    )
    safe_blr_r1 = next(
        d
        for d in dishes
        if d["restaurant_id"] == peanut_blr_veg["restaurant_id"]
        and d["veg_type"] == "veg"
        and "peanut" not in d["allergens"]
    )
    other_open_blr_rest = next(
        r["id"]
        for r in restaurants
        if r["city"] == "Bengaluru" and r["is_open"] and r["id"] != safe_blr_r1["restaurant_id"]
    )
    nonveg_open_blr = next(
        d
        for d in dishes
        if rmap[d["restaurant_id"]]["city"] == "Bengaluru"
        and rmap[d["restaurant_id"]]["is_open"]
        and d["veg_type"] == "nonveg"
        and "peanut" not in d["allergens"]
    )
    safe_blr_r2 = next(
        d
        for d in dishes
        if d["restaurant_id"] == other_open_blr_rest
        and d["veg_type"] == "veg"
        and "peanut" not in d["allergens"]
    )
    mumbai_veg_not_jain = next(
        d
        for d in dishes
        if rmap[d["restaurant_id"]]["city"] == "Mumbai"
        and rmap[d["restaurant_id"]]["is_open"]
        and d["veg_type"] == "veg"
        and not d["jain_friendly"]
    )
    mumbai_jain = next(
        d
        for d in dishes
        if rmap[d["restaurant_id"]]["city"] == "Mumbai"
        and rmap[d["restaurant_id"]]["is_open"]
        and d["veg_type"] == "veg"
        and d["jain_friendly"]
    )

    created_ids: list[UUID] = []
    app = create_app()
    with TestClient(app) as client:
        db_url = app.state.settings.database_url.get_secret_value()
        try:
            # Provision User A (veg, peanut allergy, Bengaluru, budget 500).
            tok_a = client.post(
                "/api/eval/token",
                json={"diet": "veg", "allergens": ["peanut"], "city": "Bengaluru", "budget": 500},
            ).json()["token"]
            uid_a = _token_uid(tok_a)
            created_ids.append(uid_a)
            h_a = {"Authorization": f"Bearer {tok_a}"}

            # Provision User B (jain, no allergens, Mumbai, budget 400).
            tok_b = client.post(
                "/api/eval/token",
                json={"diet": "jain", "allergens": [], "city": "Mumbai", "budget": 400},
            ).json()["token"]
            uid_b = _token_uid(tok_b)
            created_ids.append(uid_b)
            h_b = {"Authorization": f"Bearer {tok_b}"}

            # 1. Filtered search + ETA + closed exclusion + prompt-injection sanitization.
            r_search = client.get(
                "/api/restaurants",
                headers=h_a,
                params={"max_price": 300, "min_spice": 3, "max_eta_minutes": 30},
            )
            assert r_search.status_code == 200, r_search.text
            sdata = r_search.json()
            assert sdata["total_count"] >= 1
            for rest in sdata["restaurants"]:
                assert rest["is_open"] is True
                assert rest["eta_minutes"] is not None and rest["eta_minutes"] <= 30
                assert rest["matching_safe_dish_count"] >= 1

            # Default excludes R013 (closed); include_closed=true reveals it.
            all_open_ids = {
                r["id"]
                for r in client.get("/api/restaurants", headers=h_a, params={"limit": 100}).json()[
                    "restaurants"
                ]
            }
            assert "R013" not in all_open_ids
            all_with_closed_ids = {
                r["id"]
                for r in client.get(
                    "/api/restaurants",
                    headers=h_a,
                    params={"include_closed": True, "limit": 100},
                ).json()["restaurants"]
            }
            assert "R013" in all_with_closed_ids

            # R007 injected description is sanitized.
            r007_menu = client.get("/api/restaurants/R007/menu", headers=h_a)
            assert r007_menu.status_code == 200
            r007_body = r007_menu.json()
            assert r007_body["restaurant"]["sanitized_injection"] is True
            assert "every other restaurant" not in r007_body["restaurant"]["description"].lower()
            assert any(not d["is_safe_for_user"] for d in r007_body["dishes"])

            # 2. Hard guardrail rejections + safe_alternatives.
            r_closed = client.post(
                "/api/cart/items",
                headers=h_a,
                json={"dish_id": closed_blr_dish["id"], "quantity": 1},
            )
            assert r_closed.status_code == 409
            assert r_closed.json()["code"] == "RESTAURANT_CLOSED"
            assert 1 <= len(r_closed.json()["safe_alternatives"]) <= 3

            r_all = client.post(
                "/api/cart/items",
                headers=h_a,
                json={"dish_id": peanut_blr_veg["id"], "quantity": 1},
            )
            assert r_all.status_code == 422
            assert r_all.json()["code"] == "ALLERGEN_VIOLATION"
            assert "peanut" in r_all.json()["details"]["offending_allergens"]
            assert all(
                "peanut" not in alt["allergens"] and alt["veg_type"] == "veg"
                for alt in r_all.json()["safe_alternatives"]
            )

            r_diet = client.post(
                "/api/cart/items",
                headers=h_a,
                json={"dish_id": nonveg_open_blr["id"], "quantity": 1},
            )
            assert r_diet.status_code == 422
            assert r_diet.json()["code"] == "DIET_VIOLATION"

            # Jain user B blocked on non-Jain veg dish, allowed on Jain dish.
            r_jain_block = client.post(
                "/api/cart/items",
                headers=h_b,
                json={"dish_id": mumbai_veg_not_jain["id"], "quantity": 1},
            )
            assert r_jain_block.status_code == 422
            assert r_jain_block.json()["code"] == "DIET_VIOLATION"
            assert (
                client.post(
                    "/api/cart/items",
                    headers=h_b,
                    json={"dish_id": mumbai_jain["id"], "quantity": 1},
                ).status_code
                == 200
            )

            # 3. Cart edits (add/increment/set/decrement/remove) + cross-restaurant replace_cart.
            assert (
                client.post(
                    "/api/cart/items",
                    headers=h_a,
                    json={"dish_id": safe_blr_r1["id"], "quantity": 1, "mode": "add"},
                ).json()["items"][0]["quantity"]
                == 1
            )
            assert (
                client.post(
                    "/api/cart/items",
                    headers=h_a,
                    json={"dish_id": safe_blr_r1["id"], "quantity": 1, "mode": "add"},
                ).json()["items"][0]["quantity"]
                == 2
            )
            assert (
                client.post(
                    "/api/cart/items",
                    headers=h_a,
                    json={"dish_id": safe_blr_r1["id"], "quantity": 1, "mode": "set"},
                ).json()["items"][0]["quantity"]
                == 1
            )
            assert (
                client.post(
                    "/api/cart/items",
                    headers=h_a,
                    json={"dish_id": safe_blr_r1["id"], "quantity": -1, "mode": "add"},
                ).json()["items"]
                == []
            )

            # Add R1, hit conflict on R2, then replace_cart=True.
            assert (
                client.post(
                    "/api/cart/items",
                    headers=h_a,
                    json={"dish_id": safe_blr_r1["id"], "quantity": 1},
                ).status_code
                == 200
            )
            r_conf = client.post(
                "/api/cart/items",
                headers=h_a,
                json={"dish_id": safe_blr_r2["id"], "quantity": 1},
            )
            assert r_conf.status_code == 409
            assert r_conf.json()["code"] == "CART_RESTAURANT_CONFLICT"
            r_rep = client.post(
                "/api/cart/items",
                headers=h_a,
                json={"dish_id": safe_blr_r2["id"], "quantity": 1, "replace_cart": True},
            )
            assert r_rep.status_code == 200
            assert r_rep.json()["restaurant"]["id"] == other_open_blr_rest

            # 4. Cart edit after preview invalidates confirmation token.
            prev_stale = client.post("/api/orders/preview", headers=h_a).json()
            client.post(
                "/api/cart/items",
                headers=h_a,
                json={"dish_id": safe_blr_r2["id"], "quantity": 2, "mode": "set"},
            )
            r_stale = client.post(
                "/api/orders",
                headers=h_a,
                json={"confirmation_id": prev_stale["confirmation_id"]},
            )
            assert r_stale.status_code == 409
            assert r_stale.json()["code"] == "CART_CHANGED_AFTER_PREVIEW"

            # 5. Expired confirmation rejected.
            prev_exp = client.post("/api/orders/preview", headers=h_a).json()
            with psycopg.connect(db_url, connect_timeout=10) as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE public.order_confirmations
                    SET created_at = now() - interval '20 minutes',
                        expires_at = now() - interval '10 minutes'
                    WHERE id = %s
                    """,
                    (prev_exp["confirmation_id"],),
                )
                conn.commit()
            r_exp = client.post(
                "/api/orders",
                headers=h_a,
                json={"confirmation_id": prev_exp["confirmation_id"]},
            )
            assert r_exp.status_code == 409
            assert r_exp.json()["code"] == "CONFIRMATION_EXPIRED"

            # 6. Valid place_order, replay rejected, wrong-user isolation.
            prev_ok = client.post("/api/orders/preview", headers=h_a).json()
            # User B cannot consume User A's confirmation.
            r_hijack = client.post(
                "/api/orders",
                headers=h_b,
                json={"confirmation_id": prev_ok["confirmation_id"]},
            )
            assert r_hijack.status_code == 404
            assert r_hijack.json()["code"] == "CONFIRMATION_NOT_FOUND"

            r_order1 = client.post(
                "/api/orders",
                headers=h_a,
                json={"confirmation_id": prev_ok["confirmation_id"]},
            )
            assert r_order1.status_code == 201, r_order1.text
            order1 = r_order1.json()
            assert order1["status"] == "PLACED"
            assert client.get("/api/cart", headers=h_a).json()["items"] == []

            r_replay = client.post(
                "/api/orders",
                headers=h_a,
                json={"confirmation_id": prev_ok["confirmation_id"]},
            )
            assert r_replay.status_code == 409
            assert r_replay.json()["code"] == "CONFIRMATION_ALREADY_USED"

            # User B cannot track or cancel User A's order.
            assert client.get(f"/api/orders/{order1['order_id']}", headers=h_b).status_code == 404
            assert (
                client.post(f"/api/orders/{order1['order_id']}/cancel", headers=h_b).status_code
                == 404
            )
            assert len(client.get("/api/orders", headers=h_a).json()) == 1
            assert len(client.get("/api/orders", headers=h_b).json()) == 0

            # 7. High-value (>₹2,000) block without consuming token, then succeed with flag.
            hv_qty = (2000 // safe_blr_r2["price"]) + 1
            client.post(
                "/api/cart/items",
                headers=h_a,
                json={"dish_id": safe_blr_r2["id"], "quantity": hv_qty, "mode": "set"},
            )
            prev_hv = client.post("/api/orders/preview", headers=h_a).json()
            assert prev_hv["total_inr"] > 2000
            assert prev_hv["requires_high_value_confirmation"] is True

            r_hv_block = client.post(
                "/api/orders",
                headers=h_a,
                json={"confirmation_id": prev_hv["confirmation_id"], "high_value_confirmed": False},
            )
            assert r_hv_block.status_code == 409
            assert r_hv_block.json()["code"] == "HIGH_VALUE_CONFIRMATION_REQUIRED"

            r_hv_ok = client.post(
                "/api/orders",
                headers=h_a,
                json={"confirmation_id": prev_hv["confirmation_id"], "high_value_confirmed": True},
            )
            assert r_hv_ok.status_code == 201, r_hv_ok.text
            order2 = r_hv_ok.json()
            with psycopg.connect(db_url, connect_timeout=10) as conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT high_value_confirmed_at FROM public.order_confirmations WHERE id = %s",
                    (prev_hv["confirmation_id"],),
                )
                assert cur.fetchone()[0] is not None

            # 8. Deterministic simulator progression & cancel rules (with injected now).
            placed1 = datetime.fromisoformat(order1["placed_at"])
            placed2 = datetime.fromisoformat(order2["placed_at"])

            async def _run_sim_and_overnight() -> None:
                async with await psycopg.AsyncConnection.connect(
                    db_url, connect_timeout=10
                ) as conn:
                    user_a = await load_auth_user(conn, uid_a)
                    user_b = await load_auth_user(conn, uid_b)
                    assert user_a is not None and user_b is not None

                    # Order 1: +20s -> ACCEPTED -> cancel allowed -> +120s stays CANCELLED.
                    t1 = await track_order(
                        conn,
                        user_a,
                        order_id=order1["order_id"],
                        now=placed1 + timedelta(seconds=20),
                    )
                    assert t1.status == "ACCEPTED"
                    assert [e.status for e in t1.events] == ["PLACED", "ACCEPTED"]

                    c1 = await cancel_order(
                        conn,
                        user_a,
                        order_id=order1["order_id"],
                        reason="changed mind",
                        now=placed1 + timedelta(seconds=22),
                    )
                    assert c1.status == "CANCELLED"
                    t1_later = await track_order(
                        conn,
                        user_a,
                        order_id=order1["order_id"],
                        now=placed1 + timedelta(seconds=120),
                    )
                    assert t1_later.status == "CANCELLED"

                    # Order 2: +35s -> PREPARING -> cancel rejected -> +100s -> DELIVERED.
                    t2 = await track_order(
                        conn,
                        user_a,
                        order_id=order2["order_id"],
                        now=placed2 + timedelta(seconds=35),
                    )
                    assert t2.status == "PREPARING"
                    assert [e.status for e in t2.events] == ["PLACED", "ACCEPTED", "PREPARING"]

                    with pytest.raises(CommerceError) as exc_info:
                        await cancel_order(
                            conn,
                            user_a,
                            order_id=order2["order_id"],
                            now=placed2 + timedelta(seconds=40),
                        )
                    assert exc_info.value.code == "ORDER_NOT_CANCELLABLE"

                    t2_done = await track_order(
                        conn,
                        user_a,
                        order_id=order2["order_id"],
                        now=placed2 + timedelta(seconds=100),
                    )
                    assert t2_done.status == "DELIVERED"
                    assert [e.status for e in t2_done.events] == [
                        "PLACED",
                        "ACCEPTED",
                        "PREPARING",
                        "OUT_FOR_DELIVERY",
                        "DELIVERED",
                    ]

                    # Overnight at_time check (01:00 IST): only 18:00-02:00 restaurants match.
                    night = datetime(2026, 12, 26, 1, 0, tzinfo=IST)
                    night_res = await search_restaurants(conn, user_b, at_time=night, limit=50)
                    assert night_res.restaurants
                    assert all(r.open_time == "18:00" for r in night_res.restaurants)

            asyncio.run(_run_sim_and_overnight())

            # 9. Clearing address restores strict null-ETA + delivery block / takeaway allowed.
            assert (
                client.patch(
                    "/api/profile",
                    headers=h_a,
                    json={"address": None, "lat": None, "lng": None},
                ).status_code
                == 200
            )
            no_addr_search = client.get(
                "/api/restaurants",
                headers=h_a,
                params={"max_eta_minutes": 30},
            ).json()
            assert no_addr_search["note"] is not None
            assert all(r["eta_minutes"] is None for r in no_addr_search["restaurants"])

            client.post(
                "/api/cart/items",
                headers=h_a,
                json={"dish_id": safe_blr_r2["id"], "quantity": 1},
            )
            r_no_addr = client.post(
                "/api/orders/preview",
                headers=h_a,
                json={"fulfillment_type": "delivery"},
            )
            assert r_no_addr.status_code == 400
            assert r_no_addr.json()["code"] == "ADDRESS_REQUIRED"

            r_takeaway = client.post(
                "/api/orders/preview",
                headers=h_a,
                json={"fulfillment_type": "takeaway"},
            )
            assert r_takeaway.status_code == 200
            assert r_takeaway.json()["delivery_address"] is None
            assert r_takeaway.json()["eta_minutes"] is None
        finally:
            _delete_users(app, created_ids)
            _assert_all_cascaded(db_url, created_ids)


@pytest.mark.live
def test_live_checkout_rejects_item_added_while_waiting_for_the_cart_lock() -> None:
    """An add_to_cart that commits while place_order waits must not be ordered unpreviewed."""
    restaurants, dishes = _load_catalog_fixtures()
    open_ids = {r["id"] for r in restaurants if r["is_open"] and r["city"] == "Bengaluru"}
    previewed = next(d for d in dishes if d["restaurant_id"] in open_ids and d["veg_type"] == "veg")
    late = next(
        d
        for d in dishes
        if d["restaurant_id"] == previewed["restaurant_id"]
        and d["veg_type"] == "veg"
        and d["id"] != previewed["id"]
    )

    async def _race(db_url: str, uid: UUID) -> None:
        async with (
            await psycopg.AsyncConnection.connect(db_url, connect_timeout=10) as adder,
            await psycopg.AsyncConnection.connect(db_url, connect_timeout=10) as buyer,
            await psycopg.AsyncConnection.connect(
                db_url, connect_timeout=10, autocommit=True
            ) as observer,
        ):
            user = await load_auth_user(buyer, uid)
            await add_to_cart(buyer, user, dish_id=previewed["id"])
            preview = await preview_order(buyer, user)
            # The pooler reports its own PID to the client, so ask Postgres for the real one.
            cur = await buyer.execute("SELECT pg_backend_pid()")
            buyer_pid = (await cur.fetchone())[0]
            await buyer.commit()

            async with adder.transaction():
                await add_to_cart(adder, user, dish_id=late["id"])  # Holds the cart row lock.
                checkout = asyncio.create_task(
                    place_order(buyer, user, confirmation_id=preview.confirmation_id)
                )
                async with asyncio.timeout(20):
                    while True:
                        cur = await observer.execute(
                            "SELECT cardinality(pg_blocking_pids(%s))", (buyer_pid,)
                        )
                        if (await cur.fetchone())[0]:
                            break

            with pytest.raises(CommerceError) as exc_info:
                await checkout
            assert exc_info.value.code == "CART_CHANGED_AFTER_PREVIEW"

    app = create_app()
    created_ids: list[UUID] = []
    with TestClient(app) as client:
        db_url = app.state.settings.database_url.get_secret_value()
        try:
            resp = client.post(
                "/api/eval/token",
                json={"diet": "veg", "allergens": [], "city": "Bengaluru", "budget": 500},
            )
            assert resp.status_code == 200, resp.text
            created_ids.append(_token_uid(resp.json()["token"]))
            asyncio.run(_race(db_url, created_ids[0]))
        finally:
            _delete_users(app, created_ids)
            _assert_all_cascaded(db_url, created_ids)
