"""Fast offline tests for InMemoryTTLCache, profile invalidation, and catalog snapshot caching."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from helpers import CatalogConn, DummyPool, catalog_row, fake_settings

from app import main as main_module
from app.api import profile as profile_api
from app.auth import deps as auth_deps
from app.auth.jwks import JWKSJWTVerifier, VerifiedClaims
from app.main import create_app
from app.schemas.auth import AuthUser
from app.services.cache import CATALOG_SNAPSHOT_KEY, InMemoryTTLCache, profile_cache_key
from app.services.catalog import load_catalog_snapshot
from app.services.profiles import patch_profile_atomic


def test_in_memory_ttl_cache_hits_expiry_eviction_and_disabled() -> None:
    now = [100.0]
    cache = InMemoryTTLCache(enabled=True, max_entries=2, clock=lambda: now[0])

    assert cache.get("a") is None
    cache.set("a", 1, ttl_seconds=10.0)
    assert cache.get("a") == 1

    now[0] = 109.9
    assert cache.get("a") == 1
    now[0] = 110.0
    assert cache.get("a") is None

    cache.set("x", 1, ttl_seconds=60.0)
    cache.set("y", 2, ttl_seconds=60.0)
    cache.set("z", 3, ttl_seconds=60.0)
    assert cache.get("x") is None
    assert cache.get("y") == 2 and cache.get("z") == 3

    cache.clear()
    assert cache.get("y") is None

    disabled = InMemoryTTLCache(enabled=False)
    disabled.set("k", "v", ttl_seconds=60.0)
    assert disabled.get("k") is None


def test_resolve_user_caches_profile_refreshes_email_and_skips_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uid = uuid4()
    db_calls = [0]
    profile = AuthUser(
        id=uid,
        email="old@example.invalid",
        city="Bengaluru",
        diet="veg",
        allergens=("peanut",),
        default_budget=500,
    )
    return_none = [False]

    async def _fake_load(_conn, got_uid, email=None):
        db_calls[0] += 1
        if return_none[0]:
            return None
        return profile.model_copy(update={"id": got_uid, "email": email})

    monkeypatch.setattr(auth_deps, "load_auth_user", _fake_load)
    verifier = JWKSJWTVerifier("https://example.supabase.co/auth/v1/.well-known/jwks.json", "iss")

    async def _fake_verify(_token: str) -> VerifiedClaims:
        return VerifiedClaims(user_id=uid, email="fresh@jwt.invalid")

    monkeypatch.setattr(verifier, "verify_async", _fake_verify)
    cache = InMemoryTTLCache(enabled=True)

    async def _run() -> None:
        u1 = await auth_deps.resolve_user("t1", verifier=verifier, pool=DummyPool(), cache=cache)  # type: ignore[arg-type]
        u2 = await auth_deps.resolve_user("t2", verifier=verifier, pool=DummyPool(), cache=cache)  # type: ignore[arg-type]
        assert u1.email == "fresh@jwt.invalid"
        assert u2.email == "fresh@jwt.invalid"
        assert db_calls[0] == 1

        # Missing profile (None) must never be cached.
        cache.clear()
        return_none[0] = True
        with pytest.raises(HTTPException):
            await auth_deps.resolve_user("t3", verifier=verifier, pool=DummyPool(), cache=cache)  # type: ignore[arg-type]
        assert cache.get(profile_cache_key(uid)) is None

    asyncio.run(_run())


def test_patch_profile_invalidates_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _no_prewarm(*_args) -> None:
        return None

    uid = uuid4()
    db_state = {
        "user": AuthUser(
            id=uid,
            email="u@twiggy.dev",
            city="Bengaluru",
            address="1 MG Road",
            lat=12.97,
            lng=77.59,
            diet="veg",
            allergens=("peanut",),
            default_budget=500,
        ),
        "loads": 0,
    }

    async def _fake_load(_conn, got_uid, email=None):
        db_state["loads"] += 1
        return db_state["user"].model_copy(update={"id": got_uid, "email": email})

    async def _fake_patch(_conn, **kwargs):
        updates = kwargs["updates"]
        updated = db_state["user"].model_copy(
            update={
                "default_budget": updates.get("default_budget", db_state["user"].default_budget),
                "allergens": tuple(updates["allergens"])
                if updates.get("allergens") is not None
                else db_state["user"].allergens,
            }
        )
        db_state["user"] = updated
        if kwargs.get("cache") is not None:
            kwargs["cache"].delete(profile_cache_key(uid))
        return updated

    async def _fake_verify(_token: str) -> VerifiedClaims:
        return VerifiedClaims(user_id=uid, email="u@twiggy.dev")

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: DummyPool())
    monkeypatch.setattr(main_module, "_prewarm_catalog", _no_prewarm)
    monkeypatch.setattr(auth_deps, "load_auth_user", _fake_load)
    monkeypatch.setattr(profile_api, "patch_profile_atomic", _fake_patch)

    app = create_app(settings=fake_settings(cache_enabled=True))
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.jwt_verifier, "verify_async", _fake_verify)
        headers = {"Authorization": "Bearer stub"}

        # First GET populates cache; second GET hits cache (loads stays 1).
        assert client.get("/api/profile", headers=headers).json()["budget"] == 500
        assert client.get("/api/profile", headers=headers).json()["budget"] == 500
        assert db_state["loads"] == 1

        # PATCH updates DB and invalidates cache.
        r = client.patch("/api/profile", headers=headers, json={"budget": 900})
        assert r.status_code == 200
        assert r.json()["budget"] == 900
        assert app.state.cache.get(profile_cache_key(uid)) is None

        # Next GET reloads updated value from DB (loads becomes 2).
        r2 = client.get("/api/profile", headers=headers)
        assert r2.json()["budget"] == 900
        assert db_state["loads"] == 2


def test_catalog_snapshot_caching_and_clear() -> None:
    conn = CatalogConn(catalog_row())
    cache = InMemoryTTLCache(enabled=True)

    async def _run() -> None:
        s1 = await load_catalog_snapshot(conn, cache=cache, cache_ttl_seconds=60.0)  # type: ignore[arg-type]
        s2 = await load_catalog_snapshot(conn, cache=cache, cache_ttl_seconds=60.0)  # type: ignore[arg-type]
        assert conn.executions == 1
        assert s1 is s2
        assert cache.get(CATALOG_SNAPSHOT_KEY) is not None
        assert s1.by_id["R001"].meta.id == "R001"
        with pytest.raises(TypeError):
            s1.by_id["R999"] = s1.by_id["R001"]  # type: ignore[index]
        with pytest.raises(TypeError):
            s1.dishes_by_rest["R999"] = ()  # type: ignore[index]

        cache.clear()
        await load_catalog_snapshot(conn, cache=cache, cache_ttl_seconds=60.0)  # type: ignore[arg-type]
        assert conn.executions == 2

    asyncio.run(_run())


def test_cache_generation_lru_and_max_entries_validation() -> None:
    with pytest.raises(ValueError, match="max_entries"):
        InMemoryTTLCache(max_entries=0)

    cache = InMemoryTTLCache(enabled=True, max_entries=2)
    gen_before = cache.get_generation("p")
    cache.delete("p")
    assert cache.get_generation("p") != gen_before
    assert cache.set_if_generation("p", "stale", 60.0, gen_before) is False
    assert cache.get("p") is None
    assert cache.set_if_generation("p", "fresh", 60.0, cache.get_generation("p")) is True
    assert cache.get("p") == "fresh"

    # Reading "p" moves it to MRU so inserting "r" evicts "q", protecting "p".
    cache.set("q", "val-q", 60.0)
    assert cache.get("p") == "fresh"
    cache.set("r", "val-r", 60.0)
    assert cache.get("p") == "fresh"
    assert cache.get("q") is None
    assert cache.get("r") == "val-r"

    # clear() bumps global generation so even a cold/unseen read-miss cannot repopulate stale data.
    cold_gen = cache.get_generation("never-cached")
    cache.clear()
    assert cache.get_generation("never-cached") != cold_gen
    assert cache.set_if_generation("never-cached", "stale", 60.0, cold_gen) is False
    assert cache.get("never-cached") is None


def test_patch_profile_atomic_commits_before_cache_delete_and_merges_locked_row() -> None:
    events: list[str] = []
    uid = uuid4()

    class _TrackingCache(InMemoryTTLCache):
        def delete(self, key: str) -> None:
            events.append(f"cache_delete:{key}")
            super().delete(key)

    class _Tx:
        async def __aenter__(self):
            events.append("tx_enter")
            return self

        async def __aexit__(self, exc_type, _exc, _tb):
            events.append("tx_rollback" if exc_type else "tx_commit")
            return False

    class _Cursor:
        def __init__(self):
            self._rows = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, sql: str, _params=None):
            if "FOR UPDATE" in sql:
                events.append("select_for_update")
                self._rows = [("Bengaluru", "1 MG Rd", 12.97, 77.59, "veg", 500, False)]
            elif sql.strip().startswith("UPDATE"):
                events.append("update")
            elif "FROM public.user_allergens" in sql:
                self._rows = [("peanut",)]

        async def fetchone(self):
            return self._rows[0] if self._rows else None

        async def fetchall(self):
            return list(self._rows)

    class _FakeConn:
        def transaction(self):
            return _Tx()

        def cursor(self):
            return _Cursor()

    cache = _TrackingCache(enabled=True)
    key = profile_cache_key(uid)
    cache.set(key, "cached-old", 60.0)

    async def _run() -> None:
        updated = await patch_profile_atomic(
            _FakeConn(),  # type: ignore[arg-type]
            user_id=uid,
            updates={"default_budget": 800},
            email="u@twiggy.dev",
            cache=cache,
        )
        assert updated.default_budget == 800
        assert updated.address == "1 MG Rd"
        assert updated.allergens == ("peanut",)
        assert events.index("tx_commit") < events.index(f"cache_delete:{key}")

        with pytest.raises(ValueError, match="lat and lng"):
            await patch_profile_atomic(
                _FakeConn(),  # type: ignore[arg-type]
                user_id=uid,
                updates={"lat": None},
                cache=cache,
            )

    asyncio.run(_run())
