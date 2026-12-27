"""Offline unit and live integration tests for M1 Auth, Profile, JWKS, and eval tokens."""

from __future__ import annotations

import asyncio
import json
import math
import secrets
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import jwt
import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import HTTPException
from fastapi.testclient import TestClient
from helpers import DummyPool, fake_settings, sample_user
from psycopg.errors import ForeignKeyViolation, UniqueViolation
from pydantic import ValidationError

from app import main as main_module
from app.api import auth as auth_api
from app.api import commerce as commerce_api
from app.auth import deps as auth_deps
from app.auth.deps import bind_current_user, get_mcp_current_user
from app.auth.jwks import JWKSJWTVerifier, TokenVerificationError, VerifiedClaims
from app.auth.supabase import SupabaseAuthClient, SupabaseAuthError, SupabaseSession
from app.main import create_app
from app.schemas.auth import AuthUser, EvalTokenRequest, ProfileUpdateRequest, SignupRequest
from app.schemas.commerce import CartResponse
from app.services.allergens import normalize_allergens, normalize_city, normalize_diet
from app.services.geo import get_city_centroid
from app.services.profiles import create_profile


def _decode_user_id(token: str) -> UUID:
    payload = jwt.decode(token, options={"verify_signature": False})
    return UUID(payload["sub"])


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


def _create_confirmed_user(app, email: str, password: str) -> UUID:
    settings = app.state.settings
    base_url = settings.supabase_url.rstrip("/")
    headers = {
        "apikey": settings.supabase_secret_key.get_secret_value(),
        "Content-Type": "application/json",
        "User-Agent": "twiggy-genie-test/0.1",
    }
    with httpx.Client(timeout=15.0) as client:
        resp = client.post(
            f"{base_url}/auth/v1/admin/users",
            headers=headers,
            json={"email": email, "password": password, "email_confirm": True},
        )
        assert resp.status_code in (200, 201), resp.text
        return UUID(resp.json()["id"])


def _assert_cascaded(db_url: str, user_ids: list[UUID]) -> None:
    if not user_ids:
        return
    with psycopg.connect(db_url, connect_timeout=10) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM public.user_profiles WHERE id = ANY(%s)",
            (user_ids,),
        )
        assert cur.fetchone()[0] == 0
        cur.execute(
            "SELECT count(*) FROM public.user_allergens WHERE user_id = ANY(%s)",
            (user_ids,),
        )
        assert cur.fetchone()[0] == 0


def test_allergen_diet_and_city_normalization() -> None:
    valid = {"dairy", "egg", "gluten", "peanut", "shellfish", "soy", "tree_nut"}
    assert normalize_allergens(
        [
            "peanuts",
            "Tree Nuts",
            "eggs",
            "soya",
            "soybeans",
            "milk",
            "lactose",
            "wheat",
            "shrimp",
            "prawn",
            "prawns",
            "PEANUT",
        ],
        valid,
    ) == ["dairy", "egg", "gluten", "peanut", "shellfish", "soy", "tree_nut"]

    # "nuts" expands conservatively to both peanut and tree_nut (deduplicated).
    assert normalize_allergens(["nuts", "peanut"], valid) == ["peanut", "tree_nut"]

    # Unsupported/absent codes must fail loudly instead of guessing or dropping.
    for bad in ("fish", "sesame"):
        with pytest.raises(ValueError):
            normalize_allergens([bad], valid)

    assert normalize_diet("veg") == "veg"
    assert normalize_diet("Vegetarian") == "veg"
    assert normalize_diet("non-veg") == "nonveg"
    assert normalize_diet("Non Veg") == "nonveg"
    assert normalize_diet("non-vegetarian") == "nonveg"
    assert normalize_diet("jain") == "jain"
    assert normalize_diet("eggetarian") == "eggetarian"
    with pytest.raises(ValueError):
        normalize_diet("egg")

    assert normalize_city("  bengaluru ") == "Bengaluru"
    assert normalize_city("bangalore") == "Bengaluru"
    assert normalize_city("new delhi") == "Delhi"
    assert normalize_city("bombay") == "Mumbai"
    assert normalize_city("madras") == "Chennai"
    with pytest.raises(ValueError):
        normalize_city("Atlantis")


def test_signup_password_min_length_and_eval_defaults() -> None:
    with pytest.raises(ValidationError):
        SignupRequest(email="a@twiggygenie.dev", password="12345", city="Delhi")

    ok = SignupRequest(
        email="a@twiggygenie.dev",
        password="123456",
        city="Delhi",
        diet="vegetarian",
    )
    assert ok.diet == "veg"

    ev = EvalTokenRequest(diet="non-veg", city="Pune")
    assert ev.diet == "nonveg"
    assert ev.allergens == []
    assert ev.budget == 500

    ev_nulls = EvalTokenRequest(diet="veg", city="bangalore", allergens=None, budget=None)
    assert ev_nulls.allergens == []
    assert ev_nulls.budget == 500

    # Explicit null on ProfileUpdateRequest must still be rejected.
    with pytest.raises(ValidationError):
        ProfileUpdateRequest(allergens=None)
    with pytest.raises(ValidationError):
        ProfileUpdateRequest(budget=None)

    with pytest.raises(ValidationError):
        EvalTokenRequest(diet="veg", city="Pune", lat=18.5)


def test_mcp_contextvar_binding() -> None:
    with pytest.raises(HTTPException) as exc_info:
        get_mcp_current_user()
    assert exc_info.value.status_code == 401

    user = AuthUser(
        id=uuid4(),
        city="Bengaluru",
        diet="veg",
        allergens=("peanut",),
        default_budget=500,
    )
    with bind_current_user(user):
        assert get_mcp_current_user() == user
    with pytest.raises(HTTPException):
        get_mcp_current_user()


def test_jwks_verify_async_runs_off_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    verifier = JWKSJWTVerifier("https://example.supabase.co/auth/v1/.well-known/jwks.json", "iss")
    loop_thread_id: int | None = None
    worker_thread_id: int | None = None

    def _fake_verify(_token: str) -> VerifiedClaims:
        nonlocal worker_thread_id
        worker_thread_id = threading.get_ident()
        return VerifiedClaims(user_id=uuid4(), email=None)

    monkeypatch.setattr(verifier, "verify", _fake_verify)

    async def _run() -> None:
        nonlocal loop_thread_id
        loop_thread_id = threading.get_ident()
        await verifier.verify_async("tok")

    asyncio.run(_run())
    assert loop_thread_id is not None and worker_thread_id is not None
    assert worker_thread_id != loop_thread_id


def test_expired_jwt_rejected_401_offline(monkeypatch: pytest.MonkeyPatch) -> None:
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

    verifier = JWKSJWTVerifier(settings.supabase_jwks_url, settings.supabase_issuer)
    monkeypatch.setattr(
        verifier._jwks_client,
        "get_signing_key_from_jwt",
        lambda _token: SimpleNamespace(key=public_key),
    )
    with pytest.raises(TokenVerificationError):
        verifier.verify(expired_token)

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: DummyPool())
    app = create_app(settings=settings)
    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.jwt_verifier._jwks_client,
            "get_signing_key_from_jwt",
            lambda _token: SimpleNamespace(key=public_key),
        )
        resp = client.get("/api/profile", headers={"Authorization": f"Bearer {expired_token}"})
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


def test_valid_jwt_missing_profile_rejected_401_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_key = ec.generate_private_key(ec.SECP256R1())
    public_key = private_key.public_key()
    settings = fake_settings()
    valid_token = jwt.encode(
        {
            "sub": str(uuid4()),
            "aud": "authenticated",
            "iss": settings.supabase_issuer,
            "exp": int(time.time()) + 300,
        },
        private_key,
        algorithm="ES256",
    )

    async def _missing_profile(_conn: object, _user_id: UUID, email: str | None = None):
        return None

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: DummyPool())
    monkeypatch.setattr(auth_deps, "load_auth_user", _missing_profile)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.jwt_verifier._jwks_client,
            "get_signing_key_from_jwt",
            lambda _token: SimpleNamespace(key=public_key),
        )
        resp = client.get("/api/profile", headers={"Authorization": f"Bearer {valid_token}"})
    assert resp.status_code == 401
    assert resp.json()["detail"] == "User profile not found."
    assert resp.headers.get("www-authenticate") == "Bearer"


def test_supabase_auth_client_429_and_timeout_handling() -> None:
    def _429_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "12"},
            json={"msg": "rate limit exceeded"},
        )

    def _timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    def _connect_err_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_429_handler)) as c:
            client = SupabaseAuthClient(c, "https://example.supabase.co", "pub", "sec")
            for coro in (
                client.signup("a@b.dev", "123456"),
                client.login("a@b.dev", "123456"),
                client.admin_create_confirmed_user("a@b.dev", "123456"),
            ):
                with pytest.raises(SupabaseAuthError) as exc_info:
                    await coro
                assert exc_info.value.status_code == 429
                assert exc_info.value.retry_after == "12"

        async with httpx.AsyncClient(transport=httpx.MockTransport(_timeout_handler)) as c:
            client = SupabaseAuthClient(c, "https://example.supabase.co", "pub", "sec")
            with pytest.raises(SupabaseAuthError) as exc_info:
                await client.login("a@b.dev", "123456")
            assert exc_info.value.status_code == 504

        async with httpx.AsyncClient(transport=httpx.MockTransport(_connect_err_handler)) as c:
            client = SupabaseAuthClient(c, "https://example.supabase.co", "pub", "sec")
            with pytest.raises(SupabaseAuthError) as exc_info:
                await client.admin_list_users()
            assert exc_info.value.status_code == 502

    asyncio.run(_run())

    for mode in ("signup", "login", "eval"):
        with pytest.raises(HTTPException) as exc_info:
            auth_api._raise_upstream_auth_error(
                SupabaseAuthError(429, "slow down", retry_after="12"),
                mode=mode,
            )
        assert exc_info.value.status_code == 429
        assert exc_info.value.headers == {"Retry-After": "12"}


def test_signup_validation_and_rollback_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    deleted: list[UUID] = []

    async def _fake_allergens(_conn: object, raw: list[str]) -> list[str]:
        if "unknown_allergen" in raw:
            raise ValueError("Unknown allergen")
        return []

    async def _fake_signup(_email: str, _password: str) -> SupabaseSession:
        return SupabaseSession(
            user_id=uuid4(), email=_email, access_token="tok", refresh_token="ref"
        )

    async def _fake_delete(user_id: UUID | str) -> None:
        deleted.append(UUID(str(user_id)))

    async def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated DB failure")

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: DummyPool())
    monkeypatch.setattr(auth_api, "normalize_and_validate_allergens", _fake_allergens)
    monkeypatch.setattr(auth_api, "create_profile", _boom)

    app = create_app(settings=fake_settings())
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.supabase_auth, "signup", _fake_signup)
        monkeypatch.setattr(app.state.supabase_auth, "admin_delete_user", _fake_delete)

        r_invalid = client.post(
            "/api/auth/signup",
            json={
                "email": "nobody@twiggygenie.dev",
                "password": "StrongPassword123!",
                "city": "Delhi",
                "diet": "veg",
                "allergens": ["unknown_allergen"],
            },
        )
        assert r_invalid.status_code == 422
        assert deleted == []

        r_rb = client.post(
            "/api/auth/signup",
            json={
                "email": "rollback@twiggygenie.dev",
                "password": "StrongPassword123!",
                "city": "Delhi",
                "diet": "veg",
                "allergens": [],
            },
        )
        assert r_rb.status_code == 500
        assert len(deleted) == 1


def test_malformed_jwt_rejected_401_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_module, "create_pool", lambda _settings: DummyPool())
    with TestClient(create_app(settings=fake_settings())) as client:
        for token in ("garbage", "a.b.c", "eyJhbGciOiJFUzI1NiJ9.!!!.sig"):
            resp = client.get("/api/profile", headers={"Authorization": f"Bearer {token}"})
            assert resp.status_code == 401, token
            assert resp.headers.get("www-authenticate") == "Bearer"


def test_refresh_returns_rotated_tokens_and_401_for_a_dead_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _gotrue(request: httpx.Request) -> httpx.Response:
        assert request.url.params["grant_type"] == "refresh_token"
        if json.loads(request.content) != {"refresh_token": "old"}:
            return httpx.Response(400, json={"msg": "Invalid Refresh Token"})
        return httpx.Response(
            200,
            json={"access_token": "new-jwt", "refresh_token": "new", "user": {"id": str(uuid4())}},
        )

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: DummyPool())
    app = create_app(settings=fake_settings())
    with TestClient(app) as client:
        app.state.supabase_auth = SupabaseAuthClient(
            httpx.AsyncClient(transport=httpx.MockTransport(_gotrue)),
            "https://example.supabase.co",
            "pub",
            "sec",
        )
        ok = client.post("/api/auth/refresh", json={"refresh_token": "old"})
        assert ok.status_code == 200
        assert ok.json() == {"token": "new-jwt", "refresh_token": "new"}
        dead = client.post("/api/auth/refresh", json={"refresh_token": "used"})
        assert dead.status_code == 401


@pytest.mark.parametrize("violation", [UniqueViolation, ForeignKeyViolation])
def test_signup_for_existing_account_conflicts_without_deleting_it(
    monkeypatch: pytest.MonkeyPatch,
    violation: type[psycopg.Error],
) -> None:
    deleted: list[UUID] = []

    async def _signup(email: str, _password: str) -> SupabaseSession:
        return SupabaseSession(
            user_id=uuid4(), email=email, access_token="tok", refresh_token="ref"
        )

    async def _delete(user_id: UUID) -> None:
        deleted.append(user_id)

    async def _allergens(_conn: object, _raw: list[str]) -> list[str]:
        return []

    async def _conflict(*_args, **_kwargs):
        raise violation("simulated")

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: DummyPool())
    monkeypatch.setattr(auth_api, "normalize_and_validate_allergens", _allergens)
    monkeypatch.setattr(auth_api, "create_profile", _conflict)
    app = create_app(settings=fake_settings())
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.supabase_auth, "signup", _signup)
        monkeypatch.setattr(app.state.supabase_auth, "admin_delete_user", _delete)
        resp = client.post(
            "/api/auth/signup",
            json={
                "email": "existing@twiggygenie.dev",
                "password": "StrongPassword123!",
                "city": "Delhi",
                "diet": "veg",
                "allergens": [],
            },
        )
    assert resp.status_code == 409
    assert deleted == []


def test_db_dependency_commits_before_response_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class _RecordingPool(DummyPool):
        @asynccontextmanager
        async def connection(self):
            yield object()
            events.append("commit")

    async def _view_cart(_conn, _user) -> CartResponse:
        return CartResponse.empty(500)

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: _RecordingPool())
    monkeypatch.setattr(commerce_api, "view_cart", _view_cart)
    app = create_app(settings=fake_settings())
    app.dependency_overrides[auth_deps.get_current_user] = lambda: sample_user()

    async def _recording_app(scope, receive, send):
        async def _send(message):
            if message["type"] == "http.response.start":
                events.append("response")
            await send(message)

        await app(scope, receive, _send)

    with TestClient(app):
        client = TestClient(_recording_app)
        assert client.get("/api/cart").status_code == 200
    assert events == ["commit", "response"]


@pytest.mark.live
def test_live_human_signup_e2e() -> None:
    created_ids: list[UUID] = []
    app = create_app()
    with TestClient(app) as client:
        db_url = app.state.settings.database_url.get_secret_value()
        try:
            # Weak password rejected with 422 before calling Supabase.
            r_weak = client.post(
                "/api/auth/signup",
                json={
                    "email": f"weak.{uuid4().hex[:10]}@gmail.com",
                    "password": "12345",
                    "city": "Chennai",
                },
            )
            assert r_weak.status_code == 422

            # Real non-reserved domain synthetic address (deleted immediately in finally).
            email = f"twiggy.genie.audit.{uuid4().hex[:12]}@gmail.com"
            r_signup = client.post(
                "/api/auth/signup",
                json={
                    "email": email,
                    "password": secrets.token_urlsafe(18),
                    "city": "Chennai",
                    "diet": "vegetarian",
                    "allergens": ["peanuts"],
                    "budget": 550,
                },
            )
            assert r_signup.status_code == 201, r_signup.text
            body = r_signup.json()
            created_ids.append(UUID(body["user"]["id"]))

            assert body["email_confirmation_required"] is False
            token = body["token"]
            assert isinstance(token, str) and token
            assert jwt.get_unverified_header(token)["alg"] == "ES256"
            assert body["user"]["diet"] == "veg"
            assert body["user"]["allergens"] == ["peanut"]
            assert body["user"]["address"] is None
            assert body["user"]["lat"] is None
            assert body["user"]["lng"] is None
            assert body["user"]["is_eval"] is False

            prof = client.get("/api/profile", headers={"Authorization": f"Bearer {token}"})
            assert prof.status_code == 200, prof.text
            assert prof.json()["address"] is None
            assert prof.json()["lat"] is None
            assert prof.json()["lng"] is None
        finally:
            _delete_users(app, created_ids)
            _assert_cascaded(db_url, created_ids)


@pytest.mark.live
def test_live_eval_token_profile_bearer_and_isolation() -> None:
    created_ids: list[UUID] = []
    app = create_app()
    with TestClient(app) as client:
        db_url = app.state.settings.database_url.get_secret_value()
        try:
            assert client.get("/api/profile").status_code == 401
            r_bad = client.get(
                "/api/profile",
                headers={"Authorization": "Bearer not-a-jwt"},
            )
            assert r_bad.status_code == 401
            assert r_bad.headers.get("www-authenticate") == "Bearer"

            fake_hs256 = jwt.encode(
                {"sub": str(uuid4()), "aud": "authenticated", "iss": "fake", "exp": 9999999999},
                "test-hs256-secret-key-at-least-32-bytes!",
                algorithm="HS256",
            )
            assert (
                client.get(
                    "/api/profile",
                    headers={"Authorization": f"Bearer {fake_hs256}"},
                ).status_code
                == 401
            )

            # Eval token without address/lat/lng uses deterministic Bengaluru centroid.
            r_eval_a = client.post(
                "/api/eval/token",
                json={
                    "diet": "non-veg",
                    "allergens": ["peanuts", "dairy"],
                    "city": "bengaluru",
                },
            )
            assert r_eval_a.status_code == 200, r_eval_a.text
            token_a = r_eval_a.json()["token"]
            assert jwt.get_unverified_header(token_a)["alg"] == "ES256"
            uid_a = _decode_user_id(token_a)
            created_ids.append(uid_a)

            tampered = token_a[:-4] + ("AAAA" if not token_a.endswith("AAAA") else "BBBB")
            assert (
                client.get(
                    "/api/profile",
                    headers={"Authorization": f"Bearer {tampered}"},
                ).status_code
                == 401
            )

            headers_a = {"Authorization": f"Bearer {token_a}"}
            body_a = client.get("/api/profile", headers=headers_a).json()

            async def _fetch_centroid() -> tuple[float, float]:
                async with await psycopg.AsyncConnection.connect(
                    db_url, connect_timeout=10
                ) as conn:
                    return await get_city_centroid(conn, "Bengaluru")

            c_lat, c_lng = asyncio.run(_fetch_centroid())
            assert body_a["id"] == str(uid_a)
            assert body_a["city"] == "Bengaluru"
            assert body_a["diet"] == "nonveg"
            assert body_a["allergens"] == ["dairy", "peanut"]
            assert body_a["budget"] == 500
            assert body_a["is_eval"] is True
            assert body_a["address"] == "Eval Default Address, Bengaluru"
            assert math.isclose(body_a["lat"], c_lat, abs_tol=1e-6)
            assert math.isclose(body_a["lng"], c_lng, abs_tol=1e-6)

            r_eval_b = client.post(
                "/api/eval/token",
                json={
                    "diet": "jain",
                    "allergens": ["gluten"],
                    "city": "Mumbai",
                    "budget": 450,
                    "address": "10 Marine Drive, Mumbai",
                    "lat": 18.9432,
                    "lng": 72.8235,
                },
            )
            assert r_eval_b.status_code == 200, r_eval_b.text
            token_b = r_eval_b.json()["token"]
            uid_b = _decode_user_id(token_b)
            created_ids.append(uid_b)
            headers_b = {"Authorization": f"Bearer {token_b}"}

            body_b = client.get("/api/profile", headers=headers_b).json()
            assert body_b["id"] == str(uid_b)
            assert body_b["address"] == "10 Marine Drive, Mumbai"
            assert body_b["lat"] == 18.9432
            assert body_b["lng"] == 72.8235

            r_patch = client.patch(
                "/api/profile",
                headers=headers_a,
                json={"budget": 750, "allergens": ["shellfish"], "diet": "vegetarian"},
            )
            assert r_patch.status_code == 200, r_patch.text
            patched_a = r_patch.json()
            assert patched_a["budget"] == 750
            assert patched_a["allergens"] == ["shellfish"]
            assert patched_a["diet"] == "veg"
            assert patched_a["address"] == "Eval Default Address, Bengaluru"

            still_b = client.get("/api/profile", headers=headers_b).json()
            assert still_b["budget"] == 450
            assert still_b["allergens"] == ["gluten"]

            assert (
                client.patch(
                    "/api/profile",
                    headers=headers_a,
                    json={"allergens": ["mustard"]},
                ).status_code
                == 422
            )
            r_clear = client.patch(
                "/api/profile",
                headers=headers_a,
                json={"address": None, "lat": None, "lng": None},
            )
            assert r_clear.status_code == 200, r_clear.text
            assert r_clear.json()["address"] is None
            assert r_clear.json()["lat"] is None
            assert r_clear.json()["lng"] is None
            assert (
                client.patch(
                    "/api/profile",
                    headers=headers_a,
                    json={"lat": 12.97},
                ).status_code
                == 422
            )
        finally:
            _delete_users(app, created_ids)
            _assert_cascaded(db_url, created_ids)


@pytest.mark.live
def test_live_login_and_wrong_password() -> None:
    created_ids: list[UUID] = []
    app = create_app()
    email = f"eval-login-{uuid4().hex}@eval.twiggy.local"
    password = secrets.token_urlsafe(24)

    with TestClient(app) as client:
        db_url = app.state.settings.database_url.get_secret_value()
        try:
            uid = _create_confirmed_user(app, email=email, password=password)
            created_ids.append(uid)

            async def _seed_profile() -> None:
                async with await psycopg.AsyncConnection.connect(
                    db_url, connect_timeout=10
                ) as conn:
                    await create_profile(
                        conn,
                        user_id=uid,
                        city="Pune",
                        diet="eggetarian",
                        allergens=["soy"],
                        default_budget=400,
                        address=None,
                        lat=None,
                        lng=None,
                        is_eval=False,
                        email=email,
                    )

            asyncio.run(_seed_profile())

            assert (
                client.post(
                    "/api/auth/login",
                    json={"email": email, "password": "wrong-password"},
                ).status_code
                == 401
            )

            r_ok = client.post(
                "/api/auth/login",
                json={"email": email, "password": password},
            )
            assert r_ok.status_code == 200, r_ok.text
            data = r_ok.json()
            assert data["token"]
            assert data["user"]["id"] == str(uid)
            assert data["user"]["address"] is None
            assert data["user"]["lat"] is None
            assert data["user"]["lng"] is None

            r_new = client.post("/api/auth/refresh", json={"refresh_token": data["refresh_token"]})
            assert r_new.status_code == 200, r_new.text
            assert r_new.json()["refresh_token"] != data["refresh_token"]
            headers = {"Authorization": f"Bearer {r_new.json()['token']}"}
            assert client.get("/api/profile", headers=headers).json()["id"] == str(uid)
            r_bad = client.post("/api/auth/refresh", json={"refresh_token": "not-a-token"})
            assert r_bad.status_code == 401
        finally:
            _delete_users(app, created_ids)
            _assert_cascaded(db_url, created_ids)
