"""Auth endpoints: human signup/login and the POST /api/eval/token grading contract."""

from __future__ import annotations

import logging
import secrets
from typing import Annotated, Literal, NoReturn
from uuid import UUID, uuid4

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request, status
from psycopg.errors import ForeignKeyViolation, UniqueViolation
from psycopg_pool import AsyncConnectionPool

from app.auth.supabase import SupabaseAuthClient, SupabaseAuthError
from app.schemas.auth import (
    AuthResponse,
    EvalTokenRequest,
    EvalTokenResponse,
    LoginRequest,
    ProfileResponse,
    RefreshRequest,
    RefreshResponse,
    SignupRequest,
)
from app.services.allergens import normalize_and_validate_allergens, normalize_city
from app.services.geo import get_city_centroid
from app.services.profiles import EVAL_EMAIL_DOMAIN, create_profile, load_auth_user

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["auth"])


def _get_auth_client(request: Request) -> SupabaseAuthClient:
    return request.app.state.supabase_auth


def _get_pool(request: Request) -> AsyncConnectionPool:
    return request.app.state.db_pool


async def _safe_delete_auth_user(auth_client: SupabaseAuthClient, user_id: UUID) -> None:
    try:
        await auth_client.admin_delete_user(user_id)
    except Exception:
        logger.warning("Failed to roll back Supabase Auth user %s.", user_id, exc_info=False)


def _raise_upstream_auth_error(
    exc: SupabaseAuthError,
    *,
    mode: Literal["signup", "login", "refresh", "eval"],
) -> NoReturn:
    """Translate GoTrue errors while preserving 429 + Retry-After and 503/504."""
    headers = {"Retry-After": exc.retry_after} if exc.retry_after else None

    if exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=exc.message,
            headers=headers,
        ) from exc

    if exc.status_code in (
        status.HTTP_502_BAD_GATEWAY,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        status.HTTP_504_GATEWAY_TIMEOUT,
    ):
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
            headers=headers,
        ) from exc

    if mode == "signup":
        is_duplicate = exc.status_code == 422 and "already" in exc.message.lower()
        code = status.HTTP_409_CONFLICT if is_duplicate else exc.status_code
        if code >= 500:
            code = status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code=code, detail=exc.message) from exc

    if mode in ("login", "refresh"):
        code = (
            status.HTTP_401_UNAUTHORIZED
            if exc.status_code in (400, 401)
            else status.HTTP_502_BAD_GATEWAY
        )
        raise HTTPException(status_code=code, detail=exc.message) from exc

    raise HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=f"Failed to create eval user: {exc.message}",
    ) from exc


async def _validate_profile_inputs(
    conn: psycopg.AsyncConnection,
    city_raw: str,
    allergens_raw: list[str],
) -> tuple[str, list[str]]:
    try:
        city = normalize_city(city_raw)
        allergens = await normalize_and_validate_allergens(conn, allergens_raw)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    return city, allergens


@router.post("/auth/signup", status_code=status.HTTP_201_CREATED)
async def signup(
    payload: SignupRequest,
    pool: Annotated[AsyncConnectionPool, Depends(_get_pool)],
    auth_client: Annotated[SupabaseAuthClient, Depends(_get_auth_client)],
) -> AuthResponse:
    """Register a human user and create their profile (strict null-address behavior).

    Borrows DB connections only around SQL statements so external GoTrue HTTP
    latency never pins a Session pooler connection.
    """
    async with pool.connection() as conn:
        city, allergens = await _validate_profile_inputs(conn, payload.city, payload.allergens)

    try:
        session = await auth_client.signup(payload.email, payload.password)
    except SupabaseAuthError as exc:
        _raise_upstream_auth_error(exc, mode="signup")

    try:
        async with pool.connection() as conn:
            user = await create_profile(
                conn,
                user_id=session.user_id,
                city=city,
                diet=payload.diet,
                allergens=allergens,
                default_budget=payload.budget,
                address=payload.address,
                lat=payload.lat,
                lng=payload.lng,
                is_eval=False,
                email=session.email,
            )
    except (UniqueViolation, ForeignKeyViolation) as exc:
        # For an already registered email GoTrue returns the existing user, or a decoy id when
        # it is confirmed. Neither was created by this request, so neither may be deleted.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="User already registered.",
        ) from exc
    except Exception as exc:
        await _safe_delete_auth_user(auth_client, session.user_id)
        logger.exception("Profile creation failed after signup; rolled back Auth user.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create user profile.",
        ) from exc

    return AuthResponse(
        token=session.access_token,
        refresh_token=session.refresh_token,
        user=ProfileResponse.from_auth_user(user),
        email_confirmation_required=session.access_token is None,
    )


@router.post("/auth/login")
async def login(
    payload: LoginRequest,
    pool: Annotated[AsyncConnectionPool, Depends(_get_pool)],
    auth_client: Annotated[SupabaseAuthClient, Depends(_get_auth_client)],
) -> AuthResponse:
    """Authenticate an existing user via Supabase Auth and return a session JWT."""
    try:
        session = await auth_client.login(payload.email, payload.password)
    except SupabaseAuthError as exc:
        _raise_upstream_auth_error(exc, mode="login")

    async with pool.connection() as conn:
        user = await load_auth_user(conn, session.user_id, email=session.email)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User profile not found.",
        )
    return AuthResponse(
        token=session.access_token,
        refresh_token=session.refresh_token,
        user=ProfileResponse.from_auth_user(user),
        email_confirmation_required=False,
    )


@router.post("/auth/refresh")
async def refresh(
    payload: RefreshRequest,
    auth_client: Annotated[SupabaseAuthClient, Depends(_get_auth_client)],
) -> RefreshResponse:
    """Exchange a refresh token for a new access token and refresh token."""
    try:
        session = await auth_client.refresh(payload.refresh_token)
    except SupabaseAuthError as exc:
        _raise_upstream_auth_error(exc, mode="refresh")
    return RefreshResponse(token=session.access_token, refresh_token=session.refresh_token)


@router.post("/eval/token")
async def create_eval_token(
    payload: EvalTokenRequest,
    pool: Annotated[AsyncConnectionPool, Depends(_get_pool)],
    auth_client: Annotated[SupabaseAuthClient, Depends(_get_auth_client)],
) -> EvalTokenResponse:
    """Create a fresh synthetic eval user and return a genuine ES256 bearer JWT.

    Omitted `address`/`lat`/`lng` fall back to a default address and the city centroid; the
    design note in app/auth/__init__.py explains why only this endpoint may do so.
    """
    async with pool.connection() as conn:
        city, allergens = await _validate_profile_inputs(conn, payload.city, payload.allergens)
        address = payload.address or f"Eval Default Address, {city}"
        if payload.lat is not None and payload.lng is not None:
            lat, lng = payload.lat, payload.lng
        else:
            lat, lng = await get_city_centroid(conn, city)

    email = f"eval-{uuid4().hex}@{EVAL_EMAIL_DOMAIN}"
    password = secrets.token_urlsafe(32)

    try:
        user_id = await auth_client.admin_create_confirmed_user(
            email=email,
            password=password,
            user_metadata={"is_eval": True},
        )
    except SupabaseAuthError as exc:
        logger.warning("Eval user creation failed with HTTP %s.", exc.status_code)
        _raise_upstream_auth_error(exc, mode="eval")

    try:
        async with pool.connection() as conn:
            await create_profile(
                conn,
                user_id=user_id,
                city=city,
                diet=payload.diet,
                allergens=allergens,
                default_budget=payload.budget,
                address=address,
                lat=lat,
                lng=lng,
                is_eval=True,
                email=email,
            )
        session = await auth_client.login(email, password)
        if not session.access_token:
            raise SupabaseAuthError(502, "Supabase returned no access_token for eval user.")
    except SupabaseAuthError as exc:
        await _safe_delete_auth_user(auth_client, user_id)
        logger.warning(
            "Eval token login failed with HTTP %s; rolled back Auth user.",
            exc.status_code,
        )
        _raise_upstream_auth_error(exc, mode="eval")
    except Exception as exc:
        await _safe_delete_auth_user(auth_client, user_id)
        logger.exception("Eval token provisioning failed; rolled back Auth user.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to mint eval token.",
        ) from exc

    return EvalTokenResponse(token=session.access_token)
