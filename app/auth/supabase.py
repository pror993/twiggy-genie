"""Thin async HTTP wrapper for Supabase Auth (GoTrue) using modern apikey headers.

Modern `sb_publishable_*` and `sb_secret_*` keys MUST be sent ONLY in the
`apikey` header — never in `Authorization: Bearer`, which Supabase reserves
exclusively for user session JWTs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx

USER_AGENT = "twiggy-genie-backend/0.1"


class SupabaseAuthError(Exception):
    """Error raised when a Supabase Auth request fails or times out."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        retry_after: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.retry_after = retry_after


@dataclass(frozen=True)
class SupabaseSession:
    """User ID and session tokens; signup returns no tokens until the email is confirmed."""

    user_id: UUID
    email: str | None
    access_token: str | None
    refresh_token: str | None


def _extract_error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return f"Supabase Auth returned HTTP {response.status_code}."
    if isinstance(body, dict):
        for key in ("msg", "error_description", "message", "error"):
            val = body.get(key)
            if isinstance(val, str) and val.strip():
                return val
    return f"Supabase Auth returned HTTP {response.status_code}."


class SupabaseAuthClient:
    """Async wrapper over Supabase Auth endpoints."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        supabase_url: str,
        publishable_key: str,
        secret_key: str,
    ) -> None:
        self._client = http_client
        self._base_url = supabase_url.rstrip("/")
        self._publishable_key = publishable_key
        self._secret_key = secret_key

    def _public_headers(self) -> dict[str, str]:
        return {
            "apikey": self._publishable_key,
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }

    def _admin_headers(self) -> dict[str, str]:
        return {
            "apikey": self._secret_key,
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }

    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        url = f"{self._base_url}{path}"
        try:
            resp = await self._client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            raise SupabaseAuthError(504, "Supabase Auth request timed out.") from exc
        except httpx.RequestError as exc:
            raise SupabaseAuthError(502, "Unable to reach Supabase Auth.") from exc
        if resp.status_code >= 400:
            raise SupabaseAuthError(
                resp.status_code,
                _extract_error_message(resp),
                retry_after=resp.headers.get("Retry-After"),
            )
        return resp

    async def signup(self, email: str, password: str) -> SupabaseSession:
        """Register a human user via publishable key (`apikey` header only)."""
        resp = await self._request(
            "POST",
            "/auth/v1/signup",
            headers=self._public_headers(),
            json={"email": email, "password": password},
        )
        data = resp.json()
        user_obj = data.get("user") if isinstance(data.get("user"), dict) else data
        user_id = UUID(user_obj["id"])
        token = data.get("access_token")
        return SupabaseSession(
            user_id=user_id,
            email=user_obj.get("email"),
            access_token=token if isinstance(token, str) else None,
            refresh_token=data.get("refresh_token"),
        )

    async def _token_grant(self, grant_type: str, body: dict[str, str]) -> SupabaseSession:
        resp = await self._request(
            "POST",
            "/auth/v1/token",
            params={"grant_type": grant_type},
            headers=self._public_headers(),
            json=body,
        )
        data = resp.json()
        return SupabaseSession(
            user_id=UUID(data["user"]["id"]),
            email=data["user"].get("email"),
            access_token=data["access_token"],
            refresh_token=data["refresh_token"],
        )

    async def login(self, email: str, password: str) -> SupabaseSession:
        """Authenticate an existing user via password grant."""
        return await self._token_grant("password", {"email": email, "password": password})

    async def refresh(self, refresh_token: str) -> SupabaseSession:
        """Exchange a refresh token for a new session; Supabase rotates the refresh token."""
        return await self._token_grant("refresh_token", {"refresh_token": refresh_token})

    async def admin_create_confirmed_user(
        self,
        email: str,
        password: str,
        user_metadata: dict[str, Any] | None = None,
    ) -> UUID:
        """Create a pre-confirmed user via Admin API (`apikey: secret` header only)."""
        payload: dict[str, Any] = {
            "email": email,
            "password": password,
            "email_confirm": True,
        }
        if user_metadata is not None:
            payload["user_metadata"] = user_metadata
        resp = await self._request(
            "POST",
            "/auth/v1/admin/users",
            headers=self._admin_headers(),
            json=payload,
        )
        return UUID(resp.json()["id"])

    async def admin_list_users(self, page: int = 1, per_page: int = 100) -> list[dict[str, Any]]:
        """List Auth users via Admin API (`apikey: secret` header only)."""
        resp = await self._request(
            "GET",
            "/auth/v1/admin/users",
            params={"page": page, "per_page": per_page},
            headers=self._admin_headers(),
        )
        data = resp.json()
        if isinstance(data, dict) and isinstance(data.get("users"), list):
            return data["users"]
        return []

    async def admin_delete_user(self, user_id: UUID | str) -> None:
        """Delete an Auth user via Admin API (cascades to public.user_profiles)."""
        try:
            await self._request(
                "DELETE",
                f"/auth/v1/admin/users/{user_id}",
                headers=self._admin_headers(),
            )
        except SupabaseAuthError as exc:
            if exc.status_code == 404:
                return
            raise
