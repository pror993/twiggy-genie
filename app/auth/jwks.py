"""Local ES256 JWT verifier backed by Supabase's cached JWKS endpoint."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

import anyio
import jwt
from jwt import PyJWKClient
from jwt.exceptions import PyJWKClientConnectionError, PyJWKClientError, PyJWTError

ALLOWED_ALGORITHMS = ["ES256"]
EXPECTED_AUDIENCE = "authenticated"
# Tolerates small clock drift between this host and Supabase on exp/iat/nbf.
CLOCK_SKEW_LEEWAY_SECONDS = 10


class TokenVerificationError(Exception):
    """Raised when a bearer JWT is missing, malformed, expired, or invalid."""


class JWKSUnavailableError(Exception):
    """Raised when the Supabase JWKS endpoint cannot be reached."""


@dataclass(frozen=True)
class VerifiedClaims:
    """Validated identity claims extracted from a Supabase Auth access token."""

    user_id: UUID
    email: str | None


class JWKSJWTVerifier:
    """Verify Supabase Auth ES256 JWTs locally with cached public keys."""

    def __init__(self, jwks_url: str, issuer: str, cache_lifespan_seconds: int = 3600) -> None:
        self._issuer = issuer
        self._jwks_client = PyJWKClient(
            jwks_url,
            cache_keys=True,
            lifespan=cache_lifespan_seconds,
            timeout=5,
        )

    def verify(self, token: str) -> VerifiedClaims:
        """Validate signature, algorithm, issuer, audience, expiry, and UUID sub.

        Note: PyJWKClient refreshes keys synchronously via urllib on cache miss;
        async callers MUST use `verify_async()` so the event loop is never blocked.
        """
        if not token or not token.strip():
            raise TokenVerificationError("Missing bearer token.")

        try:
            header = jwt.get_unverified_header(token)
        except PyJWTError as exc:
            raise TokenVerificationError("Malformed JWT header.") from exc

        if header.get("alg") != "ES256":
            raise TokenVerificationError("Unsupported JWT signing algorithm.")

        try:
            signing_key = self._jwks_client.get_signing_key_from_jwt(token)
        except PyJWKClientConnectionError as exc:
            raise JWKSUnavailableError("Unable to reach Supabase JWKS endpoint.") from exc
        except PyJWKClientError as exc:
            raise TokenVerificationError("Unknown JWT signing key.") from exc
        except PyJWTError as exc:
            raise TokenVerificationError("Malformed JWT.") from exc

        try:
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=ALLOWED_ALGORITHMS,
                audience=EXPECTED_AUDIENCE,
                issuer=self._issuer,
                leeway=CLOCK_SKEW_LEEWAY_SECONDS,
                options={"require": ["exp", "sub", "aud", "iss"]},
            )
        except PyJWTError as exc:
            raise TokenVerificationError("Invalid or expired JWT.") from exc

        raw_sub = payload.get("sub")
        if not isinstance(raw_sub, str):
            raise TokenVerificationError("JWT missing string sub claim.")
        try:
            user_id = UUID(raw_sub)
        except ValueError as exc:
            raise TokenVerificationError("JWT sub claim is not a valid UUID.") from exc

        email = payload.get("email")
        return VerifiedClaims(user_id=user_id, email=email if isinstance(email, str) else None)

    async def verify_async(self, token: str) -> VerifiedClaims:
        """Run JWT verification (including any JWKS HTTP refresh) off the event loop."""
        return await anyio.to_thread.run_sync(self.verify, token)
