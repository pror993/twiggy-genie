"""Application configuration loaded from environment / local .env file."""

from __future__ import annotations

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


class Settings(BaseSettings):
    """Runtime settings for Twiggy Genie backend (Option 2: Supabase Auth + Session pooler)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: SecretStr
    supabase_url: str
    supabase_publishable_key: str
    supabase_secret_key: SecretStr

    # Conservative pool sizing for Supabase Session pooler (:5432), which pins
    # one backend Postgres connection per client session.
    db_pool_min_size: int = 1
    db_pool_max_size: int = 8

    # Comma-separated allowlists for DNS rebinding protection on /mcp and browser CORS.
    mcp_allowed_hosts: str = "127.0.0.1:*,localhost:*,[::1]:*"
    mcp_allowed_origins: str = "http://127.0.0.1:*,http://localhost:*,http://[::1]:*"
    cors_allow_origins: str = (
        "http://127.0.0.1:3000,http://localhost:3000,"
        "http://127.0.0.1:5173,http://localhost:5173,"
        "http://127.0.0.1:6274,http://localhost:6274"
    )

    @property
    def supabase_issuer(self) -> str:
        return f"{self.supabase_url.rstrip('/')}/auth/v1"

    @property
    def supabase_jwks_url(self) -> str:
        return f"{self.supabase_issuer}/.well-known/jwks.json"

    @property
    def mcp_allowed_hosts_list(self) -> list[str]:
        return _split_csv(self.mcp_allowed_hosts)

    @property
    def mcp_allowed_origins_list(self) -> list[str]:
        return _split_csv(self.mcp_allowed_origins)

    @property
    def cors_allow_origins_list(self) -> list[str]:
        return _split_csv(self.cors_allow_origins)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
