"""Application configuration loaded from environment / local .env file."""

from __future__ import annotations

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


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

    @property
    def supabase_issuer(self) -> str:
        return f"{self.supabase_url.rstrip('/')}/auth/v1"

    @property
    def supabase_jwks_url(self) -> str:
        return f"{self.supabase_issuer}/.well-known/jwks.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
