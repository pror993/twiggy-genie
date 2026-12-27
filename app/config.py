"""Application configuration loaded from environment / local .env file."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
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
    db_pool_min_size: int = Field(default=1, ge=1)
    db_pool_max_size: int = Field(default=8, ge=1)

    @model_validator(mode="after")
    def _check_pool_bounds(self) -> Settings:
        if self.db_pool_max_size < self.db_pool_min_size:
            raise ValueError("db_pool_max_size must be >= db_pool_min_size")
        return self

    # In-process TTL cache settings (disable in tests or debugging via CACHE_ENABLED=false).
    cache_enabled: bool = True
    catalog_cache_ttl_seconds: float = Field(default=600.0, gt=0.0)
    profile_cache_ttl_seconds: float = Field(default=20.0, gt=0.0)

    # Adaptive multi-provider LLM router configuration.
    llm_routing_mode: Literal["priority", "fastest"] = "priority"
    llm_cooldown_seconds: float = Field(default=60.0, ge=0.0)
    llm_timeout_seconds: float = Field(default=25.0, gt=0.0)
    llm_models_json: str = ""
    gemini_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    openrouter_primary_model: str = "anthropic/claude-haiku-5.5"
    openrouter_fallback_models: str = "google/gemini-3-flash-preview,openai/gpt-5-mini"
    openai_api_key: SecretStr | None = None

    # Live order tracking SSE polling interval (seconds).
    order_stream_poll_seconds: float = Field(default=2.0, gt=0.0)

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

    @property
    def openrouter_fallback_models_list(self) -> list[str]:
        return _split_csv(self.openrouter_fallback_models)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
