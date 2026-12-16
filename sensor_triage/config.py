"""Settings, read from the environment or a .env file.

Nothing secret lives in code. Every field below can be set as an environment
variable named in upper case, e.g. ``SENSOR_API_KEY``.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the tools and, from Stage 2, the agent."""

    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", case_sensitive=False
    )

    # --- the IoT sensor platform this project wraps -----------------------
    sensor_api_base_url: str = "http://127.0.0.1:8000"
    sensor_api_key: str | None = None
    sensor_api_timeout_seconds: float = 5.0
    sensor_api_max_retries: int = 2
    sensor_api_backoff_base_seconds: float = 0.5

    # --- the LLM the agent uses from Stage 2 on ---------------------------
    # Tests never read these: they inject a stub LLM.
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str | None = None
    llm_base_url: str | None = None


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings object (cached)."""
    return Settings()
