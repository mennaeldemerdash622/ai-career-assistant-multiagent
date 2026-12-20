"""Define application settings and load them on first use."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Centralized application configuration."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: SecretStr | None = None
    groq_model: str | None = None
    jsearch_api_key: SecretStr | None = None
    temperature: float = Field(default=0.0, ge=0, le=2)
    max_retries: int = Field(default=2, ge=0)
    max_agent_steps: int = Field(default=12, ge=1)
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "ai-career-assistant"
    app_env: Literal["local", "production"] = "local"


@lru_cache(maxsize=2)
def _get_cached_settings(load_dotenv_file: bool) -> Settings:
    if load_dotenv_file:
        return Settings()
    return Settings(_env_file=None)


def get_settings(*, load_dotenv_file: bool = True) -> Settings:
    """Return cached settings for the requested dotenv mode.

    Treat the instance as read-only. Environment or dotenv changes take effect
    after a process restart or get_settings.cache_clear().
    """
    return _get_cached_settings(load_dotenv_file)


get_settings.cache_clear = _get_cached_settings.cache_clear
get_settings.cache_info = _get_cached_settings.cache_info
get_settings.cache_parameters = _get_cached_settings.cache_parameters
