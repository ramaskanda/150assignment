from datetime import date
from functools import lru_cache
from typing import Any

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_API_KEY_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "150 Concierge API"
    environment: str = "local"

    database_url: str = "postgresql+psycopg://localhost:5432/concierge"
    # Non-login Postgres role the API switches to for member-scoped requests.
    # Row-level security policies apply to this role (superusers bypass RLS).
    app_db_role: str = "concierge_app"
    # Tests run each client on its own event loop; pooled async connections
    # can't cross loops, so they use NullPool.
    db_null_pool: bool = False

    cors_origins: list[str] = ["http://localhost:3000"]

    # Shared key every /api/v1 request must send as X-API-Key. Required (the API
    # won't start without it) except in the unit tests. It also ships in the web
    # bundle, so it keeps out scanners and stray scripts; it does not identify
    # the member.
    api_key: SecretStr | None = None

    # "Today" for the assignment. Callers may pass an earlier as_of for testing.
    default_as_of: date = date(2026, 11, 27)

    # Chat
    llm_provider: str = "none"  # "none" | "litellm"
    # Any LiteLLM model string: anthropic/<model>, openai/<model>, gemini/<model>,
    # bedrock/<model>, azure/<deployment>, ollama/<model>, openai/<model> + LLM_API_BASE
    # for any OpenAI-compatible server.
    llm_model: str = "anthropic/claude-haiku-5-5"
    llm_api_key: SecretStr | None = None  # else LiteLLM reads the provider's own env var
    llm_api_base: str | None = None  # self-hosted or OpenAI-compatible endpoint
    llm_max_tokens: int = 16000
    # Ask for the JSON reply via response_format. Turn off for models that reject it;
    # the prompt still describes the format.
    llm_structured_output: bool = True
    # Passed straight to the provider, e.g. {"reasoning_effort": "low"} (JSON in env).
    llm_extra_params: dict[str, Any] = {}
    # Classifier (first call): defaults to llm_model. It reads one message and
    # returns a small JSON object, so a cheaper model can be set here.
    llm_classifier_model: str | None = None
    llm_classifier_max_tokens: int = 8000
    # Extra provider params for the classifier only; unset = same as llm_extra_params.
    llm_classifier_extra_params: dict[str, Any] | None = None
    # Both calls together. Must stay below pending_query_stale_seconds.
    llm_timeout_seconds: float = 45.0
    chat_history_turns: int = 6
    # Days of Band data always in the member record. Anything else a question
    # needs (older dates, averages) is loaded on request by code.
    context_daily_days: int = 7
    pending_query_stale_seconds: int = 60

    seed_on_start: bool = False
    seed_data_path: str = "seed_data"

    @field_validator("api_key")
    @classmethod
    def _strong_api_key(cls, v: SecretStr | None) -> SecretStr | None:
        if v is None or not v.get_secret_value():
            return None
        if len(v.get_secret_value()) < MIN_API_KEY_LENGTH:
            raise ValueError(
                f"API_KEY must be at least {MIN_API_KEY_LENGTH} characters; generate one with "
                "python -c 'import secrets; print(secrets.token_urlsafe(48))'"
            )
        return v

    @model_validator(mode="after")
    def _api_key_required(self) -> "Settings":
        # Every running API checks X-API-Key, locally too. Only the unit tests
        # (ENVIRONMENT=test, set in tests/conftest.py) run without one.
        if self.api_key is None and self.environment != "test":
            raise ValueError(
                "API_KEY is required (at least 32 characters). Set it in api/.env; generate "
                "one with python -c 'import secrets; print(secrets.token_urlsafe(48))'"
            )
        return self

    @field_validator("database_url")
    @classmethod
    def _use_psycopg_driver(cls, v: str) -> str:
        # Railway and most hosts hand out postgres:// or postgresql:// URLs.
        for prefix in ("postgres://", "postgresql://"):
            if v.startswith(prefix):
                return "postgresql+psycopg://" + v[len(prefix) :]
        return v

    @field_validator("app_db_role")
    @classmethod
    def _safe_identifier(cls, v: str) -> str:
        if not v.replace("_", "").isalnum():
            raise ValueError("app_db_role must be a plain identifier")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
