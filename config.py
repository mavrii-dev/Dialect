"""Application configuration.

Reads configuration from environment variables (and a project-local ``.env``).
Nothing is hardcoded that a user may reasonably want to change, and secrets are
never persisted anywhere except the user's own environment / ``.env`` file.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

from core.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"

# Load .env once, without clobbering variables that are already set.
load_dotenv(ENV_FILE, override=False)

AgentRole = Literal["debater", "critic", "judge"]

DEFAULT_MODEL = "llama-3.3-70b-versatile"


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: Path) -> Path:
    raw = _env(name)
    if raw is None:
        return default
    return Path(raw).expanduser()


class Settings(BaseModel):
    """Runtime settings for the whole application."""

    model_config = {"validate_assignment": True}

    groq_api_key: str | None = None
    groq_model: str = DEFAULT_MODEL
    groq_temperature: float = 0.7

    debater_model: str | None = None
    critic_model: str | None = None
    judge_model: str | None = None

    debater_temperature: float | None = None
    critic_temperature: float | None = None
    judge_temperature: float | None = None

    request_timeout: float = 60.0
    max_retries: int = Field(default=4, ge=1, le=10)
    json_retries: int = Field(default=2, ge=0, le=5)

    data_dir: Path = Field(default_factory=lambda: Path("~/.local/share/dialect").expanduser())
    database_path: Path | None = None
    checkpoint_path: Path | None = None
    log_path: Path | None = None

    streaming: bool = True
    summary_trigger_messages: int = Field(default=40, ge=4)
    summary_keep_last: int = Field(default=10, ge=2)
    max_context_turns: int = Field(default=8, ge=2, le=30)
    log_level: str = "INFO"

    @field_validator("groq_temperature", "debater_temperature", "critic_temperature", "judge_temperature")
    @classmethod
    def _valid_temperature(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not 0.0 <= value <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        return value

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = _env_path("DIALECT_DATA_DIR", Path("~/.local/share/dialect").expanduser())
        return cls(
            groq_api_key=_env("GROQ_API_KEY"),
            groq_model=_env("GROQ_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL,
            groq_temperature=_env_float("GROQ_TEMPERATURE", 0.7),
            debater_model=_env("GROQ_DEBATER_MODEL"),
            critic_model=_env("GROQ_CRITIC_MODEL"),
            judge_model=_env("GROQ_JUDGE_MODEL"),
            debater_temperature=(
                _env_float("GROQ_DEBATER_TEMPERATURE", 0.7)
                if _env("GROQ_DEBATER_TEMPERATURE")
                else None
            ),
            critic_temperature=(
                _env_float("GROQ_CRITIC_TEMPERATURE", 0.7)
                if _env("GROQ_CRITIC_TEMPERATURE")
                else None
            ),
            judge_temperature=(
                _env_float("GROQ_JUDGE_TEMPERATURE", 0.7)
                if _env("GROQ_JUDGE_TEMPERATURE")
                else None
            ),
            request_timeout=_env_float("GROQ_REQUEST_TIMEOUT", 60.0),
            max_retries=_env_int("DIALECT_MAX_RETRIES", 4),
            json_retries=_env_int("DIALECT_JSON_RETRIES", 2),
            data_dir=data_dir,
            database_path=_env_path("DIALECT_DB_PATH", data_dir / "dialect.db"),
            checkpoint_path=_env_path("DIALECT_CHECKPOINT_DB", data_dir / "checkpoints.db"),
            log_path=_env_path("DIALECT_LOG_PATH", data_dir / "dialect.log"),
            streaming=_env_bool("DIALECT_STREAMING", True),
            summary_trigger_messages=_env_int("DIALECT_SUMMARY_TRIGGER_MESSAGES", 40),
            summary_keep_last=_env_int("DIALECT_SUMMARY_KEEP_LAST", 10),
            max_context_turns=_env_int("DIALECT_MAX_CONTEXT_TURNS", 8),
            log_level=(_env("DIALECT_LOG_LEVEL", "INFO") or "INFO").upper(),
        )

    @property
    def db_path(self) -> Path:
        return (self.database_path or (self.data_dir / "dialect.db")).expanduser()

    @property
    def ckpt_path(self) -> Path:
        return (self.checkpoint_path or (self.data_dir / "checkpoints.db")).expanduser()

    @property
    def log_file(self) -> Path:
        return (self.log_path or (self.data_dir / "dialect.log")).expanduser()

    def role_model(self, role: AgentRole) -> str:
        override = {
            "debater": self.debater_model,
            "critic": self.critic_model,
            "judge": self.judge_model,
        }[role]
        return override or self.groq_model

    def role_temperature(self, role: AgentRole) -> float:
        override = {
            "debater": self.debater_temperature,
            "critic": self.critic_temperature,
            "judge": self.judge_temperature,
        }[role]
        return self.groq_temperature if override is None else override

    def require_api_key(self) -> str:
        key = (self.groq_api_key or "").strip()
        if not key:
            raise ConfigurationError(
                "GROQ_API_KEY is not set.",
                hint=(
                    "Copy .env.example to .env and add your key from "
                    "https://console.groq.com/keys, or open Settings in the menu."
                ),
            )
        return key

    def masked_api_key(self) -> str:
        key = (self.groq_api_key or "").strip()
        if not key:
            return "not set"
        if len(key) <= 8:
            return "*" * len(key)
        return f"{key[:4]}…{key[-4:]}"

    def ensure_directories(self) -> None:
        self.data_dir.expanduser().mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return process-wide settings loaded from the environment."""
    settings = Settings.from_env()
    settings.ensure_directories()
    return settings


def reload_settings() -> Settings:
    """Clear the cache and reload settings (used after editing .env)."""
    get_settings.cache_clear()
    return get_settings()
