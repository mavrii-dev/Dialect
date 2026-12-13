"""DIALECT custom exception hierarchy."""

from __future__ import annotations


class DialectError(Exception):
    """Base class for all DIALECT errors."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.message} ({self.hint})" if self.hint else self.message


class ConfigurationError(DialectError):
    """Raised when required configuration (e.g. API key) is missing or invalid."""


class LLMError(DialectError):
    """Raised when the LLM provider fails after all retries."""


class RateLimitError(LLMError):
    """Raised when the provider keeps returning rate-limit errors."""


class StructuredOutputError(LLMError):
    """Raised when the model cannot produce a valid structured object."""


class DebateNotFoundError(DialectError):
    """Raised when a debate id cannot be found in the database."""


class InvalidDebateStateError(DialectError):
    """Raised when a resume operation finds inconsistent state."""


class InvalidCommandError(DialectError):
    """Raised for unknown slash commands."""


class LLMTimeoutError(LLMError):
    """Raised when calls keep timing out."""
