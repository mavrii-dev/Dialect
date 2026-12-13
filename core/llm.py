"""Groq access layer.

This module owns every interaction with the language model:

* one configurable ChatGroq instance per agent role,
* transport retries with exponential backoff and jitter,
* JSON extraction, validation, and one or more repair attempts,
* normalisation of provider errors into DIALECT's exception types.

Agents never talk to Groq directly. Tests inject a fake model factory or
subclass :class:`LLMClient`.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

from config import AgentRole, Settings
from core.exceptions import (
    ConfigurationError,
    LLMError,
    LLMTimeoutError,
    RateLimitError,
    StructuredOutputError,
)
from core.logging_setup import get_logger

logger = get_logger("llm")

SchemaT = TypeVar("SchemaT", bound=BaseModel)

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
NON_RETRYABLE_MARKERS = (
    "authentication",
    "permissiondenied",
    "permission_denied",
    "badrequest",
    "notfound",
    "invalidrequest",
)


def _sleep(seconds: float) -> None:  # pragma: no cover - patched in tests
    time.sleep(seconds)


def _status_code(exc: BaseException) -> int | None:
    for candidate in (exc, getattr(exc, "__cause__", None)):
        if candidate is None:
            continue
        for attr in ("status_code", "status"):
            value = getattr(candidate, attr, None)
            if isinstance(value, int):
                return value
    return None


def is_retryable(exc: BaseException) -> bool:
    """Best-effort classification across Groq/OpenAI/httpx/LangChain errors."""
    name = type(exc).__name__.lower()
    if any(marker in name for marker in NON_RETRYABLE_MARKERS):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    status = _status_code(exc)
    if status is not None:
        return status in RETRYABLE_STATUS
    markers = (
        "ratelimit",
        "rate_limit",
        "timeout",
        "timedout",
        "connection",
        "internalserver",
        "serviceunavailable",
        "apistatus",
        "overloaded",
        "temporar",
    )
    return any(marker in name for marker in markers)


def _retry_after(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    for key in ("retry-after", "x-ratelimit-reset-requests"):
        raw = headers.get(key)
        if not raw:
            continue
        try:
            return max(0.0, float(str(raw).rstrip("s")))
        except ValueError:
            continue
    return None


def normalize_content(content: object) -> str:
    """Flatten LangChain message content (string, block list, etc.) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content")
                if isinstance(text, str):
                    parts.append(text)
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


def extract_json_object(text: str) -> dict:
    """Extract the first JSON object from a model response.

    Handles fenced code blocks, leading commentary, and trailing prose.
    """
    if not text or not text.strip():
        raise ValueError("empty model response")

    cleaned = text.strip()
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        if first_newline != -1:
            cleaned = cleaned[first_newline + 1 :]
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
        cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned, index)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("no JSON object found in model response")


def parse_structured(schema: type[SchemaT], text: str) -> SchemaT:
    data = extract_json_object(text)
    return schema.model_validate(data)


class LLMClient:
    """Configurable, retrying Groq client with structured-output support."""

    def __init__(
        self,
        settings: Settings,
        model_factory: Callable[[AgentRole], BaseChatModel] | None = None,
    ) -> None:
        self.settings = settings
        self._model_factory = model_factory
        self._models: dict[AgentRole, BaseChatModel] = {}

    # -- model management -------------------------------------------------
    def reset_models(self) -> None:
        self._models.clear()

    def model(self, role: AgentRole = "debater") -> BaseChatModel:
        cached = self._models.get(role)
        if cached is not None:
            return cached

        if self._model_factory is not None:
            model = self._model_factory(role)
        else:
            api_key = self.settings.require_api_key()
            try:
                model = ChatGroq(
                    model=self.settings.role_model(role),
                    temperature=self.settings.role_temperature(role),
                    groq_api_key=api_key,
                    request_timeout=self.settings.request_timeout,
                    max_retries=1,
                )
            except ConfigurationError:
                raise
            except Exception as exc:  # pragma: no cover - provider init failure
                raise LLMError(
                    f"Could not initialise the Groq model: {type(exc).__name__}",
                    hint="Check GROQ_MODEL and your network connection.",
                ) from exc
        self._models[role] = model
        return model

    # -- raw invocation ---------------------------------------------------
    def _invoke_once(self, role: AgentRole, messages: Sequence[BaseMessage]) -> str:
        model = self.model(role)
        try:
            response = model.invoke(list(messages))
        except ConfigurationError:
            raise
        except Exception as exc:
            self._raise_provider_error(exc)
        text = normalize_content(response.content)
        usage = getattr(response, "usage_metadata", None)
        if usage:
            logger.debug(
                "role=%s model=%s tokens in=%s out=%s",
                role,
                self.settings.role_model(role),
                usage.get("input_tokens"),
                usage.get("output_tokens"),
            )
        if not text.strip():
            raise LLMError(
                "The model returned an empty response.",
                hint="Try again or choose a different GROQ_MODEL.",
            )
        return text

    @staticmethod
    def _raise_provider_error(exc: Exception) -> None:
        status = _status_code(exc)
        name = type(exc).__name__
        if status == 429 or "ratelimit" in name.lower():
            raise RateLimitError(
                "Groq rate limit reached.",
                hint="Wait a moment, then retry. Free-tier limits reset quickly.",
            ) from exc
        if status in {401, 403} or "authentication" in name.lower():
            raise ConfigurationError(
                "Groq rejected the API key.",
                hint="Open Settings to update GROQ_API_KEY.",
            ) from exc
        if status == 400 or "badrequest" in name.lower():
            raise LLMError(
                "Groq rejected the request (400).",
                hint="The selected model may not support this request. Try another GROQ_MODEL.",
            ) from exc
        if isinstance(exc, (TimeoutError,)) or "timeout" in name.lower():
            raise LLMTimeoutError(
                "The Groq request timed out.",
                hint="Increase GROQ_REQUEST_TIMEOUT or retry.",
            ) from exc
        raise LLMError(
            f"Groq request failed ({name}).",
            hint=str(exc)[:240] or None,
        ) from exc

    def invoke(self, role: AgentRole, messages: Sequence[BaseMessage]) -> str:
        """Invoke the model, retrying retryable provider errors."""
        attempts = max(1, self.settings.max_retries)
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return self._invoke_once(role, messages)
            except ConfigurationError:
                raise
            except (RateLimitError, LLMTimeoutError, LLMError) as exc:
                last_exc = exc
                if attempt >= attempts or not is_retryable(exc.__cause__ or exc):
                    raise
            except Exception as exc:  # defensive: unexpected transport error
                last_exc = exc
                if attempt >= attempts or not is_retryable(exc):
                    raise LLMError(
                        f"Unexpected model failure ({type(exc).__name__}).",
                        hint=str(exc)[:240] or None,
                    ) from exc

            delay = min(20.0, (1.6 ** attempt) + random.uniform(0.0, 0.5))
            if last_exc is not None:
                override = _retry_after(last_exc.__cause__ or last_exc)
                if override is not None:
                    delay = min(30.0, max(delay, override))
            logger.warning(
                "retrying model call role=%s attempt=%d/%d in %.1fs (%s)",
                role,
                attempt,
                attempts,
                delay,
                type(last_exc).__name__ if last_exc else "unknown",
            )
            _sleep(delay)

        raise LLMError("Model call failed after retries.") from last_exc

    # -- high-level helpers ----------------------------------------------
    def text(self, role: AgentRole, system: str, prompt: str) -> str:
        return self.invoke(role, [SystemMessage(content=system), HumanMessage(content=prompt)])

    def structured(
        self,
        role: AgentRole,
        schema: type[SchemaT],
        system: str,
        prompt: str,
    ) -> SchemaT:
        """Get a validated Pydantic object, repairing invalid JSON if needed."""
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        guarded_system = (
            f"{system}\n\n"
            "OUTPUT FORMAT: Return ONLY one valid JSON object. No markdown fences, "
            "no commentary before or after it.\n"
            f"JSON SCHEMA:\n{schema_json}"
        )
        messages: list[BaseMessage] = [
            SystemMessage(content=guarded_system),
            HumanMessage(content=prompt),
        ]

        attempts = max(1, self.settings.json_retries + 1)
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            content = self.invoke(role, messages)
            try:
                return parse_structured(schema, content)
            except (ValueError, ValidationError) as exc:
                last_error = exc
                logger.warning(
                    "invalid structured output schema=%s attempt=%d/%d error=%s",
                    schema.__name__,
                    attempt,
                    attempts,
                    str(exc)[:180],
                )
                if attempt >= attempts:
                    break
                messages = [
                    SystemMessage(content=guarded_system),
                    HumanMessage(content=prompt),
                    AIMessage(content=content[:3000]),
                    HumanMessage(
                        "Your previous reply could not be parsed or validated. "
                        f"Error: {str(exc)[:500]}\n"
                        "Return the corrected JSON object only. Include every required field "
                        "with the correct type."
                    ),
                ]

        raise StructuredOutputError(
            f"The model did not return valid {schema.__name__} JSON.",
            hint="Retry the turn, or try a stronger GROQ_MODEL.",
        ) from last_error
