"""Shared Gemini LLM client with exponential backoff retry for transient errors."""

from __future__ import annotations

import os
import random
import time
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_ATTEMPTS = 4
BASE_BACKOFF_SECONDS = 1.5


def get_api_key() -> str:
    """Resolve the Gemini API key from environment variables."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). Add it to .env or the environment."
        )
    return api_key


def get_client(timeout_ms: int = 45000) -> genai.Client:
    """Create a configured google-genai Client."""
    return genai.Client(
        api_key=get_api_key(),
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for 503 UNAVAILABLE, 429 rate-limit, and transient network/server errors."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "").upper()
        message = str(exc).upper()
        if code in (429, 500, 502, 503, 504):
            return True
        if any(
            token in status or token in message
            for token in ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "RATE_LIMIT", "503", "429")
        ):
            return True
    msg = str(exc).upper()
    return any(
        token in msg
        for token in ("503", "UNAVAILABLE", "429", "RATE LIMIT", "RESOURCE_EXHAUSTED", "TIMED OUT", "TIMEOUT")
    )


def _execute_with_retry(fn, max_attempts: int = MAX_ATTEMPTS):
    """Run fn with exponential backoff up to max_attempts (4) on 503/rate-limit errors."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            is_last = attempt >= max_attempts - 1
            if is_last or not _is_retryable_error(exc):
                raise
            delay = BASE_BACKOFF_SECONDS * (2**attempt) + random.uniform(0.0, 0.4)
            time.sleep(delay)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("LLM call failed without exception details.")


def generate_text(
    prompt: str,
    *,
    system_instruction: str | None = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    max_attempts: int = MAX_ATTEMPTS,
) -> str:
    """Generate plain text with exponential backoff retry."""
    client = get_client()
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system_instruction,
    )

    def _call() -> str:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        return (response.text or "").strip()

    return _execute_with_retry(_call, max_attempts=max_attempts)


def generate_structured(
    prompt: str,
    schema: type[T],
    *,
    system_instruction: str | None = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    max_attempts: int = MAX_ATTEMPTS,
) -> T:
    """Generate structured output validated strictly against a Pydantic BaseModel."""
    client = get_client()
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=schema,
    )

    def _call() -> T:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        if getattr(response, "parsed", None) is not None and isinstance(response.parsed, schema):
            return response.parsed
        raw_text = (response.text or "").strip()
        return schema.model_validate_json(raw_text)

    return _execute_with_retry(_call, max_attempts=max_attempts)
