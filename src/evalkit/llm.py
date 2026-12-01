"""The only module that knows the LLM provider (Gemini). Key: GEMINI_API_KEY."""

import os
import re
from functools import lru_cache
from typing import TypeVar

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

MODEL = "gemini-3.8-flash"  # pinned, never a "-latest" alias: a moving judge invalidates calibration
T = TypeVar("T", bound=BaseModel)


@lru_cache
def _client() -> genai.Client:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY is not set")
    return genai.Client(api_key=key, http_options=types.HttpOptions(
        timeout=60_000, retry_options=types.HttpRetryOptions(attempts=3)))


def complete(system: str, user: str, schema: type[T]) -> T:
    """One structured-output call at temperature 0. Every failure is a ValueError."""
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0,
        response_mime_type="application/json",
        response_schema=schema,
    )
    try:
        resp = _client().models.generate_content(model=MODEL, contents=user, config=config)
    except (errors.APIError, httpx.HTTPError) as e:
        raise ValueError(f"LLM call failed: {e}") from e
    # Google reroutes retired models to a different one without an error.
    if resp.model_version and not re.fullmatch(rf"(models/)?{re.escape(MODEL)}(-\d+)?", resp.model_version):
        raise ValueError(f"asked for {MODEL}, answered by {resp.model_version}")
    try:
        return schema.model_validate_json(resp.text or "")
    except ValidationError as e:
        raise ValueError(f"invalid structured output from {MODEL}: {e}") from e
