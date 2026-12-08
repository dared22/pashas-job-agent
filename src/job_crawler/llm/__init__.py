"""OpenAI-compatible structured LLM client implementations."""

from __future__ import annotations

from job_crawler.llm.jev_client import (
    DEFAULT_JEV_MAX_SNIPPET_CHARS,
    DEFAULT_JEV_MAX_TEXT_CHARS,
    DEFAULT_JEV_TIMEOUT,
    NO_TRACK_MATCH,
    JevAuthenticationError,
    JevError,
    OpenRouterJevClient,
    build_full_text_questions,
    build_metadata_questions,
    looks_non_english,
)
from job_crawler.llm.openai_client import (
    DEFAULT_OPENAI_BASE_URL,
    LLMAuthenticationError,
    LLMError,
    LLMResponseError,
    OpenAICompatClient,
    extract_json_object,
    strip_url_userinfo,
)

__all__ = [
    "DEFAULT_JEV_MAX_SNIPPET_CHARS",
    "DEFAULT_JEV_MAX_TEXT_CHARS",
    "DEFAULT_JEV_TIMEOUT",
    "DEFAULT_OPENAI_BASE_URL",
    "JevAuthenticationError",
    "JevError",
    "LLMAuthenticationError",
    "LLMError",
    "LLMResponseError",
    "NO_TRACK_MATCH",
    "OpenAICompatClient",
    "OpenRouterJevClient",
    "build_full_text_questions",
    "build_metadata_questions",
    "extract_json_object",
    "looks_non_english",
    "strip_url_userinfo",
]
