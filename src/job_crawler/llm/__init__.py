"""Provider-agnostic OpenAI-compatible LLM and OpenRouter Jev clients."""

from __future__ import annotations

from job_crawler._common import strip_url_userinfo, suppress_sdk_logs
from job_crawler.llm.client import (
    DEFAULT_OPENAI_BASE_URL,
    LLMAuthenticationError,
    LLMError,
    LLMResponseError,
    OpenAICompatClient,
    extract_json_object,
    resolve_effective_base_url,
    validate_and_split_base_url,
)
from job_crawler.llm.jev import (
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
    parse_noul_answer,
    validate_jev_api_url,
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
    "parse_noul_answer",
    "resolve_effective_base_url",
    "strip_url_userinfo",
    "suppress_sdk_logs",
    "validate_and_split_base_url",
    "validate_jev_api_url",
]
