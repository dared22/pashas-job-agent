"""Environment and .env secret loading without persisting keys into YAML."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, SecretStr

from job_crawler.config.paths import AppPaths, expand_user_path, resolve_paths

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_JEV_MODEL = "typesafe/jev-1.14"


def _is_openrouter_url(url: str | None) -> bool:
    if not url:
        return False
    try:
        host = (urlsplit(url.strip()).hostname or "").lower()
    except ValueError:
        return False
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


class SecretsConfig(BaseModel):
    """Runtime credentials loaded strictly from process env and .env files."""

    model_config = ConfigDict(frozen=True)

    openai_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_model: str = DEFAULT_OPENAI_MODEL
    jev_model: str | None = None
    jev_api_url: str | None = None
    brave_api_key: SecretStr | None = None
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None

    @property
    def has_openai(self) -> bool:
        return self.openai_api_key is not None

    @property
    def has_openrouter(self) -> bool:
        return self.openrouter_api_key is not None

    @property
    def uses_openrouter(self) -> bool:
        """Return True when the active model/base URL should route via OpenRouter."""
        if self.openai_base_url:
            return _is_openrouter_url(self.openai_base_url)
        return "/" in (self.openai_model or "")

    @property
    def has_llm(self) -> bool:
        return self.effective_llm_api_key() is not None

    @property
    def has_jev(self) -> bool:
        """Return True when an OpenRouter API key is available for Jev Decisions calls."""
        return self.effective_jev_api_key() is not None

    @property
    def has_brave(self) -> bool:
        return self.brave_api_key is not None

    @property
    def has_telegram(self) -> bool:
        return self.telegram_bot_token is not None and bool(self.telegram_chat_id)

    def get_openai_api_key(self) -> str | None:
        return self.openai_api_key.get_secret_value() if self.openai_api_key else None

    def get_openrouter_api_key(self) -> str | None:
        return (
            self.openrouter_api_key.get_secret_value()
            if self.openrouter_api_key
            else None
        )

    def effective_llm_base_url(self) -> str | None:
        """Return the effective OpenAI-compatible base URL (or None for OpenAI default)."""
        if self.openai_base_url:
            return self.openai_base_url
        if self.uses_openrouter:
            return OPENROUTER_BASE_URL
        return None

    def effective_llm_api_key(self) -> str | None:
        """Return the API key matching the active LLM provider (OpenRouter or OpenAI)."""
        if self.uses_openrouter:
            return self.get_openrouter_api_key() or self.get_openai_api_key()
        return self.get_openai_api_key()

    def effective_jev_api_key(self) -> str | None:
        """Return the OpenRouter API key for Jev Decisions calls (never leaks OpenAI keys)."""
        openrouter_key = self.get_openrouter_api_key()
        if openrouter_key:
            return openrouter_key
        if _is_openrouter_url(self.openai_base_url):
            return self.get_openai_api_key()
        return None

    def effective_jev_api_url(self) -> str:
        """Return the resolved Decisions API endpoint URL for Jev."""
        return self.jev_api_url or OPENROUTER_DECISIONS_URL

    def effective_jev_model(self, profile_model: str | None = None) -> str:
        """Return the active Jev decision model slug (env override > profile > default)."""
        if self.jev_model:
            return self.jev_model
        if profile_model and profile_model.strip():
            return profile_model.strip()
        return DEFAULT_JEV_MODEL

    def effective_llm_provider(self) -> str:
        """Return a short human-readable label for the active LLM provider."""
        if self.uses_openrouter:
            return "OpenRouter"
        if self.openai_base_url:
            try:
                host = urlsplit(self.openai_base_url.strip()).hostname
                if host:
                    return host
            except ValueError:
                pass
            return "Custom"
        return "OpenAI"

    def get_brave_api_key(self) -> str | None:
        return self.brave_api_key.get_secret_value() if self.brave_api_key else None

    def get_telegram_bot_token(self) -> str | None:
        return (
            self.telegram_bot_token.get_secret_value()
            if self.telegram_bot_token
            else None
        )


def _clean_opt(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _clean_secret(value: str | None) -> SecretStr | None:
    cleaned = _clean_opt(value)
    return SecretStr(cleaned) if cleaned is not None else None


def _resolve_abs(candidate: Path, base_dir: Path) -> Path | None:
    anchored = candidate if candidate.is_absolute() else (base_dir / candidate)
    try:
        return anchored.resolve(strict=False)
    except (OSError, RuntimeError):
        return None


def candidate_env_files(
    paths: AppPaths | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> list[Path]:
    """Return ordered absolute .env lookup paths from lowest to highest precedence."""
    environ = env if env is not None else os.environ
    resolved_home = home if home is not None else Path.home()
    resolved_paths = paths or resolve_paths(env=environ, home=resolved_home)
    raw_cwd = cwd if cwd is not None else Path.cwd()
    working_dir = raw_cwd if raw_cwd.is_absolute() else (Path.cwd() / raw_cwd)

    raw_candidates: list[Path] = [
        resolved_home / ".config" / "job-crawler" / ".env",
    ]
    jc_home = (environ.get("JOB_CRAWLER_HOME") or "").strip()
    if jc_home:
        raw_candidates.append(expand_user_path(jc_home, resolved_home) / ".env")
    raw_candidates.append(expand_user_path(resolved_paths.config_env_path, resolved_home))
    raw_candidates.append(working_dir / ".env")

    # Deduplicate by resolved absolute path, keeping the highest-priority occurrence.
    deduped_reversed: list[Path] = []
    seen: set[Path] = set()
    for candidate in reversed(raw_candidates):
        resolved = _resolve_abs(candidate, working_dir)
        if resolved is None or resolved in seen:
            continue
        seen.add(resolved)
        deduped_reversed.append(resolved)
    deduped_reversed.reverse()
    return deduped_reversed


def load_secrets(
    paths: AppPaths | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> SecretsConfig:
    """Load credentials from .env files and process environment (process env wins)."""
    environ = env if env is not None else os.environ
    merged: dict[str, str] = {}

    for env_file in candidate_env_files(paths=paths, cwd=cwd, env=environ, home=home):
        try:
            if env_file.is_file():
                for key, value in dotenv_values(env_file, interpolate=False).items():
                    if value is not None:
                        merged[key] = value
        except (OSError, RuntimeError, UnicodeDecodeError):
            continue

    for key in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "JEV_MODEL",
        "JEV_API_URL",
        "BRAVE_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
    ):
        if key in environ:
            merged[key] = environ[key]

    return SecretsConfig(
        openai_api_key=_clean_secret(merged.get("OPENAI_API_KEY")),
        openrouter_api_key=_clean_secret(merged.get("OPENROUTER_API_KEY")),
        openai_base_url=_clean_opt(merged.get("OPENAI_BASE_URL")),
        openai_model=_clean_opt(merged.get("OPENAI_MODEL")) or DEFAULT_OPENAI_MODEL,
        jev_model=_clean_opt(merged.get("JEV_MODEL")),
        jev_api_url=_clean_opt(merged.get("JEV_API_URL")),
        brave_api_key=_clean_secret(merged.get("BRAVE_API_KEY")),
        telegram_bot_token=_clean_secret(merged.get("TELEGRAM_BOT_TOKEN")),
        telegram_chat_id=_clean_opt(merged.get("TELEGRAM_CHAT_ID")),
    )
