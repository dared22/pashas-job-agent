"""Environment and .env secret loading without persisting keys into YAML."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import SecretStr

from job_crawler.config.paths import AppPaths, expand_user_path, resolve_paths
from job_crawler.models.profile import _FrozenModel

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_JEV_MODEL = "typesafe/jev-1.14"
_ENV_KEYS = ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "JEV_MODEL", "JEV_API_URL", "BRAVE_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")


def _is_openrouter_url(url: str | None) -> bool:
    if not url:
        return False
    try:
        host = (urlsplit(url.strip()).hostname or "").lower()
    except ValueError:
        return False
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def _unwrap(secret: SecretStr | None) -> str | None:
    return secret.get_secret_value() if secret else None


class SecretsConfig(_FrozenModel):
    """Runtime credentials loaded strictly from process env and .env files."""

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
    def has_openai(self) -> bool: return self.openai_api_key is not None
    @property
    def has_openrouter(self) -> bool: return self.openrouter_api_key is not None
    @property
    def uses_openrouter(self) -> bool: return _is_openrouter_url(self.openai_base_url) if self.openai_base_url else ("/" in (self.openai_model or ""))
    @property
    def has_llm(self) -> bool: return self.effective_llm_api_key() is not None
    @property
    def has_jev(self) -> bool: return self.effective_jev_api_key() is not None
    @property
    def has_brave(self) -> bool: return self.brave_api_key is not None
    @property
    def has_telegram(self) -> bool: return self.telegram_bot_token is not None and bool(self.telegram_chat_id)

    def get_openai_api_key(self) -> str | None: return _unwrap(self.openai_api_key)
    def get_openrouter_api_key(self) -> str | None: return _unwrap(self.openrouter_api_key)
    def get_brave_api_key(self) -> str | None: return _unwrap(self.brave_api_key)
    def get_telegram_bot_token(self) -> str | None: return _unwrap(self.telegram_bot_token)
    def effective_llm_base_url(self) -> str | None: return self.openai_base_url or (OPENROUTER_BASE_URL if self.uses_openrouter else None)
    def effective_llm_api_key(self) -> str | None: return (self.get_openrouter_api_key() or self.get_openai_api_key()) if self.uses_openrouter else self.get_openai_api_key()
    def effective_jev_api_key(self) -> str | None: return self.get_openrouter_api_key() or (self.get_openai_api_key() if _is_openrouter_url(self.openai_base_url) else None)
    def effective_jev_api_url(self) -> str: return self.jev_api_url or OPENROUTER_DECISIONS_URL
    def effective_jev_model(self, profile_model: str | None = None) -> str: return self.jev_model or (profile_model.strip() if profile_model and profile_model.strip() else DEFAULT_JEV_MODEL)

    def effective_llm_provider(self) -> str:
        if self.uses_openrouter:
            return "OpenRouter"
        if self.openai_base_url:
            try:
                return urlsplit(self.openai_base_url.strip()).hostname or "Custom"
            except ValueError:
                return "Custom"
        return "OpenAI"


def _clean_opt(value: str | None) -> str | None:
    return (value.strip() or None) if value is not None else None


def _clean_secret(value: str | None) -> SecretStr | None:
    return SecretStr(c) if (c := _clean_opt(value)) is not None else None


def candidate_env_files(
    paths: AppPaths | None = None, cwd: Path | None = None, env: Mapping[str, str] | None = None, home: Path | None = None,
) -> list[Path]:
    environ = env if env is not None else os.environ
    r_home = home if home is not None else Path.home()
    r_paths = paths or resolve_paths(env=environ, home=r_home)
    raw_cwd = cwd if cwd is not None else Path.cwd()
    wdir = raw_cwd if raw_cwd.is_absolute() else (Path.cwd() / raw_cwd)

    cands = [r_home / ".config" / "job-crawler" / ".env"]
    if jc_home := (environ.get("JOB_CRAWLER_HOME") or "").strip():
        cands.append(expand_user_path(jc_home, r_home) / ".env")
    cands.extend([expand_user_path(r_paths.config_env_path, r_home), wdir / ".env"])

    dedup_rev: list[Path] = []
    seen: set[Path] = set()
    for c in reversed(cands):
        try:
            res = (c if c.is_absolute() else (wdir / c)).resolve(strict=False)
        except (OSError, RuntimeError):
            continue
        if res not in seen:
            seen.add(res)
            dedup_rev.append(res)
    return list(reversed(dedup_rev))


def load_secrets(
    paths: AppPaths | None = None, cwd: Path | None = None, env: Mapping[str, str] | None = None, home: Path | None = None,
) -> SecretsConfig:
    environ = env if env is not None else os.environ
    merged: dict[str, str] = {}
    for env_file in candidate_env_files(paths=paths, cwd=cwd, env=environ, home=home):
        try:
            if env_file.is_file():
                merged.update({k: v for k, v in dotenv_values(env_file, interpolate=False).items() if v is not None})
        except (OSError, RuntimeError, UnicodeDecodeError):
            continue
    merged.update({k: environ[k] for k in _ENV_KEYS if k in environ})
    return SecretsConfig(
        openai_api_key=_clean_secret(merged.get("OPENAI_API_KEY")), openrouter_api_key=_clean_secret(merged.get("OPENROUTER_API_KEY")),
        openai_base_url=_clean_opt(merged.get("OPENAI_BASE_URL")), openai_model=_clean_opt(merged.get("OPENAI_MODEL")) or DEFAULT_OPENAI_MODEL,
        jev_model=_clean_opt(merged.get("JEV_MODEL")), jev_api_url=_clean_opt(merged.get("JEV_API_URL")),
        brave_api_key=_clean_secret(merged.get("BRAVE_API_KEY")), telegram_bot_token=_clean_secret(merged.get("TELEGRAM_BOT_TOKEN")),
        telegram_chat_id=_clean_opt(merged.get("TELEGRAM_CHAT_ID")),
    )
