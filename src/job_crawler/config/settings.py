"""Runtime path resolution (CLI > JOB_CRAWLER_HOME > XDG > default) and .env/env secret loading."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import SecretStr

from job_crawler.models._types import FrozenModel

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_JEV_MODEL = "typesafe/jev-1.14"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
_DEFAULT_OPENAI_ORIGIN = ("https", "api.openai.com", 443)
_SECRET_FIELDS = frozenset(
    {
        "openai_api_key",
        "openrouter_api_key",
        "critic_api_key",
        "brave_api_key",
        "telegram_bot_token",
    }
)
_ENV_KEYS = (
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_MODEL",
    "CRITIC_MODEL",
    "CRITIC_API_KEY",
    "CRITIC_BASE_URL",
    "JEV_MODEL",
    "JEV_API_URL",
    "BRAVE_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
)
_CONFIG_FILES = {
    "profile_path": "profile.yaml",
    "sources_path": "sources.yaml",
    "dossier_path": "dossier.yaml",
    "templates_dir": "templates",
    "config_env_path": ".env",
}
_STATE_FILES = {
    "ledger_path": "jobs.json",
    "legacy_seen_path": "seen_jobs.json",
    "deliveries_path": "deliveries.json",
    "source_health_path": "source_health.json",
    "last_digest_path": "last_digest.txt",
    "linkedin_staging_path": "linkedin_candidates.json",
    "postings_dir": "postings",
    "packets_dir": "packets",
    "applications_path": "applications.json",
}


def expand_user_path(raw: Path | str, home: Path) -> Path:
    text = str(raw)
    if text == "~":
        return home
    if text.startswith("~/"):
        return home / suffix if (suffix := text[2:].lstrip("/")) else home
    return Path(raw)


@dataclass(frozen=True)
class AppPaths:
    config_dir: Path
    state_dir: Path

    def __getattr__(self, name: str) -> Path:
        if name in _CONFIG_FILES:
            return self.config_dir / _CONFIG_FILES[name]
        if name in _STATE_FILES:
            return self.state_dir / _STATE_FILES[name]
        raise AttributeError(name)

    def ensure_dirs(self) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)


def _resolve_dir(
    explicit: Path | str | None,
    jc_home: str,
    jc_sub: str,
    xdg_val: str,
    default_rel: Path,
    home: Path,
) -> Path:
    if explicit is not None:
        return expand_user_path(explicit, home)
    if jc_home:
        return expand_user_path(jc_home, home) / jc_sub
    return expand_user_path(xdg_val, home) / "job-crawler" if xdg_val else home / default_rel


def resolve_paths(
    config_dir: Path | str | None = None,
    state_dir: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> AppPaths:
    environ = os.environ if env is None else env
    resolved_home = Path.home() if home is None else home
    jc_home = (environ.get("JOB_CRAWLER_HOME") or "").strip()
    return AppPaths(
        config_dir=_resolve_dir(
            config_dir,
            jc_home,
            "config",
            (environ.get("XDG_CONFIG_HOME") or "").strip(),
            Path(".config/job-crawler"),
            resolved_home,
        ),
        state_dir=_resolve_dir(
            state_dir,
            jc_home,
            "state",
            (environ.get("XDG_DATA_HOME") or "").strip(),
            Path(".local/share/job-crawler"),
            resolved_home,
        ),
    )


def _clean_opt(value: str | None) -> str | None:
    return (value.strip() or None) if value is not None else None


def _is_openrouter_url(url: str | None) -> bool:
    try:
        host = (urlsplit(url.strip()).hostname or "").lower() if url else ""
    except ValueError:
        return False
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def _endpoint_origin(url: str | None) -> tuple[str, str, int] | None:
    if not (cleaned := _clean_opt(url)):
        return _DEFAULT_OPENAI_ORIGIN
    try:
        p = urlsplit(cleaned)
        port = p.port
    except ValueError:
        return None
    scheme, host = p.scheme.lower(), (p.hostname or "").lower()
    if (
        scheme not in ("http", "https")
        or not host
        or p.username is not None
        or p.password is not None
    ):
        return None
    return (scheme, host, port if port is not None else (443 if scheme == "https" else 80))


class SecretsConfig(FrozenModel):
    openai_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_model: str = DEFAULT_OPENAI_MODEL
    critic_model: str | None = None
    critic_api_key: SecretStr | None = None
    critic_base_url: str | None = None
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
        return (
            _is_openrouter_url(self.openai_base_url)
            if self.openai_base_url
            else ("/" in (self.openai_model or ""))
        )

    @property
    def has_dedicated_critic(self) -> bool:
        return any(
            _clean_opt(v) is not None
            for v in (self.critic_model, self.critic_base_url, self.get_critic_api_key())
        )

    @property
    def has_llm(self) -> bool:
        return self.effective_llm_api_key() is not None

    @property
    def has_jev(self) -> bool:
        return self.effective_jev_api_key() is not None

    @property
    def has_brave(self) -> bool:
        return self.brave_api_key is not None

    @property
    def has_telegram(self) -> bool:
        return self.telegram_bot_token is not None and bool(self.telegram_chat_id)

    @property
    def critic_uses_openrouter(self) -> bool:
        if cb := _clean_opt(self.critic_base_url):
            return _is_openrouter_url(cb)
        if cm := _clean_opt(self.critic_model):
            return (
                True
                if "/" in cm
                else (_is_openrouter_url(self.openai_base_url) if self.openai_base_url else False)
            )
        return self.uses_openrouter

    def get_openai_api_key(self) -> str | None:
        return self.openai_api_key.get_secret_value() if self.openai_api_key else None

    def get_openrouter_api_key(self) -> str | None:
        return self.openrouter_api_key.get_secret_value() if self.openrouter_api_key else None

    def get_critic_api_key(self) -> str | None:
        return self.critic_api_key.get_secret_value() if self.critic_api_key else None

    def get_brave_api_key(self) -> str | None:
        return self.brave_api_key.get_secret_value() if self.brave_api_key else None

    def get_telegram_bot_token(self) -> str | None:
        return self.telegram_bot_token.get_secret_value() if self.telegram_bot_token else None

    def effective_llm_base_url(self) -> str | None:
        return self.openai_base_url or (OPENROUTER_BASE_URL if self.uses_openrouter else None)

    def effective_llm_api_key(self) -> str | None:
        return (
            (self.get_openrouter_api_key() or self.get_openai_api_key())
            if self.uses_openrouter
            else self.get_openai_api_key()
        )

    def effective_critic_model(self) -> str:
        return _clean_opt(self.critic_model) or self.openai_model

    def effective_jev_api_key(self) -> str | None:
        return self.get_openrouter_api_key() or (
            self.get_openai_api_key() if _is_openrouter_url(self.openai_base_url) else None
        )

    def effective_jev_api_url(self) -> str:
        return self.jev_api_url or OPENROUTER_DECISIONS_URL

    def effective_jev_model(self, profile_model: str | None = None) -> str:
        return self.jev_model or _clean_opt(profile_model) or DEFAULT_JEV_MODEL

    def effective_critic_base_url(self) -> str | None:
        if cb := _clean_opt(self.critic_base_url):
            return cb
        if cm := _clean_opt(self.critic_model):
            return OPENROUTER_BASE_URL if "/" in cm else _clean_opt(self.openai_base_url)
        return self.effective_llm_base_url()

    def effective_critic_api_key(self) -> str | None:
        if ck := _clean_opt(self.get_critic_api_key()):
            return ck
        if not self.has_dedicated_critic:
            return self.effective_llm_api_key()
        if (origin := _endpoint_origin(self.effective_critic_base_url())) is None:
            return None
        if self.critic_uses_openrouter:
            if origin[0] != "https" or origin[2] != 443:
                return None
            return _clean_opt(self.get_openrouter_api_key()) or (
                _clean_opt(self.get_openai_api_key())
                if self.uses_openrouter
                and origin == _endpoint_origin(self.effective_llm_base_url())
                else None
            )
        if (
            not self.uses_openrouter or _clean_opt(self.get_openrouter_api_key()) is not None
        ) and origin == _endpoint_origin(self.openai_base_url):
            return _clean_opt(self.get_openai_api_key())
        return None

    def effective_llm_provider(self) -> str:
        if self.uses_openrouter:
            return "OpenRouter"
        if self.openai_base_url:
            try:
                return urlsplit(self.openai_base_url.strip()).hostname or "Custom"
            except ValueError:
                return "Custom"
        return "OpenAI"


def candidate_env_files(
    paths: AppPaths | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> list[Path]:
    environ = os.environ if env is None else env
    r_home = Path.home() if home is None else home
    r_paths = paths or resolve_paths(env=environ, home=r_home)
    wdir = Path.cwd() if cwd is None else (cwd if cwd.is_absolute() else Path.cwd() / cwd)
    cands = [r_home / ".config/job-crawler/.env"]
    if jc_home := (environ.get("JOB_CRAWLER_HOME") or "").strip():
        cands.append(expand_user_path(jc_home, r_home) / ".env")
    cands.extend((expand_user_path(r_paths.config_env_path, r_home), wdir / ".env"))
    dedup: list[Path] = []
    seen: set[Path] = set()
    for c in reversed(cands):
        try:
            res = (c if c.is_absolute() else wdir / c).resolve(strict=False)
        except (OSError, RuntimeError):
            continue
        if res not in seen:
            seen.add(res)
            dedup.append(res)
    return list(reversed(dedup))


def load_secrets(
    paths: AppPaths | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> SecretsConfig:
    environ = os.environ if env is None else env
    merged: dict[str, str] = {}
    for env_file in candidate_env_files(paths=paths, cwd=cwd, env=environ, home=home):
        try:
            if env_file.is_file():
                merged.update(
                    {
                        k: v
                        for k, v in dotenv_values(env_file, interpolate=False).items()
                        if v is not None
                    }
                )
        except (OSError, RuntimeError, UnicodeDecodeError):
            continue
    merged.update({k: environ[k] for k in _ENV_KEYS if k in environ})
    kw: dict[str, object] = {}
    for key in _ENV_KEYS:
        field = key.lower()
        val = _clean_opt(merged.get(key))
        kw[field] = (
            SecretStr(val)
            if (field in _SECRET_FIELDS and val is not None)
            else (val or DEFAULT_OPENAI_MODEL if field == "openai_model" else val)
        )
    return SecretsConfig(**kw)  # type: ignore[arg-type]
