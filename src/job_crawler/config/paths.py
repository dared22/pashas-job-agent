"""XDG, JOB_CRAWLER_HOME, and CLI flag path resolution."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


def expand_user_path(raw: Path | str, home: Path) -> Path:
    """Expand a bare '~' or '~/...' prefix against an explicit home directory."""
    text = str(raw)
    if text == "~":
        return home
    if text.startswith("~/"):
        suffix = text[2:].lstrip("/")
        return home / suffix if suffix else home
    return Path(raw)


@dataclass(frozen=True)
class AppPaths:
    """Resolved external configuration and runtime state locations."""

    config_dir: Path
    state_dir: Path

    @property
    def profile_path(self) -> Path: return self.config_dir / "profile.yaml"
    @property
    def sources_path(self) -> Path: return self.config_dir / "sources.yaml"
    @property
    def dossier_path(self) -> Path: return self.config_dir / "dossier.yaml"
    @property
    def templates_dir(self) -> Path: return self.config_dir / "templates"
    @property
    def config_env_path(self) -> Path: return self.config_dir / ".env"
    @property
    def ledger_path(self) -> Path: return self.state_dir / "jobs.json"
    @property
    def legacy_seen_path(self) -> Path: return self.state_dir / "seen_jobs.json"
    @property
    def deliveries_path(self) -> Path: return self.state_dir / "deliveries.json"
    @property
    def source_health_path(self) -> Path: return self.state_dir / "source_health.json"
    @property
    def last_digest_path(self) -> Path: return self.state_dir / "last_digest.txt"
    @property
    def linkedin_staging_path(self) -> Path: return self.state_dir / "linkedin_candidates.json"
    @property
    def postings_dir(self) -> Path: return self.state_dir / "postings"
    @property
    def packets_dir(self) -> Path: return self.state_dir / "packets"
    @property
    def applications_path(self) -> Path: return self.state_dir / "applications.json"

    def ensure_dirs(self) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)


def _resolve_dir(explicit: Path | str | None, jc_home: str, jc_sub: str, xdg_val: str, default_rel: Path, home: Path) -> Path:
    if explicit is not None:
        return expand_user_path(explicit, home)
    if jc_home:
        return expand_user_path(jc_home, home) / jc_sub
    if xdg_val:
        return expand_user_path(xdg_val, home) / "job-crawler"
    return home / default_rel


def resolve_paths(
    config_dir: Path | str | None = None,
    state_dir: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> AppPaths:
    """Resolve config and state directories using CLI > JOB_CRAWLER_HOME > XDG > default."""
    environ = env if env is not None else os.environ
    resolved_home = home if home is not None else Path.home()
    jc_home = (environ.get("JOB_CRAWLER_HOME") or "").strip()
    return AppPaths(
        config_dir=_resolve_dir(config_dir, jc_home, "config", (environ.get("XDG_CONFIG_HOME") or "").strip(), Path(".config/job-crawler"), resolved_home),
        state_dir=_resolve_dir(state_dir, jc_home, "state", (environ.get("XDG_DATA_HOME") or "").strip(), Path(".local/share/job-crawler"), resolved_home),
    )
