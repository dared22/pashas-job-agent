"""Configuration path resolution, YAML I/O, defaults, and secret loading."""

from __future__ import annotations

from job_crawler.config.defaults import default_sources_config, legacy_default_profile, load_default_employer_targets
from job_crawler.config.loader import ConfigError, load_profile, load_sources, save_profile, save_sources
from job_crawler.config.paths import AppPaths, resolve_paths
from job_crawler.config.secrets import DEFAULT_OPENAI_MODEL, SecretsConfig, candidate_env_files, load_secrets

__all__ = [
    "AppPaths", "ConfigError", "DEFAULT_OPENAI_MODEL", "SecretsConfig", "candidate_env_files",
    "default_sources_config", "legacy_default_profile", "load_default_employer_targets",
    "load_profile", "load_secrets", "load_sources", "resolve_paths", "save_profile", "save_sources",
]
