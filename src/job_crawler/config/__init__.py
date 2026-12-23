"""Configuration path resolution, YAML 1.2 I/O, defaults, and secret loading."""

from __future__ import annotations

from job_crawler.config.io import (
    REPO_ROOT,
    ConfigError,
    _YAML12SafeDumper,
    _YAML12SafeLoader,
    default_sources_config,
    dump_yaml,
    legacy_default_profile,
    load_default_employer_targets,
    load_profile,
    load_sources,
    load_yaml,
    save_profile,
    save_sources,
    save_yaml,
)
from job_crawler.config.settings import (
    DEFAULT_JEV_MODEL,
    DEFAULT_OPENAI_MODEL,
    OPENROUTER_BASE_URL,
    OPENROUTER_DECISIONS_URL,
    AppPaths,
    SecretsConfig,
    candidate_env_files,
    expand_user_path,
    load_secrets,
    resolve_paths,
)

__all__ = [
    "AppPaths",
    "ConfigError",
    "DEFAULT_JEV_MODEL",
    "DEFAULT_OPENAI_MODEL",
    "OPENROUTER_BASE_URL",
    "OPENROUTER_DECISIONS_URL",
    "REPO_ROOT",
    "SecretsConfig",
    "_YAML12SafeDumper",
    "_YAML12SafeLoader",
    "candidate_env_files",
    "default_sources_config",
    "dump_yaml",
    "expand_user_path",
    "legacy_default_profile",
    "load_default_employer_targets",
    "load_profile",
    "load_secrets",
    "load_sources",
    "load_yaml",
    "resolve_paths",
    "save_profile",
    "save_sources",
    "save_yaml",
]
