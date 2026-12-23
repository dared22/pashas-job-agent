"""Unit tests for Wave 0 foundation contracts (typst, AppPaths, SecretsConfig critic routing)."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from pydantic import SecretStr

from job_crawler.config import AppPaths, SecretsConfig, load_secrets, resolve_paths
from job_crawler.config.settings import DEFAULT_OPENAI_MODEL, OPENROUTER_BASE_URL


def test_typst_dependency_importable() -> None:
    import typst

    assert callable(getattr(typst, "compile", None))


def test_app_paths_wave0_properties_and_ensure_dirs_compat(tmp_path: Path) -> None:
    paths = resolve_paths(env={"JOB_CRAWLER_HOME": str(tmp_path / "jc")}, home=tmp_path)
    assert paths.dossier_path == tmp_path / "jc" / "config" / "dossier.yaml"
    assert paths.templates_dir == tmp_path / "jc" / "config" / "templates"
    assert paths.postings_dir == tmp_path / "jc" / "state" / "postings"
    assert paths.packets_dir == tmp_path / "jc" / "state" / "packets"
    assert paths.applications_path == tmp_path / "jc" / "state" / "applications.json"

    for attr in (
        "dossier_path",
        "templates_dir",
        "postings_dir",
        "packets_dir",
        "applications_path",
    ):
        with pytest.raises((AttributeError, FrozenInstanceError)):
            setattr(paths, attr, tmp_path / "mutated")

    paths.ensure_dirs()
    assert paths.config_dir.is_dir() and paths.state_dir.is_dir()
    assert list(paths.config_dir.iterdir()) == []
    assert list(paths.state_dir.iterdir()) == []


def test_secrets_critic_falls_back_to_primary_when_unset() -> None:
    openai_primary = SecretsConfig(
        openai_api_key=SecretStr("sk-primary-openai"),
        openai_model="gpt-4.1-mini",
    )
    assert openai_primary.has_dedicated_critic is False
    assert openai_primary.effective_critic_model() == "gpt-4.1-mini"
    assert openai_primary.effective_critic_api_key() == "sk-primary-openai"
    assert openai_primary.effective_critic_base_url() is None

    openrouter_primary = SecretsConfig(
        openrouter_api_key=SecretStr("sk-or-primary"),
        openai_model="deepseek/deepseek-v4",
    )
    assert openrouter_primary.has_dedicated_critic is False
    assert openrouter_primary.effective_critic_model() == "deepseek/deepseek-v4"
    assert openrouter_primary.effective_critic_api_key() == "sk-or-primary"
    assert openrouter_primary.effective_critic_base_url() == OPENROUTER_BASE_URL


def test_secrets_critic_openrouter_auto_routing_and_key_isolation() -> None:
    # Primary is OpenAI, critic is an OpenRouter provider/model -> routes via OpenRouter.
    hybrid = SecretsConfig(
        openai_api_key=SecretStr("sk-openai-only"),
        openrouter_api_key=SecretStr("sk-or-shared"),
        openai_base_url="https://custom-primary.example/v1",
        openai_model="gpt-4.1-mini",
        critic_model="anthropic/claude-sonnet-4.5",
    )
    assert hybrid.has_dedicated_critic is True
    assert hybrid.critic_uses_openrouter is True
    assert hybrid.effective_critic_model() == "anthropic/claude-sonnet-4.5"
    assert hybrid.effective_critic_base_url() == OPENROUTER_BASE_URL
    assert hybrid.effective_critic_api_key() == "sk-or-shared"

    # Plain OpenAI key must not be sent to OpenRouter when OPENROUTER_API_KEY is unset.
    openai_only = SecretsConfig(
        openai_api_key=SecretStr("sk-openai-only"),
        openai_model="gpt-4.1-mini",
        critic_model="anthropic/claude-sonnet-4.5",
    )
    assert openai_only.effective_critic_base_url() == OPENROUTER_BASE_URL
    assert openai_only.effective_critic_api_key() is None

    # Primary already using OpenRouter via OPENAI_API_KEY + OPENROUTER_BASE_URL reuses that key.
    or_via_openai = SecretsConfig(
        openai_api_key=SecretStr("sk-or-via-openai"),
        openai_base_url=OPENROUTER_BASE_URL,
        critic_model="anthropic/claude-sonnet-4.5",
    )
    assert or_via_openai.effective_critic_base_url() == OPENROUTER_BASE_URL
    assert or_via_openai.effective_critic_api_key() == "sk-or-via-openai"

    # Primary is OpenRouter, critic is a non-slash OpenAI model -> routes to OpenAI without leaking OR key.
    or_to_openai = SecretsConfig(
        openrouter_api_key=SecretStr("sk-or-primary"),
        openai_api_key=SecretStr("sk-openai-secondary"),
        openai_model="deepseek/deepseek-v4",
        critic_model="gpt-4.1",
    )
    assert or_to_openai.critic_uses_openrouter is False
    assert or_to_openai.effective_critic_base_url() is None
    assert or_to_openai.effective_critic_api_key() == "sk-openai-secondary"

    or_only_to_openai = SecretsConfig(
        openrouter_api_key=SecretStr("sk-or-only"),
        openai_model="deepseek/deepseek-v4",
        critic_model="gpt-4.1",
    )
    assert or_only_to_openai.effective_critic_base_url() is None
    assert or_only_to_openai.effective_critic_api_key() is None


def test_secrets_critic_explicit_overrides_and_dedicated_flag() -> None:
    # Explicit non-OpenRouter CRITIC_BASE_URL overrides slash-model OpenRouter auto-routing.
    custom = SecretsConfig(
        openai_api_key=SecretStr("sk-primary"),
        openrouter_api_key=SecretStr("sk-or"),
        critic_model="anthropic/claude-sonnet-4.5",
        critic_base_url="https://critic-gateway.example/v1",
        critic_api_key=SecretStr("sk-critic-gateway"),
    )
    assert custom.has_dedicated_critic is True
    assert custom.critic_uses_openrouter is False
    assert custom.effective_critic_model() == "anthropic/claude-sonnet-4.5"
    assert custom.effective_critic_base_url() == "https://critic-gateway.example/v1"
    assert custom.effective_critic_api_key() == "sk-critic-gateway"

    # Any single CRITIC_* override sets has_dedicated_critic; whitespace-only does not.
    assert SecretsConfig(critic_model="o3-mini").has_dedicated_critic is True
    assert SecretsConfig(critic_api_key=SecretStr("sk-c")).has_dedicated_critic is True
    assert SecretsConfig(critic_base_url="https://api.example/v1").has_dedicated_critic is True
    blank = SecretsConfig(critic_model="   ", critic_base_url="  ", critic_api_key=SecretStr("  "))
    assert blank.has_dedicated_critic is False
    assert blank.effective_critic_model() == DEFAULT_OPENAI_MODEL


def test_secrets_critic_url_override_without_key_blocks_cross_origin_leak() -> None:
    # Separate custom endpoint with no CRITIC_API_KEY must NOT receive OPENAI_API_KEY or OPENROUTER_API_KEY.
    separate_host = SecretsConfig(
        openai_api_key=SecretStr("sk-primary-openai"),
        openrouter_api_key=SecretStr("sk-or-primary"),
        openai_model="gpt-4.1-mini",
        critic_base_url="https://critic-gateway.example/v1",
    )
    assert separate_host.effective_critic_base_url() == "https://critic-gateway.example/v1"
    assert separate_host.effective_critic_api_key() is None

    # HTTP downgrade or malformed URL must NOT inherit primary or OpenRouter credentials.
    for bad_url in (
        "http://api.openai.com/v1",
        "http://openrouter.ai/api/v1",
        "https://user:pass@api.openai.com/v1",
        "http://[bad",
    ):
        downgraded = SecretsConfig(
            openai_api_key=SecretStr("sk-primary-openai"),
            openrouter_api_key=SecretStr("sk-or-primary"),
            critic_base_url=bad_url,
        )
        assert downgraded.effective_critic_api_key() is None

    # Same trusted origin reuses primary credential safely.
    same_openai = SecretsConfig(
        openai_api_key=SecretStr("sk-primary-openai"),
        critic_base_url="https://api.openai.com/v1",
        critic_model="o3-mini",
    )
    assert same_openai.effective_critic_api_key() == "sk-primary-openai"

    same_custom = SecretsConfig(
        openai_api_key=SecretStr("sk-gateway"),
        openai_base_url="https://gw.internal/v1",
        critic_base_url="https://gw.internal/v1",
        critic_model="critic-v1",
    )
    assert same_custom.effective_critic_api_key() == "sk-gateway"

    # Explicit HTTPS OpenRouter base URL without CRITIC_API_KEY uses OPENROUTER_API_KEY.
    explicit_or = SecretsConfig(
        openai_api_key=SecretStr("sk-primary-openai"),
        openrouter_api_key=SecretStr("sk-or-primary"),
        critic_base_url=OPENROUTER_BASE_URL,
    )
    assert explicit_or.effective_critic_api_key() == "sk-or-primary"

    # Distinct OpenRouter-classified origins with both CRITIC_API_KEY and OPENROUTER_API_KEY unset
    # must NOT forward OPENAI_API_KEY across origins.
    cross_or_subdomain = SecretsConfig(
        openai_api_key=SecretStr("sk-or-via-openai"),
        openai_base_url=OPENROUTER_BASE_URL,
        critic_base_url="https://alt.openrouter.ai/api/v1",
    )
    assert cross_or_subdomain.critic_uses_openrouter is True
    assert cross_or_subdomain.effective_critic_api_key() is None

    cross_or_from_subdomain = SecretsConfig(
        openai_api_key=SecretStr("sk-or-subdomain"),
        openai_base_url="https://alt.openrouter.ai/api/v1",
        critic_model="anthropic/claude-sonnet-4.5",
    )
    assert cross_or_from_subdomain.effective_critic_base_url() == OPENROUTER_BASE_URL
    assert cross_or_from_subdomain.effective_critic_api_key() is None


def test_load_secrets_reads_critic_env_precedence_and_masks_secret(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    paths = AppPaths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    paths.ensure_dirs()
    paths.config_env_path.write_text(
        "CRITIC_MODEL=openai/o3-mini\nCRITIC_API_KEY=sk-critic-dotenv\nCRITIC_BASE_URL=https://dotenv.example/v1\n",
        encoding="utf-8",
    )
    secrets = load_secrets(
        paths=paths,
        cwd=tmp_path,
        env={"CRITIC_API_KEY": "sk-critic-env-secret"},
        home=fake_home,
    )
    assert secrets.has_dedicated_critic is True
    assert secrets.effective_critic_model() == "openai/o3-mini"
    assert secrets.effective_critic_base_url() == "https://dotenv.example/v1"
    assert secrets.effective_critic_api_key() == "sk-critic-env-secret"

    serialized = " ".join(
        [repr(secrets), str(secrets), json.dumps(secrets.model_dump(mode="json"))]
    )
    assert "sk-critic-env-secret" not in serialized
    assert "sk-critic-dotenv" not in serialized
