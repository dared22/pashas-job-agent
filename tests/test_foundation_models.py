"""Unit tests for Stage 1 shared Pydantic models and config helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from job_crawler.config import (
    ConfigError,
    candidate_env_files,
    default_sources_config,
    legacy_default_profile,
    load_profile,
    load_secrets,
    load_sources,
    resolve_paths,
    save_profile,
    save_sources,
)
from job_crawler.models import (
    ATSBoardsConfig,
    BoardTarget,
    CandidateProfile,
    CoverageConfig,
    DeliveryChunk,
    DeliveryRecord,
    DigestArtifact,
    GeographyConfig,
    LedgerRecord,
    PostingEvidence,
    RawLead,
    SelectedJob,
    SourcesConfig,
    TrackConfig,
    VerifiedCandidate,
    normalize_country_code,
)


def test_country_normalization_maps_gb_to_uk_and_rejects_invalid_and_non_ascii() -> None:
    assert normalize_country_code(" gb ", strict=True) == "UK"
    assert normalize_country_code("no", strict=True) == "NO"
    assert normalize_country_code(" gb ") == "UK"

    for bad_shape in ("Norway", "123", "", "ß", "ıe"):
        with pytest.raises(ValueError):
            normalize_country_code(bad_shape)

    for bad in ("Norway", "123", "ZZ", "", "ß", "ıe"):
        with pytest.raises(ValidationError):
            GeographyConfig(primary_countries=[bad])

    with pytest.raises(ValidationError):
        CoverageConfig(minimum_per_country={"Norway": 2})

    with pytest.raises(ValidationError):
        RawLead(title="Role", url="https://example.com/1", source_id="gh", country="123")


def test_profile_requires_unique_non_empty_tracks() -> None:
    with pytest.raises(ValidationError):
        CandidateProfile(tracks=[])

    with pytest.raises(ValidationError):
        CandidateProfile(
            tracks=[
                TrackConfig(id="climate_ml", name="Climate ML"),
                TrackConfig(id="climate_ml", name="Duplicate"),
            ]
        )


def test_shared_models_are_frozen_including_nested_structures() -> None:
    profile = legacy_default_profile()
    assert isinstance(profile.tracks, tuple)
    assert not hasattr(profile.tracks, "append")

    with pytest.raises(ValidationError):
        profile.tracks = ()  # type: ignore[misc]

    with pytest.raises(ValidationError):
        profile.tracks[0].name = "Mutated"  # type: ignore[misc]

    with pytest.raises(TypeError):
        profile.coverage.minimum_per_country["NO"] = -1  # type: ignore[index]

    candidate = VerifiedCandidate(title="ML Intern", url="https://example.com/1")
    with pytest.raises(ValidationError):
        candidate.evidence_verified = True  # type: ignore[misc]

    selected = SelectedJob(
        title="ML Intern",
        url="https://example.com/1",
        lane="ai_research",
        score=90,
        country="NO",
    )
    artifact = DigestArtifact(
        generated_at="2026-10-01T12:00:00Z",
        message="💼 digest",
        selected_urls=("https://example.com/1",),
        selected_jobs=(selected,),
    )
    with pytest.raises(ValidationError):
        artifact.selected_jobs[0].url = "https://evil.example/2"  # type: ignore[misc]

    chunk = DeliveryChunk(index=0, text="hello", job_urls=["https://example.com/1"])
    with pytest.raises(ValidationError):
        chunk.status = "sent"  # type: ignore[misc]


def test_ledger_record_validates_and_normalizes_country() -> None:
    normalized = LedgerRecord(
        url="https://example.com/1",
        country="gb",
        status="reported",
    )
    assert normalized.country == "UK"

    no_country = LedgerRecord(
        url="https://example.com/2",
        country=None,
        status="legacy_seen",
    )
    assert no_country.country is None

    for bad_country in ("ZZ", "", "   "):
        with pytest.raises(ValidationError):
            LedgerRecord(url="https://example.com/3", country=bad_country, status="reported")


def test_verified_candidate_defaults_unverified_and_accepts_null_evidence() -> None:
    default_candidate = VerifiedCandidate(
        title="ML Intern",
        url="https://example.com/1",
        country="gb",
    )
    assert default_candidate.country == "UK"
    assert default_candidate.evidence_verified is False

    evidence = PostingEvidence.model_validate(
        {"open": True, "skills": None, "rolling": None, "phd_required": None}
    )
    assert evidence.skills is None
    assert evidence.rolling is None
    assert evidence.phd_required is None

    transferred = VerifiedCandidate(
        title="ML Intern",
        url="https://example.com/1",
        skills=evidence.skills,
        rolling=evidence.rolling,
        open=evidence.open,
        phd_required=evidence.phd_required,
        evidence_verified=True,
    )
    assert transferred.skills is None
    assert transferred.rolling is None
    assert transferred.evidence_verified is True


def test_profile_yaml_round_trip_and_unique_atomic_temp_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = legacy_default_profile()
    assert len(profile.tracks) == 4
    assert len(profile.priority_employers) >= 40
    assert profile.coverage.mode == "error"

    target = tmp_path / "profile.yaml"
    observed_sources: list[Path] = []
    real_replace = os.replace

    def tracking_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        observed_sources.append(Path(src))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", tracking_replace)
    save_profile(profile, target)
    save_profile(profile, target)

    assert len(observed_sources) == 2
    assert observed_sources[0] != observed_sources[1]
    assert all(src.parent == target.parent for src in observed_sources)
    assert list(tmp_path.glob("*.tmp")) == []

    loaded = load_profile(target)
    assert [t.id for t in loaded.tracks] == [t.id for t in profile.tracks]
    assert loaded.geography.primary_countries == ("NO", "IE", "NL", "CH")
    assert loaded.geography.secondary_countries == ("UK",)
    assert dict(loaded.coverage.minimum_per_country) == {
        "NO": 2,
        "NL": 2,
        "CH": 2,
        "IE": 2,
        "UK": 1,
    }


    # Hand-authored YAML with unquoted NO and YAML 1.2 decimal/octal ints must load cleanly.
    hand_authored = tmp_path / "hand_profile.yaml"
    hand_authored.write_text(
        "version: 1\n"
        "tracks:\n"
        "  - id: climate_ml\n"
        "    name: Climate ML\n"
        "geography:\n"
        "  primary_countries:\n"
        "    - NO\n"
        "    - NL\n"
        "  remote_ok: true\n"
        "hard_gates:\n"
        "  allow_phd_required: false\n"
        "limits:\n"
        "  minimum_score: 055\n"
        "coverage:\n"
        "  mode: warn\n"
        "  minimum_per_country:\n"
        "    NO: 2\n",
        encoding="utf-8",
    )
    hand_loaded = load_profile(hand_authored)
    assert hand_loaded.geography.primary_countries == ("NO", "NL")
    assert hand_loaded.geography.remote_ok is True
    assert hand_loaded.hard_gates.allow_phd_required is False
    assert hand_loaded.limits.minimum_score == 55
    assert dict(hand_loaded.coverage.minimum_per_country) == {"NO": 2}

    hand_sources = tmp_path / "hand_sources.yaml"
    hand_sources.write_text(
        "version: 1\n"
        "brave_search:\n"
        "  enabled: true\n"
        "  max_queries_per_run: 0o14\n",
        encoding="utf-8",
    )
    assert load_sources(hand_sources).brave_search.max_queries_per_run == 12


def test_sources_yaml_round_trip_and_slug_coercion(tmp_path: Path) -> None:
    sources = default_sources_config()
    assert sources.bindeleddet.enabled is True
    assert BoardTarget.model_validate("optiverus").slug == "optiverus"

    target = tmp_path / "sources.yaml"
    save_sources(sources, target)
    assert list(tmp_path.glob("*.tmp")) == []
    loaded = load_sources(target)
    assert isinstance(loaded, SourcesConfig)
    assert loaded.greenhouse.boards[0].slug == "optiverus"

    # Numeric-looking and exponent/date-shaped string slugs must round-trip cleanly.
    tricky_sources = SourcesConfig(
        greenhouse=ATSBoardsConfig(
            enabled=True,
            boards=(
                BoardTarget(slug="09"),
                BoardTarget(slug="0o14"),
                BoardTarget(slug="1e3"),
                BoardTarget(slug=".5e2"),
                BoardTarget(slug="2026-12-05"),
            ),
        )
    )
    tricky_path = tmp_path / "tricky_sources.yaml"
    save_sources(tricky_sources, tricky_path)
    dumped_text = tricky_path.read_text(encoding="utf-8")
    assert "'1e3'" in dumped_text or '"1e3"' in dumped_text
    assert "'.5e2'" in dumped_text or '".5e2"' in dumped_text
    loaded_tricky = load_sources(tricky_path)
    assert [b.slug for b in loaded_tricky.greenhouse.boards] == [
        "09",
        "0o14",
        "1e3",
        ".5e2",
        "2026-12-05",
    ]

    # Hand-authored unquoted date-shaped slug and bare '!' string stay strings under YAML 1.2 Core Schema.
    date_slug_sources = tmp_path / "date_slug_sources.yaml"
    date_slug_sources.write_text(
        "version: 1\ngreenhouse:\n  enabled: true\n  boards:\n    - 2026-12-05\n    - ! true\n",
        encoding="utf-8",
    )
    assert [b.slug for b in load_sources(date_slug_sources).greenhouse.boards] == [
        "2026-12-05",
        "true",
    ]

    # Implicit and explicit YAML 1.2 floats (including .5e2 and !!float 42) resolve cleanly.
    from job_crawler.config.loader import _YAML12SafeLoader
    import yaml

    parsed_floats = yaml.load(
        "a: .5e2\nb: !!float .5e2\nc: !!float 42\nd: 42\n",
        Loader=_YAML12SafeLoader,
    )
    assert parsed_floats["a"] == 50.0 and isinstance(parsed_floats["a"], float)
    assert parsed_floats["b"] == 50.0 and isinstance(parsed_floats["b"], float)
    assert parsed_floats["c"] == 42.0 and isinstance(parsed_floats["c"], float)
    assert parsed_floats["d"] == 42 and type(parsed_floats["d"]) is int

    # Saving through a directory symlink followed by '..' places temp file in resolved target parent.
    real_parent = tmp_path / "yaml_real_parent"
    real_child = real_parent / "child"
    real_child.mkdir(parents=True)
    holder = tmp_path / "yaml_holder"
    holder.mkdir()
    link = holder / "link_child"
    link.symlink_to(real_child)
    symlink_target = link / ".." / "sources.yaml"
    save_sources(sources, symlink_target)
    assert (real_parent / "sources.yaml").is_file()
    assert not (holder / "sources.yaml").exists()


def test_invalid_yaml_and_invalid_utf8_raise_config_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    with pytest.raises(ConfigError) as missing_exc:
        load_profile(missing)
    assert isinstance(missing_exc.value.__cause__, FileNotFoundError)

    # ENOTDIR (path beneath a regular file) wraps NotADirectoryError into ConfigError.
    regular_file = tmp_path / "regular_file"
    regular_file.write_text("not a directory\n", encoding="utf-8")
    with pytest.raises(ConfigError) as notdir_exc:
        load_profile(regular_file / "profile.yaml")
    assert isinstance(notdir_exc.value.__cause__, NotADirectoryError)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_sources(bad_yaml)

    bad_utf8 = tmp_path / "bad_utf8.yaml"
    bad_utf8.write_bytes(b"\xff\xfe\x00invalid-utf8")
    with pytest.raises(ConfigError):
        load_profile(bad_utf8)
    with pytest.raises(ConfigError):
        load_sources(bad_utf8)

    oversized_int = "9" * 5000
    for idx, content in enumerate(
        (
            "version: 1\ntracks:\n  - id: ml\n    name: ML\ngeography:\n  remote_ok: !!bool NO\n",
            "version: 1\ntracks:\n  - id: ml\n    name: ML\ngeography:\n  remote_ok: !!bool maybe\n",
            "version: !!int 0o8\ntracks:\n  - id: ml\n    name: ML\n",
            f"version: !!int {oversized_int}\ntracks:\n  - id: ml\n    name: ML\n",
            "version: !!timestamp 2026-12-05\ntracks:\n  - id: ml\n    name: ML\n",
            "version: !!timestamp tomorrow\ntracks:\n  - id: ml\n    name: ML\n",
            "base: &b\n  version: 1\n!!merge <<: *b\n",
            "version: 1\n!!value =: fallback\n",
        )
    ):
        bad_tag = tmp_path / f"bad_tag_{idx}.yaml"
        bad_tag.write_text(content, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_profile(bad_tag)
        with pytest.raises(ConfigError):
            load_sources(bad_tag)

    # Scalar-tagged mapping containing !!value must be rejected by the BaseConstructor override.
    import yaml as _yaml

    scalar_value_tag = tmp_path / "scalar_value_tag.yaml"
    scalar_value_tag.write_text(
        "version: 1\nlinkedin_staging:\n  path: !!str { !!value '=': fallback }\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as scalar_val_exc:
        load_sources(scalar_value_tag)
    assert isinstance(scalar_val_exc.value.__cause__, _yaml.constructor.ConstructorError)

    # Duplicate keys in nested config sections must fail loudly instead of silently overwriting.
    dup_key_profile = tmp_path / "dup_key_profile.yaml"
    dup_key_profile.write_text(
        "version: 1\n"
        "tracks:\n"
        "  - id: ml\n"
        "    name: ML\n"
        "hard_gates:\n"
        "  allow_security_clearance: false\n"
        "  allow_security_clearance: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="found duplicate key") as dup_exc:
        load_profile(dup_key_profile)
    assert isinstance(dup_exc.value.__cause__, _yaml.constructor.ConstructorError)

    # Duplicate oversized hexadecimal keys must not fail on int-to-str repr conversion.
    huge_hex = "0x" + ("f" * 4000)
    dup_hex_sources = tmp_path / "dup_hex_sources.yaml"
    dup_hex_sources.write_text(
        f"? {huge_hex}\n: 1\n? {huge_hex}\n: 2\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="found duplicate key") as dup_hex_exc:
        load_sources(dup_hex_sources)
    assert isinstance(dup_hex_exc.value.__cause__, _yaml.constructor.ConstructorError)


def test_resolve_paths_precedence(tmp_path: Path) -> None:
    default_paths = resolve_paths(env={}, home=tmp_path)
    assert default_paths.config_dir == tmp_path / ".config" / "job-crawler"
    assert default_paths.state_dir == tmp_path / ".local" / "share" / "job-crawler"

    xdg = resolve_paths(
        env={
            "XDG_CONFIG_HOME": str(tmp_path / "xdg_cfg"),
            "XDG_DATA_HOME": str(tmp_path / "xdg_data"),
        },
        home=tmp_path,
    )
    assert xdg.config_dir == tmp_path / "xdg_cfg" / "job-crawler"
    assert xdg.state_dir == tmp_path / "xdg_data" / "job-crawler"

    jc_home = resolve_paths(
        env={
            "JOB_CRAWLER_HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg_cfg"),
        },
        home=tmp_path,
    )
    assert jc_home.config_dir == tmp_path / "home" / "config"
    assert jc_home.state_dir == tmp_path / "home" / "state"

    cli = resolve_paths(
        config_dir=tmp_path / "cli_cfg",
        state_dir=tmp_path / "cli_state",
        env={"JOB_CRAWLER_HOME": str(tmp_path / "home")},
        home=tmp_path,
    )
    assert cli.config_dir == tmp_path / "cli_cfg"
    assert cli.state_dir == tmp_path / "cli_state"


def test_secrets_process_env_overrides_dotenv_and_masks_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home = tmp_path / "fake_home"
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    paths.ensure_dirs()
    paths.config_env_path.write_text(
        "OPENAI_API_KEY=sk-from-config\nBRAVE_API_KEY=brv-config-secret\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-from-cwd\nOPENAI_MODEL=gpt-4.1-mini\nTELEGRAM_BOT_TOKEN=123:tg-secret\n",
        encoding="utf-8",
    )

    secrets = load_secrets(
        paths=paths,
        cwd=tmp_path,
        env={"OPENAI_API_KEY": "sk-from-env-secret"},
        home=fake_home,
    )
    assert secrets.get_openai_api_key() == "sk-from-env-secret"
    assert secrets.openai_model == "gpt-4.1-mini"
    assert secrets.get_brave_api_key() == "brv-config-secret"
    assert secrets.get_telegram_bot_token() == "123:tg-secret"
    assert secrets.has_openai is True
    assert secrets.has_brave is True
    assert secrets.has_telegram is False

    serialized = " ".join(
        [
            repr(secrets),
            str(secrets),
            json.dumps(secrets.model_dump(mode="json")),
        ]
    )
    for raw_secret in ("sk-from-env-secret", "brv-config-secret", "123:tg-secret"):
        assert raw_secret not in serialized

    # Verify isolated home with paths omitted and no ambient env interpolation.
    isolated_dir = tmp_path / "isolated"
    isolated_dir.mkdir()
    monkeypatch.setenv("AMBIENT_ONLY_SECRET", "leaked-ambient-value")
    monkeypatch.setenv("OPENAI_API_KEY", "leaked-ambient-openai")
    (isolated_dir / ".env").write_text(
        "BRAVE_API_KEY=${AMBIENT_ONLY_SECRET}\n",
        encoding="utf-8",
    )
    isolated = load_secrets(paths=None, cwd=isolated_dir, env={}, home=fake_home)
    assert isolated.get_openai_api_key() is None
    assert isolated.get_brave_api_key() == "${AMBIENT_ONLY_SECRET}"

    # Tilde-prefixed JOB_CRAWLER_HOME resolves against injected home, not process HOME.
    process_home = tmp_path / "process_home"
    injected_home = tmp_path / "injected_home"
    (process_home / "jc").mkdir(parents=True)
    (injected_home / "jc").mkdir(parents=True)
    (process_home / "jc" / ".env").write_text("OPENAI_API_KEY=from-process-home\n", encoding="utf-8")
    (injected_home / "jc" / ".env").write_text("OPENAI_API_KEY=from-injected-home\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(process_home))
    tilde_paths = resolve_paths(env={"JOB_CRAWLER_HOME": "~/jc"}, home=injected_home)
    assert tilde_paths.config_dir == injected_home / "jc" / "config"
    double_slash_paths = resolve_paths(env={"JOB_CRAWLER_HOME": "~//jc"}, home=injected_home)
    assert double_slash_paths.config_dir == injected_home / "jc" / "config"
    assert double_slash_paths.state_dir == injected_home / "jc" / "state"
    tilde_secrets = load_secrets(
        paths=None,
        cwd=tmp_path / "empty_cwd",
        env={"JOB_CRAWLER_HOME": "~//jc"},
        home=injected_home,
    )
    assert tilde_secrets.get_openai_api_key() == "from-injected-home"

    # Relative JOB_CRAWLER_HOME="." deduplicates against cwd/.env keeping highest-priority order
    # and resolves config/.env relative to injected cwd (not process cwd).
    jc_root = tmp_path / "jc_cwd_precedence"
    (jc_root / "config").mkdir(parents=True)
    (jc_root / ".env").write_text("OPENAI_API_KEY=from-cwd-root\n", encoding="utf-8")
    (jc_root / "config" / ".env").write_text(
        "OPENAI_API_KEY=from-config-subdir\nBRAVE_API_KEY=only-in-config-subdir\n",
        encoding="utf-8",
    )
    env_files = candidate_env_files(
        paths=None,
        cwd=jc_root,
        env={"JOB_CRAWLER_HOME": "."},
        home=fake_home,
    )
    assert all(p.is_absolute() for p in env_files)
    assert len(env_files) == len(set(env_files))
    assert env_files[-1] == (jc_root / ".env").resolve(strict=False)
    precedence_secrets = load_secrets(
        paths=None,
        cwd=jc_root,
        env={"JOB_CRAWLER_HOME": "."},
        home=fake_home,
    )
    assert precedence_secrets.get_openai_api_key() == "from-cwd-root"
    assert precedence_secrets.get_brave_api_key() == "only-in-config-subdir"

    # Cyclic symlink .env is skipped safely without aborting secret loading.
    loop_dir = tmp_path / "symlink_loop"
    loop_dir.mkdir()
    loop_env = loop_dir / ".env"
    loop_env.symlink_to(loop_env)
    loop_secrets = load_secrets(
        paths=None,
        cwd=loop_dir,
        env={"OPENAI_API_KEY": "env-survives-loop"},
        home=fake_home,
    )
    assert loop_secrets.get_openai_api_key() == "env-survives-loop"

    # Invalid UTF-8 .env is skipped safely without blocking process environment credentials.
    bad_utf8_dir = tmp_path / "bad_utf8_env"
    bad_utf8_dir.mkdir()
    (bad_utf8_dir / ".env").write_bytes(b"\xff\xfeOPENAI_API_KEY=broken\n")
    bad_utf8_secrets = load_secrets(
        paths=None,
        cwd=bad_utf8_dir,
        env={"OPENAI_API_KEY": "env-survives-bad-utf8"},
        home=fake_home,
    )
    assert bad_utf8_secrets.get_openai_api_key() == "env-survives-bad-utf8"

    # Directory symlink followed by '..' resolves through the symlink target's parent.
    real_parent = tmp_path / "real_parent"
    real_child = real_parent / "child"
    real_child.mkdir(parents=True)
    (real_parent / ".env").write_text("BRAVE_API_KEY=from-real-parent\n", encoding="utf-8")
    symlink_holder = tmp_path / "holder"
    symlink_holder.mkdir()
    symlink_dir = symlink_holder / "link_to_child"
    symlink_dir.symlink_to(real_child)
    symlink_secrets = load_secrets(
        paths=None,
        cwd=symlink_dir / "..",
        env={},
        home=fake_home,
    )
    assert symlink_secrets.get_brave_api_key() == "from-real-parent"


def test_delivery_and_source_models() -> None:
    lead = RawLead(title="ML Intern", url="https://example.com/1", source_id="gh", country="gb")
    assert lead.country == "UK"

    record = DeliveryRecord(
        delivery_id="del-1",
        created_at="2026-10-01T12:00:00Z",
        channel="telegram",
        digest_hash="abc123",
        selected_urls=["https://example.com/1"],
        chunks=[DeliveryChunk(index=0, text="chunk", job_urls=["https://example.com/1"])],
    )
    assert record.status == "pending"


def test_bounded_float_coercion_and_json_schema() -> None:
    from job_crawler.models.llm import FullTextTriageResult, MetadataTriageResult
    from job_crawler.models.profile import JevConfig

    assert JevConfig(reject_threshold=True).reject_threshold == 1.0
    with pytest.raises(ValidationError):
        JevConfig(reject_threshold=False)
    for cls, prop in (
        (JevConfig, "reject_threshold"), (JevConfig, "min_fit_score_for_stage_b"),
        (VerifiedCandidate, "jev_fit_score"), (MetadataTriageResult, "is_plausible_match_prob"),
        (FullTextTriageResult, "profile_fit_score"),
    ):
        schema_txt = str(cls.model_json_schema()["properties"][prop])
        assert "'minimum'" in schema_txt and "'maximum'" in schema_txt
        assert "'ge'" not in schema_txt and "'le'" not in schema_txt
