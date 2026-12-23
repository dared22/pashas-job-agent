"""Unit tests for Stage 1 shared Pydantic models and config helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml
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
from job_crawler.config.io import _YAML12SafeLoader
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
    for bad in ("Norway", "123", "", "ß", "ıe"):
        with pytest.raises(ValueError):
            normalize_country_code(bad)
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
    assert isinstance(profile.tracks, tuple) and not hasattr(profile.tracks, "append")
    with pytest.raises(ValidationError):
        profile.tracks = ()  # type: ignore[misc]
    with pytest.raises(ValidationError):
        profile.tracks[0].name = "Mutated"  # type: ignore[misc]
    with pytest.raises(TypeError):
        profile.coverage.minimum_per_country["NO"] = -1  # type: ignore[index]

    cand = VerifiedCandidate(title="ML Intern", url="https://example.com/1")
    with pytest.raises(ValidationError):
        cand.evidence_verified = True  # type: ignore[misc]

    sel = SelectedJob(
        title="ML Intern", url="https://example.com/1", lane="ai_research", score=90, country="NO"
    )
    art = DigestArtifact(
        generated_at="2026-10-01T12:00:00Z",
        message="💼 digest",
        selected_urls=("https://example.com/1",),
        selected_jobs=(sel,),
    )
    with pytest.raises(ValidationError):
        art.selected_jobs[0].url = "https://evil.example/2"  # type: ignore[misc]

    chunk = DeliveryChunk(index=0, text="hello", job_urls=["https://example.com/1"])
    with pytest.raises(ValidationError):
        chunk.status = "sent"  # type: ignore[misc]


def test_ledger_record_validates_and_normalizes_country() -> None:
    assert (
        LedgerRecord(url="https://example.com/1", country="gb", status="reported").country == "UK"
    )
    assert (
        LedgerRecord(url="https://example.com/2", country=None, status="legacy_seen").country
        is None
    )
    for bad in ("ZZ", "", "   "):
        with pytest.raises(ValidationError):
            LedgerRecord(url="https://example.com/3", country=bad, status="reported")


def test_verified_candidate_defaults_unverified_and_accepts_null_evidence() -> None:
    default = VerifiedCandidate(title="ML Intern", url="https://example.com/1", country="gb")
    assert default.country == "UK" and default.evidence_verified is False

    ev = PostingEvidence.model_validate(
        {"open": True, "skills": None, "rolling": None, "phd_required": None}
    )
    assert ev.skills is None and ev.rolling is None and ev.phd_required is None

    transferred = VerifiedCandidate(
        title="ML Intern",
        url="https://example.com/1",
        skills=ev.skills,
        rolling=ev.rolling,
        open=ev.open,
        phd_required=ev.phd_required,
        evidence_verified=True,
    )
    assert (
        transferred.skills is None
        and transferred.rolling is None
        and transferred.evidence_verified is True
    )


def test_profile_yaml_round_trip_and_unique_atomic_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = legacy_default_profile()
    assert (
        len(profile.tracks) == 4
        and len(profile.priority_employers) >= 40
        and profile.coverage.mode == "error"
    )

    target, observed = tmp_path / "profile.yaml", []
    real_replace = os.replace
    monkeypatch.setattr(
        os, "replace", lambda src, dst: (observed.append(Path(src)), real_replace(src, dst))
    )
    save_profile(profile, target)
    save_profile(profile, target)
    assert (
        len(observed) == 2
        and observed[0] != observed[1]
        and all(s.parent == target.parent for s in observed)
    )
    assert list(tmp_path.glob("*.tmp")) == []

    loaded = load_profile(target)
    assert [t.id for t in loaded.tracks] == [t.id for t in profile.tracks]
    assert loaded.geography.primary_countries == (
        "NO",
        "IE",
        "NL",
        "CH",
    ) and loaded.geography.secondary_countries == ("UK",)
    assert dict(loaded.coverage.minimum_per_country) == {
        "NO": 2,
        "NL": 2,
        "CH": 2,
        "IE": 2,
        "UK": 1,
    }

    hand_profile = tmp_path / "hand_profile.yaml"
    hand_profile.write_text(
        "version: 1\ntracks:\n  - id: climate_ml\n    name: Climate ML\n"
        "geography:\n  primary_countries:\n    - NO\n    - NL\n  remote_ok: true\n"
        "hard_gates:\n  allow_phd_required: false\nlimits:\n  minimum_score: 055\n"
        "coverage:\n  mode: warn\n  minimum_per_country:\n    NO: 2\n",
        encoding="utf-8",
    )
    hl = load_profile(hand_profile)
    assert hl.geography.primary_countries == ("NO", "NL") and hl.geography.remote_ok is True
    assert hl.hard_gates.allow_phd_required is False and hl.limits.minimum_score == 55
    assert dict(hl.coverage.minimum_per_country) == {"NO": 2}

    hand_sources = tmp_path / "hand_sources.yaml"
    hand_sources.write_text(
        "version: 1\nbrave_search:\n  enabled: true\n  max_queries_per_run: 0o14\n",
        encoding="utf-8",
    )
    assert load_sources(hand_sources).brave_search.max_queries_per_run == 12


def test_sources_yaml_round_trip_and_slug_coercion(tmp_path: Path) -> None:
    sources = default_sources_config()
    assert (
        sources.bindeleddet.enabled is True
        and BoardTarget.model_validate("optiverus").slug == "optiverus"
    )
    target = tmp_path / "sources.yaml"
    save_sources(sources, target)
    assert list(tmp_path.glob("*.tmp")) == []
    loaded = load_sources(target)
    assert isinstance(loaded, SourcesConfig) and loaded.greenhouse.boards[0].slug == "optiverus"

    slugs = ["09", "0o14", "1e3", ".5e2", "2026-12-05"]
    tricky_path = tmp_path / "tricky_sources.yaml"
    save_sources(
        SourcesConfig(
            greenhouse=ATSBoardsConfig(
                enabled=True, boards=tuple(BoardTarget(slug=s) for s in slugs)
            )
        ),
        tricky_path,
    )
    dumped = tricky_path.read_text(encoding="utf-8")
    assert ("'1e3'" in dumped or '"1e3"' in dumped) and ("'.5e2'" in dumped or '".5e2"' in dumped)
    assert [b.slug for b in load_sources(tricky_path).greenhouse.boards] == slugs

    date_path = tmp_path / "date_slug_sources.yaml"
    date_path.write_text(
        "version: 1\ngreenhouse:\n  enabled: true\n  boards:\n    - 2026-12-05\n    - ! true\n",
        encoding="utf-8",
    )
    assert [b.slug for b in load_sources(date_path).greenhouse.boards] == ["2026-12-05", "true"]

    floats = yaml.load("a: .5e2\nb: !!float .5e2\nc: !!float 42\nd: 42\n", Loader=_YAML12SafeLoader)
    assert floats["a"] == 50.0 and isinstance(floats["a"], float)
    assert floats["b"] == 50.0 and isinstance(floats["b"], float)
    assert floats["c"] == 42.0 and isinstance(floats["c"], float)
    assert floats["d"] == 42 and type(floats["d"]) is int

    real_parent = tmp_path / "yaml_real_parent"
    real_child = real_parent / "child"
    real_child.mkdir(parents=True)
    holder = tmp_path / "yaml_holder"
    holder.mkdir()
    link = holder / "link_child"
    link.symlink_to(real_child)
    save_sources(sources, link / ".." / "sources.yaml")
    assert (real_parent / "sources.yaml").is_file() and not (holder / "sources.yaml").exists()


def test_invalid_yaml_and_invalid_utf8_raise_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as missing_exc:
        load_profile(tmp_path / "missing.yaml")
    assert isinstance(missing_exc.value.__cause__, FileNotFoundError)

    reg = tmp_path / "regular_file"
    reg.write_text("not a directory\n", encoding="utf-8")
    with pytest.raises(ConfigError) as notdir_exc:
        load_profile(reg / "profile.yaml")
    assert isinstance(notdir_exc.value.__cause__, NotADirectoryError)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_sources(bad_yaml)

    bad_utf8 = tmp_path / "bad_utf8.yaml"
    bad_utf8.write_bytes(b"\xff\xfe\x00invalid-utf8")
    for loader in (load_profile, load_sources):
        with pytest.raises(ConfigError):
            loader(bad_utf8)

    oversized_int = "9" * 5000
    bad_docs = (
        "version: 1\ntracks:\n  - id: ml\n    name: ML\ngeography:\n  remote_ok: !!bool NO\n",
        "version: 1\ntracks:\n  - id: ml\n    name: ML\ngeography:\n  remote_ok: !!bool maybe\n",
        "version: !!int 0o8\ntracks:\n  - id: ml\n    name: ML\n",
        f"version: !!int {oversized_int}\ntracks:\n  - id: ml\n    name: ML\n",
        "version: !!timestamp 2026-12-05\ntracks:\n  - id: ml\n    name: ML\n",
        "version: !!timestamp tomorrow\ntracks:\n  - id: ml\n    name: ML\n",
        "base: &b\n  version: 1\n!!merge <<: *b\n",
        "version: 1\n!!value =: fallback\n",
    )
    for idx, content in enumerate(bad_docs):
        p = tmp_path / f"bad_tag_{idx}.yaml"
        p.write_text(content, encoding="utf-8")
        for loader in (load_profile, load_sources):
            with pytest.raises(ConfigError):
                loader(p)

    sv = tmp_path / "scalar_value_tag.yaml"
    sv.write_text(
        "version: 1\nlinkedin_staging:\n  path: !!str { !!value '=': fallback }\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError) as sv_exc:
        load_sources(sv)
    assert isinstance(sv_exc.value.__cause__, yaml.constructor.ConstructorError)

    dup = tmp_path / "dup_key_profile.yaml"
    dup.write_text(
        "version: 1\ntracks:\n  - id: ml\n    name: ML\nhard_gates:\n  allow_security_clearance: false\n  allow_security_clearance: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="found duplicate key") as dup_exc:
        load_profile(dup)
    assert isinstance(dup_exc.value.__cause__, yaml.constructor.ConstructorError)

    huge_hex = "0x" + ("f" * 4000)
    dup_hex = tmp_path / "dup_hex_sources.yaml"
    dup_hex.write_text(f"? {huge_hex}\n: 1\n? {huge_hex}\n: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="found duplicate key") as dh_exc:
        load_sources(dup_hex)
    assert isinstance(dh_exc.value.__cause__, yaml.constructor.ConstructorError)


def test_resolve_paths_precedence(tmp_path: Path) -> None:
    d = resolve_paths(env={}, home=tmp_path)
    assert (d.config_dir, d.state_dir) == (
        tmp_path / ".config" / "job-crawler",
        tmp_path / ".local" / "share" / "job-crawler",
    )
    xdg = resolve_paths(
        env={
            "XDG_CONFIG_HOME": str(tmp_path / "xdg_cfg"),
            "XDG_DATA_HOME": str(tmp_path / "xdg_data"),
        },
        home=tmp_path,
    )
    assert (xdg.config_dir, xdg.state_dir) == (
        tmp_path / "xdg_cfg" / "job-crawler",
        tmp_path / "xdg_data" / "job-crawler",
    )
    jc = resolve_paths(
        env={
            "JOB_CRAWLER_HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg_cfg"),
        },
        home=tmp_path,
    )
    assert (jc.config_dir, jc.state_dir) == (
        tmp_path / "home" / "config",
        tmp_path / "home" / "state",
    )
    cli = resolve_paths(
        config_dir=tmp_path / "cli_cfg",
        state_dir=tmp_path / "cli_state",
        env={"JOB_CRAWLER_HOME": str(tmp_path / "home")},
        home=tmp_path,
    )
    assert (cli.config_dir, cli.state_dir) == (tmp_path / "cli_cfg", tmp_path / "cli_state")


def test_secrets_process_env_overrides_dotenv_and_masks_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "fake_home"
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    paths.ensure_dirs()
    paths.config_env_path.write_text(
        "OPENAI_API_KEY=sk-from-config\nBRAVE_API_KEY=brv-config-secret\n", encoding="utf-8"
    )
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-from-cwd\nOPENAI_MODEL=gpt-4.1-mini\nTELEGRAM_BOT_TOKEN=123:tg-secret\n",
        encoding="utf-8",
    )

    secrets = load_secrets(
        paths=paths, cwd=tmp_path, env={"OPENAI_API_KEY": "sk-from-env-secret"}, home=fake_home
    )
    assert (
        secrets.get_openai_api_key() == "sk-from-env-secret"
        and secrets.openai_model == "gpt-4.1-mini"
    )
    assert (
        secrets.get_brave_api_key() == "brv-config-secret"
        and secrets.get_telegram_bot_token() == "123:tg-secret"
    )
    assert (
        secrets.has_openai is True and secrets.has_brave is True and secrets.has_telegram is False
    )
    serialized = " ".join(
        [repr(secrets), str(secrets), json.dumps(secrets.model_dump(mode="json"))]
    )
    for raw in ("sk-from-env-secret", "brv-config-secret", "123:tg-secret"):
        assert raw not in serialized

    iso = tmp_path / "isolated"
    iso.mkdir()
    monkeypatch.setenv("AMBIENT_ONLY_SECRET", "leaked-ambient-value")
    monkeypatch.setenv("OPENAI_API_KEY", "leaked-ambient-openai")
    (iso / ".env").write_text("BRAVE_API_KEY=${AMBIENT_ONLY_SECRET}\n", encoding="utf-8")
    isolated = load_secrets(paths=None, cwd=iso, env={}, home=fake_home)
    assert (
        isolated.get_openai_api_key() is None
        and isolated.get_brave_api_key() == "${AMBIENT_ONLY_SECRET}"
    )

    proc_home, inj_home = tmp_path / "process_home", tmp_path / "injected_home"
    for h, val in ((proc_home, "from-process-home"), (inj_home, "from-injected-home")):
        (h / "jc").mkdir(parents=True)
        (h / "jc" / ".env").write_text(f"OPENAI_API_KEY={val}\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(proc_home))
    assert (
        resolve_paths(env={"JOB_CRAWLER_HOME": "~/jc"}, home=inj_home).config_dir
        == inj_home / "jc" / "config"
    )
    dbl = resolve_paths(env={"JOB_CRAWLER_HOME": "~//jc"}, home=inj_home)
    assert (dbl.config_dir, dbl.state_dir) == (
        inj_home / "jc" / "config",
        inj_home / "jc" / "state",
    )
    assert (
        load_secrets(
            paths=None, cwd=tmp_path / "empty_cwd", env={"JOB_CRAWLER_HOME": "~//jc"}, home=inj_home
        ).get_openai_api_key()
        == "from-injected-home"
    )

    jc_root = tmp_path / "jc_cwd_precedence"
    (jc_root / "config").mkdir(parents=True)
    (jc_root / ".env").write_text("OPENAI_API_KEY=from-cwd-root\n", encoding="utf-8")
    (jc_root / "config" / ".env").write_text(
        "OPENAI_API_KEY=from-config-subdir\nBRAVE_API_KEY=only-in-config-subdir\n", encoding="utf-8"
    )
    env_files = candidate_env_files(
        paths=None, cwd=jc_root, env={"JOB_CRAWLER_HOME": "."}, home=fake_home
    )
    assert all(p.is_absolute() for p in env_files) and len(env_files) == len(set(env_files))
    assert env_files[-1] == (jc_root / ".env").resolve(strict=False)
    prec = load_secrets(paths=None, cwd=jc_root, env={"JOB_CRAWLER_HOME": "."}, home=fake_home)
    assert (
        prec.get_openai_api_key() == "from-cwd-root"
        and prec.get_brave_api_key() == "only-in-config-subdir"
    )

    loop_dir = tmp_path / "symlink_loop"
    loop_dir.mkdir()
    (loop_env := loop_dir / ".env").symlink_to(loop_env)
    assert (
        load_secrets(
            paths=None, cwd=loop_dir, env={"OPENAI_API_KEY": "env-survives-loop"}, home=fake_home
        ).get_openai_api_key()
        == "env-survives-loop"
    )

    bad_dir = tmp_path / "bad_utf8_env"
    bad_dir.mkdir()
    (bad_dir / ".env").write_bytes(b"\xff\xfeOPENAI_API_KEY=broken\n")
    assert (
        load_secrets(
            paths=None, cwd=bad_dir, env={"OPENAI_API_KEY": "env-survives-bad-utf8"}, home=fake_home
        ).get_openai_api_key()
        == "env-survives-bad-utf8"
    )

    real_parent = tmp_path / "real_parent"
    (real_child := real_parent / "child").mkdir(parents=True)
    (real_parent / ".env").write_text("BRAVE_API_KEY=from-real-parent\n", encoding="utf-8")
    (holder := tmp_path / "holder").mkdir()
    (sym := holder / "link_to_child").symlink_to(real_child)
    assert (
        load_secrets(paths=None, cwd=sym / "..", env={}, home=fake_home).get_brave_api_key()
        == "from-real-parent"
    )


def test_delivery_and_source_models() -> None:
    assert (
        RawLead(
            title="ML Intern", url="https://example.com/1", source_id="gh", country="gb"
        ).country
        == "UK"
    )
    rec = DeliveryRecord(
        delivery_id="del-1",
        created_at="2026-10-01T12:00:00Z",
        channel="telegram",
        digest_hash="abc123",
        selected_urls=["https://example.com/1"],
        chunks=[DeliveryChunk(index=0, text="chunk", job_urls=["https://example.com/1"])],
    )
    assert rec.status == "pending"


def test_bounded_float_coercion_and_json_schema() -> None:
    from job_crawler.models import FullTextTriageResult, MetadataTriageResult
    from job_crawler.models import JevConfig

    assert JevConfig(reject_threshold=True).reject_threshold == 1.0
    with pytest.raises(ValidationError):
        JevConfig(reject_threshold=False)
    for cls, prop in (
        (JevConfig, "reject_threshold"),
        (JevConfig, "min_fit_score_for_stage_b"),
        (VerifiedCandidate, "jev_fit_score"),
        (MetadataTriageResult, "is_plausible_match_prob"),
        (FullTextTriageResult, "profile_fit_score"),
    ):
        schema_txt = str(cls.model_json_schema()["properties"][prop])
        assert "'minimum'" in schema_txt and "'maximum'" in schema_txt
        assert "'ge'" not in schema_txt and "'le'" not in schema_txt
