"""Comprehensive unit tests for the configurable v1 deterministic pipeline."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from job_crawler.config.defaults import legacy_default_profile
from job_crawler.models import (
    CandidateProfile,
    CoverageConfig,
    CrossBonus,
    EmployerTarget,
    GeographyConfig,
    HardGatesConfig,
    LimitsConfig,
    SkillSignal,
    SourceAttempt,
    TrackConfig,
    VerifiedCandidate,
)
from job_crawler.pipeline import (
    PipelineRunResult,
    canonicalize_url,
    country_flag,
    fit_digest_to_limit,
    hard_gate,
    infer_lane,
    infer_seniority,
    load_ledger,
    prepare_candidates,
    promote_pending_delivery,
    render_digest,
    run_pipeline,
    save_ledger,
    score_job,
    select_diverse,
    validate_coverage,
    validate_digest,
)

NOW = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)


def _load_legacy_wrapper():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "job_pipeline.py"
    spec = importlib.util.spec_from_file_location("legacy_job_pipeline_v1_test", module_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def custom_profile(**overrides) -> CandidateProfile:
    defaults = dict(
        version=1,
        tracks=(
            TrackConfig(
                id="climate_ml",
                name="Climate ML",
                icon="🌍",
                description="Geospatial and weather forecasting ML",
                base_points=28,
                title_keywords=("climate", "earth observation", "weather ml"),
                body_keywords=("geospatial", "satellite", "climate model", "era5"),
                require_priority_employer=False,
            ),
            TrackConfig(
                id="robotics",
                name="Robotics & Autonomy",
                icon="🦾",
                description="Perception, planning, and control",
                base_points=26,
                title_keywords=("robotics", "autonomy"),
                body_keywords=("ros2", "slam", "kinematics", "motion planning"),
                require_priority_employer=False,
            ),
            TrackConfig(
                id="quantum_sw",
                name="Quantum Software",
                icon="⚛️",
                description="Selective quantum software roles at priority labs",
                base_points=24,
                title_keywords=("quantum software", "quantum engineer"),
                body_keywords=("qiskit", "quantum circuit", "error correction"),
                require_priority_employer=True,
            ),
        ),
        skill_signals=(
            SkillSignal(label="JAX", terms=("jax",), points=8),
            SkillSignal(label="Geospatial", terms=("geospatial", "xarray", "era5"), points=7),
            SkillSignal(label="ROS2", terms=("ros2", "slam"), points=6),
            SkillSignal(
                label="Error correction",
                terms=("error correction", "fault-tolerant"),
                points=9,
                only_tracks=("quantum_sw",),
            ),
        ),
        cross_bonuses=(
            CrossBonus(
                label="Climate∩JAX",
                group_a_terms=("climate", "weather", "satellite"),
                group_b_terms=("jax", "pytorch"),
                points=10,
                flag_name="climate_jax",
            ),
        ),
        geography=GeographyConfig(
            primary_countries=("DE", "SE"),
            secondary_countries=("UK", "US"),
            preferred_cities=("munich", "stockholm", "berlin"),
            remote_ok=True,
        ),
        seniority_targets=("internship", "graduate", "junior"),
        hard_gates=HardGatesConfig(
            allow_phd_required=False,
            allow_security_clearance=False,
            max_years_required=3,
            max_stale_days=30,
            exclude_senior_titles=True,
            exclude_pure_frontend=True,
            exclude_nontechnical_pm=True,
        ),
        priority_employers=(
            EmployerTarget(
                name="Nordic Quantum Lab",
                aliases=("Nordic Quantum", "NQL"),
                markets=("SE", "DE"),
            ),
            EmployerTarget(
                name="Alpine Weather AI",
                aliases=("Alpine Weather",),
                markets=("DE",),
            ),
        ),
        limits=LimitsConfig(
            max_results=10,
            max_per_country=3,
            max_per_employer=2,
            minimum_score=50,
            max_digest_chars=12000,
        ),
        coverage=CoverageConfig(mode="warn", minimum_per_country={}),
    )
    defaults.update(overrides)
    return CandidateProfile(**defaults)


def verified_job(**overrides) -> VerifiedCandidate:
    defaults = dict(
        title="Climate ML Graduate Engineer",
        company="Alpine Weather AI",
        location="Munich",
        country="DE",
        url="https://alpineweather.ai/jobs/1?utm_source=brave",
        description="Build JAX climate model pipelines with ERA5 geospatial satellite data.",
        seniority="graduate",
        posted_at="2026-10-10T10:00:00Z",
        deadline="2026-11-15T23:59:59Z",
        open=True,
        evidence_verified=True,
        why="Strong JAX and ERA5 climate modeling match.",
    )
    defaults.update(overrides)
    return VerifiedCandidate(**defaults)


def test_custom_tracks_end_to_end_matching_scoring_selection_and_rendering() -> None:
    profile = custom_profile()
    candidates = [
        verified_job(
            title="Weather ML Intern",
            company="Alpine Weather",
            location="Munich",
            country="DE",
            url="https://alpineweather.ai/jobs/climate-1",
            description="JAX weather forecasting on ERA5 satellite data.",
            seniority="internship",
            lane=None,
        ),
        verified_job(
            title="Autonomy Engineer",
            company="RoboCorp",
            location="Stockholm",
            country="SE",
            url="https://robocorp.se/jobs/robo-1",
            description="Develop ROS2 SLAM and motion planning stacks.",
            seniority="graduate",
            lane="unknown_hallucinated_track",
        ),
        verified_job(
            title="Quantum Software Engineer",
            company="NQL",
            location="Berlin",
            country="DE",
            url="https://nql.de/jobs/quantum-1",
            description="Implement fault-tolerant quantum circuit error correction.",
            seniority="graduate",
            lane=None,
        ),
        verified_job(
            title="Quantum Software Intern",
            company="Generic Consulting",
            location="Berlin",
            country="DE",
            url="https://generic.example/jobs/quantum-2",
            description="Quantum circuit error correction.",
            seniority="internship",
            lane="quantum_sw",
        ),
    ]
    sources = [
        SourceAttempt(id="greenhouse-alpine", country="DE", status="ok", fetched_count=5, new_count=2),
        SourceAttempt(id="lever-robocorp", country="SE", status="ok", fetched_count=3, new_count=1),
    ]
    ledger: dict = {"version": 2, "jobs": {}}

    result = run_pipeline(
        candidates,
        sources,
        profile,
        ledger,
        now=NOW,
        commit_ledger=True,
        selected_status="pending_delivery",
    )

    assert isinstance(result, PipelineRunResult)
    assert result.coverage_warnings == ()
    assert len(result.selected) == 3
    assert {job["lane"] for job in result.selected} == {"climate_ml", "robotics", "quantum_sw"}

    rejected = [job for job in result.processed if job["status"] == "rejected"]
    assert len(rejected) == 1
    assert rejected[0]["rejection_reason"] == "quantum_sw_employer_not_priority"

    climate_job = next(job for job in result.selected if job["lane"] == "climate_ml")
    assert climate_job.get("cross_bonus_flags", {}).get("climate_jax") is True
    assert "Climate∩JAX" in climate_job["signals"]

    quantum_job = next(job for job in result.selected if job["lane"] == "quantum_sw")
    assert "Error correction" in quantum_job["signals"]

    msg = result.artifact.message
    validate_digest(msg, max_chars=profile.limits.max_digest_chars)
    assert "🌍 Climate ML 1" in msg
    assert "🦾 Robotics & Autonomy 1" in msg
    assert "⚛️ Quantum Software 1" in msg
    assert "🇩🇪" in msg
    assert "🇸🇪" in msg
    assert "Pay not disclosed · priority employer" in msg
    assert len(result.artifact.digest_hash) == 64
    assert len(result.artifact.selected_jobs) == 3


def test_configurable_hard_gates_and_seniority_behavior() -> None:
    strict_profile = custom_profile(
        hard_gates=HardGatesConfig(
            allow_phd_required=False,
            allow_security_clearance=False,
            max_years_required=3,
            max_stale_days=14,
            exclude_senior_titles=True,
            exclude_pure_frontend=True,
            exclude_nontechnical_pm=True,
        )
    )
    relaxed_profile = custom_profile(
        hard_gates=HardGatesConfig(
            allow_phd_required=True,
            allow_security_clearance=True,
            max_years_required=8,
            max_stale_days=60,
            exclude_senior_titles=False,
            exclude_pure_frontend=False,
            exclude_nontechnical_pm=False,
        )
    )

    phd_job = verified_job(phd_required=True).model_dump()
    clearance_job = verified_job(security_clearance=True).model_dump()
    years_job = verified_job(years_required=4).model_dump()
    years_text_job = verified_job(description="Requires 4+ years of production Python.").model_dump()
    stale_job = verified_job(deadline=None, rolling=False, posted_at="2026-09-20T10:00:00Z").model_dump()
    senior_intl_job = verified_job(
        title="Senior Climate Engineer",
        seniority=None,
        description="Join our international team working on climate models.",
    ).model_dump()
    frontend_job = verified_job(pure_frontend=True).model_dump()
    pm_job = verified_job(nontechnical_pm=True).model_dump()
    unverified_job = verified_job(evidence_verified=False).model_dump()

    assert infer_seniority(senior_intl_job) == "senior"
    assert hard_gate(phd_job, NOW, strict_profile) == "phd_required"
    assert hard_gate(clearance_job, NOW, strict_profile) == "security_clearance"
    assert hard_gate(years_job, NOW, strict_profile) == "experience_3_plus"
    assert hard_gate(years_text_job, NOW, strict_profile) == "experience_3_plus"
    assert hard_gate(stale_job, NOW, strict_profile) == "stale_undated"
    assert hard_gate(senior_intl_job, NOW, strict_profile) == "senior_role"
    assert hard_gate(frontend_job, NOW, strict_profile) == "pure_frontend"
    assert hard_gate(pm_job, NOW, strict_profile) == "nontechnical_pm"
    assert hard_gate(unverified_job, NOW, strict_profile) == "unverified_evidence"

    assert hard_gate(phd_job, NOW, relaxed_profile) is None
    assert hard_gate(clearance_job, NOW, relaxed_profile) is None
    assert hard_gate(years_job, NOW, relaxed_profile) is None
    assert hard_gate(years_text_job, NOW, relaxed_profile) is None
    assert hard_gate(stale_job, NOW, relaxed_profile) is None
    assert hard_gate(senior_intl_job, NOW, relaxed_profile) is None
    assert hard_gate(frontend_job, NOW, relaxed_profile) is None
    assert hard_gate(pm_job, NOW, relaxed_profile) is None
    assert hard_gate(unverified_job, NOW, relaxed_profile) == "unverified_evidence"

    zero_years_profile = custom_profile(hard_gates=HardGatesConfig(max_years_required=0))
    assert hard_gate(verified_job(years_required=0).model_dump(), NOW, zero_years_profile) is None
    assert hard_gate(verified_job(years_required=1).model_dump(), NOW, zero_years_profile) == "experience_0_plus"

    naive_now = datetime(2026, 10, 15, 12, 0)
    assert hard_gate(stale_job, naive_now, strict_profile) == "stale_undated"
    score, _ = score_job(verified_job().model_dump(), naive_now, strict_profile)
    assert 0 <= score <= 100


def test_coverage_warn_mode_vs_error_mode_and_skipped_sources() -> None:
    warn_profile = custom_profile(
        coverage=CoverageConfig(mode="warn", minimum_per_country={"DE": 2, "SE": 1})
    )
    error_profile = custom_profile(
        coverage=CoverageConfig(mode="error", minimum_per_country={"DE": 2, "SE": 1})
    )
    sources = [
        SourceAttempt(id="gh-de", country="DE", status="ok"),
        SourceAttempt(id="brave-de", country="DE", status="skipped", warning="BRAVE_API_KEY unset"),
        SourceAttempt(id="lever-se", country="SE", status="nothing_new"),
    ]

    assert validate_coverage(sources, warn_profile) == ["insufficient source coverage: DE 1/2"]
    with pytest.raises(ValueError, match="insufficient source coverage: DE 1/2"):
        validate_coverage(sources, error_profile)

    result = run_pipeline([verified_job()], sources, warn_profile, {"version": 2, "jobs": {}}, now=NOW)
    assert result.coverage_warnings == ("insufficient source coverage: DE 1/2",)
    assert result.artifact.coverage_warnings == ("insufficient source coverage: DE 1/2",)

    with pytest.raises(ValueError, match="insufficient source coverage: DE 1/2"):
        run_pipeline(
            [verified_job()],
            sources,
            warn_profile,
            {"version": 2, "jobs": {}},
            now=NOW,
            strict_coverage=True,
        )

    default_cov_profile = custom_profile(coverage=CoverageConfig(mode="warn"))
    assert validate_coverage([SourceAttempt(id="gh-de", country="DE", status="ok")], default_cov_profile) == [
        "insufficient source coverage: SE 0/1"
    ]


def test_pending_delivery_suppression_alias_merge_and_promotion(tmp_path: Path) -> None:
    profile = custom_profile()
    ledger = load_ledger(tmp_path / "jobs.json")
    sources = [
        SourceAttempt(id="gh-de", country="DE", status="ok"),
        SourceAttempt(id="lever-se", country="SE", status="ok"),
    ]

    job1 = verified_job(url="https://alpineweather.ai/jobs/1?utm_source=gh")
    res1 = run_pipeline(
        [job1],
        sources,
        profile,
        ledger,
        now=NOW,
        commit_ledger=True,
        selected_status="pending_delivery",
    )
    assert res1.artifact.selected_urls == ("https://alpineweather.ai/jobs/1",)
    record = ledger["jobs"]["https://alpineweather.ai/jobs/1"]
    assert record["status"] == "pending_delivery"
    assert record["reported_at"] is None
    original_hash = record["content_hash"]
    assert original_hash is not None

    # Editing description while pending_delivery is in flight MUST stay suppressed and keep pending hash.
    later = datetime(2026, 10, 16, 12, 0, tzinfo=timezone.utc)
    job1_updated = verified_job(
        url="https://alpineweather.ai/jobs/1",
        alternate_urls=("https://linkedin.com/jobs/view/999888",),
        description="Updated requirements: build JAX climate models with ERA5 and PyTorch.",
    )
    res2 = run_pipeline(
        [job1_updated],
        sources,
        profile,
        ledger,
        now=later,
        commit_ledger=True,
        selected_status="pending_delivery",
    )
    assert res2.selected == ()
    assert ledger["jobs"]["https://alpineweather.ai/jobs/1"]["status"] == "pending_delivery"
    assert ledger["jobs"]["https://alpineweather.ai/jobs/1"]["content_hash"] == original_hash
    assert ledger["jobs"]["https://alpineweather.ai/jobs/1"]["alternate_urls"] == [
        "https://linkedin.com/jobs/view/999888"
    ]

    # Promote transitions pending_delivery -> reported; idempotent on repeat calls.
    delivered_at = datetime(2026, 10, 16, 14, 0, tzinfo=timezone.utc)
    promoted = promote_pending_delivery(
        ledger,
        ["https://alpineweather.ai/jobs/1?utm_medium=email"],
        now=delivered_at,
    )
    assert promoted == ["https://alpineweather.ai/jobs/1"]
    assert ledger["jobs"]["https://alpineweather.ai/jobs/1"]["status"] == "reported"
    assert ledger["jobs"]["https://alpineweather.ai/jobs/1"]["reported_at"] == delivered_at.isoformat()
    assert promote_pending_delivery(ledger, ["https://alpineweather.ai/jobs/1"], now=later) == []

    # After promotion, updated description with new hash IS reconsidered.
    res3 = run_pipeline(
        [job1_updated],
        sources,
        profile,
        ledger,
        now=datetime(2026, 10, 17, 13, 0, tzinfo=timezone.utc),
        commit_ledger=True,
        selected_status="pending_delivery",
    )
    assert res3.artifact.selected_urls == ("https://alpineweather.ai/jobs/1",)
    assert ledger["jobs"]["https://alpineweather.ai/jobs/1"]["content_hash"] != original_hash


def test_alias_joining_reported_and_pending_delivery_preserves_pending_state() -> None:
    profile = custom_profile()
    sources = [SourceAttempt(id="gh-de", country="DE", status="ok")]
    reported_url = "https://linkedin.com/jobs/view/777111"
    pending_url = "https://alpineweather.ai/jobs/777"
    ledger = {
        "version": 2,
        "jobs": {
            reported_url: {
                "url": reported_url,
                "status": "reported",
                "content_hash": "old-reported-hash-000",
                "first_seen": "2026-10-01T00:00:00+00:00",
                "reported_at": "2026-10-05T00:00:00+00:00",
            },
            pending_url: {
                "url": pending_url,
                "status": "pending_delivery",
                "content_hash": "in-flight-pending-111",
                "first_seen": "2026-10-14T00:00:00+00:00",
                "reported_at": None,
            },
        },
    }
    joined = verified_job(
        url=pending_url,
        alternate_urls=(reported_url,),
        description="Completely changed JAX climate description while delivery is still pending.",
    )
    result = run_pipeline(
        [joined],
        sources,
        profile,
        ledger,
        now=NOW,
        commit_ledger=True,
        selected_status="pending_delivery",
    )
    assert result.selected == ()
    merged = ledger["jobs"][pending_url]
    assert merged["status"] == "pending_delivery"
    assert merged["content_hash"] == "in-flight-pending-111"
    assert merged["first_seen"] == "2026-10-01T00:00:00+00:00"
    assert merged["reported_at"] == "2026-10-05T00:00:00+00:00"
    assert merged["alternate_urls"] == [reported_url]


def test_save_ledger_uses_unique_atomic_temp_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "jobs.json"
    observed_sources: list[Path] = []
    real_replace = os.replace

    def tracking_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        observed_sources.append(Path(src))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", tracking_replace)
    ledger = {"version": 2, "jobs": {"https://example.com/1": {"url": "https://example.com/1", "status": "reported"}}}
    save_ledger(target, ledger)
    save_ledger(target, ledger)

    assert len(observed_sources) == 2
    assert observed_sources[0] != observed_sources[1]
    assert all(src.parent == target.resolve().parent for src in observed_sources)
    assert list(tmp_path.glob("*.tmp")) == []
    assert json.loads(target.read_text(encoding="utf-8")) == ledger


def test_selection_exact_coverage_with_saturated_caps_and_14_track_proof() -> None:
    # 7-candidate, 3-track case with max_per_country=1, max_per_employer=1 where
    # saturated resources must be part of memoization keys so all 3 tracks are found.
    profile_3 = custom_profile(
        tracks=(
            TrackConfig(id="t1", name="T1"),
            TrackConfig(id="t2", name="T2"),
            TrackConfig(id="t3", name="T3"),
        ),
        geography=GeographyConfig(primary_countries=("NO", "SE", "DK"), secondary_countries=()),
        limits=LimitsConfig(max_results=3, max_per_country=1, max_per_employer=1, minimum_score=50),
    )
    candidates_7 = [
        {"title": "1a", "company": "E1", "country": "NO", "url": "https://ex.com/1a", "lane": "t1", "score": 99},
        {"title": "1b", "company": "E2", "country": "SE", "url": "https://ex.com/1b", "lane": "t1", "score": 95},
        {"title": "1c", "company": "E3", "country": "DK", "url": "https://ex.com/1c", "lane": "t1", "score": 80},
        {"title": "2a", "company": "E1", "country": "NO", "url": "https://ex.com/2a", "lane": "t2", "score": 97},
        {"title": "2b", "company": "E2", "country": "NO", "url": "https://ex.com/2b", "lane": "t2", "score": 90},
        {"title": "3a", "company": "E1", "country": "SE", "url": "https://ex.com/3a", "lane": "t3", "score": 96},
        {"title": "3b", "company": "E2", "country": "SE", "url": "https://ex.com/3b", "lane": "t3", "score": 85},
    ]
    selected_3 = select_diverse(candidates_7, profile_3)
    assert len(selected_3) == 3
    assert {j["lane"] for j in selected_3} == {"t1", "t2", "t3"}

    # 14-track infeasible upper bound (13 tracks sharing 12 slots + 14th disjoint track)
    # must prove 14 impossible and return exact 13 tracks well under 1.0s.
    shared_countries = ("NO", "SE", "DK", "FI", "DE", "NL", "BE", "FR", "CH", "AT", "IE", "UK")
    tracks_14 = tuple(TrackConfig(id=f"t{i}", name=f"Track {i}") for i in range(14))
    profile_14 = custom_profile(
        tracks=tracks_14,
        geography=GeographyConfig(primary_countries=(*shared_countries, "ES"), secondary_countries=()),
        limits=LimitsConfig(max_results=14, max_per_country=1, max_per_employer=1, minimum_score=50),
    )
    candidates_14: list[dict] = []
    for t in range(13):
        for c_idx, country in enumerate(shared_countries):
            candidates_14.append(
                {
                    "title": f"T{t}-{country}",
                    "company": f"Emp-{t}-{c_idx}",
                    "country": country,
                    "url": f"https://ex.com/t{t}-{c_idx}",
                    "lane": f"t{t}",
                    "score": 90 - (c_idx % 5),
                }
            )
    candidates_14.append(
        {
            "title": "T13-ES",
            "company": "Emp-13",
            "country": "ES",
            "url": "https://ex.com/t13-es",
            "lane": "t13",
            "score": 85,
        }
    )

    start = time.monotonic()
    selected_14 = select_diverse(candidates_14, profile_14)
    elapsed = time.monotonic() - start
    assert elapsed < 1.0
    assert len(selected_14) == 13
    assert len({j["lane"] for j in selected_14}) == 13
    assert "t13" in {j["lane"] for j in selected_14}


def test_fit_digest_to_limit_two_removals_upgrade_and_rank_backfill() -> None:
    # Case 1: preserving both tracks requires dropping BOTH long cards (2 removals).
    profile_tight = custom_profile(
        tracks=(
            TrackConfig(id="a", name="A", icon="🅰️"),
            TrackConfig(id="b", name="B", icon="🅱️"),
        ),
        limits=LimitsConfig(max_digest_chars=500),
    )
    cards_two_removals = [
        {
            "title": "A Long " + ("X" * 80),
            "company": "Company " + ("Y" * 40),
            "location": "Munich " + ("Z" * 40),
            "country": "DE",
            "url": "https://a.co/1",
            "lane": "a",
            "seniority": "junior",
            "score": 99,
            "signals": ["SignalOne", "SignalTwo", "SignalThree"],
            "why": "L" * 180,
        },
        {
            "title": "B Long " + ("X" * 80),
            "company": "Company " + ("Y" * 40),
            "location": "Stockholm " + ("Z" * 40),
            "country": "SE",
            "url": "https://b.co/1",
            "lane": "b",
            "seniority": "junior",
            "score": 98,
            "signals": ["SignalOne", "SignalTwo", "SignalThree"],
            "why": "M" * 180,
        },
        {
            "title": "A",
            "company": "C",
            "location": "DE",
            "country": "DE",
            "url": "https://a.co/2",
            "lane": "a",
            "seniority": "junior",
            "score": 80,
            "signals": [],
            "why": "Fit.",
        },
        {
            "title": "B",
            "company": "C",
            "location": "SE",
            "country": "SE",
            "url": "https://b.co/2",
            "lane": "b",
            "seniority": "junior",
            "score": 79,
            "signals": [],
            "why": "Fit.",
        },
    ]
    kept, message = fit_digest_to_limit(cards_two_removals, [], NOW, profile_tight)
    assert len(message) <= 500
    assert {j["lane"] for j in kept} == {"a", "b"}
    assert {j["url"] for j in kept} == {"https://a.co/2", "https://b.co/2"}
    validate_digest(message, max_chars=500)

    # Case 2: Representative upgrade + rank-ordered backfill under a 620-char cap.
    # Highest-ranked per track (A1_medium + B1_huge) doesn't fit; shortest per track
    # (A2_short + B2_short) fits -> upgrades A2 -> A1_medium AND backfills A2_short in rank order!
    profile_upgrade = custom_profile(
        tracks=(
            TrackConfig(id="a", name="A", icon="🅰️"),
            TrackConfig(id="b", name="B", icon="🅱️"),
        ),
        limits=LimitsConfig(max_digest_chars=620),
    )
    cards_upgrade = [
        {
            "title": "A1 Medium",
            "company": "Alpha",
            "location": "DE",
            "country": "DE",
            "url": "https://a.co/1",
            "lane": "a",
            "seniority": "junior",
            "score": 99,
            "signals": ["JAX"],
            "why": "W" * 90,
        },
        {
            "title": "B1 Huge " + ("X" * 80),
            "company": "Beta " + ("Y" * 40),
            "location": "SE " + ("Z" * 50),
            "country": "SE",
            "url": "https://b.co/1",
            "lane": "b",
            "seniority": "junior",
            "score": 98,
            "signals": ["ROS2", "SLAM", "C++"],
            "why": "H" * 180,
        },
        {
            "title": "A2",
            "company": "C",
            "location": "DE",
            "country": "DE",
            "url": "https://a.co/2",
            "lane": "a",
            "seniority": "junior",
            "score": 85,
            "signals": [],
            "why": "Ok.",
        },
        {
            "title": "B2",
            "company": "C",
            "location": "SE",
            "country": "SE",
            "url": "https://b.co/2",
            "lane": "b",
            "seniority": "junior",
            "score": 80,
            "signals": [],
            "why": "Ok.",
        },
    ]
    kept2, msg2 = fit_digest_to_limit(cards_upgrade, [], NOW, profile_upgrade)
    assert len(msg2) <= 620
    assert [j["url"] for j in kept2] == ["https://a.co/1", "https://a.co/2", "https://b.co/2"]
    validate_digest(msg2, max_chars=620)


def test_legacy_migration_offsets_omitted_seconds_midnight_and_code_fences() -> None:
    def old_clean(val: object) -> str:
        return " ".join(str(val or "").split()).replace("*", "")

    def old_hash(job: dict) -> str:
        stable = {
            k: old_clean(job.get(k))
            for k in ("title", "company", "location", "description", "deadline", "requirements")
        }
        return hashlib.sha256(
            json.dumps(stable, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:20]

    profile = custom_profile()
    sources = [SourceAttempt(id="gh-de", country="DE", status="ok")]
    base_job = {
        "title": "Climate ML Graduate Engineer",
        "company": "Alpine Weather AI",
        "location": "Munich",
        "country": "DE",
        "url": "https://alpineweather.ai/jobs/migrate-offset-1",
        "description": "Use ```python jax.jit``` on ERA5 satellite data.",
        "requirements": "MSc",
        "seniority": "graduate",
        "posted_at": "2026-10-10T10:00:00Z",
        "open": True,
        "evidence_verified": True,
    }

    # Test legacy hashes with +02:00 offset and omitted seconds against incoming UTC Z spelling.
    for old_deadline in ("2026-11-01T02:00:00+02:00", "2026-11-01T00:00Z", "2026-11-01"):
        seeded_job = dict(base_job, deadline=old_deadline)
        ledger = {
            "version": 2,
            "jobs": {
                base_job["url"]: {
                    "url": base_job["url"],
                    "status": "reported",
                    "content_hash": old_hash(seeded_job),
                    "first_seen": NOW.isoformat(),
                    "reported_at": NOW.isoformat(),
                }
            },
        }
        # Round 1: arrives as 2026-11-01T00:00:00Z -> suppressed and migrated to new hash.
        incoming_utc = dict(base_job, deadline="2026-11-01T00:00:00Z")
        res1 = run_pipeline([incoming_utc], sources, profile, ledger, now=NOW, commit_ledger=True)
        assert res1.selected == ()

        # Round 2: arrives as date-only 2026-11-01 (still midnight UTC) -> remains suppressed!
        incoming_date_only = dict(base_job, deadline="2026-11-01")
        res2 = run_pipeline([incoming_date_only], sources, profile, ledger, now=NOW, commit_ledger=True)
        assert res2.selected == ()

        # Round 3: genuinely different deadline -> reconsidered!
        incoming_changed = dict(base_job, deadline="2026-11-02T00:00:00Z")
        res3 = run_pipeline([incoming_changed], sources, profile, ledger, now=NOW)
        assert res3.artifact.selected_urls == (base_job["url"],)


def test_legacy_wrapper_parity_code_fences_entry_level_and_internships_coordinator() -> None:
    legacy_mod = _load_legacy_wrapper()

    # 1. Code fences in description must NOT be stripped in legacy_mode to create "working student".
    fenced_senior = {
        "title": "Senior Engineer",
        "company": "Example Corp",
        "location": "Oslo",
        "country": "NO",
        "url": "https://example.no/jobs/senior-fence",
        "description": "Build systems working ```student``` tooling in Python.",
        "open": True,
    }
    assert legacy_mod.infer_seniority(fenced_senior) == "senior"
    assert legacy_mod.hard_gate(fenced_senior, NOW) == "senior_role"
    fenced_score, _ = legacy_mod.score_job(fenced_senior, NOW)
    assert fenced_score == 67  # 22 + 24 (ai_eng) + 8 (senior) + 3 (Python) + 4 (Oslo) + 6 (NO)

    # 2. Explicit "entry level" seniority scores 54 (below 55 cutoff) in legacy mode.
    entry_level_job = {
        "title": "Software Engineer",
        "company": "Example UK Org",
        "location": "London",
        "country": "UK",
        "url": "https://example.co.uk/jobs/entry-1",
        "description": "General engineering role.",
        "seniority": "entry level",
        "open": True,
    }
    score_entry, _ = legacy_mod.score_job(entry_level_job, NOW)
    assert score_entry == 54
    eligible_entry, _ = legacy_mod.prepare_candidates(
        {"candidates": [entry_level_job]},
        {"version": 2, "jobs": {}},
        NOW,
    )
    assert eligible_entry == []

    # 3. "ML Internships Coordinator" uses original substring check -> internship -> 64 (>= 55).
    coord_job = {
        "title": "ML Internships Coordinator",
        "company": "Example UK Org",
        "location": "London",
        "country": "UK",
        "url": "https://example.co.uk/jobs/coord-1",
        "description": "Coordinate early-career engineering programmes.",
        "open": True,
    }
    assert legacy_mod.infer_seniority(coord_job) == "internship"
    score_coord, _ = legacy_mod.score_job(coord_job, NOW)
    assert score_coord == 64
    eligible_coord, _ = legacy_mod.prepare_candidates(
        {"candidates": [coord_job]},
        {"version": 2, "jobs": {}},
        NOW,
    )
    assert len(eligible_coord) == 1

    # 4. Data Engineer with body "experimentation" & Quant Developer ending with "AI" parity.
    data_eng = {
        "title": "Data Engineer",
        "company": "Non-Priority Startup",
        "location": "Oslo",
        "country": "NO",
        "url": "https://startup.no/jobs/de-1",
        "description": "Build experimentation pipelines in Python.",
        "seniority": "graduate",
        "open": True,
    }
    assert legacy_mod.infer_lane(data_eng) == "ai_engineering"
    assert legacy_mod.hard_gate(data_eng, NOW) is None

    quant_boundary = {
        "title": "Quant Developer",
        "company": "Trading Firm",
        "location": "Amsterdam",
        "country": "NL",
        "url": "https://trading.nl/jobs/1",
        "description": "Build tools with AI",
    }
    assert legacy_mod.infer_lane(quant_boundary) == "ai_engineering"


def test_validate_digest_globe_prefixed_preambles_vs_track_names_and_card_text() -> None:
    # Globe-prefixed preamble lines before real summary MUST fail validation.
    with pytest.raises(ValueError, match="reasoning preamble"):
        validate_digest(
            "💼 JOB RADAR · 15 OCT\n"
            "🌍 Based on checked sources\n"
            "1 fresh matches · 🛰️ Forecasts 1\n\n"
            "🔗 https://example.com/1"
        )
    with pytest.raises(ValueError, match="reasoning preamble"):
        validate_digest(
            "💼 JOB RADAR · 15 OCT\n"
            "🌍 Coverage overview\n"
            "After checking, I found this opportunity\n"
            "1 fresh matches · 🛰️ Forecasts 1\n\n"
            "🔗 https://example.com/1"
        )
    with pytest.raises(ValueError, match="reasoning preamble"):
        validate_digest(
            "💼 No new job matches this week.\n"
            "🌍 Based on checked sources\n"
            "🌍 Checked: 🇩🇪 · 1 sources"
        )

    # Same phrases inside track name and card `why` text MUST pass cleanly.
    profile = custom_profile(
        tracks=(
            TrackConfig(
                id="sat_forecasts",
                name="Roles I found based on satellite data",
                icon="🛰️",
                title_keywords=("satellite", "climate"),
            ),
        )
    )
    result = run_pipeline(
        [verified_job(lane="sat_forecasts", why="Here is why: based on JAX and ERA5.")],
        [SourceAttempt(id="gh-de", country="DE", status="ok")],
        profile,
        {"version": 2, "jobs": {}},
        now=NOW,
    )
    assert "Roles I found based on satellite data" in result.artifact.message
    assert "Here is why: based on JAX and ERA5." in result.artifact.message
    validate_digest(result.artifact.message)


def test_artifact_validation_transactional_ledger_and_custom_flags_and_same_icon_tracks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = custom_profile(
        tracks=(
            TrackConfig(id="climate_ml", name="Climate ML", icon="🎯"),
            TrackConfig(id="robotics", name="Robotics", icon="🎯"),
        ),
        cross_bonuses=(
            CrossBonus(
                label="Climate∩JAX",
                group_a_terms=("climate",),
                group_b_terms=("jax",),
                points=10,
                flag_name="source",
            ),
            CrossBonus(
                label="QuantTag",
                group_a_terms=("climate",),
                group_b_terms=("era5",),
                points=5,
                flag_name="ml_quant",
            ),
        ),
    )
    sources = [SourceAttempt(id="gh-de", country="DE", status="ok")]
    candidate = verified_job(source="greenhouse:alpine", ml_quant=False)
    ledger_ok: dict = {"version": 2, "jobs": {}}
    res = run_pipeline([candidate], sources, profile, ledger_ok, now=NOW, commit_ledger=True)
    assert res.selected[0]["source"] == "greenhouse:alpine"
    assert res.selected[0]["ml_quant"] is False
    assert res.selected[0]["cross_bonus_flags"] == {"source": True, "ml_quant": True}
    assert res.artifact.selected_jobs[0].source == "greenhouse:alpine"
    assert res.artifact.selected_jobs[0].ml_quant is False
    assert "🎯 Climate ML 1" in res.artifact.message

    # Transactional guarantee: if artifact construction fails, ledger stays unchanged.
    import job_crawler.pipeline.runner as runner_mod

    monkeypatch.setattr(runner_mod, "_to_selected_job", lambda _j: (_ for _ in ()).throw(ValueError("boom")))
    ledger_fail: dict = {"version": 2, "jobs": {}}
    snapshot = copy.deepcopy(ledger_fail)
    with pytest.raises(ValueError, match="boom"):
        run_pipeline([candidate], sources, profile, ledger_fail, now=NOW, commit_ledger=True)
    assert ledger_fail == snapshot


def test_url_canonicalization_flags_and_empty_run() -> None:
    assert canonicalize_url("https://[malformed/jobs/1") == ""
    assert canonicalize_url("javascript:alert(1)") == ""
    assert country_flag("DE") == "🇩🇪"
    assert country_flag("GB") == "🇬🇧"
    assert country_flag("ZZ") == "🌍"

    legacy = legacy_default_profile()
    assert legacy.coverage.mode == "error"
    reused_ids_profile = custom_profile(
        tracks=(
            TrackConfig(id="ai_research", name="T1", title_keywords=("alpha",)),
            TrackConfig(id="ai_engineering", name="T2", title_keywords=("beta",)),
            TrackConfig(id="quant_ml", name="T3", title_keywords=("gamma",)),
            TrackConfig(id="data_science", name="T4", title_keywords=("delta",)),
        )
    )
    assert infer_lane({"title": "Gamma Role", "description": "No ML."}, reused_ids_profile) == "quant_ml"

    empty_res = run_pipeline(
        [],
        [SourceAttempt(id="gh", country="DE", status="nothing_new")],
        custom_profile(),
        {"version": 2, "jobs": {}},
        now=NOW,
    )
    assert empty_res.artifact.message.startswith("💼 No new job matches this week.")
    validate_digest(empty_res.artifact.message)


def test_hard_gate_uses_oslo_calendar_date_for_finn_date_only_deadline() -> None:
    profile = custom_profile(
        geography=GeographyConfig(primary_countries=("NO",), secondary_countries=())
    )
    finn_candidate = verified_job(
        url="https://finn.no/job/ad/479709555",
        source="finn",
        location="Oslo",
        country="NO",
        deadline="2026-12-05",
    )
    finn_dict = finn_candidate.model_dump()
    # 2026-12-05T22:30Z == 2026-12-05 23:30 Oslo -> still eligible on deadline day.
    assert (
        hard_gate(finn_dict, datetime(2026, 12, 5, 22, 30, tzinfo=timezone.utc), profile)
        is None
    )
    # 2026-12-05T23:30Z == 2026-12-06 00:30 Oslo -> expired after Oslo midnight.
    assert (
        hard_gate(finn_dict, datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc), profile)
        == "deadline_passed"
    )
    # Also verify via full run_pipeline using the VerifiedCandidate model directly.
    sources = [SourceAttempt(id="finn", country="NO", status="ok")]
    kept = run_pipeline(
        [finn_candidate],
        sources,
        profile,
        {"version": 2, "jobs": {}},
        now=datetime(2026, 12, 5, 22, 30, tzinfo=timezone.utc),
    )
    assert kept.artifact.selected_urls == ("https://finn.no/job/ad/479709555",)
    expired = run_pipeline(
        [finn_candidate],
        sources,
        profile,
        {"version": 2, "jobs": {}},
        now=datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc),
    )
    assert expired.artifact.selected_urls == ()


def test_jev_hard_gates_years_override_and_legacy_isolation() -> None:
    profile = custom_profile()  # hard_gates.max_years_required == 3

    # Jev explicitly verified experience does NOT exceed max_years -> suppresses
    # false positive from "10+ years in business" boilerplate.
    company_history_job = verified_job(
        description="Founded over 10+ years ago, we build climate ML models with JAX.",
        jev_exceeds_max_years=False,
    ).model_dump()
    assert hard_gate(company_history_job, NOW, profile) is None
    # Without Jev signal, regex still catches it as before.
    no_jev_job = dict(company_history_job, jev_exceeds_max_years=None)
    assert hard_gate(no_jev_job, NOW, profile) == "experience_3_plus"
    # Explicit Stage B numeric years_required=4 still rejects even if Jev said False.
    explicit_years_job = dict(company_history_job, years_required=4)
    assert hard_gate(explicit_years_job, NOW, profile) == "experience_3_plus"
    # Explicit Stage B numeric years_required=2 (< 3) overrides Jev True.
    stage_b_wins_job = verified_job(
        description="Climate ML engineering role with JAX.",
        years_required=2,
        jev_exceeds_max_years=True,
    ).model_dump()
    assert hard_gate(stage_b_wins_job, NOW, profile) is None
    # Negative years_required must NOT override Jev True.
    negative_years_job = verified_job(
        description="Climate ML engineering role with JAX.",
        years_required=-1,
        jev_exceeds_max_years=True,
    ).model_dump()
    assert hard_gate(negative_years_job, NOW, profile) == "experience_3_plus"

    # Jev True rejects even without matching regex phrase in text.
    jev_too_senior = verified_job(
        description="Must have extensive multi-decade industry background.",
        jev_exceeds_max_years=True,
    ).model_dump()
    assert hard_gate(jev_too_senior, NOW, profile) == "experience_3_plus"
    # legacy_mode ignores Jev flags completely and preserves positive-infinity rejection,
    # whereas Jev-aware mode treats non-finite years_required as invalid Stage B evidence.
    assert hard_gate(jev_too_senior, NOW, profile, legacy_mode=True) is None
    legacy_inf_job = dict(jev_too_senior, years_required="inf", jev_exceeds_max_years=False)
    assert hard_gate(legacy_inf_job, NOW, profile, legacy_mode=True) == "experience_3_plus"
    assert hard_gate(legacy_inf_job, NOW, profile, legacy_mode=False) is None

    # pure_frontend and nontechnical_pm gates activate cleanly.
    assert hard_gate(verified_job(pure_frontend=True).model_dump(), NOW, profile) == "pure_frontend"
    assert hard_gate(verified_job(nontechnical_pm=True).model_dump(), NOW, profile) == "nontechnical_pm"


def test_jev_bounded_semantic_scoring_and_malformed_input_safety() -> None:
    from job_crawler.models.profile import JevConfig

    profile = custom_profile(
        jev=JevConfig(scoring_bonus_max=10, scoring_penalty_max=8),
    )
    base_job = verified_job(
        description="General graduate role.",
        skills=(),
        company="Regular Co",
        location="Berlin",
        country="SE",
        posted_at=None,
    ).model_dump()
    base_score, base_signals = score_job(dict(base_job), NOW, profile)

    high_score, high_signals = score_job(dict(base_job, jev_fit_score=5.0), NOW, profile)
    assert high_score == min(100, base_score + 10)
    assert "semantic fit 5.0/5" in high_signals

    neutral_score, neutral_signals = score_job(dict(base_job, jev_fit_score=3.0), NOW, profile)
    assert neutral_score == base_score
    assert neutral_signals == base_signals

    low_score, low_signals = score_job(dict(base_job, jev_fit_score=1.0), NOW, profile)
    assert low_score == max(0, base_score - 8)
    assert not any(s.startswith("semantic fit") for s in low_signals)

    # Malformed / out-of-range / oversized / bool values are safely ignored.
    for bad in (float("nan"), float("inf"), 0.5, 5.5, True, 10**400, "4.5"):
        score_bad, _ = score_job(dict(base_job, jev_fit_score=bad), NOW, profile)
        assert score_bad == base_score

    # legacy_mode completely ignores jev_fit_score.
    legacy_base, _ = score_job(dict(base_job), NOW, profile, legacy_mode=True)
    legacy_with_jev, _ = score_job(dict(base_job, jev_fit_score=5.0), NOW, profile, legacy_mode=True)
    assert legacy_with_jev == legacy_base


def test_clean_text_preserves_fence_before_star_removal_order() -> None:
    from job_crawler.pipeline.normalize import clean_text, content_hash

    # Removing ``` before * leaves ``*` -> ``` intact (different from ``` which is stripped),
    # keeping pre-refactor content hashes stable.
    assert clean_text("``*`hello`") == "```hello`"
    assert clean_text("```hello`") == "hello`"
    assert content_hash({"title": "``*`Role`", "company": "Co", "location": "Oslo"}) != content_hash(
        {"title": "```Role`", "company": "Co", "location": "Oslo"}
    )

