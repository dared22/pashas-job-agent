"""Comprehensive unit tests for the configurable v1 deterministic pipeline."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from job_crawler.config.io import legacy_default_profile
from job_crawler.models import (
    CandidateProfile,
    CoverageConfig,
    CrossBonus,
    EmployerTarget,
    GeographyConfig,
    HardGatesConfig,
    JevConfig,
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
    promote_pending_delivery,
    run_pipeline,
    save_ledger,
    score_job,
    select_diverse,
    validate_coverage,
    validate_digest,
)
from job_crawler.pipeline import runner as runner_mod
from job_crawler.pipeline.normalize import clean_text, content_hash

NOW = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)


def _ledger(jobs: dict | None = None) -> dict:
    return {"version": 2, "jobs": {} if jobs is None else jobs}


def _src(source_id: str, country: str, status: str = "ok", **kw) -> SourceAttempt:
    return SourceAttempt(id=source_id, country=country, status=status, **kw)


def custom_profile(**overrides) -> CandidateProfile:
    defaults = dict(
        tracks=(
            TrackConfig(
                id="climate_ml",
                name="Climate ML",
                icon="🌍",
                base_points=28,
                description="Geospatial and weather forecasting ML",
                title_keywords=("climate", "earth observation", "weather ml"),
                body_keywords=("geospatial", "satellite", "climate model", "era5"),
            ),
            TrackConfig(
                id="robotics",
                name="Robotics & Autonomy",
                icon="🦾",
                base_points=26,
                description="Perception, planning, and control",
                title_keywords=("robotics", "autonomy"),
                body_keywords=("ros2", "slam", "kinematics", "motion planning"),
            ),
            TrackConfig(
                id="quantum_sw",
                name="Quantum Software",
                icon="⚛️",
                base_points=24,
                description="Selective quantum software roles at priority labs",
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
        ),
        hard_gates=HardGatesConfig(max_years_required=3, max_stale_days=30),
        priority_employers=(
            EmployerTarget(
                name="Nordic Quantum Lab", aliases=("Nordic Quantum", "NQL"), markets=("SE", "DE")
            ),
            EmployerTarget(name="Alpine Weather AI", aliases=("Alpine Weather",), markets=("DE",)),
        ),
        limits=LimitsConfig(
            max_results=10, max_per_country=3, max_per_employer=2, minimum_score=50
        ),
    )
    return CandidateProfile(**(defaults | overrides))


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
    return VerifiedCandidate(**(defaults | overrides))


def test_custom_tracks_end_to_end_matching_scoring_selection_and_rendering() -> None:
    profile = custom_profile()
    candidates = [
        verified_job(
            title="Weather ML Intern",
            company="Alpine Weather",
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
            lane="unknown_hallucinated_track",
        ),
        verified_job(
            title="Quantum Software Engineer",
            company="NQL",
            location="Berlin",
            url="https://nql.de/jobs/quantum-1",
            description="Implement fault-tolerant quantum circuit error correction.",
            lane=None,
        ),
        verified_job(
            title="Quantum Software Intern",
            company="Generic Consulting",
            location="Berlin",
            url="https://generic.example/jobs/quantum-2",
            description="Quantum circuit error correction.",
            seniority="internship",
            lane="quantum_sw",
        ),
    ]
    sources = [
        _src("greenhouse-alpine", "DE", fetched_count=5, new_count=2),
        _src("lever-robocorp", "SE", fetched_count=3, new_count=1),
    ]
    result = run_pipeline(
        candidates,
        sources,
        profile,
        _ledger(),
        now=NOW,
        commit_ledger=True,
        selected_status="pending_delivery",
    )

    assert isinstance(result, PipelineRunResult)
    assert result.coverage_warnings == () and len(result.selected) == 3
    assert {j["lane"] for j in result.selected} == {"climate_ml", "robotics", "quantum_sw"}
    rejected = [j for j in result.processed if j["status"] == "rejected"]
    assert (
        len(rejected) == 1 and rejected[0]["rejection_reason"] == "quantum_sw_employer_not_priority"
    )

    climate_job = next(j for j in result.selected if j["lane"] == "climate_ml")
    assert climate_job.get("cross_bonus_flags", {}).get("climate_jax") is True
    assert "Climate∩JAX" in climate_job["signals"]
    assert (
        "Error correction"
        in next(j for j in result.selected if j["lane"] == "quantum_sw")["signals"]
    )

    msg = result.artifact.message
    validate_digest(msg, max_chars=profile.limits.max_digest_chars)
    for token in (
        "🌍 Climate ML 1",
        "🦾 Robotics & Autonomy 1",
        "⚛️ Quantum Software 1",
        "🇩🇪",
        "🇸🇪",
        "Pay not disclosed · priority employer",
    ):
        assert token in msg
    assert len(result.artifact.digest_hash) == 64 and len(result.artifact.selected_jobs) == 3


def test_configurable_hard_gates_and_seniority_behavior() -> None:
    strict = custom_profile(hard_gates=HardGatesConfig(max_years_required=3, max_stale_days=14))
    relaxed = custom_profile(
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
    stale_job = verified_job(
        deadline=None, rolling=False, posted_at="2026-09-20T10:00:00Z"
    ).model_dump()
    senior_intl_job = verified_job(
        title="Senior Climate Engineer",
        seniority=None,
        description="Join our international team working on climate models.",
    ).model_dump()
    assert infer_seniority(senior_intl_job) == "senior"

    for spec, strict_exp, relaxed_exp in (
        ({"phd_required": True}, "phd_required", None),
        ({"security_clearance": True}, "security_clearance", None),
        ({"years_required": 4}, "experience_3_plus", None),
        ({"description": "Requires 4+ years of production Python."}, "experience_3_plus", None),
        (stale_job, "stale_undated", None),
        (senior_intl_job, "senior_role", None),
        ({"pure_frontend": True}, "pure_frontend", None),
        ({"nontechnical_pm": True}, "nontechnical_pm", None),
        ({"evidence_verified": False}, "unverified_evidence", "unverified_evidence"),
    ):
        job = spec if "url" in spec else verified_job(**spec).model_dump()
        assert hard_gate(job, NOW, strict) == strict_exp
        got = hard_gate(job, NOW, relaxed)
        assert got is None if relaxed_exp is None else got == relaxed_exp

    zero_years = custom_profile(hard_gates=HardGatesConfig(max_years_required=0))
    assert hard_gate(verified_job(years_required=0).model_dump(), NOW, zero_years) is None
    assert (
        hard_gate(verified_job(years_required=1).model_dump(), NOW, zero_years)
        == "experience_0_plus"
    )

    naive_now = datetime(2026, 10, 15, 12, 0)
    assert hard_gate(stale_job, naive_now, strict) == "stale_undated"
    assert 0 <= score_job(verified_job().model_dump(), naive_now, strict)[0] <= 100


def test_coverage_warn_mode_vs_error_mode_and_skipped_sources() -> None:
    warn_profile = custom_profile(
        coverage=CoverageConfig(mode="warn", minimum_per_country={"DE": 2, "SE": 1})
    )
    error_profile = custom_profile(
        coverage=CoverageConfig(mode="error", minimum_per_country={"DE": 2, "SE": 1})
    )
    sources = [
        _src("gh-de", "DE"),
        _src("brave-de", "DE", "skipped", warning="BRAVE_API_KEY unset"),
        _src("lever-se", "SE", "nothing_new"),
    ]
    msg = "insufficient source coverage: DE 1/2"
    assert validate_coverage(sources, warn_profile) == [msg]
    with pytest.raises(ValueError, match=msg):
        validate_coverage(sources, error_profile)

    result = run_pipeline([verified_job()], sources, warn_profile, _ledger(), now=NOW)
    assert result.coverage_warnings == (msg,) and result.artifact.coverage_warnings == (msg,)
    with pytest.raises(ValueError, match=msg):
        run_pipeline(
            [verified_job()], sources, warn_profile, _ledger(), now=NOW, strict_coverage=True
        )
    assert validate_coverage(
        [_src("gh-de", "DE")], custom_profile(coverage=CoverageConfig(mode="warn"))
    ) == ["insufficient source coverage: SE 0/1"]


def test_pending_delivery_suppression_alias_merge_and_promotion(tmp_path: Path) -> None:
    profile, ledger = custom_profile(), load_ledger(tmp_path / "jobs.json")
    sources, canonical = (
        [_src("gh-de", "DE"), _src("lever-se", "SE")],
        "https://alpineweather.ai/jobs/1",
    )

    res1 = run_pipeline(
        [verified_job(url=f"{canonical}?utm_source=gh")],
        sources,
        profile,
        ledger,
        now=NOW,
        commit_ledger=True,
        selected_status="pending_delivery",
    )
    assert res1.artifact.selected_urls == (canonical,)
    rec = ledger["jobs"][canonical]
    assert rec["status"] == "pending_delivery" and rec["reported_at"] is None
    original_hash = rec["content_hash"]
    assert original_hash is not None

    # Editing description while pending_delivery is in flight MUST stay suppressed and keep pending hash.
    later = datetime(2026, 10, 16, 12, 0, tzinfo=timezone.utc)
    job1_updated = verified_job(
        url=canonical,
        alternate_urls=("https://linkedin.com/jobs/view/999888",),
        description="Updated requirements: build JAX climate models with ERA5 and PyTorch.",
    )
    assert (
        run_pipeline(
            [job1_updated],
            sources,
            profile,
            ledger,
            now=later,
            commit_ledger=True,
            selected_status="pending_delivery",
        ).selected
        == ()
    )
    rec = ledger["jobs"][canonical]
    assert rec["status"] == "pending_delivery" and rec["content_hash"] == original_hash
    assert rec["alternate_urls"] == ["https://linkedin.com/jobs/view/999888"]

    # Promote transitions pending_delivery -> reported; idempotent on repeat calls.
    delivered_at = datetime(2026, 10, 16, 14, 0, tzinfo=timezone.utc)
    assert promote_pending_delivery(
        ledger, [f"{canonical}?utm_medium=email"], now=delivered_at
    ) == [canonical]
    rec = ledger["jobs"][canonical]
    assert rec["status"] == "reported" and rec["reported_at"] == delivered_at.isoformat()
    assert promote_pending_delivery(ledger, [canonical], now=later) == []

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
    assert (
        res3.artifact.selected_urls == (canonical,)
        and ledger["jobs"][canonical]["content_hash"] != original_hash
    )


def test_alias_joining_reported_and_pending_delivery_preserves_pending_state() -> None:
    reported_url, pending_url = (
        "https://linkedin.com/jobs/view/777111",
        "https://alpineweather.ai/jobs/777",
    )
    ledger = _ledger(
        {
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
        }
    )
    joined = verified_job(
        url=pending_url,
        alternate_urls=(reported_url,),
        description="Completely changed JAX climate description while delivery is still pending.",
    )
    res = run_pipeline(
        [joined],
        [_src("gh-de", "DE")],
        custom_profile(),
        ledger,
        now=NOW,
        commit_ledger=True,
        selected_status="pending_delivery",
    )
    assert res.selected == ()
    merged = ledger["jobs"][pending_url]
    assert (merged["status"], merged["content_hash"]) == (
        "pending_delivery",
        "in-flight-pending-111",
    )
    assert (merged["first_seen"], merged["reported_at"]) == (
        "2026-10-01T00:00:00+00:00",
        "2026-10-05T00:00:00+00:00",
    )
    assert merged["alternate_urls"] == [reported_url]


def test_save_ledger_uses_unique_atomic_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target, observed, real_replace = tmp_path / "jobs.json", [], os.replace
    monkeypatch.setattr(
        os, "replace", lambda src, dst: (observed.append(Path(src)), real_replace(src, dst))
    )

    ledger = _ledger(
        {"https://example.com/1": {"url": "https://example.com/1", "status": "reported"}}
    )
    save_ledger(target, ledger)
    save_ledger(target, ledger)
    assert len(observed) == 2 and observed[0] != observed[1]
    assert all(src.parent == target.resolve().parent for src in observed)
    assert (
        list(tmp_path.glob("*.tmp")) == []
        and json.loads(target.read_text(encoding="utf-8")) == ledger
    )


def test_selection_exact_coverage_with_saturated_caps_and_14_track_proof() -> None:
    def _cand(title: str, company: str, country: str, url: str, lane: str, score: int) -> dict:
        return {
            "title": title,
            "company": company,
            "country": country,
            "url": url,
            "lane": lane,
            "score": score,
        }

    # 7-candidate, 3-track case with saturated caps must still find all 3 tracks.
    profile_3 = custom_profile(
        tracks=tuple(TrackConfig(id=f"t{i}", name=f"T{i}") for i in (1, 2, 3)),
        geography=GeographyConfig(primary_countries=("NO", "SE", "DK"), secondary_countries=()),
        limits=LimitsConfig(max_results=3, max_per_country=1, max_per_employer=1, minimum_score=50),
    )
    candidates_7 = [
        _cand(t, e, c, f"https://ex.com/{t}", l, s)
        for t, e, c, l, s in (
            ("1a", "E1", "NO", "t1", 99),
            ("1b", "E2", "SE", "t1", 95),
            ("1c", "E3", "DK", "t1", 80),
            ("2a", "E1", "NO", "t2", 97),
            ("2b", "E2", "NO", "t2", 90),
            ("3a", "E1", "SE", "t3", 96),
            ("3b", "E2", "SE", "t3", 85),
        )
    ]
    selected_3 = select_diverse(candidates_7, profile_3)
    assert len(selected_3) == 3 and {j["lane"] for j in selected_3} == {"t1", "t2", "t3"}

    # 14-track infeasible upper bound (13 tracks sharing 12 slots + 14th disjoint track) proves 13 fast.
    shared = ("NO", "SE", "DK", "FI", "DE", "NL", "BE", "FR", "CH", "AT", "IE", "UK")
    profile_14 = custom_profile(
        tracks=tuple(TrackConfig(id=f"t{i}", name=f"Track {i}") for i in range(14)),
        geography=GeographyConfig(primary_countries=(*shared, "ES"), secondary_countries=()),
        limits=LimitsConfig(
            max_results=14, max_per_country=1, max_per_employer=1, minimum_score=50
        ),
    )
    candidates_14 = [
        _cand(f"T{t}-{c}", f"Emp-{t}-{i}", c, f"https://ex.com/t{t}-{i}", f"t{t}", 90 - (i % 5))
        for t in range(13)
        for i, c in enumerate(shared)
    ] + [_cand("T13-ES", "Emp-13", "ES", "https://ex.com/t13-es", "t13", 85)]
    start = time.monotonic()
    selected_14 = select_diverse(candidates_14, profile_14)
    lanes_14 = {j["lane"] for j in selected_14}
    assert (
        time.monotonic() - start < 1.0
        and len(selected_14) == 13
        and len(lanes_14) == 13
        and "t13" in lanes_14
    )


def test_fit_digest_to_limit_two_removals_upgrade_and_rank_backfill() -> None:
    def _card(
        title: str,
        company: str,
        location: str,
        country: str,
        url: str,
        lane: str,
        score: int,
        signals: list[str],
        why: str,
    ) -> dict:
        return {
            "title": title,
            "company": company,
            "location": location,
            "country": country,
            "url": url,
            "lane": lane,
            "seniority": "junior",
            "score": score,
            "signals": signals,
            "why": why,
        }

    tracks_ab = (TrackConfig(id="a", name="A", icon="🅰️"), TrackConfig(id="b", name="B", icon="🅱️"))
    # Case 1: preserving both tracks requires dropping BOTH long cards (2 removals).
    cards_two = [
        _card(
            "A Long " + "X" * 80,
            "Company " + "Y" * 40,
            "Munich " + "Z" * 40,
            "DE",
            "https://a.co/1",
            "a",
            99,
            ["SignalOne", "SignalTwo", "SignalThree"],
            "L" * 180,
        ),
        _card(
            "B Long " + "X" * 80,
            "Company " + "Y" * 40,
            "Stockholm " + "Z" * 40,
            "SE",
            "https://b.co/1",
            "b",
            98,
            ["SignalOne", "SignalTwo", "SignalThree"],
            "M" * 180,
        ),
        _card("A", "C", "DE", "DE", "https://a.co/2", "a", 80, [], "Fit."),
        _card("B", "C", "SE", "SE", "https://b.co/2", "b", 79, [], "Fit."),
    ]
    kept, message = fit_digest_to_limit(
        cards_two,
        [],
        NOW,
        custom_profile(tracks=tracks_ab, limits=LimitsConfig(max_digest_chars=500)),
    )
    assert (
        len(message) <= 500
        and {j["lane"] for j in kept} == {"a", "b"}
        and {j["url"] for j in kept} == {"https://a.co/2", "https://b.co/2"}
    )
    validate_digest(message, max_chars=500)

    # Case 2: representative upgrade + rank-ordered backfill under a 620-char cap.
    cards_upgrade = [
        _card("A1 Medium", "Alpha", "DE", "DE", "https://a.co/1", "a", 99, ["JAX"], "W" * 90),
        _card(
            "B1 Huge " + "X" * 80,
            "Beta " + "Y" * 40,
            "SE " + "Z" * 50,
            "SE",
            "https://b.co/1",
            "b",
            98,
            ["ROS2", "SLAM", "C++"],
            "H" * 180,
        ),
        _card("A2", "C", "DE", "DE", "https://a.co/2", "a", 85, [], "Ok."),
        _card("B2", "C", "SE", "SE", "https://b.co/2", "b", 80, [], "Ok."),
    ]
    kept2, msg2 = fit_digest_to_limit(
        cards_upgrade,
        [],
        NOW,
        custom_profile(tracks=tracks_ab, limits=LimitsConfig(max_digest_chars=620)),
    )
    assert len(msg2) <= 620 and [j["url"] for j in kept2] == [
        "https://a.co/1",
        "https://a.co/2",
        "https://b.co/2",
    ]
    validate_digest(msg2, max_chars=620)


@pytest.mark.parametrize(
    "old_deadline", ("2026-11-01T02:00:00+02:00", "2026-11-01T00:00Z", "2026-11-01")
)
def test_legacy_migration_offsets_omitted_seconds_midnight_and_code_fences(
    old_deadline: str,
) -> None:
    def old_hash(job: dict) -> str:
        fields = ("title", "company", "location", "description", "deadline", "requirements")
        stable = {k: " ".join(str(job.get(k) or "").split()).replace("*", "") for k in fields}
        return hashlib.sha256(
            json.dumps(stable, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:20]

    profile, sources = custom_profile(), [_src("gh-de", "DE")]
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
    ledger = _ledger(
        {
            base_job["url"]: {
                "url": base_job["url"],
                "status": "reported",
                "content_hash": old_hash(dict(base_job, deadline=old_deadline)),
                "first_seen": NOW.isoformat(),
                "reported_at": NOW.isoformat(),
            }
        }
    )
    assert (
        run_pipeline(
            [dict(base_job, deadline="2026-11-01T00:00:00Z")],
            sources,
            profile,
            ledger,
            now=NOW,
            commit_ledger=True,
        ).selected
        == ()
    )
    assert (
        run_pipeline(
            [dict(base_job, deadline="2026-11-01")],
            sources,
            profile,
            ledger,
            now=NOW,
            commit_ledger=True,
        ).selected
        == ()
    )
    assert run_pipeline(
        [dict(base_job, deadline="2026-11-02T00:00:00Z")], sources, profile, ledger, now=NOW
    ).artifact.selected_urls == (base_job["url"],)


@pytest.mark.parametrize(
    "bad_msg",
    [
        "💼 JOB RADAR · 15 OCT\n🌍 Based on checked sources\n1 fresh matches · 🛰️ Forecasts 1\n\n🔗 https://example.com/1",
        (
            "💼 JOB RADAR · 15 OCT\n🌍 Coverage overview\nAfter checking, I found this opportunity\n"
            "1 fresh matches · 🛰️ Forecasts 1\n\n🔗 https://example.com/1"
        ),
        "💼 No new job matches this week.\n🌍 Based on checked sources\n🌍 Checked: 🇩🇪 · 1 sources",
    ],
)
def test_validate_digest_rejects_globe_prefixed_preambles(bad_msg: str) -> None:
    with pytest.raises(ValueError, match="reasoning preamble"):
        validate_digest(bad_msg)


def test_validate_digest_allows_preamble_phrases_in_track_names_and_card_text() -> None:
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
    res = run_pipeline(
        [verified_job(lane="sat_forecasts", why="Here is why: based on JAX and ERA5.")],
        [_src("gh-de", "DE")],
        profile,
        _ledger(),
        now=NOW,
    )
    assert (
        "Roles I found based on satellite data" in res.artifact.message
        and "Here is why: based on JAX and ERA5." in res.artifact.message
    )
    validate_digest(res.artifact.message)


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
    sources, candidate = (
        [_src("gh-de", "DE")],
        verified_job(source="greenhouse:alpine", ml_quant=False),
    )
    res = run_pipeline([candidate], sources, profile, _ledger(), now=NOW, commit_ledger=True)
    assert res.selected[0]["source"] == "greenhouse:alpine" and res.selected[0]["ml_quant"] is False
    assert res.selected[0]["cross_bonus_flags"] == {"source": True, "ml_quant": True}
    assert (
        res.artifact.selected_jobs[0].source == "greenhouse:alpine"
        and res.artifact.selected_jobs[0].ml_quant is False
    )
    assert "🎯 Climate ML 1" in res.artifact.message

    monkeypatch.setattr(
        runner_mod, "_to_selected_job", lambda _j: (_ for _ in ()).throw(ValueError("boom"))
    )
    ledger_fail = _ledger()
    snapshot = copy.deepcopy(ledger_fail)
    with pytest.raises(ValueError, match="boom"):
        run_pipeline([candidate], sources, profile, ledger_fail, now=NOW, commit_ledger=True)
    assert ledger_fail == snapshot


def test_url_canonicalization_flags_and_empty_run() -> None:
    assert (
        canonicalize_url("https://[malformed/jobs/1") == ""
        and canonicalize_url("javascript:alert(1)") == ""
    )
    assert (country_flag("DE"), country_flag("GB"), country_flag("ZZ")) == ("🇩🇪", "🇬🇧", "🌍")
    assert legacy_default_profile().coverage.mode == "error"

    reused_ids = custom_profile(
        tracks=tuple(
            TrackConfig(id=tid, name=name, title_keywords=(kw,))
            for tid, name, kw in (
                ("ai_research", "T1", "alpha"),
                ("ai_engineering", "T2", "beta"),
                ("quant_ml", "T3", "gamma"),
                ("data_science", "T4", "delta"),
            )
        )
    )
    assert infer_lane({"title": "Gamma Role", "description": "No ML."}, reused_ids) == "quant_ml"
    empty_res = run_pipeline(
        [], [_src("gh", "DE", "nothing_new")], custom_profile(), _ledger(), now=NOW
    )
    assert empty_res.artifact.message.startswith("💼 No new job matches this week.")
    validate_digest(empty_res.artifact.message)


def test_hard_gate_uses_oslo_calendar_date_for_finn_date_only_deadline() -> None:
    profile = custom_profile(
        geography=GeographyConfig(primary_countries=("NO",), secondary_countries=())
    )
    finn = verified_job(
        url="https://finn.no/job/ad/479709555",
        source="finn",
        location="Oslo",
        country="NO",
        deadline="2026-12-05",
    )
    before = datetime(2026, 12, 5, 22, 30, tzinfo=timezone.utc)  # 23:30 Oslo -> eligible
    after = datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc)  # 00:30 Oslo next day -> expired
    assert hard_gate(finn.model_dump(), before, profile) is None
    assert hard_gate(finn.model_dump(), after, profile) == "deadline_passed"
    assert run_pipeline(
        [finn], [_src("finn", "NO")], profile, _ledger(), now=before
    ).artifact.selected_urls == ("https://finn.no/job/ad/479709555",)
    assert (
        run_pipeline(
            [finn], [_src("finn", "NO")], profile, _ledger(), now=after
        ).artifact.selected_urls
        == ()
    )


def test_jev_hard_gates_years_override_and_legacy_isolation() -> None:
    profile = custom_profile()  # hard_gates.max_years_required == 3
    company_history = verified_job(
        description="Founded over 10+ years ago, we build climate ML models with JAX.",
        jev_exceeds_max_years=False,
    ).model_dump()
    assert hard_gate(company_history, NOW, profile) is None
    assert (
        hard_gate(dict(company_history, jev_exceeds_max_years=None), NOW, profile)
        == "experience_3_plus"
    )
    assert hard_gate(dict(company_history, years_required=4), NOW, profile) == "experience_3_plus"

    base_clean = verified_job(
        description="Climate ML engineering role with JAX.", jev_exceeds_max_years=True
    ).model_dump()
    assert hard_gate(dict(base_clean, years_required=2), NOW, profile) is None
    assert hard_gate(dict(base_clean, years_required=-1), NOW, profile) == "experience_3_plus"

    jev_too_senior = verified_job(
        description="Must have extensive multi-decade industry background.",
        jev_exceeds_max_years=True,
    ).model_dump()
    assert (
        hard_gate(jev_too_senior, NOW, profile) == "experience_3_plus"
        and hard_gate(jev_too_senior, NOW, profile, legacy_mode=True) is None
    )

    legacy_inf = dict(jev_too_senior, years_required="inf", jev_exceeds_max_years=False)
    assert (
        hard_gate(legacy_inf, NOW, profile, legacy_mode=True) == "experience_3_plus"
        and hard_gate(legacy_inf, NOW, profile, legacy_mode=False) is None
    )
    assert hard_gate(verified_job(pure_frontend=True).model_dump(), NOW, profile) == "pure_frontend"
    assert (
        hard_gate(verified_job(nontechnical_pm=True).model_dump(), NOW, profile)
        == "nontechnical_pm"
    )


def test_jev_bounded_semantic_scoring_and_malformed_input_safety() -> None:
    profile = custom_profile(jev=JevConfig(scoring_bonus_max=10, scoring_penalty_max=8))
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
    assert high_score == min(100, base_score + 10) and "semantic fit 5.0/5" in high_signals
    assert score_job(dict(base_job, jev_fit_score=3.0), NOW, profile) == (base_score, base_signals)
    low_score, low_signals = score_job(dict(base_job, jev_fit_score=1.0), NOW, profile)
    assert low_score == max(0, base_score - 8) and not any(
        s.startswith("semantic fit") for s in low_signals
    )

    for bad in (float("nan"), float("inf"), 0.5, 5.5, True, 10**400, "4.5"):
        assert score_job(dict(base_job, jev_fit_score=bad), NOW, profile)[0] == base_score
    legacy_base, _ = score_job(dict(base_job), NOW, profile, legacy_mode=True)
    assert (
        score_job(dict(base_job, jev_fit_score=5.0), NOW, profile, legacy_mode=True)[0]
        == legacy_base
    )


def test_clean_text_preserves_fence_before_star_removal_order() -> None:
    assert clean_text("``*`hello`") == "```hello`" and clean_text("```hello`") == "hello`"
    assert content_hash(
        {"title": "``*`Role`", "company": "Co", "location": "Oslo"}
    ) != content_hash({"title": "```Role`", "company": "Co", "location": "Oslo"})
