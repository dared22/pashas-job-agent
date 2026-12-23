"""Unit tests for PostingSnapshot cache, ATS detection, ghost telemetry, ApplicationStore, and runner hook."""

from __future__ import annotations

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from job_crawler.config.io import legacy_default_profile
from job_crawler.models import ApplicationRecord, PostingSnapshot, StatusTransition
from job_crawler.models import LedgerRecord, VerifiedCandidate
from job_crawler.models import CoverageConfig
from job_crawler.models import SourceAttempt
from job_crawler.pipeline.postings import (
    detect_ats_platform,
    job_id_for_url,
    list_posting_snapshots,
    load_posting_by_url,
    load_posting_snapshot,
    reconcile_or_backfill_snapshot,
    save_posting_snapshot,
    snapshot_from_candidate,
)
from job_crawler.pipeline.runner import run_pipeline
from job_crawler.tracker import (
    STORE_VERSION,
    ApplicationStore,
    ApplicationStoreError,
    detect_ghost_signals,
)

NOW = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)


def _sample_candidate(**overrides) -> VerifiedCandidate:
    defaults = dict(
        title="Junior ML Research Engineer",
        company="Nordic AI Lab",
        location="Oslo",
        country="NO",
        url="https://boards.greenhouse.io/nordicai/jobs/4242?utm_source=linkedin&gh_jid=4242",
        alternate_urls=("https://www.finn.no/job/fulltime/ad.html?finnkode=987654",),
        source="greenhouse",
        description="Build PyTorch forecasting models.\n\nWork on time-series neural architectures.",
        requirements="- MSc in CS or Applied Math\n- Strong Python and PyTorch",
        skills=("PyTorch", "Python", "Time Series", "Python"),
        lane="ai_research",
        seniority="junior",
        score=82,
        posted_at="2026-10-10T09:00:00Z",
        deadline="2026-11-01",
        rolling=False,
        work_authorization="EU/EEA",
        language_requirement="English",
        compensation="750k-850k NOK",
        compensation_basis="employer_disclosed",
        why="Strong PyTorch and time-series research fit.",
        open=True,
        evidence_verified=True,
    )
    return VerifiedCandidate(**(defaults | overrides))


# ---------------------------------------------------------------------------
# 1. Models & Validation
# ---------------------------------------------------------------------------


def test_models_are_frozen_and_validate_fields() -> None:
    snap = snapshot_from_candidate(_sample_candidate(), now=NOW)
    with pytest.raises(ValidationError):
        snap.title = "Mutated"  # type: ignore[misc]

    tr = StatusTransition(from_status=None, to_status="queued", at=NOW.isoformat(), note="init")
    with pytest.raises(ValidationError):
        tr.note = "changed"  # type: ignore[misc]

    rec = ApplicationRecord(
        job_id=snap.job_id,
        url=snap.url,
        title=snap.title,
        company=snap.company,
        country="GB",
        created_at=NOW.isoformat(),
        updated_at=NOW.isoformat(),
        history=(tr,),
    )
    assert rec.country == "UK"
    with pytest.raises(ValidationError):
        rec.status = "submitted"  # type: ignore[misc]

    # Reject path-traversal job_id and non-finite / bool numeric fields
    with pytest.raises(ValidationError):
        PostingSnapshot(
            job_id="../escape", url="https://example.com/1", title="Eng", saved_at=NOW.isoformat()
        )
    with pytest.raises(ValidationError):
        PostingSnapshot(
            job_id="abc123",
            url="https://example.com/1",
            title="Eng",
            score=True,
            saved_at=NOW.isoformat(),
        )
    with pytest.raises(ValidationError):
        ApplicationRecord(
            job_id="abc123",
            url="https://example.com/1",
            title="Eng",
            ats_score_after=math.nan,
            created_at=NOW.isoformat(),
            updated_at=NOW.isoformat(),
        )
    with pytest.raises(ValidationError):
        ApplicationRecord(
            job_id="abc123",
            url="https://example.com/1",
            title="Eng",
            critic_score=True,  # type: ignore[arg-type]
            created_at=NOW.isoformat(),
            updated_at=NOW.isoformat(),
        )


# ---------------------------------------------------------------------------
# 2. Deterministic job_id & Strict ATS Detection
# ---------------------------------------------------------------------------


def test_job_id_for_url_is_deterministic_across_canonical_variants() -> None:
    id1 = job_id_for_url("http://www.example.com/jobs/123/?utm_source=x&ref=abc")
    id2 = job_id_for_url("https://example.com/jobs/123")
    assert id1 == id2
    assert len(id1) == 16
    assert all(ch in "0123456789abcdef" for ch in id1)

    finn1 = job_id_for_url("https://www.finn.no/job/fulltime/ad.html?finnkode=555111")
    finn2 = job_id_for_url("https://finn.no/job/ad/555111?utm_medium=social")
    assert finn1 == finn2

    with pytest.raises(ValueError):
        job_id_for_url("not-a-url")
    with pytest.raises(ValueError):
        job_id_for_url("ftp://example.com/jobs/1")


@pytest.mark.parametrize(
    ("url", "apply_url", "expected"),
    [
        ("https://boards.greenhouse.io/acme/jobs/1", None, "greenhouse"),
        ("https://job-boards.greenhouse.io/acme/jobs/1", None, "greenhouse"),
        ("https://job-boards.eu.greenhouse.io/acme/jobs/1", None, "greenhouse"),
        ("https://jobs.lever.co/acme/uuid-1", None, "lever"),
        ("https://jobs.eu.lever.co/acme/uuid-1", None, "lever"),
        ("https://jobs.ashbyhq.com/acme/uuid-2", None, "ashby"),
        ("https://acme.wd3.myworkdayjobs.com/en-US/Careers/job/Oslo/ML_R1", None, "workday"),
        ("https://wd5.myworkdaysite.com/recruiting/acme/jobs", None, "workday"),
        ("https://www.finn.no/job/ad/123456", None, "finn"),
        ("https://finn.no/job/ad/123456", None, "finn"),
        ("https://www.bindeleddet.no/jobs/789", None, "bindeleddet"),
        ("https://careers.acme.ai/roles/ml-engineer", None, "custom"),
        # Prefer apply_url when it points to a recognized ATS
        (
            "https://www.finn.no/job/ad/123456",
            "https://boards.greenhouse.io/acme/jobs/1",
            "greenhouse",
        ),
        # Fall back to primary url when apply_url is custom
        ("https://www.finn.no/job/ad/123456", "https://careers.acme.ai/apply/1", "finn"),
        # Strict hostname matching — reject lookalikes, path substrings, and non-HTTP schemes
        ("https://evil.com/boards.greenhouse.io/acme/jobs/1", None, "custom"),
        ("https://boards.greenhouse.io.evil.com/acme/jobs/1", None, "custom"),
        ("https://notfinn.no/job/ad/123456", None, "custom"),
        ("https://finn.no.attacker.org/job/ad/123456", None, "custom"),
        ("https://notmyworkdayjobs.com/job/1", None, "custom"),
        ("https://evil-bindeleddet.no/jobs/1", None, "custom"),
        ("https://company.com/?next=https://jobs.lever.co/acme/1", None, "custom"),
        ("javascript://boards.greenhouse.io/%0aalert(1)", None, "custom"),
    ],
)
def test_detect_ats_platform(url: str, apply_url: str | None, expected: str) -> None:
    assert detect_ats_platform(url, apply_url) == expected


# ---------------------------------------------------------------------------
# 3. PostingSnapshot Cache Persistence
# ---------------------------------------------------------------------------


def test_snapshot_roundtrip_and_lookup(tmp_path: Path) -> None:
    postings_dir = tmp_path / "postings"
    cand = _sample_candidate()
    snap = snapshot_from_candidate(cand, now=NOW)

    assert snap.ats_platform == "greenhouse"
    assert snap.skills == ("PyTorch", "Python", "Time Series")
    assert snap.alternate_urls == ("https://finn.no/job/ad/987654",)
    assert "\n\n" in snap.description  # preserves paragraph formatting
    assert snap.saved_at == NOW.isoformat()

    saved_path = save_posting_snapshot(snap, postings_dir)
    assert saved_path == postings_dir / f"{snap.job_id}.json"
    assert saved_path.is_file()

    loaded = load_posting_snapshot(snap.job_id, postings_dir)
    assert loaded == snap

    # Look up by primary URL variant and by alternate URL
    assert (
        load_posting_by_url(
            "http://boards.greenhouse.io/nordicai/jobs/4242?gh_jid=4242&utm_campaign=test",
            postings_dir,
        )
        == snap
    )
    assert load_posting_by_url("https://finn.no/job/ad/987654", postings_dir) == snap
    assert load_posting_by_url("https://example.com/unknown", postings_dir) is None
    assert load_posting_by_url("not-a-url", postings_dir) is None

    # Path traversal job_id returns None safely
    assert load_posting_snapshot("../escape", postings_dir) is None

    # Direct PostingSnapshot construction with apply_url and no alternate_urls retains apply_url on first save
    direct_dir = tmp_path / "direct_postings"
    direct_url = "https://linkedin.com/jobs/view/313131"
    direct_apply = "https://jobs.lever.co/nordicai/direct-1"
    direct_snap = PostingSnapshot(
        job_id=job_id_for_url(direct_url),
        url=direct_url,
        apply_url=direct_apply,
        title="Direct Model Role",
        saved_at=NOW.isoformat(),
    )
    assert direct_snap.apply_url_explicit is True
    save_posting_snapshot(direct_snap, direct_dir)
    reloaded_direct = load_posting_snapshot(direct_snap.job_id, direct_dir)
    assert reloaded_direct is not None
    assert reloaded_direct.apply_url == direct_apply
    assert reloaded_direct.apply_url_explicit is True
    assert reloaded_direct.ats_platform == "lever"


def test_list_posting_snapshots_orders_newest_first_and_skips_corrupt(tmp_path: Path) -> None:
    postings_dir = tmp_path / "postings"
    assert list_posting_snapshots(postings_dir) == []

    snap_old = snapshot_from_candidate(
        _sample_candidate(url="https://jobs.lever.co/acme/1", alternate_urls=(), title="Role Old"),
        now=NOW - timedelta(hours=2),
    )
    snap_new = snapshot_from_candidate(
        _sample_candidate(
            url="https://jobs.ashbyhq.com/acme/2", alternate_urls=(), title="Role New"
        ),
        now=NOW,
    )
    save_posting_snapshot(snap_old, postings_dir)
    save_posting_snapshot(snap_new, postings_dir)
    (postings_dir / "corrupt.json").write_text("{not valid json", encoding="utf-8")
    (postings_dir / "bad_utf8.json").write_bytes(b"\xff\xfe\x00\x80")
    (postings_dir / "notes.txt").write_text("ignored", encoding="utf-8")

    listed = list_posting_snapshots(postings_dir)
    assert [s.job_id for s in listed] == [snap_new.job_id, snap_old.job_id]
    assert load_posting_by_url("https://jobs.ashbyhq.com/acme/2", postings_dir) == snap_new


def test_snapshot_resolves_apply_url_and_ats_from_alternate_urls(tmp_path: Path) -> None:
    # LinkedIn staging shape: primary LinkedIn URL + routed Greenhouse application URL in alternate_urls
    routed_gh = "https://boards.greenhouse.io/nordicai/jobs/777?ref=board#apply-form"
    linkedin_cand = _sample_candidate(
        url="https://www.linkedin.com/jobs/view/ml-engineer-123456789?trk=feed",
        alternate_urls=(routed_gh,),
        source="linkedin_no",
    )
    snap_li = snapshot_from_candidate(linkedin_cand, now=NOW)
    assert snap_li.url == "https://linkedin.com/jobs/view/123456789"
    assert snap_li.apply_url == routed_gh
    assert snap_li.ats_platform == "greenhouse"

    # Routed inferred apply_url survives save, reload, AND a later save with only the bare canonical alternate
    postings_dir = tmp_path / "routed_cache"
    save_posting_snapshot(snap_li, postings_dir)
    reloaded_li = load_posting_snapshot(snap_li.job_id, postings_dir)
    assert reloaded_li is not None
    assert reloaded_li.apply_url == routed_gh
    assert reloaded_li.ats_platform == "greenhouse"

    bare_refresh = snapshot_from_candidate(
        _sample_candidate(
            url="https://www.linkedin.com/jobs/view/ml-engineer-123456789",
            alternate_urls=("https://boards.greenhouse.io/nordicai/jobs/777",),
            source="linkedin_no",
        ),
        now=NOW + timedelta(hours=1),
    )
    save_posting_snapshot(bare_refresh, postings_dir)
    after_bare = load_posting_snapshot(snap_li.job_id, postings_dir)
    assert after_bare is not None
    assert after_bare.apply_url == routed_gh

    # Explicit apply_url preserves fragments, ports, and routing query parameters verbatim
    routed_apply = "http://careers.nordicai.no:8080/apply?ref=grad#step-1"
    snap_routed = snapshot_from_candidate(
        {
            **_sample_candidate(
                url="https://careers.nordicai.no/jobs/1", alternate_urls=()
            ).model_dump(),
            "apply_url": routed_apply,
        },
        now=NOW,
    )
    assert snap_routed.apply_url == routed_apply
    assert snap_routed.apply_url_explicit is True
    save_posting_snapshot(snap_routed, postings_dir)
    assert load_posting_snapshot(snap_routed.job_id, postings_dir).apply_url == routed_apply  # type: ignore[union-attr]

    # Lever shape: posting URL + separate /apply URL in alternate_urls
    lever_cand = _sample_candidate(
        url="https://jobs.lever.co/nordicai/abc-123",
        alternate_urls=("https://jobs.lever.co/nordicai/abc-123/apply",),
        source="lever",
    )
    snap_lever = snapshot_from_candidate(lever_cand, now=NOW)
    assert snap_lever.apply_url == "https://jobs.lever.co/nordicai/abc-123/apply"
    assert snap_lever.ats_platform == "lever"

    # LinkedIn with custom company apply URL preserves apply_url
    linkedin_custom = _sample_candidate(
        url="https://linkedin.com/jobs/view/555666",
        alternate_urls=("https://careers.nordicai.no/roles/ml-1",),
        source="linkedin_no",
    )
    snap_custom = snapshot_from_candidate(linkedin_custom, now=NOW)
    assert snap_custom.apply_url == "https://careers.nordicai.no/roles/ml-1"
    assert snap_custom.ats_platform == "custom"


def test_two_run_alias_promotion_reuses_job_id_and_updates_both_urls(tmp_path: Path) -> None:
    profile = legacy_default_profile().model_copy(update={"coverage": CoverageConfig(mode="warn")})
    sources = [
        SourceAttempt(id="linkedin_no", country="NO", status="ok", fetched_count=1, new_count=1)
    ]
    postings_dir = tmp_path / "postings"
    store = ApplicationStore(tmp_path / "applications.json")
    ledger: dict = {"version": 2, "jobs": {}}

    linkedin_url = "https://linkedin.com/jobs/view/444555"
    greenhouse_url = "https://boards.greenhouse.io/sintef/jobs/888"

    # Run 1: LinkedIn-only posting cached and tracked
    run1_cand = _sample_candidate(
        url=linkedin_url,
        alternate_urls=(),
        company="SINTEF",
        description="PyTorch time series forecasting research engineering initial description.",
        posted_at="2026-10-12T10:00:00Z",
        deadline="2026-11-20",
    )
    run_pipeline(
        [run1_cand],
        sources,
        profile,
        ledger,
        now=NOW,
        commit_ledger=True,
        selected_status="reported",
        postings_dir=postings_dir,
    )
    snap1 = load_posting_by_url(linkedin_url, postings_dir)
    assert snap1 is not None
    rec1 = store.upsert_from_snapshot(snap1, now=NOW)

    # Run 2: Employer board URL arrives with LinkedIn as alternate -> coalesce switches primary URL
    t2 = NOW + timedelta(days=1)
    run2_cand = _sample_candidate(
        url=greenhouse_url,
        alternate_urls=(linkedin_url,),
        company="SINTEF",
        description="PyTorch time series forecasting research engineering UPDATED FULL JD.",
        posted_at="2026-10-12T10:00:00Z",
        deadline="2026-11-25",
    )
    run_pipeline(
        [run2_cand],
        sources,
        profile,
        ledger,
        now=t2,
        commit_ledger=True,
        selected_status="reported",
        postings_dir=postings_dir,
    )

    assert len(list_posting_snapshots(postings_dir)) == 1
    by_linkedin = load_posting_by_url(linkedin_url, postings_dir)
    by_greenhouse = load_posting_by_url(greenhouse_url, postings_dir)
    assert by_linkedin is not None and by_greenhouse is not None
    assert by_linkedin == by_greenhouse
    assert by_greenhouse.job_id == snap1.job_id
    assert by_greenhouse.url == greenhouse_url
    assert by_greenhouse.ats_platform == "greenhouse"
    assert "UPDATED FULL JD" in by_greenhouse.description

    # Upserting refreshed snapshot updates existing ApplicationRecord in place (no duplicate!)
    rec2 = store.upsert_from_snapshot(by_greenhouse, now=t2)
    assert rec2.job_id == rec1.job_id
    assert rec2.url == greenhouse_url
    assert rec2.ats_platform == "greenhouse"
    assert len(store.list_records()) == 1
    assert store.get_by_url(linkedin_url) == rec2
    assert store.get_by_url(greenhouse_url) == rec2


def test_linkedin_only_refresh_preserves_cached_greenhouse_apply_target(tmp_path: Path) -> None:
    postings_dir = tmp_path / "postings"
    store = ApplicationStore(tmp_path / "applications.json")
    linkedin_url = "https://linkedin.com/jobs/view/777888"
    greenhouse_url = "https://boards.greenhouse.io/nordicai/jobs/909"

    # Initial save has LinkedIn primary + Greenhouse application URL
    initial = snapshot_from_candidate(
        _sample_candidate(url=linkedin_url, alternate_urls=(greenhouse_url,)),
        now=NOW,
    )
    save_posting_snapshot(initial, postings_dir)
    first_loaded = load_posting_by_url(linkedin_url, postings_dir)
    assert first_loaded is not None
    assert first_loaded.apply_url == greenhouse_url
    assert first_loaded.ats_platform == "greenhouse"
    store.upsert_from_snapshot(first_loaded, now=NOW)

    # Later refresh supplies only LinkedIn URL without alternate_urls / apply_url
    t2 = NOW + timedelta(hours=6)
    refresh = snapshot_from_candidate(
        _sample_candidate(
            url=linkedin_url, alternate_urls=(), description="Refreshed LinkedIn summary."
        ),
        now=t2,
    )
    save_posting_snapshot(refresh, postings_dir)

    by_gh = load_posting_by_url(greenhouse_url, postings_dir)
    by_li = load_posting_by_url(linkedin_url, postings_dir)
    assert by_gh is not None and by_gh == by_li
    assert by_gh.apply_url == greenhouse_url
    assert by_gh.ats_platform == "greenhouse"
    assert greenhouse_url in by_gh.alternate_urls

    updated_rec = store.upsert_from_snapshot(by_gh, now=t2)
    assert updated_rec.ats_platform == "greenhouse"

    # Refresh with only a weaker aggregator alternate (FINN) still keeps Greenhouse target
    finn_url = "https://finn.no/job/ad/909090"
    t3 = NOW + timedelta(hours=12)
    weaker_refresh = snapshot_from_candidate(
        _sample_candidate(url=linkedin_url, alternate_urls=(finn_url,)),
        now=t3,
    )
    assert weaker_refresh.apply_url == finn_url  # inferred from incoming alternates alone
    save_posting_snapshot(weaker_refresh, postings_dir)

    after_weaker = load_posting_by_url(linkedin_url, postings_dir)
    assert after_weaker is not None
    assert after_weaker.apply_url == greenhouse_url
    assert after_weaker.ats_platform == "greenhouse"
    assert {greenhouse_url, finn_url}.issubset(set(after_weaker.alternate_urls))
    assert store.upsert_from_snapshot(after_weaker, now=t3).ats_platform == "greenhouse"

    # Explicit replacement apply_url IS honored even when it also appears in incoming alternate_urls
    lever_url = "https://jobs.lever.co/nordicai/new-uuid"
    t4 = NOW + timedelta(hours=18)
    explicit_refresh = snapshot_from_candidate(
        {
            **_sample_candidate(url=linkedin_url, alternate_urls=(lever_url,)).model_dump(),
            "apply_url": lever_url,
        },
        now=t4,
    )
    save_posting_snapshot(explicit_refresh, postings_dir)
    after_explicit = load_posting_by_url(linkedin_url, postings_dir)
    assert after_explicit is not None
    assert after_explicit.apply_url == lever_url
    assert after_explicit.ats_platform == "lever"

    # Explicit migration from dedicated ATS (Lever) to custom employer form overrides store ATS platform
    custom_form = "https://careers.nordicai.no/apply/custom-form"
    t5 = NOW + timedelta(hours=24)
    custom_explicit = snapshot_from_candidate(
        {
            **_sample_candidate(url=linkedin_url, alternate_urls=()).model_dump(),
            "apply_url": custom_form,
        },
        now=t5,
    )
    save_posting_snapshot(custom_explicit, postings_dir)
    after_custom = load_posting_by_url(linkedin_url, postings_dir)
    assert (
        after_custom is not None
        and after_custom.ats_platform == "custom"
        and after_custom.apply_url_explicit is True
    )
    assert store.upsert_from_snapshot(after_custom, now=t5).ats_platform == "custom"

    # Moving between two direct ATS boards (old Greenhouse sorts before new Lever) picks the fresher Lever target
    p_move = tmp_path / "postings_ats_move"
    li_move = "https://linkedin.com/jobs/view/777999"
    gh_old = "https://boards.greenhouse.io/nordicai/jobs/100"
    lever_new = "https://jobs.lever.co/nordicai/200"
    save_posting_snapshot(
        snapshot_from_candidate(_sample_candidate(url=li_move, alternate_urls=(gh_old,)), now=NOW),
        p_move,
    )
    save_posting_snapshot(
        snapshot_from_candidate(
            _sample_candidate(url=li_move, alternate_urls=(lever_new,)),
            now=NOW + timedelta(hours=2),
        ),
        p_move,
    )
    moved = load_posting_by_url(li_move, p_move)
    assert moved is not None
    assert moved.apply_url == lever_new
    assert moved.ats_platform == "lever"

    # Delayed reconciliation with an older explicit target must NOT overwrite a newer known target
    older_explicit_reconcile = snapshot_from_candidate(
        {**_sample_candidate(url=li_move, alternate_urls=()).model_dump(), "apply_url": gh_old},
        now=NOW + timedelta(hours=1),
    )
    reconciled_delayed = reconcile_or_backfill_snapshot(older_explicit_reconcile, p_move)
    assert reconciled_delayed is not None
    assert reconciled_delayed.apply_url == lever_new
    assert reconciled_delayed.ats_platform == "lever"

    # LinkedIn-only targetless normal refresh after Greenhouse -> Lever move preserves Lever (never resurrects GH)
    # and does NOT advance target observation timestamp
    save_posting_snapshot(
        snapshot_from_candidate(
            _sample_candidate(url=li_move, alternate_urls=(), description="Targetless refresh"),
            now=NOW + timedelta(hours=4),
        ),
        p_move,
    )
    after_targetless = load_posting_by_url(li_move, p_move)
    assert after_targetless is not None
    assert after_targetless.apply_url == lever_new
    assert after_targetless.ats_platform == "lever"

    # Reconfirming Lever at T5 via reconciliation advances target timestamp; a delayed T3 normal save with GH cannot overwrite it
    reconcile_or_backfill_snapshot(
        snapshot_from_candidate(
            _sample_candidate(url=li_move, alternate_urls=(lever_new,)),
            now=NOW + timedelta(hours=5),
        ),
        p_move,
    )
    save_posting_snapshot(
        snapshot_from_candidate(
            {**_sample_candidate(url=li_move, alternate_urls=()).model_dump(), "apply_url": gh_old},
            now=NOW + timedelta(hours=3),
        ),
        p_move,
    )
    after_delayed_normal = load_posting_by_url(li_move, p_move)
    assert after_delayed_normal is not None
    assert after_delayed_normal.apply_url == lever_new
    assert after_delayed_normal.ats_platform == "lever"


def test_refresh_before_link_preserves_first_cache_id_and_out_of_order_write_keeps_newest(
    tmp_path: Path,
) -> None:
    postings_dir = tmp_path / "postings"
    url_a = "https://linkedin.com/jobs/view/7001"
    url_b = "https://boards.greenhouse.io/nordicai/jobs/7002"
    url_c = "https://finn.no/job/ad/7003"

    # Cache A at T0, cache B at T1, refresh A at T2 -> A still has earliest first_saved_at (T0 < T1)
    snap_a_t0 = snapshot_from_candidate(
        _sample_candidate(url=url_a, alternate_urls=(), description="A v1"), now=NOW
    )
    snap_b_t1 = snapshot_from_candidate(
        _sample_candidate(url=url_b, alternate_urls=(), description="B v1"),
        now=NOW + timedelta(minutes=10),
    )
    snap_a_t2 = snapshot_from_candidate(
        _sample_candidate(url=url_a, alternate_urls=(), description="A v2"),
        now=NOW + timedelta(minutes=20),
    )
    save_posting_snapshot(snap_a_t0, postings_dir)
    save_posting_snapshot(snap_b_t1, postings_dir)
    save_posting_snapshot(snap_a_t2, postings_dir)

    # Link A and B at T3 -> A must remain surviving job_id despite newer saved_at on A
    snap_link_t3 = snapshot_from_candidate(
        _sample_candidate(
            url=url_b,
            alternate_urls=(url_a,),
            description="Linked newest JD",
            deadline="2026-12-01",
        ),
        now=NOW + timedelta(minutes=30),
    )
    save_posting_snapshot(snap_link_t3, postings_dir)
    linked = load_posting_by_url(url_b, postings_dir)
    assert linked is not None
    assert linked.job_id == snap_a_t0.job_id
    assert linked.description == "Linked newest JD"

    # Delayed out-of-order older write (T2+5m < T3) with a new alias C must keep T3 payload while merging C
    delayed_older = snapshot_from_candidate(
        _sample_candidate(
            url=url_a,
            alternate_urls=(url_c,),
            description="Stale delayed JD",
            deadline="2026-11-01",
        ),
        now=NOW + timedelta(minutes=25),
    )
    save_posting_snapshot(delayed_older, postings_dir)
    after_delayed = load_posting_by_url(url_c, postings_dir)
    assert after_delayed is not None
    assert after_delayed.job_id == snap_a_t0.job_id
    assert after_delayed.description == "Linked newest JD"
    assert after_delayed.deadline == "2026-12-01"
    assert url_c in after_delayed.alternate_urls

    # Newer inferred Greenhouse target followed by an older explicit Lever write keeps Greenhouse
    postings_dir2 = tmp_path / "postings_older_explicit"
    li_url = "https://linkedin.com/jobs/view/7101"
    gh_url = "https://boards.greenhouse.io/nordicai/jobs/7102"
    lever_url = "https://jobs.lever.co/nordicai/7103"
    newer_inferred = snapshot_from_candidate(
        _sample_candidate(url=li_url, alternate_urls=(gh_url,), description="Newer inferred GH"),
        now=NOW + timedelta(hours=2),
    )
    save_posting_snapshot(newer_inferred, postings_dir2)
    older_explicit = snapshot_from_candidate(
        {
            **_sample_candidate(
                url=li_url, alternate_urls=(), description="Older explicit Lever"
            ).model_dump(),
            "apply_url": lever_url,
        },
        now=NOW + timedelta(hours=1),
    )
    save_posting_snapshot(older_explicit, postings_dir2)
    kept = load_posting_by_url(li_url, postings_dir2)
    assert kept is not None
    assert kept.apply_url == gh_url
    assert kept.ats_platform == "greenhouse"
    assert kept.description == "Newer inferred GH"

    # Delayed older write with an explicit apply_url fills a missing target on a newer snapshot
    postings_dir_fill = tmp_path / "postings_delayed_fill"
    li_fill = "https://linkedin.com/jobs/view/7151"
    lever_fill = "https://jobs.lever.co/nordicai/7152"
    newer_no_apply = snapshot_from_candidate(
        _sample_candidate(
            url=li_fill, alternate_urls=(), description="Newer LinkedIn JD without apply"
        ),
        now=NOW + timedelta(hours=3),
    )
    save_posting_snapshot(newer_no_apply, postings_dir_fill)
    older_with_explicit = snapshot_from_candidate(
        {
            **_sample_candidate(
                url=li_fill, alternate_urls=(), description="Older JD"
            ).model_dump(),
            "apply_url": lever_fill,
        },
        now=NOW + timedelta(hours=1),
    )
    save_posting_snapshot(older_with_explicit, postings_dir_fill)
    filled = load_posting_by_url(li_fill, postings_dir_fill)
    assert filled is not None
    assert filled.description == "Newer LinkedIn JD without apply"
    assert filled.saved_at == newer_no_apply.saved_at
    assert filled.apply_url == lever_fill
    assert filled.apply_url_explicit is True
    assert filled.ats_platform == "lever"

    # Delayed update to B with saved_at predating A does not let B overtake A's insertion order
    postings_dir3 = tmp_path / "postings_insert_order"
    u1 = "https://linkedin.com/jobs/view/7201"
    u2 = "https://boards.greenhouse.io/nordicai/jobs/7202"
    s1 = snapshot_from_candidate(
        _sample_candidate(url=u1, alternate_urls=()), now=NOW + timedelta(hours=2)
    )
    s2 = snapshot_from_candidate(
        _sample_candidate(url=u2, alternate_urls=()), now=NOW + timedelta(hours=3)
    )
    save_posting_snapshot(s1, postings_dir3)
    save_posting_snapshot(s2, postings_dir3)
    # Delayed refresh of B with saved_at BEFORE A's saved_at
    s2_predated = snapshot_from_candidate(_sample_candidate(url=u2, alternate_urls=()), now=NOW)
    save_posting_snapshot(s2_predated, postings_dir3)
    # Link A and B -> A was inserted first, so A's job_id survives
    s_link = snapshot_from_candidate(
        _sample_candidate(url=u2, alternate_urls=(u1,)),
        now=NOW + timedelta(hours=4),
    )
    save_posting_snapshot(s_link, postings_dir3)
    merged_order = load_posting_by_url(u2, postings_dir3)
    assert merged_order is not None
    assert merged_order.job_id == s1.job_id


def test_loaded_inferred_apply_url_does_not_promote_to_explicit_on_resave(tmp_path: Path) -> None:
    cache_a = tmp_path / "cache_a"
    cache_b = tmp_path / "cache_b"
    li_url = "https://linkedin.com/jobs/view/7301"
    finn_url = "https://finn.no/job/ad/7302"
    gh_url = "https://boards.greenhouse.io/nordicai/jobs/7303"

    # Save LinkedIn + FINN (inferred apply_url) into cache_a, then reload by ID and by URL
    inferred_finn = snapshot_from_candidate(
        _sample_candidate(url=li_url, alternate_urls=(finn_url,)), now=NOW
    )
    save_posting_snapshot(inferred_finn, cache_a)
    loaded_by_id = load_posting_snapshot(inferred_finn.job_id, cache_a)
    loaded_by_url = load_posting_by_url(li_url, cache_a)
    assert loaded_by_id is not None and loaded_by_url is not None
    assert loaded_by_id.apply_url == finn_url

    # Seed cache_b with Greenhouse target, then resave the loaded inferred FINN snapshot (newer timestamp)
    gh_snap = snapshot_from_candidate(
        _sample_candidate(url=li_url, alternate_urls=(gh_url,)), now=NOW
    )
    save_posting_snapshot(gh_snap, cache_b)
    save_posting_snapshot(
        loaded_by_id.model_copy(update={"saved_at": (NOW + timedelta(minutes=10)).isoformat()}),
        cache_b,
    )

    after_id_resave = load_posting_by_url(li_url, cache_b)
    assert after_id_resave is not None
    assert after_id_resave.apply_url == gh_url
    assert after_id_resave.ats_platform == "greenhouse"

    # Same check using snapshot loaded by URL
    save_posting_snapshot(
        loaded_by_url.model_copy(update={"saved_at": (NOW + timedelta(minutes=20)).isoformat()}),
        cache_b,
    )
    after_url_resave = load_posting_by_url(li_url, cache_b)
    assert after_url_resave is not None
    assert after_url_resave.apply_url == gh_url
    assert after_url_resave.ats_platform == "greenhouse"


def test_linking_two_independently_cached_urls_keeps_ids_resolvable_and_reconciles_store(
    tmp_path: Path,
) -> None:
    postings_dir = tmp_path / "postings"
    store = ApplicationStore(tmp_path / "applications.json")
    url_a = "https://linkedin.com/jobs/view/111222"
    url_b = "https://boards.greenhouse.io/nordicai/jobs/333"

    # Cache and track both URLs independently before they are linked
    snap_a = snapshot_from_candidate(_sample_candidate(url=url_a, alternate_urls=()), now=NOW)
    snap_b = snapshot_from_candidate(
        _sample_candidate(url=url_b, alternate_urls=()),
        now=NOW + timedelta(minutes=5),
    )
    save_posting_snapshot(snap_a, postings_dir)
    save_posting_snapshot(snap_b, postings_dir)
    assert len(list_posting_snapshots(postings_dir)) == 2

    rec_a = store.upsert_from_snapshot(snap_a, now=NOW)
    rec_b = store.upsert_from_snapshot(snap_b, now=NOW + timedelta(minutes=5))
    store.add_note(rec_a.job_id, "Note from LinkedIn record", now=NOW + timedelta(minutes=6))
    store.record_packet(
        rec_b.job_id,
        packet_dir=tmp_path / "packets" / rec_b.job_id,
        cv_pdf_path=tmp_path / "packets" / rec_b.job_id / "cv.pdf",
        ats_score_after=89.0,
        now=NOW + timedelta(minutes=7),
    )
    store.transition(
        rec_b.job_id, "submitted", note="Submitted on Greenhouse", now=NOW + timedelta(minutes=8)
    )

    # Later crawl links url_b and url_a as aliases
    t_link = NOW + timedelta(hours=1)
    linked = snapshot_from_candidate(
        _sample_candidate(url=url_b, alternate_urls=(url_a,), description="Unified full JD."),
        now=t_link,
    )
    save_posting_snapshot(linked, postings_dir)

    # Single canonical snapshot on disk, and BOTH previously issued job_ids remain resolvable
    assert len(list_posting_snapshots(postings_dir)) == 1
    via_a = load_posting_snapshot(snap_a.job_id, postings_dir)
    via_b = load_posting_snapshot(snap_b.job_id, postings_dir)
    assert via_a is not None and via_a == via_b
    assert via_a.description == "Unified full JD."
    assert via_a.ats_platform == "greenhouse"

    # Store reconciles both tracked records into one without losing status, packet, notes, or history
    reconciled = store.upsert_from_snapshot(via_a, now=t_link)
    assert len(store.list_records()) == 1
    assert reconciled.status == "submitted"
    assert reconciled.submitted_at == (NOW + timedelta(minutes=8)).isoformat()
    assert reconciled.ats_score_after == 89.0
    assert reconciled.cv_pdf_path is not None and reconciled.cv_pdf_path.endswith("cv.pdf")
    assert "Note from LinkedIn record" in reconciled.notes
    assert reconciled.created_at == NOW.isoformat()
    assert any("Submitted on Greenhouse" in tr.note for tr in reconciled.history)
    assert any("reconciled linked application records" in tr.note for tr in reconciled.history)
    # The reconciled record's job_id still resolves in postings_dir
    assert load_posting_snapshot(reconciled.job_id, postings_dir) == via_a

    # Retired ID and URL remain resolvable through store lookups and mutations
    assert store.get(rec_a.job_id) == reconciled
    assert store.get(rec_b.job_id) == reconciled
    assert store.get_by_url(url_a) == reconciled
    assert store.get_by_url(url_b) == reconciled

    noted_via_retired = store.add_note(
        rec_a.job_id, "Follow-up via retired ID", now=t_link + timedelta(minutes=1)
    )
    assert noted_via_retired.job_id == reconciled.job_id
    assert "Follow-up via retired ID" in noted_via_retired.notes

    scored_via_retired = store.record_packet(
        rec_a.job_id, critic_score=4.7, now=t_link + timedelta(minutes=2)
    )
    assert scored_via_retired.critic_score == 4.7

    interviewed_via_retired = store.transition(
        rec_a.job_id,
        "interviewing",
        note="Invited to technical screen",
        now=t_link + timedelta(minutes=3),
    )
    assert interviewed_via_retired.status == "interviewing"
    assert len(store.list_records()) == 1


def test_reconciliation_handles_conflicting_lifecycle_atomic_packets_and_repeated_notes(
    tmp_path: Path,
) -> None:
    store = ApplicationStore(tmp_path / "applications.json")
    url_a = "https://linkedin.com/jobs/view/601"
    url_b = "https://boards.greenhouse.io/nordicai/jobs/602"

    snap_a = snapshot_from_candidate(_sample_candidate(url=url_a, alternate_urls=()), now=NOW)
    snap_b = snapshot_from_candidate(_sample_candidate(url=url_b, alternate_urls=()), now=NOW)

    # Record A: withdrawn BEFORE submission, with its own packet_dir & scores (no cover letter)
    rec_a = store.upsert_from_snapshot(snap_a, now=NOW)
    store.record_packet(
        rec_a.job_id,
        packet_dir=tmp_path / "pkt_a",
        cv_pdf_path=tmp_path / "pkt_a" / "cv_a.pdf",
        ats_score_before=50.0,
        ats_score_after=70.0,
        critic_score=3.5,
        now=NOW + timedelta(minutes=1),
    )
    store.transition(
        rec_a.job_id, "withdrawn", note="Duplicate listing", now=NOW + timedelta(minutes=2)
    )

    # Record B: submitted -> interviewing, with its own distinct packet (cv + cover letter + higher scores)
    rec_b = store.upsert_from_snapshot(snap_b, now=NOW + timedelta(minutes=3))
    store.record_packet(
        rec_b.job_id,
        packet_dir=tmp_path / "pkt_b",
        cv_pdf_path=tmp_path / "pkt_b" / "cv_b.pdf",
        cover_letter_pdf_path=tmp_path / "pkt_b" / "cl_b.pdf",
        ats_score_before=60.0,
        ats_score_after=92.0,
        critic_score=4.8,
        now=NOW + timedelta(minutes=4),
    )
    submit_time = NOW + timedelta(minutes=5)
    store.transition(rec_b.job_id, "submitted", now=submit_time)
    store.transition(rec_b.job_id, "interviewing", now=NOW + timedelta(minutes=6))

    # Reconcile A and B -> interviewing (with submission evidence) beats unsubmitted withdrawn,
    # and packet fields come atomically from B (never mixed with A)
    linked = snapshot_from_candidate(
        _sample_candidate(url=url_b, alternate_urls=(url_a,)), now=NOW + timedelta(hours=1)
    )
    merged = store.upsert_from_snapshot(linked, now=NOW + timedelta(hours=1))
    assert merged.status == "interviewing"
    assert merged.submitted_at == submit_time.isoformat()
    assert merged.packet_dir == str(tmp_path / "pkt_b")
    assert merged.cv_pdf_path == str(tmp_path / "pkt_b" / "cv_b.pdf")
    assert merged.cover_letter_pdf_path == str(tmp_path / "pkt_b" / "cl_b.pdf")
    assert merged.ats_score_before == 60.0
    assert merged.ats_score_after == 92.0
    assert merged.critic_score == 4.8

    # Single-record refresh preserves repeated notes added via add_note
    store.add_note(merged.job_id, "Pinged recruiter", now=NOW + timedelta(hours=2))
    store.add_note(merged.job_id, "Pinged recruiter", now=NOW + timedelta(hours=3))
    refreshed = store.upsert_from_snapshot(linked, now=NOW + timedelta(hours=4))
    assert refreshed.notes.count("Pinged recruiter") == 2


def test_store_initial_insert_registers_alternate_urls_and_recovers_submitted_at_on_merge(
    tmp_path: Path,
) -> None:
    store = ApplicationStore(tmp_path / "applications.json")
    url_a = "https://linkedin.com/jobs/view/8101"
    url_b = "https://boards.greenhouse.io/nordicai/jobs/8102"

    # Initial insert with primary A and alternate B registers B immediately
    snap_a = snapshot_from_candidate(_sample_candidate(url=url_a, alternate_urls=(url_b,)), now=NOW)
    rec_a = store.upsert_from_snapshot(snap_a, now=NOW)
    assert store.get_by_url(url_b) == rec_a

    # Subsequent B-only upsert returns the existing application instead of duplicating
    snap_b_only = snapshot_from_candidate(
        _sample_candidate(url=url_b, alternate_urls=()), now=NOW + timedelta(hours=1)
    )
    rec_after_b = store.upsert_from_snapshot(snap_b_only, now=NOW + timedelta(hours=1))
    assert rec_after_b.job_id == rec_a.job_id
    assert len(store.list_records()) == 1

    # Reconciling interviewing (moved directly, no submitted_at) with submitted (has submitted_at) recovers submitted_at
    store2 = ApplicationStore(tmp_path / "applications2.json")
    url_x = "https://linkedin.com/jobs/view/8201"
    url_y = "https://jobs.lever.co/nordicai/8202"
    rec_x = store2.upsert_from_snapshot(
        snapshot_from_candidate(_sample_candidate(url=url_x, alternate_urls=()), now=NOW), now=NOW
    )
    rec_y = store2.upsert_from_snapshot(
        snapshot_from_candidate(_sample_candidate(url=url_y, alternate_urls=()), now=NOW), now=NOW
    )
    sub_ts = NOW + timedelta(minutes=10)
    store2.transition(rec_x.job_id, "submitted", now=sub_ts)
    store2.transition(rec_y.job_id, "interviewing", now=NOW + timedelta(minutes=20))
    assert store2.get(rec_y.job_id).submitted_at is None  # type: ignore[union-attr]

    reconciled = store2.upsert_from_snapshot(
        snapshot_from_candidate(
            _sample_candidate(url=url_y, alternate_urls=(url_x,)), now=NOW + timedelta(hours=1)
        ),
        now=NOW + timedelta(hours=1),
    )
    assert reconciled.status == "interviewing"
    assert reconciled.submitted_at == sub_ts.isoformat()

    # Identical StatusTransition entries on two distinct records preserve exact multiplicity after merge
    store3 = ApplicationStore(tmp_path / "applications3.json")
    u_m1 = "https://linkedin.com/jobs/view/8301"
    u_m2 = "https://boards.greenhouse.io/nordicai/jobs/8302"
    r1 = store3.upsert_from_snapshot(
        snapshot_from_candidate(_sample_candidate(url=u_m1, alternate_urls=()), now=NOW), now=NOW
    )
    r2 = store3.upsert_from_snapshot(
        snapshot_from_candidate(_sample_candidate(url=u_m2, alternate_urls=()), now=NOW), now=NOW
    )
    same_ts = NOW + timedelta(minutes=15)
    store3.transition(r1.job_id, "submitted", note="Applied", now=same_ts)
    store3.transition(r2.job_id, "submitted", note="Applied", now=same_ts)
    merged3 = store3.upsert_from_snapshot(
        snapshot_from_candidate(
            _sample_candidate(url=u_m2, alternate_urls=(u_m1,)), now=NOW + timedelta(hours=1)
        ),
        now=NOW + timedelta(hours=1),
    )
    submitted_events = [
        tr for tr in merged3.history if tr.to_status == "submitted" and tr.at == same_ts.isoformat()
    ]
    assert len(submitted_events) == 2


def test_concurrent_redirect_read_during_chained_merge_never_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import job_crawler.pipeline.postings as postings_mod

    postings_dir = tmp_path / "postings"
    url_a = "https://linkedin.com/jobs/view/9001"
    url_b = "https://finn.no/job/ad/9002"
    url_c = "https://boards.greenhouse.io/nordicai/jobs/9003"

    # Create C earliest, then B, then link A -> B so .aliases.json has A -> B
    snap_c = snapshot_from_candidate(_sample_candidate(url=url_c, alternate_urls=()), now=NOW)
    snap_b = snapshot_from_candidate(
        _sample_candidate(url=url_b, alternate_urls=()), now=NOW + timedelta(minutes=1)
    )
    save_posting_snapshot(snap_c, postings_dir)
    save_posting_snapshot(snap_b, postings_dir)
    snap_a_to_b = snapshot_from_candidate(
        _sample_candidate(url=url_a, alternate_urls=(url_b,)),
        now=NOW + timedelta(minutes=2),
    )
    save_posting_snapshot(snap_a_to_b, postings_dir)
    assert load_posting_snapshot(snap_a_to_b.job_id, postings_dir) is not None

    # Pause the writer right inside the lock while a reader attempts to load A;
    # the lock forces the reader to wait until B -> C merge & redirect update finish.
    orig_load_meta = postings_mod._load_meta_unlocked
    writer_entered = threading.Event()
    release_writer = threading.Event()

    def _pausing_load_meta(directory: Path):
        result = orig_load_meta(directory)
        if not writer_entered.is_set():
            writer_entered.set()
            release_writer.wait(timeout=5.0)
        return result

    monkeypatch.setattr(postings_mod, "_load_meta_unlocked", _pausing_load_meta)

    snap_b_to_c = snapshot_from_candidate(
        _sample_candidate(url=url_c, alternate_urls=(url_b,), description="Merged into C"),
        now=NOW + timedelta(minutes=3),
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        writer_future = pool.submit(save_posting_snapshot, snap_b_to_c, postings_dir)
        assert writer_entered.wait(timeout=5.0)
        reader_future = pool.submit(load_posting_snapshot, snap_a_to_b.job_id, postings_dir)
        release_writer.set()
        writer_future.result()
        resolved = reader_future.result()

    assert resolved is not None
    assert resolved.job_id == snap_c.job_id
    assert resolved.description == "Merged into C"


def test_concurrent_overlapping_snapshot_refreshes_preserve_both_aliases(tmp_path: Path) -> None:
    postings_dir = tmp_path / "postings"
    primary_url = "https://boards.greenhouse.io/nordicai/jobs/505"
    alias_1 = "https://linkedin.com/jobs/view/505001"
    alias_2 = "https://finn.no/job/ad/505002"

    base = snapshot_from_candidate(_sample_candidate(url=primary_url, alternate_urls=()), now=NOW)
    save_posting_snapshot(base, postings_dir)

    snap_1 = snapshot_from_candidate(
        _sample_candidate(url=primary_url, alternate_urls=(alias_1,)),
        now=NOW + timedelta(seconds=10),
    )
    snap_2 = snapshot_from_candidate(
        _sample_candidate(url=primary_url, alternate_urls=(alias_2,)),
        now=NOW + timedelta(seconds=20),
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(save_posting_snapshot, snap_1, postings_dir)
        f2 = pool.submit(save_posting_snapshot, snap_2, postings_dir)
        f1.result()
        f2.result()

    assert len(list_posting_snapshots(postings_dir)) == 1
    final = load_posting_by_url(primary_url, postings_dir)
    assert final is not None
    assert set(final.alternate_urls) == {alias_1, alias_2}
    assert load_posting_by_url(alias_1, postings_dir) == final
    assert load_posting_by_url(alias_2, postings_dir) == final


# ---------------------------------------------------------------------------
# 4. Pipeline Runner Opt-In Hook
# ---------------------------------------------------------------------------


def test_runner_postings_dir_hook_persists_eligible_snapshots(tmp_path: Path) -> None:
    profile = legacy_default_profile().model_copy(update={"coverage": CoverageConfig(mode="warn")})
    sources = [
        SourceAttempt(id="finn", country="NO", status="ok", fetched_count=2, new_count=2),
    ]
    good = _sample_candidate(
        url="https://boards.greenhouse.io/nordicai/jobs/101",
        title="Junior ML Research Engineer",
        company="SINTEF",
        country="NO",
        description="PyTorch time series forecasting research software engineering in Oslo.",
        posted_at="2026-10-12T10:00:00Z",
        deadline="2026-11-20",
    )
    rejected = _sample_candidate(
        url="https://boards.greenhouse.io/nordicai/jobs/102",
        alternate_urls=(),
        title="Senior Staff Director of AI",
        company="SINTEF",
        country="NO",
        seniority="senior",
        posted_at="2026-10-12T10:00:00Z",
        deadline="2026-11-20",
    )

    # Default postings_dir=None leaves directory untouched
    ledger_default: dict = {"version": 2, "jobs": {}}
    res_default = run_pipeline([good, rejected], sources, profile, ledger_default, now=NOW)
    assert len(res_default.eligible) == 1

    # Opt-in postings_dir persists eligible/selected snapshot but not rejected candidates
    postings_dir = tmp_path / "postings"
    ledger_optin: dict = {"version": 2, "jobs": {}}
    res_optin = run_pipeline(
        [good, rejected],
        sources,
        profile,
        ledger_optin,
        now=NOW,
        postings_dir=postings_dir,
    )
    assert res_optin.artifact.digest_hash == res_default.artifact.digest_hash
    snaps = list_posting_snapshots(postings_dir)
    assert len(snaps) == 1
    assert snaps[0].url == "https://boards.greenhouse.io/nordicai/jobs/101"
    assert snaps[0].ats_platform == "greenhouse"
    assert snaps[0].score == res_optin.eligible[0]["score"]


def test_runner_postings_dir_hook_is_best_effort_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = legacy_default_profile().model_copy(update={"coverage": CoverageConfig(mode="warn")})
    sources = [SourceAttempt(id="finn", country="NO", status="ok", fetched_count=1, new_count=1)]
    good = _sample_candidate(
        url="https://boards.greenhouse.io/nordicai/jobs/202",
        company="SINTEF",
        description="PyTorch time series forecasting research engineering.",
        posted_at="2026-10-12T10:00:00Z",
        deadline="2026-11-20",
    )

    # Test write-failure retry with an initially unscored candidate retains computed score on backfill
    unscored_good = _sample_candidate(
        url="https://boards.greenhouse.io/nordicai/jobs/202",
        company="SINTEF",
        score=None,
        description="PyTorch time series forecasting research engineering.",
        posted_at="2026-10-12T10:00:00Z",
        deadline="2026-11-20",
    )

    def _boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("job_crawler.pipeline.runner.save_posting_snapshot", _boom)
    postings_dir = tmp_path / "p"
    ledger: dict = {"version": 2, "jobs": {}}
    result = run_pipeline(
        [unscored_good],
        sources,
        profile,
        ledger,
        now=NOW,
        commit_ledger=True,
        postings_dir=postings_dir,
    )
    assert len(result.eligible) == 1
    expected_score = result.eligible[0]["score"]
    assert isinstance(expected_score, int)
    assert load_posting_by_url(unscored_good.url, postings_dir) is None

    # Subsequent rerun with committed ledger (job suppressed as pending_delivery) backfills missing cache entry WITH score
    monkeypatch.undo()
    rerun = run_pipeline(
        [unscored_good],
        sources,
        profile,
        ledger,
        now=NOW + timedelta(hours=1),
        commit_ledger=True,
        postings_dir=postings_dir,
    )
    assert len(rerun.eligible) == 0
    backfilled = load_posting_by_url(unscored_good.url, postings_dir)
    assert backfilled is not None
    assert backfilled.url == unscored_good.url
    assert backfilled.score == expected_score

    # Reported LinkedIn listing rediscovered at same URL with new Greenhouse alternate & unchanged description
    postings_dir_alias = tmp_path / "p_suppressed_alias"
    ledger_alias: dict = {"version": 2, "jobs": {}}
    li_url = "https://linkedin.com/jobs/view/202601"
    gh_url = "https://boards.greenhouse.io/sintef/jobs/202602"
    li_run1 = _sample_candidate(
        url=li_url,
        alternate_urls=(),
        company="SINTEF",
        score=None,
        description="PyTorch time series forecasting research engineering.",
        posted_at="2026-10-12T10:00:00Z",
        deadline="2026-11-20",
    )
    res1 = run_pipeline(
        [li_run1],
        sources,
        profile,
        ledger_alias,
        now=NOW,
        commit_ledger=True,
        selected_status="reported",
        postings_dir=postings_dir_alias,
    )
    assert len(res1.eligible) == 1
    first_score = res1.eligible[0]["score"]
    assert load_posting_by_url(li_url, postings_dir_alias).ats_platform == "custom"  # type: ignore[union-attr]

    # Run 2: same primary URL & unchanged description, only alternate_urls adds routed Greenhouse link
    routed_gh_url = f"{gh_url}?ref=board#apply-form"
    li_run2 = li_run1.model_copy(update={"alternate_urls": (routed_gh_url,)})
    res2 = run_pipeline(
        [li_run2],
        sources,
        profile,
        ledger_alias,
        now=NOW + timedelta(hours=2),
        commit_ledger=True,
        selected_status="reported",
        postings_dir=postings_dir_alias,
    )
    assert len(res2.eligible) == 0  # suppressed by ledger
    reconciled_snap = load_posting_by_url(gh_url, postings_dir_alias)
    assert reconciled_snap is not None
    assert reconciled_snap.ats_platform == "greenhouse"
    assert reconciled_snap.apply_url == routed_gh_url
    assert reconciled_snap.score == first_score

    # Run 3: suppressed candidate with only bare canonical alternate (or omitted) still preserves routed apply_url
    li_run3_bare = li_run1.model_copy(update={"alternate_urls": (gh_url,)})
    run_pipeline(
        [li_run3_bare],
        sources,
        profile,
        ledger_alias,
        now=NOW + timedelta(hours=3),
        commit_ledger=True,
        selected_status="reported",
        postings_dir=postings_dir_alias,
    )
    after_bare_suppressed = load_posting_by_url(li_url, postings_dir_alias)
    assert after_bare_suppressed is not None
    assert after_bare_suppressed.apply_url == routed_gh_url

    # Coalescing bare + routed alternates in EITHER input order always preserves the routed apply_url
    for order_idx, pair in enumerate([(gh_url, routed_gh_url), (routed_gh_url, gh_url)]):
        p_order = tmp_path / f"p_order_{order_idx}"
        c_first = _sample_candidate(
            url=f"https://linkedin.com/jobs/view/20280{order_idx}",
            alternate_urls=(pair[0],),
            company="SINTEF",
            description="PyTorch time series forecasting research engineering.",
            posted_at="2026-10-12T10:00:00Z",
            deadline="2026-11-20",
        )
        c_second = c_first.model_copy(update={"alternate_urls": (pair[1],)})
        run_pipeline(
            [c_first, c_second],
            sources,
            profile,
            {"version": 2, "jobs": {}},
            now=NOW,
            postings_dir=p_order,
        )
        saved_order = load_posting_by_url(c_first.url, p_order)
        assert saved_order is not None
        assert saved_order.apply_url == routed_gh_url

    # Malformed port variant in candidates does not abort run_pipeline after ledger update
    p_bad_port = tmp_path / "p_bad_port"
    valid_url = "https://careers.sintef.no/jobs/501"
    bad_port_cand = {
        **_sample_candidate(
            url=valid_url,
            alternate_urls=("https://careers.sintef.no:99999/jobs/501",),
            company="SINTEF",
            description="PyTorch time series forecasting research engineering.",
            posted_at="2026-10-12T10:00:00Z",
            deadline="2026-11-20",
        ).model_dump(),
    }
    res_bad_port = run_pipeline(
        [bad_port_cand],
        sources,
        profile,
        {"version": 2, "jobs": {}},
        now=NOW,
        commit_ledger=True,
        postings_dir=p_bad_port,
    )
    assert len(res_bad_port.eligible) == 1
    assert load_posting_by_url(valid_url, p_bad_port) is not None

    # Explicit apply_url on a shorter-description losing row in a coalesced group is preserved
    p_loser_apply = tmp_path / "p_loser_apply"
    shared_url = "https://careers.sintef.no/jobs/601"
    loser_apply_url = "https://jobs.ashbyhq.com/sintef/role-601"
    winner_row = {
        **_sample_candidate(
            url=shared_url,
            alternate_urls=(),
            company="SINTEF",
            description="Very long detailed PyTorch time series forecasting research engineering description in Oslo.",
            posted_at="2026-10-12T10:00:00Z",
            deadline="2026-11-20",
        ).model_dump(),
    }
    loser_row = {
        **_sample_candidate(
            url=shared_url,
            alternate_urls=(),
            company="SINTEF",
            description="Short stub.",
            posted_at="2026-10-12T10:00:00Z",
            deadline="2026-11-20",
        ).model_dump(),
        "apply_url": loser_apply_url,
    }
    run_pipeline(
        [winner_row, loser_row],
        sources,
        profile,
        {"version": 2, "jobs": {}},
        now=NOW,
        postings_dir=p_loser_apply,
    )
    saved_group = load_posting_by_url(shared_url, p_loser_apply)
    assert saved_group is not None
    assert saved_group.apply_url == loser_apply_url
    assert saved_group.apply_url_explicit is True
    assert saved_group.ats_platform == "ashby"

    # Ledger-backed runner: Greenhouse -> Lever move updates target even when ledger retains old GH alias,
    # and a subsequent LinkedIn-only refresh keeps Lever
    p_runner_move = tmp_path / "p_runner_move"
    ledger_move: dict = {"version": 2, "jobs": {}}
    li_mv = "https://linkedin.com/jobs/view/202901"
    gh_mv = "https://boards.greenhouse.io/sintef/jobs/202902"
    lever_mv = "https://jobs.lever.co/sintef/202903"
    base_mv = _sample_candidate(
        url=li_mv,
        alternate_urls=(gh_mv,),
        company="SINTEF",
        description="PyTorch time series forecasting research engineering.",
        posted_at="2026-10-12T10:00:00Z",
        deadline="2026-11-20",
    )
    run_pipeline(
        [base_mv],
        sources,
        profile,
        ledger_move,
        now=NOW,
        commit_ledger=True,
        selected_status="reported",
        postings_dir=p_runner_move,
    )
    assert load_posting_by_url(li_mv, p_runner_move).apply_url == gh_mv  # type: ignore[union-attr]

    run_pipeline(
        [base_mv.model_copy(update={"alternate_urls": (lever_mv,)})],
        sources,
        profile,
        ledger_move,
        now=NOW + timedelta(hours=2),
        commit_ledger=True,
        selected_status="reported",
        postings_dir=p_runner_move,
    )
    moved_runner = load_posting_by_url(li_mv, p_runner_move)
    assert moved_runner is not None
    assert moved_runner.apply_url == lever_mv
    assert moved_runner.ats_platform == "lever"

    run_pipeline(
        [base_mv.model_copy(update={"alternate_urls": ()})],
        sources,
        profile,
        ledger_move,
        now=NOW + timedelta(hours=4),
        commit_ledger=True,
        selected_status="reported",
        postings_dir=p_runner_move,
    )
    after_li_only = load_posting_by_url(li_mv, p_runner_move)
    assert after_li_only is not None
    assert after_li_only.apply_url == lever_mv
    assert after_li_only.ats_platform == "lever"

    # Separate rows connected only by a set-valued alternate_urls do NOT share explicit apply_url hints
    p_set_iso = tmp_path / "p_set_isolation"
    url_iso_a = "https://careers.sintef.no/jobs/701"
    url_iso_b = "https://careers.sintef.no/jobs/702"
    row_iso_a = {
        **_sample_candidate(
            url=url_iso_a,
            company="SINTEF",
            description="PyTorch time series forecasting research engineering role A.",
            posted_at="2026-10-12T10:00:00Z",
            deadline="2026-11-20",
        ).model_dump(),
        "alternate_urls": {url_iso_b},  # set-valued: ignored by coalescer record_urls
        "apply_url": "https://jobs.lever.co/sintef/only-for-a",
    }
    row_iso_b = {
        **_sample_candidate(
            url=url_iso_b,
            alternate_urls=(),
            company="SINTEF",
            description="PyTorch time series forecasting research engineering role B.",
            posted_at="2026-10-12T10:00:00Z",
            deadline="2026-11-20",
        ).model_dump(),
    }
    run_pipeline(
        [row_iso_a, row_iso_b],
        sources,
        profile,
        {"version": 2, "jobs": {}},
        now=NOW,
        postings_dir=p_set_iso,
    )
    snap_iso_a = load_posting_by_url(url_iso_a, p_set_iso)
    snap_iso_b = load_posting_by_url(url_iso_b, p_set_iso)
    assert snap_iso_a is not None and snap_iso_b is not None
    assert snap_iso_a.apply_url == "https://jobs.lever.co/sintef/only-for-a"
    assert snap_iso_b.apply_url is None
    assert snap_iso_b.ats_platform == "custom"

    # Pending-delivery regression: sparse/stale candidate with new alias preserves cached payload & fresher score
    postings_dir_pd = tmp_path / "p_pending_sparse"
    ledger_pd: dict = {"version": 2, "jobs": {}}
    pd_li = "https://linkedin.com/jobs/view/202699"
    pd_gh = "https://boards.greenhouse.io/sintef/jobs/202700"
    pd_run1 = _sample_candidate(
        url=pd_li,
        alternate_urls=(),
        company="SINTEF",
        score=None,
        description="Rich full JD with PyTorch time series forecasting details.",
        skills=("PyTorch", "Time Series"),
        compensation="800k NOK",
        posted_at="2026-10-12T10:00:00Z",
        deadline="2026-11-20",
    )
    run_pipeline(
        [pd_run1],
        sources,
        profile,
        ledger_pd,
        now=NOW,
        commit_ledger=True,
        selected_status="pending_delivery",
        postings_dir=postings_dir_pd,
    )
    # Manually bump cached score to simulate a fresher cached score than ledger
    cached_pd = load_posting_by_url(pd_li, postings_dir_pd)
    assert cached_pd is not None
    fresher_score = (cached_pd.score or 0) + 5
    save_posting_snapshot(cached_pd.model_copy(update={"score": fresher_score}), postings_dir_pd)

    # Run 2: pending_delivery candidate arrives with a NEW primary URL, old cached URL as alternate,
    # and sparse/stale description/skills/compensation -> preserves cached payload & fresher score
    pd_run2_new_primary = _sample_candidate(
        url=pd_gh,
        alternate_urls=(pd_li,),
        company="SINTEF",
        score=None,
        description="Stale short stub.",
        skills=(),
        compensation=None,
        posted_at="2026-10-12T10:00:00Z",
        deadline="2026-11-20",
    )
    run_pipeline(
        [pd_run2_new_primary],
        sources,
        profile,
        ledger_pd,
        now=NOW + timedelta(hours=3),
        commit_ledger=True,
        selected_status="pending_delivery",
        postings_dir=postings_dir_pd,
    )
    preserved_pd = load_posting_by_url(pd_gh, postings_dir_pd)
    assert preserved_pd is not None
    assert load_posting_snapshot(job_id_for_url(pd_li), postings_dir_pd) == preserved_pd
    assert load_posting_snapshot(job_id_for_url(pd_gh), postings_dir_pd) == preserved_pd
    assert preserved_pd.ats_platform == "greenhouse"
    assert preserved_pd.description == "Rich full JD with PyTorch time series forecasting details."
    assert preserved_pd.skills == ("PyTorch", "Time Series")
    assert preserved_pd.compensation == "800k NOK"
    assert preserved_pd.score == fresher_score

    # Suppressed candidate can explicitly move apply_url from external target back to the cached primary URL
    ext_apply_url = "https://jobs.lever.co/sintef/external-1"
    save_posting_snapshot(
        preserved_pd.model_copy(
            update={"apply_url": ext_apply_url, "apply_url_explicit": True, "ats_platform": "lever"}
        ),
        postings_dir_pd,
    )
    pd_run3_back_to_primary = {
        **pd_run1.model_dump(),
        "apply_url": pd_li,
    }
    run_pipeline(
        [pd_run3_back_to_primary],
        sources,
        profile,
        ledger_pd,
        now=NOW + timedelta(hours=4),
        commit_ledger=True,
        selected_status="pending_delivery",
        postings_dir=postings_dir_pd,
    )
    moved_back = load_posting_by_url(pd_li, postings_dir_pd)
    assert moved_back is not None
    assert moved_back.apply_url == pd_li
    assert moved_back.apply_url_explicit is True

    # Merge fault-injection: metadata failure (consistent pre-merge), interrupt AFTER real meta replace
    postings_dir_fault = tmp_path / "p_merge_faults"
    u_a = "https://linkedin.com/jobs/view/7501"
    u_b = "https://boards.greenhouse.io/nordicai/jobs/7502"
    s_a = snapshot_from_candidate(
        _sample_candidate(url=u_a, alternate_urls=(), description="Old A"), now=NOW
    )
    s_b = snapshot_from_candidate(
        _sample_candidate(url=u_b, alternate_urls=(), description="Old B"),
        now=NOW + timedelta(minutes=1),
    )
    save_posting_snapshot(s_a, postings_dir_fault)
    save_posting_snapshot(s_b, postings_dir_fault)

    # 1) Metadata write fails during merge: BOTH IDs, BOTH URLs, and listing stay 100% consistent pre-merge
    s_merge = snapshot_from_candidate(
        _sample_candidate(url=u_b, alternate_urls=(u_a,), description="Merged AB"),
        now=NOW + timedelta(minutes=5),
    )
    monkeypatch.setattr("job_crawler.pipeline.postings._save_meta_unlocked", _boom)
    with pytest.raises(OSError):
        save_posting_snapshot(s_merge, postings_dir_fault)
    monkeypatch.undo()
    assert load_posting_snapshot(s_a.job_id, postings_dir_fault).description == "Old A"  # type: ignore[union-attr]
    assert load_posting_snapshot(s_b.job_id, postings_dir_fault).description == "Old B"  # type: ignore[union-attr]
    assert load_posting_by_url(u_a, postings_dir_fault).description == "Old A"  # type: ignore[union-attr]
    assert load_posting_by_url(u_b, postings_dir_fault).description == "Old B"  # type: ignore[union-attr]
    assert len(list_posting_snapshots(postings_dir_fault)) == 2

    # 2) Fault right AFTER real .cache_meta.json replacement AND filesystem Path.read_text OSError during check:
    # staged payload must NOT be deleted when commit outcome is uncertain, and next reader recovers 100% post-merge
    import job_crawler.pipeline.postings as postings_mod

    orig_save_meta = postings_mod._save_meta_unlocked
    orig_read_text = Path.read_text
    fail_meta_read = {"active": False}

    def _fail_after_real_meta_replace(directory: Path, meta) -> None:
        orig_save_meta(directory, meta)
        fail_meta_read["active"] = True
        raise OSError("directory fsync failed after replace")

    def _fail_meta_read_text(self: Path, *args, **kwargs) -> str:
        if fail_meta_read["active"] and self.name == ".cache_meta.json":
            fail_meta_read["active"] = False
            raise OSError("filesystem read error on .cache_meta.json")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(postings_mod, "_save_meta_unlocked", _fail_after_real_meta_replace)
    monkeypatch.setattr(Path, "read_text", _fail_meta_read_text)
    with pytest.raises(OSError):
        save_posting_snapshot(s_merge, postings_dir_fault)
    monkeypatch.undo()
    # Reader immediately replays pending_commit -> 100% consistent post-merge state for both IDs, URLs, and listing
    assert load_posting_snapshot(s_b.job_id, postings_dir_fault).description == "Merged AB"  # type: ignore[union-attr]
    assert load_posting_snapshot(s_a.job_id, postings_dir_fault).description == "Merged AB"  # type: ignore[union-attr]
    assert load_posting_by_url(u_a, postings_dir_fault).description == "Merged AB"  # type: ignore[union-attr]
    assert load_posting_by_url(u_b, postings_dir_fault).description == "Merged AB"  # type: ignore[union-attr]
    assert len(list_posting_snapshots(postings_dir_fault)) == 1
    assert not (postings_dir_fault / f"{s_b.job_id}.json").exists()

    # 3) Transient os.replace OSError during staged-payload recovery propagates without deleting superseded files
    # or clearing the journal; retrying completes recovery and resolves both IDs
    postings_dir_rec = tmp_path / "p_recovery_fault"
    s_r1 = snapshot_from_candidate(
        _sample_candidate(url=u_a, alternate_urls=(), description="Rec Old A"), now=NOW
    )
    s_r2 = snapshot_from_candidate(
        _sample_candidate(url=u_b, alternate_urls=(), description="Rec Old B"),
        now=NOW + timedelta(minutes=1),
    )
    save_posting_snapshot(s_r1, postings_dir_rec)
    save_posting_snapshot(s_r2, postings_dir_rec)
    s_r_merge = snapshot_from_candidate(
        _sample_candidate(url=u_b, alternate_urls=(u_a,), description="Rec Merged AB"),
        now=NOW + timedelta(minutes=5),
    )
    orig_os_replace = postings_mod.os.replace

    def _fail_staged_replace(src, dst) -> None:
        if str(src).endswith(".staged.json"):
            raise OSError("transient replace failure")
        orig_os_replace(src, dst)

    monkeypatch.setattr(postings_mod.os, "replace", _fail_staged_replace)
    with pytest.raises(OSError):
        save_posting_snapshot(s_r_merge, postings_dir_rec)
    # Superseded file and staged payload must still exist (journal not cleared!)
    assert (postings_dir_rec / f"{s_r2.job_id}.json").exists()
    assert (postings_dir_rec / f".{s_r1.job_id}.staged.json").exists()
    monkeypatch.undo()
    # Retrying via reader completes recovery cleanly and resolves both IDs
    assert load_posting_snapshot(s_r1.job_id, postings_dir_rec).description == "Rec Merged AB"  # type: ignore[union-attr]
    assert load_posting_snapshot(s_r2.job_id, postings_dir_rec).description == "Rec Merged AB"  # type: ignore[union-attr]
    assert len(list_posting_snapshots(postings_dir_rec)) == 1
    assert not (postings_dir_rec / f"{s_r2.job_id}.json").exists()

    # 4) Ordinary save with filesystem read error on .cache_meta.json raises instead of wiping existing aliases
    meta_before = (postings_dir_fault / ".cache_meta.json").read_text(encoding="utf-8")
    fail_meta_read["active"] = True
    monkeypatch.setattr(Path, "read_text", _fail_meta_read_text)
    with pytest.raises(OSError):
        save_posting_snapshot(
            snapshot_from_candidate(
                _sample_candidate(url="https://jobs.ashbyhq.com/nordicai/999", alternate_urls=()),
                now=NOW,
            ),
            postings_dir_fault,
        )
    monkeypatch.undo()
    assert (postings_dir_fault / ".cache_meta.json").read_text(encoding="utf-8") == meta_before
    assert load_posting_snapshot(s_b.job_id, postings_dir_fault).description == "Merged AB"  # type: ignore[union-attr]

    # 3) Interrupted refresh of an existing snapshot cannot corrupt its stored apply_url_explicit provenance
    postings_dir_interrupted = tmp_path / "p_interrupted"
    li_int = "https://linkedin.com/jobs/view/7401"
    gh_int = "https://boards.greenhouse.io/nordicai/jobs/7402"
    lever_int = "https://jobs.lever.co/nordicai/7403"
    initial_inferred = snapshot_from_candidate(
        _sample_candidate(url=li_int, alternate_urls=(gh_int,)),
        now=NOW,
    )
    save_posting_snapshot(initial_inferred, postings_dir_interrupted)
    assert load_posting_by_url(li_int, postings_dir_interrupted).apply_url_explicit is False  # type: ignore[union-attr]

    explicit_lever_refresh = snapshot_from_candidate(
        {
            **_sample_candidate(url=li_int, alternate_urls=()).model_dump(),
            "apply_url": lever_int,
        },
        now=NOW + timedelta(hours=1),
    )
    monkeypatch.setattr("job_crawler.pipeline.postings.atomic_write_text", _boom)
    with pytest.raises(OSError):
        save_posting_snapshot(explicit_lever_refresh, postings_dir_interrupted)
    monkeypatch.undo()

    intact = load_posting_by_url(li_int, postings_dir_interrupted)
    assert intact is not None
    assert intact.apply_url == gh_int
    assert intact.apply_url_explicit is False
    assert intact.ats_platform == "greenhouse"


def test_runner_postings_dir_handles_unselected_mapping_with_unhashable_compensation_basis(
    tmp_path: Path,
) -> None:
    profile = legacy_default_profile().model_copy(update={"coverage": CoverageConfig(mode="warn")})
    sources = [SourceAttempt(id="finn", country="NO", status="ok", fetched_count=1, new_count=1)]
    mapping_cand = {
        "title": "Junior ML Research Engineer",
        "company": "SINTEF",
        "location": "Oslo",
        "country": "NO",
        "url": "https://boards.greenhouse.io/sintef/jobs/303",
        "description": "PyTorch time series forecasting research engineering in Oslo.",
        "posted_at": "2026-10-12T10:00:00Z",
        "deadline": "2026-11-20",
        "open": True,
        "evidence_verified": True,
        "compensation_basis": ["employer_disclosed"],
    }
    postings_dir = tmp_path / "postings"
    result = run_pipeline(
        [mapping_cand],
        sources,
        profile,
        {"version": 2, "jobs": {}},
        now=NOW,
        max_results=0,
        commit_ledger=True,
        postings_dir=postings_dir,
    )
    assert len(result.eligible) == 1
    assert len(result.selected) == 0
    snap = load_posting_by_url("https://boards.greenhouse.io/sintef/jobs/303", postings_dir)
    assert snap is not None
    assert snap.compensation_basis is None


# ---------------------------------------------------------------------------
# 5. Ghost-Job Telemetry
# ---------------------------------------------------------------------------


def test_detect_ghost_signals_clean_fresh_posting_has_no_warnings() -> None:
    snap = snapshot_from_candidate(
        _sample_candidate(posted_at="2026-10-05T10:00:00Z", deadline="2026-11-01", rolling=False),
        now=NOW,
    )
    ledger = LedgerRecord(
        url=snap.url,
        status="reported",
        first_seen="2026-10-06T08:00:00Z",
        last_seen="2026-10-15T12:00:00Z",
    )
    assert detect_ghost_signals(snap, ledger, now=NOW) == ()


def test_detect_ghost_signals_stale_reposted_and_deadlines() -> None:
    # Stale posted_at (>30d) without rolling + expired date-only deadline
    stale_snap = snapshot_from_candidate(
        _sample_candidate(posted_at="2026-09-01T10:00:00Z", deadline="2026-10-14", rolling=False),
        now=NOW,
    )
    warnings = detect_ghost_signals(stale_snap, now=NOW)
    assert any(w.startswith("stale_posting:") for w in warnings)
    assert any(w.startswith("expired_deadline:") for w in warnings)

    # Deadline on today's date (date-only) is NOT expired
    today_snap = snapshot_from_candidate(
        _sample_candidate(posted_at="2026-10-10", deadline="2026-10-15", rolling=False),
        now=NOW,
    )
    assert detect_ghost_signals(today_snap, now=NOW) == ()

    # FINN date-only deadline uses Oslo calendar date (matching pipeline hard_gate)
    finn_snap = snapshot_from_candidate(
        _sample_candidate(
            url="https://www.finn.no/job/ad/654321",
            alternate_urls=(),
            source="finn",
            posted_at="2026-12-01",
            deadline="2026-12-05",
            rolling=False,
        ),
        now=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
    )
    # 22:30 UTC on Dec 5 = 23:30 CET (Oslo) -> still Dec 5 in Oslo -> NOT expired
    assert (
        detect_ghost_signals(finn_snap, now=datetime(2026, 12, 5, 22, 30, tzinfo=timezone.utc))
        == ()
    )
    # 23:30 UTC on Dec 5 = 00:30 CET on Dec 6 (Oslo) -> expired under Oslo date rule
    finn_expired = detect_ghost_signals(
        finn_snap, now=datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc)
    )
    assert any(w.startswith("expired_deadline:") for w in finn_expired)

    # source="linkedin" + source_id="finn" with employer URL preserves both fields across save/reload & uses Oslo date
    finn_both_sources_snap = snapshot_from_candidate(
        {
            "title": "ML Engineer",
            "company": "Nordic Co",
            "url": "https://careers.nordicco.no/jobs/42",
            "source": "linkedin",
            "source_id": "finn",
            "posted_at": "2026-12-01",
            "deadline": "2026-12-05",
            "rolling": False,
        },
        now=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
    )
    assert finn_both_sources_snap.source == "linkedin"
    assert finn_both_sources_snap.source_id == "finn"
    reloaded_finn = PostingSnapshot.model_validate(finn_both_sources_snap.model_dump(mode="json"))
    assert reloaded_finn.source == "linkedin" and reloaded_finn.source_id == "finn"
    assert (
        detect_ghost_signals(reloaded_finn, now=datetime(2026, 12, 5, 22, 30, tzinfo=timezone.utc))
        == ()
    )
    assert any(
        w.startswith("expired_deadline:")
        for w in detect_ghost_signals(
            reloaded_finn, now=datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc)
        )
    )

    # Non-FINN posting with a FINN apply_url uses UTC date (matching pipeline hard_gate)
    non_finn_with_finn_apply = snapshot_from_candidate(
        {
            "title": "ML Engineer",
            "company": "Nordic Co",
            "url": "https://careers.nordicco.no/jobs/43",
            "apply_url": "https://www.finn.no/job/ad/999888",
            "source": "linkedin",
            "posted_at": "2026-12-01",
            "deadline": "2026-12-05",
            "rolling": False,
        },
        now=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
    )
    assert non_finn_with_finn_apply.ats_platform == "finn"
    assert (
        detect_ghost_signals(
            non_finn_with_finn_apply, now=datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc)
        )
        == ()
    )

    # Rolling job >30d with no deadline should NOT trigger stale or missing_deadline
    rolling_snap = snapshot_from_candidate(
        _sample_candidate(posted_at="2026-08-01", deadline=None, rolling=True),
        now=NOW,
    )
    assert detect_ghost_signals(rolling_snap, now=NOW) == ()

    # Missing deadline without rolling triggers missing_deadline
    missing_dl_snap = snapshot_from_candidate(
        _sample_candidate(posted_at="2026-10-10", deadline=None, rolling=None),
        now=NOW,
    )
    assert any(
        w.startswith("missing_deadline:") for w in detect_ghost_signals(missing_dl_snap, now=NOW)
    )

    # Repeated reposting pattern: first_seen 45d ago, posted_at refreshed 5d ago
    repost_snap = snapshot_from_candidate(
        _sample_candidate(posted_at="2026-10-10T00:00:00Z", deadline="2026-11-10", rolling=False),
        now=NOW,
    )
    ledger_dict = {"first_seen": "2026-08-31T00:00:00Z", "last_seen": "2026-10-15T12:00:00Z"}
    repost_warnings = detect_ghost_signals(repost_snap, ledger_dict, now=NOW)
    assert any(w.startswith("stale_posting:") for w in repost_warnings)
    assert any(w.startswith("reposted_listing:") for w in repost_warnings)

    # ApplicationRecord (and its serialized dict form) without posting metadata does not emit missing_deadline
    rec = ApplicationRecord(
        job_id=repost_snap.job_id,
        url=repost_snap.url,
        title=repost_snap.title,
        created_at=NOW.isoformat(),
        updated_at=NOW.isoformat(),
    )
    for rec_input in (rec, rec.model_dump()):
        rec_warnings = detect_ghost_signals(rec_input, ledger_dict, now=NOW)
        assert any(w.startswith("stale_posting:") for w in rec_warnings)
        assert not any(w.startswith("missing_deadline:") for w in rec_warnings)


# ---------------------------------------------------------------------------
# 6. ApplicationStore Lifecycle & Persistence
# ---------------------------------------------------------------------------


def test_application_store_full_lifecycle(tmp_path: Path) -> None:
    store_path = tmp_path / "applications.json"
    store = ApplicationStore(store_path)

    assert store.load() == {}
    assert store.summary_counts() == {}
    assert store.list_records() == []

    snap = snapshot_from_candidate(_sample_candidate(), now=NOW)
    created = store.upsert_from_snapshot(snap, ghost_warnings=("missing_deadline: test",), now=NOW)
    assert created.status == "queued"
    assert created.job_id == snap.job_id
    assert created.ats_platform == "greenhouse"
    assert created.ghost_warnings == ("missing_deadline: test",)
    assert len(created.history) == 1
    assert created.history[0].from_status is None
    assert created.history[0].to_status == "queued"

    # Verify versioned JSON file structure on disk
    raw_disk = json.loads(store_path.read_text(encoding="utf-8"))
    assert raw_disk["version"] == STORE_VERSION
    assert snap.job_id in raw_disk["applications"]

    # Record packet without any artifact path does NOT mark queued application as packet_ready
    t1b = NOW + timedelta(minutes=5)
    still_queued = store.record_packet(snap.job_id, now=t1b)
    assert still_queued.status == "queued"
    assert len(still_queued.history) == 1

    # Record packet advances queued -> packet_ready once artifact paths are provided
    t2 = NOW + timedelta(minutes=10)
    packaged = store.record_packet(
        snap.job_id,
        packet_dir=tmp_path / "packets" / snap.job_id,
        cv_pdf_path=tmp_path / "packets" / snap.job_id / "cv.pdf",
        cover_letter_pdf_path=tmp_path / "packets" / snap.job_id / "cover_letter.pdf",
        ats_score_before=62.5,
        ats_score_after=88.0,
        critic_score=4.6,
        now=t2,
    )
    assert packaged.status == "packet_ready"
    assert packaged.ats_score_before == 62.5
    assert packaged.ats_score_after == 88.0
    assert packaged.critic_score == 4.6
    assert packaged.cv_pdf_path is not None and packaged.cv_pdf_path.endswith("cv.pdf")
    assert len(packaged.history) == 2
    assert packaged.history[-1].from_status == "queued"
    assert packaged.history[-1].to_status == "packet_ready"

    # Score-only partial update preserves saved artifact paths and other scores
    t2b = NOW + timedelta(minutes=15)
    scored = store.record_packet(snap.job_id, critic_score=4.9, now=t2b)
    assert scored.status == "packet_ready"
    assert scored.critic_score == 4.9
    assert scored.packet_dir == packaged.packet_dir
    assert scored.cv_pdf_path == packaged.cv_pdf_path
    assert scored.cover_letter_pdf_path == packaged.cover_letter_pdf_path
    assert scored.ats_score_before == 62.5
    assert scored.ats_score_after == 88.0

    # Re-upserting snapshot refreshes metadata without clobbering status/packet/notes
    t3 = NOW + timedelta(minutes=20)
    refreshed_snap = snap.model_copy(
        update={"title": "Junior ML Research Engineer (Updated)", "score": 90}
    )
    refreshed = store.upsert_from_snapshot(refreshed_snap, now=t3)
    assert refreshed.status == "packet_ready"
    assert refreshed.title == "Junior ML Research Engineer (Updated)"
    assert refreshed.match_score == 90
    assert refreshed.ats_score_after == 88.0
    assert refreshed.ghost_warnings == ("missing_deadline: test",)

    # Passing ghost_warnings=() explicitly clears stale warnings
    cleared = store.upsert_from_snapshot(refreshed_snap, ghost_warnings=(), now=t3)
    assert cleared.ghost_warnings == ()

    # Transition approved -> submitted records submitted_at
    t4 = NOW + timedelta(minutes=30)
    approved = store.transition(snap.job_id, "approved", note="Looks great", now=t4)
    assert approved.status == "approved"
    assert approved.submitted_at is None
    assert approved.history[-1].note == "Looks great"

    t5 = NOW + timedelta(minutes=40)
    submitted = store.transition(snap.job_id, "submitted", note="Submitted via Greenhouse", now=t5)
    assert submitted.status == "submitted"
    assert submitted.submitted_at == t5.isoformat()

    # Re-recording packet on an already submitted application does not regress status
    t6 = NOW + timedelta(minutes=45)
    repkt = store.record_packet(
        snap.job_id,
        packet_dir=tmp_path / "packets" / snap.job_id,
        cv_pdf_path=tmp_path / "packets" / snap.job_id / "cv_v2.pdf",
        cover_letter_pdf_path=None,
        ats_score_before=62.5,
        ats_score_after=91.0,
        critic_score=4.8,
        now=t6,
    )
    assert repkt.status == "submitted"
    assert repkt.ats_score_after == 91.0

    # Add note
    t7 = NOW + timedelta(hours=1)
    noted = store.add_note(snap.job_id, "Recruiter replied for intro call", now=t7)
    assert noted.notes == ("Recruiter replied for intro call",)

    # Lookups & listings
    assert store.get(snap.job_id) == noted
    assert store.get("nonexistent") is None
    assert (
        store.get_by_url("http://boards.greenhouse.io/nordicai/jobs/4242?gh_jid=4242&utm_source=x")
        == noted
    )
    assert store.get_by_url("https://example.com/missing") is None
    assert store.get_by_url("bad-url") is None

    # Add a second job to test filtering and summary counts
    snap2 = snapshot_from_candidate(
        _sample_candidate(url="https://jobs.lever.co/acme/99", alternate_urls=(), title="ML Eng"),
        now=NOW,
    )
    rec2 = store.upsert_from_snapshot(snap2, now=NOW + timedelta(hours=2))
    assert store.summary_counts() == {"queued": 1, "submitted": 1}
    assert [r.job_id for r in store.list_records()] == [rec2.job_id, snap.job_id]
    assert [r.job_id for r in store.list_records(status="queued")] == [rec2.job_id]
    assert [r.job_id for r in store.list_records(status="submitted")] == [snap.job_id]
    assert store.list_records(status="offer") == []


def test_application_store_error_handling(tmp_path: Path) -> None:
    store_path = tmp_path / "applications.json"
    store = ApplicationStore(store_path)

    with pytest.raises(KeyError):
        store.transition("missing", "approved")
    with pytest.raises(KeyError):
        store.add_note("missing", "hello")
    with pytest.raises(KeyError):
        store.record_packet("missing", packet_dir="/tmp/p")
    with pytest.raises(ValueError):
        store.transition("missing", "bogus_status")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.add_note("missing", "   ")
    with pytest.raises(ValueError):
        store.list_records(status="bogus")  # type: ignore[arg-type]

    # record_packet rejects non-finite float scores
    snap_bad = snapshot_from_candidate(
        _sample_candidate(url="https://jobs.ashbyhq.com/acme/bad"), now=NOW
    )
    store.upsert_from_snapshot(snap_bad, now=NOW)
    with pytest.raises(ValidationError):
        store.record_packet(snap_bad.job_id, ats_score_after=math.inf)

    # Corrupt JSON and invalid UTF-8 raise ApplicationStoreError instead of silently wiping history
    store_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ApplicationStoreError):
        store.load()

    store_path.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(ApplicationStoreError):
        store.load()

    # Unsupported version raises ApplicationStoreError
    store_path.write_text(json.dumps({"version": 99, "applications": {}}), encoding="utf-8")
    with pytest.raises(ApplicationStoreError):
        store.load()

    # Key / job_id mismatch raises ApplicationStoreError
    snap = snapshot_from_candidate(_sample_candidate(), now=NOW)
    rec = ApplicationRecord(
        job_id=snap.job_id,
        url=snap.url,
        title=snap.title,
        created_at=NOW.isoformat(),
        updated_at=NOW.isoformat(),
    )
    store_path.write_text(
        json.dumps({"version": 1, "applications": {"wrong_key": rec.model_dump(mode="json")}}),
        encoding="utf-8",
    )
    with pytest.raises(ApplicationStoreError):
        store.load()
