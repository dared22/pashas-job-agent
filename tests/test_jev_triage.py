"""Unit tests for Stage A broad-recall relaxation and Stage A.5 two-pass Jev triage."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor as RealThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from _helpers import FakeLLMClient, html_response, json_response, make_http_client, make_lead
from job_crawler.cli.app import CLIContext, RunOptions
from job_crawler.cli.services import RuntimeFactories, build_default_services
from job_crawler.cli.theme import build_console
from job_crawler.config.io import save_profile, save_sources
from job_crawler.config.settings import resolve_paths
from job_crawler.config.settings import OPENROUTER_DECISIONS_URL, SecretsConfig
from job_crawler.extraction import (
    pipeline as triage_mod,
    prefilter_leads_detailed,
    run_extraction_pipeline,
)
from job_crawler.llm import NO_TRACK_MATCH, JevAuthenticationError, JevError
from job_crawler.models import (
    CandidateInfo,
    CandidateProfile,
    FinnSourceConfig,
    FullTextTriageResult,
    GeographyConfig,
    HardGatesConfig,
    JevConfig,
    LimitsConfig,
    MetadataTriageResult,
    PostingEvidence,
    RawLead,
    TrackConfig,
)
from job_crawler.models import BindeleddetSourceConfig, SourcesConfig
from job_crawler.sources import BINDELEDDET_API_URL
from job_crawler.sources.external import build_brave_queries
from job_crawler.sources.nordic import build_finn_queries

_EV = PostingEvidence(
    open=True,
    lane="ai_engineering",
    seniority="junior",
    skills=("Python", "PyTorch"),
    why="Strong match.",
)
_META = MetadataTriageResult(
    is_plausible_match_prob=0.85,
    is_senior_or_irrelevant_prob=0.1,
    coarse_track="ai_engineering",
    coarse_track_confidence=0.8,
)
_FULL = FullTextTriageResult(
    is_valid_single_posting_prob=0.98,
    is_open_prob=0.97,
    phd_required_prob=0.05,
    security_clearance_prob=0.02,
    exceeds_max_years_prob=0.05,
    pure_frontend_prob=0.04,
    nontechnical_pm_prob=0.02,
    track="ai_engineering",
    track_confidence=0.92,
    seniority="junior",
    seniority_confidence=0.90,
    profile_fit_score=4.2,
    profile_fit_confidence=0.85,
)


class FakeTriageClient:
    model, endpoint = "typesafe/jev-1.14", OPENROUTER_DECISIONS_URL

    def __init__(
        self,
        *,
        meta_by_url: dict[str, MetadataTriageResult | Exception] | None = None,
        full_by_url: dict[str, FullTextTriageResult | Exception] | None = None,
    ) -> None:
        self._meta, self._full, self._lock = (
            dict(meta_by_url or {}),
            dict(full_by_url or {}),
            threading.Lock(),
        )
        self.meta_calls: list[str] = []
        self.full_calls: list[str] = []

    def triage_metadata(self, lead: RawLead, profile: CandidateProfile) -> MetadataTriageResult:
        with self._lock:
            self.meta_calls.append(lead.url)
        item = self._meta.get(lead.url)
        if isinstance(item, Exception):
            raise item
        return item if item is not None else _META

    def triage_full_text(
        self, lead: RawLead, posting_text: str, profile: CandidateProfile
    ) -> FullTextTriageResult:
        with self._lock:
            self.full_calls.append(lead.url)
        item = self._full.get(lead.url)
        if isinstance(item, Exception):
            raise item
        return item if item is not None else _FULL


def _profile(*, max_llm_extractions: int = 10, concurrency: int = 2) -> CandidateProfile:
    return CandidateProfile(
        candidate=CandidateInfo(summary="MSc ML student targeting early-career AI roles."),
        tracks=(
            TrackConfig(
                id="ai_engineering",
                name="AI Engineering",
                description="Applied ML systems and PyTorch",
                title_keywords=("ml engineer", "ai engineer"),
                body_keywords=("pytorch", "transformer", "forecasting"),
                search_queries=("ml engineer intern",),
            ),
        ),
        geography=GeographyConfig(primary_countries=("NO", "NL"), secondary_countries=("UK",)),
        hard_gates=HardGatesConfig(
            allow_phd_required=False,
            allow_security_clearance=False,
            max_years_required=5,
            exclude_senior_titles=True,
            exclude_pure_frontend=True,
            exclude_nontechnical_pm=True,
        ),
        limits=LimitsConfig(max_llm_extractions=max_llm_extractions),
        jev=JevConfig(
            enabled=True,
            broad_recall=True,
            max_triage_leads=100,
            max_page_fetches=50,
            concurrency=concurrency,
            reject_threshold=0.88,
            non_english_reject_threshold=0.95,
            min_fit_score_for_stage_b=2.2,
        ),
    )


def test_broad_recall_expands_finn_and_brave_queries() -> None:
    prof = _profile()
    finn_cfg = FinnSourceConfig(enabled=True, max_queries_per_run=20, max_pages_per_query=8)
    assert finn_cfg.max_pages_per_query == 8
    narrow_finn, broad_finn = (
        build_finn_queries(prof, finn_cfg, broad_recall=False),
        build_finn_queries(prof, finn_cfg, broad_recall=True),
    )
    assert "pytorch" not in narrow_finn and "pytorch" in broad_finn and "forecasting" in broad_finn
    narrow_b = [q.query for q in build_brave_queries(prof, 20, broad_recall=False)]
    broad_b = [q.query for q in build_brave_queries(prof, 20, broad_recall=True)]
    assert len(broad_b) > len(narrow_b) and any("pytorch" in q for q in broad_b)


def test_prefilter_broad_recall_rescues_zero_keyword_leads_below_keyword_matches() -> None:
    prof = _profile()
    leads = [
        make_lead(
            title="Utvikler - maskinlæring og analyse",
            company="Equinor",
            location="Oslo",
            url="https://finn.no/job/ad/1001",
            source_id="finn",
            description="Spennende nyutdannet stilling innen data og modeller.",
        ),
        make_lead(
            title="Junior ML Engineer",
            company="Cognite",
            location="Oslo",
            url="https://example.com/jobs/2002",
            source_id="greenhouse",
            description="Work with PyTorch and ML systems.",
        ),
    ]
    strict = prefilter_leads_detailed(leads, prof, broad_recall=False)
    assert (
        len(strict.shortlist) == 1
        and strict.filtered_keyword_count == 1
        and strict.relaxed_keyword_count == 0
    )
    broad = prefilter_leads_detailed(leads, prof, broad_recall=True, shortlist_limit=50)
    assert (
        len(broad.shortlist) == 2
        and broad.filtered_keyword_count == 0
        and broad.relaxed_keyword_count == 1
    )
    assert [l.url for l in broad.shortlist] == [
        "https://example.com/jobs/2002",
        "https://finn.no/job/ad/1001",
    ]


def test_two_pass_triage_skips_junk_before_fetch_and_never_fetches_twice() -> None:
    prof = _profile(max_llm_extractions=5, concurrency=1)
    junk = make_lead(
        title="Truck Driver",
        company="Logistics AS",
        location="Oslo",
        url="https://jobs.example.com/post/truck-1",
        source_id="finn",
        description="Driving heavy vehicles.",
        needs_page_fetch=True,
    )
    good = make_lead(
        title="Dataingeniør nyutdannet",
        company="Nordic Tech",
        location="Oslo",
        url="https://jobs.example.com/post/data-2",
        source_id="finn",
        description="Nyutdannet stilling innen data.",
        needs_page_fetch=True,
    )
    fetched: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "GET" and str(req.url) == good.url
        fetched.append(str(req.url))
        return html_response(
            "<html><body><main><h1>Dataingeniør nyutdannet</h1><p>Location: Oslo, Norway</p><p>Responsibilities: Build data and machine learning pipelines with Python.</p><p>Qualifications: BSc or MSc graduate.</p></main></body></html>"
        )

    triage = FakeTriageClient(
        meta_by_url={
            junk.url: MetadataTriageResult(
                is_plausible_match_prob=0.04,
                is_senior_or_irrelevant_prob=0.95,
                coarse_track=NO_TRACK_MATCH,
                coarse_track_confidence=0.96,
            ),
            good.url: MetadataTriageResult(
                is_plausible_match_prob=0.89,
                is_senior_or_irrelevant_prob=0.05,
                coarse_track="ai_engineering",
                coarse_track_confidence=0.82,
            ),
        },
        full_by_url={
            good.url: FullTextTriageResult(
                is_valid_single_posting_prob=0.96,
                is_open_prob=0.95,
                phd_required_prob=0.02,
                security_clearance_prob=0.01,
                exceeds_max_years_prob=0.04,
                pure_frontend_prob=0.03,
                nontechnical_pm_prob=0.02,
                track="ai_engineering",
                track_confidence=0.93,
                seniority="graduate",
                seniority_confidence=0.91,
                profile_fit_score=4.6,
                profile_fit_confidence=0.88,
            )
        },
    )
    with make_http_client(handler) as client:
        res = run_extraction_pipeline(
            [junk, good], prof, FakeLLMClient([_EV]), http_client=client, triage_client=triage
        )

    assert res.triage is not None and (
        res.triage.pass1_calls,
        res.triage.pass1_rejected,
        res.triage.fetched_count,
    ) == (2, 1, 1)
    assert fetched == [good.url] and res.llm_calls == 1 and len(res.candidates) == 1
    c = res.candidates[0]
    assert (
        c.jev_fit_score == pytest.approx(4.6)
        and c.pure_frontend is False
        and c.nontechnical_pm is False
        and c.jev_exceeds_max_years is False
    )
    assert c.jev_triage_summary is not None and "fit=4.6/5" in c.jev_triage_summary


def test_pass2_gates_non_english_conservatism_and_fit_reranking() -> None:
    prof = _profile(max_llm_extractions=2, concurrency=2)
    l_fe = make_lead(
        title="Junior ML UI Engineer",
        company="WebCo",
        location="Oslo",
        url="https://example.com/jobs/frontend",
        source_id="greenhouse",
        description="Build React CSS ML dashboards with PyTorch team.",
    )
    l_cl = make_lead(
        title="Junior AI Engineer",
        company="ClosedCo",
        location="Oslo",
        url="https://example.com/jobs/closed",
        source_id="greenhouse",
        description="Apply to join our ML engineering team. Sorry, recruitment completed.",
    )
    l_no = make_lead(
        title="Utvikler maskinlæring",
        company="NorskAI",
        location="Oslo",
        url="https://example.com/jobs/norsk",
        source_id="bindeleddet",
        description="Vi søker nyutdannet utvikler med kunnskap om maskinlæring og forskning.",
    )
    l_lo = make_lead(
        title="AI Engineer",
        company="OkayCo",
        location="Oslo",
        url="https://example.com/jobs/low",
        source_id="greenhouse",
        description="ML engineer role building internal tooling.",
    )
    l_hi = make_lead(
        title="Research Software Graduate",
        company="TopLab",
        location="Oslo",
        url="https://example.com/jobs/top",
        source_id="greenhouse",
        description="Graduate role working on scientific deep learning.",
    )

    triage = FakeTriageClient(
        full_by_url={
            l_fe.url: FullTextTriageResult(
                is_valid_single_posting_prob=0.99,
                is_open_prob=0.98,
                pure_frontend_prob=0.93,
                track="ai_engineering",
                track_confidence=0.7,
                profile_fit_score=2.5,
            ),
            l_cl.url: FullTextTriageResult(
                is_valid_single_posting_prob=0.99,
                is_open_prob=0.05,
                track="ai_engineering",
                track_confidence=0.9,
                profile_fit_score=4.0,
            ),
            l_no.url: FullTextTriageResult(
                is_valid_single_posting_prob=0.95,
                is_open_prob=0.95,
                phd_required_prob=0.90,
                detected_non_english=True,
                track="ai_engineering",
                track_confidence=0.9,
                profile_fit_score=4.4,
            ),
            l_lo.url: FullTextTriageResult(
                is_valid_single_posting_prob=0.98,
                is_open_prob=0.98,
                track="ai_engineering",
                track_confidence=0.8,
                profile_fit_score=3.1,
            ),
            l_hi.url: FullTextTriageResult(
                is_valid_single_posting_prob=0.98,
                is_open_prob=0.98,
                track="ai_engineering",
                track_confidence=0.95,
                profile_fit_score=4.9,
            ),
        }
    )
    res = run_extraction_pipeline(
        [l_fe, l_cl, l_no, l_lo, l_hi], prof, FakeLLMClient([_EV] * 2), triage_client=triage
    )
    assert (
        res.triage is not None
        and res.triage.pass2_rejected_by_reason == {"closed": 1, "pure_frontend": 1}
        and res.llm_calls == 2
    )
    urls = {c.url for c in res.candidates}
    assert l_fe.url not in urls and l_lo.url not in urls and l_hi.url in urls and l_no.url in urls
    closed = [c for c in res.candidates if c.url == l_cl.url]
    assert len(closed) == 1 and closed[0].open is False


def test_triage_fails_open_and_short_circuits_on_auth_error() -> None:
    prof = _profile(max_llm_extractions=5, concurrency=1)
    leads = [
        make_lead(
            title=f"Junior ML Engineer {i}",
            company=f"Co{i}",
            location="Oslo",
            url=f"https://example.com/jobs/{i}",
            source_id="greenhouse",
            description=f"PyTorch role {i}",
        )
        for i in (1, 2)
    ]

    auth_tr = FakeTriageClient(
        full_by_url={
            leads[0].url: JevAuthenticationError("HTTP 401 rejected"),
            leads[1].url: JevAuthenticationError("should not be called"),
        }
    )
    res = run_extraction_pipeline(leads, prof, FakeLLMClient([_EV] * 2), triage_client=auth_tr)
    assert (
        res.triage is not None
        and res.triage.auth_failed is True
        and res.triage.jev_warning is not None
    )
    assert len(auth_tr.full_calls) == 1 and res.llm_calls == 2 and len(res.candidates) == 2

    tr2 = FakeTriageClient(full_by_url={leads[0].url: JevError("HTTP 529 overloaded")})
    res2 = run_extraction_pipeline(leads, prof, FakeLLMClient([_EV] * 2), triage_client=tr2)
    assert (
        res2.triage is not None
        and res2.triage.auth_failed is False
        and res2.triage.fallback_count == 1
        and res2.llm_calls == 2
    )


def test_zero_extraction_budget_performs_no_triage_or_llm_calls() -> None:
    lead = make_lead(
        title="Junior ML Engineer",
        company="Co",
        location="Oslo",
        url="https://example.com/jobs/zero",
        source_id="greenhouse",
        description="PyTorch role",
    )
    tr, llm = FakeTriageClient(), FakeLLMClient([])
    res = run_extraction_pipeline([lead], _profile(max_llm_extractions=0), llm, triage_client=tr)
    assert tr.full_calls == [] and llm.calls == [] and res.llm_calls == 0 and res.candidates == ()


def test_triage_enforces_bounded_concurrency_in_both_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prof, recorded = _profile(max_llm_extractions=10, concurrency=2), []

    class SpyPool(RealThreadPoolExecutor):
        def __init__(self, max_workers: int | None = None, *a, **kw) -> None:
            recorded.append(max_workers)
            super().__init__(max_workers=max_workers, *a, **kw)

    monkeypatch.setattr(triage_mod, "ThreadPoolExecutor", SpyPool)

    class SyncTriage:
        model, endpoint = "typesafe/jev-1.14", OPENROUTER_DECISIONS_URL

        def __init__(self) -> None:
            self._lock, self._state, self._bar = (
                threading.Lock(),
                {1: [0, 0, 0], 2: [0, 0, 0]},
                {1: threading.Barrier(2), 2: threading.Barrier(2)},
            )

        def _sync(self, p: int, result):
            with self._lock:
                st = self._state[p]
                st[0] += 1
                st[1] = max(st[1], st[0])
                st[2] += 1
                wait = st[2] <= 2
            try:
                if wait:
                    self._bar[p].wait(timeout=3.0)
                    time.sleep(0.02)
                return result
            finally:
                with self._lock:
                    self._state[p][0] -= 1

        def triage_metadata(self, lead, prof):
            return self._sync(1, _META)

        def triage_full_text(self, lead, posting_text, prof):
            return self._sync(2, _FULL)

    leads = [
        make_lead(
            title=f"Graduate Engineer {i}",
            company=f"Co{i}",
            location="Oslo",
            url=f"https://jobs.example.com/post/{i}",
            source_id="finn",
            description="Graduate role",
            needs_page_fetch=True,
        )
        for i in range(6)
    ]
    exp_urls = {l.url for l in leads}

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "GET" and str(req.url) in exp_urls
        idx = req.url.path.rsplit("/", 1)[-1]
        return html_response(
            f"<html><body><main><h1>Graduate Engineer {idx}</h1><p>Location: Oslo, Norway</p><p>Responsibilities: Build ML pipelines with Python.</p></main></body></html>"
        )

    sync_tr = SyncTriage()
    with make_http_client(handler) as client:
        res = run_extraction_pipeline(
            leads, prof, FakeLLMClient([_EV] * 6), http_client=client, triage_client=sync_tr
        )
    assert (
        recorded == [2, 2, 2]
        and sync_tr._state[1][1] == 2
        and sync_tr._state[2][1] == 2
        and res.llm_calls == 6
    )


def test_normal_service_run_routes_zero_keyword_lead_through_jev_triage(tmp_path: Path) -> None:
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    save_profile(_profile(max_llm_extractions=5, concurrency=1), paths.profile_path)
    save_sources(
        SourcesConfig(
            bindeleddet=BindeleddetSourceConfig(enabled=True), finn=FinnSourceConfig(enabled=False)
        ),
        paths.sources_path,
    )
    payload = [
        {
            "id": 999,
            "title": "Utvikler - maskinlæring og analyse",
            "company": {"name": "NorskAI"},
            "locations": [{"name": "Oslo"}],
            "description": "Spennende nyutdannet stilling innen data og modeller i Oslo.",
            "url": "https://bindeleddet.no/jobs/999",
        }
    ]

    def _bind(req: httpx.Request) -> httpx.Response:
        assert req.method == "GET" and str(req.url) == BINDELEDDET_API_URL
        return json_response(payload)

    tr, llm = FakeTriageClient(), FakeLLMClient([_EV])
    svcs = build_default_services(
        RuntimeFactories(
            llm_client_factory=lambda _s: llm,
            triage_client_factory=lambda _s, _p: tr,
            discovery_http_client_factory=lambda: make_http_client(_bind),
        )
    )
    ctx = CLIContext(
        paths=paths,
        secrets=SecretsConfig(openrouter_api_key="sk-or-test"),
        plain=True,
        no_color=True,
        console=build_console(plain=True, no_color=True),
        err_console=build_console(plain=True, no_color=True, stderr=True),
        services=svcs,
    )  # type: ignore[arg-type]
    assert svcs.run_handler is not None
    res = svcs.run_handler(ctx, RunOptions(dry_run=True, no_deliver=True))
    assert any(u.rstrip("/") == "https://bindeleddet.no/jobs/999" for u in tr.full_calls)
    assert len(llm.calls) == 1 and any(
        j.url.rstrip("/") == "https://bindeleddet.no/jobs/999" for j in res.artifact.selected_jobs
    )
