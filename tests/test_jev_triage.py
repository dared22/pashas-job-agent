"""Unit tests for Stage A broad-recall relaxation and Stage A.5 two-pass Jev triage."""

from __future__ import annotations

import threading
from typing import TypeVar

import httpx
import pytest
from pydantic import BaseModel

from job_crawler.extraction import (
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
from job_crawler.sources.brave_search import build_brave_queries
from job_crawler.sources.finn import build_finn_queries

T = TypeVar("T", bound=BaseModel)


class FakeLLMClient:
    """Thread-safe fake Stage B LLM client returning canned PostingEvidence."""

    def __init__(self, evidence_factory=None) -> None:
        self._factory = evidence_factory or (
            lambda _prompt: PostingEvidence(
                open=True,
                lane="ai_engineering",
                seniority="junior",
                skills=("Python", "PyTorch"),
                why="Strong match.",
            )
        )
        self.calls: list[str] = []

    @property
    def model(self) -> str:
        return "fake-gpt"

    @property
    def base_url(self) -> str | None:
        return None

    def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
        self.calls.append(user)
        result = self._factory(user)
        assert isinstance(result, response_model)
        return result


class FakeTriageClient:
    """Thread-safe fake TriageClient keyed by lead URL."""

    def __init__(
        self,
        *,
        meta_by_url: dict[str, MetadataTriageResult | Exception] | None = None,
        full_by_url: dict[str, FullTextTriageResult | Exception] | None = None,
    ) -> None:
        self._meta = dict(meta_by_url or {})
        self._full = dict(full_by_url or {})
        self._lock = threading.Lock()
        self.meta_calls: list[str] = []
        self.full_calls: list[str] = []

    @property
    def model(self) -> str:
        return "typesafe/jev-1.14"

    @property
    def endpoint(self) -> str:
        return "https://openrouter.ai/api/alpha/decisions"

    def triage_metadata(
        self,
        lead: RawLead,
        profile: CandidateProfile,
    ) -> MetadataTriageResult:
        with self._lock:
            self.meta_calls.append(lead.url)
        item = self._meta.get(lead.url)
        if isinstance(item, Exception):
            raise item
        if item is not None:
            return item
        return MetadataTriageResult(
            is_plausible_match_prob=0.85,
            is_senior_or_irrelevant_prob=0.1,
            coarse_track="ai_engineering",
            coarse_track_confidence=0.8,
        )

    def triage_full_text(
        self,
        lead: RawLead,
        posting_text: str,
        profile: CandidateProfile,
    ) -> FullTextTriageResult:
        with self._lock:
            self.full_calls.append(lead.url)
        item = self._full.get(lead.url)
        if isinstance(item, Exception):
            raise item
        if item is not None:
            return item
        return FullTextTriageResult(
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


def _profile(
    *,
    broad_recall: bool = True,
    max_llm_extractions: int = 10,
    max_triage_leads: int = 100,
    max_page_fetches: int = 50,
    concurrency: int = 2,
) -> CandidateProfile:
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
            broad_recall=broad_recall,
            max_triage_leads=max_triage_leads,
            max_page_fetches=max_page_fetches,
            concurrency=concurrency,
            reject_threshold=0.88,
            non_english_reject_threshold=0.95,
            min_fit_score_for_stage_b=2.2,
        ),
    )


def test_broad_recall_expands_finn_and_brave_queries() -> None:
    profile = _profile(broad_recall=True)
    finn_cfg = FinnSourceConfig(enabled=True, max_queries_per_run=20, max_pages_per_query=8)
    assert finn_cfg.max_pages_per_query == 8

    narrow_finn = build_finn_queries(profile, finn_cfg, broad_recall=False)
    broad_finn = build_finn_queries(profile, finn_cfg, broad_recall=True)
    assert "pytorch" not in narrow_finn
    assert "pytorch" in broad_finn
    assert "forecasting" in broad_finn

    narrow_brave = [q.query for q in build_brave_queries(profile, 20, broad_recall=False)]
    broad_brave = [q.query for q in build_brave_queries(profile, 20, broad_recall=True)]
    assert len(broad_brave) > len(narrow_brave)
    assert any("pytorch" in q for q in broad_brave)


def test_prefilter_broad_recall_rescues_zero_keyword_leads_below_keyword_matches() -> None:
    profile = _profile(broad_recall=True)
    leads = [
        RawLead(
            title="Utvikler - maskinlæring og analyse",
            company="Equinor",
            location="Oslo",
            country="NO",
            url="https://finn.no/job/ad/1001",
            source_id="finn",
            description="Spennende nyutdannet stilling innen data og modeller.",
        ),
        RawLead(
            title="Junior ML Engineer",
            company="Cognite",
            location="Oslo",
            country="NO",
            url="https://example.com/jobs/2002",
            source_id="greenhouse",
            description="Work with PyTorch and ML systems.",
        ),
    ]

    strict_res = prefilter_leads_detailed(leads, profile, broad_recall=False)
    assert len(strict_res.shortlist) == 1
    assert strict_res.filtered_keyword_count == 1
    assert strict_res.relaxed_keyword_count == 0

    broad_res = prefilter_leads_detailed(
        leads, profile, broad_recall=True, shortlist_limit=50
    )
    assert len(broad_res.shortlist) == 2
    assert broad_res.filtered_keyword_count == 0
    assert broad_res.relaxed_keyword_count == 1
    # Keyword-matched lead stays ranked ahead of zero-keyword rescued lead.
    assert broad_res.shortlist[0].url == "https://example.com/jobs/2002"
    assert broad_res.shortlist[1].url == "https://finn.no/job/ad/1001"


def test_two_pass_triage_skips_junk_before_fetch_and_never_fetches_twice() -> None:
    profile = _profile(broad_recall=True, max_llm_extractions=5, concurrency=1)
    fetched_urls: list[str] = []

    def http_handler(request: httpx.Request) -> httpx.Response:
        fetched_urls.append(str(request.url))
        html = (
            "<html><body><main>"
            "<h1>Dataingeniør nyutdannet</h1>"
            "<p>Location: Oslo, Norway</p>"
            "<p>Responsibilities: Build data and machine learning pipelines with Python.</p>"
            "<p>Qualifications: BSc or MSc graduate.</p>"
            "</main></body></html>"
        )
        return httpx.Response(200, text=html, headers={"content-type": "text/html"})

    junk_lead = RawLead(
        title="Truck Driver",
        company="Logistics AS",
        location="Oslo",
        country="NO",
        url="https://jobs.example.com/post/truck-1",
        source_id="finn",
        description="Driving heavy vehicles.",
        needs_page_fetch=True,
    )
    good_fetch_lead = RawLead(
        title="Dataingeniør nyutdannet",
        company="Nordic Tech",
        location="Oslo",
        country="NO",
        url="https://jobs.example.com/post/data-2",
        source_id="finn",
        description="Nyutdannet stilling innen data.",
        needs_page_fetch=True,
    )

    triage = FakeTriageClient(
        meta_by_url={
            junk_lead.url: MetadataTriageResult(
                is_plausible_match_prob=0.04,
                is_senior_or_irrelevant_prob=0.95,
                coarse_track=NO_TRACK_MATCH,
                coarse_track_confidence=0.96,
            ),
            good_fetch_lead.url: MetadataTriageResult(
                is_plausible_match_prob=0.89,
                is_senior_or_irrelevant_prob=0.05,
                coarse_track="ai_engineering",
                coarse_track_confidence=0.82,
            ),
        },
        full_by_url={
            good_fetch_lead.url: FullTextTriageResult(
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
    llm = FakeLLMClient()

    with httpx.Client(transport=httpx.MockTransport(http_handler)) as client:
        res = run_extraction_pipeline(
            [junk_lead, good_fetch_lead],
            profile,
            llm,
            http_client=client,
            triage_client=triage,
        )

    assert res.triage is not None
    assert res.triage.pass1_calls == 2
    assert res.triage.pass1_rejected == 1
    # Junk lead was NEVER fetched, and good lead was fetched exactly ONCE (not again in Stage B).
    assert fetched_urls == [good_fetch_lead.url]
    assert res.triage.fetched_count == 1
    assert res.llm_calls == 1
    assert len(res.candidates) == 1
    cand = res.candidates[0]
    assert cand.jev_fit_score == pytest.approx(4.6)
    assert cand.pure_frontend is False
    assert cand.nontechnical_pm is False
    assert cand.jev_exceeds_max_years is False
    assert cand.jev_triage_summary is not None
    assert "fit=4.6/5" in cand.jev_triage_summary


def test_pass2_gates_non_english_conservatism_and_fit_reranking() -> None:
    profile = _profile(broad_recall=True, max_llm_extractions=2, concurrency=2)

    lead_frontend = RawLead(
        title="Junior ML UI Engineer",
        company="WebCo",
        location="Oslo",
        country="NO",
        url="https://example.com/jobs/frontend",
        source_id="greenhouse",
        description="Build React CSS ML dashboards with PyTorch team.",
    )
    lead_closed = RawLead(
        title="Junior AI Engineer",
        company="ClosedCo",
        location="Oslo",
        country="NO",
        url="https://example.com/jobs/closed",
        source_id="greenhouse",
        description="Apply to join our ML engineering team. Sorry, recruitment completed.",
    )
    lead_no_borderline = RawLead(
        title="Utvikler maskinlæring",
        company="NorskAI",
        location="Oslo",
        country="NO",
        url="https://example.com/jobs/norsk",
        source_id="bindeleddet",
        description="Vi søker nyutdannet utvikler med kunnskap om maskinlæring og forskning.",
    )
    lead_low_fit = RawLead(
        title="AI Engineer",
        company="OkayCo",
        location="Oslo",
        country="NO",
        url="https://example.com/jobs/low",
        source_id="greenhouse",
        description="ML engineer role building internal tooling.",
    )
    lead_top_fit = RawLead(
        title="Research Software Graduate",
        company="TopLab",
        location="Oslo",
        country="NO",
        url="https://example.com/jobs/top",
        source_id="greenhouse",
        description="Graduate role working on scientific deep learning.",
    )

    triage = FakeTriageClient(
        full_by_url={
            lead_frontend.url: FullTextTriageResult(
                is_valid_single_posting_prob=0.99,
                is_open_prob=0.98,
                pure_frontend_prob=0.93,  # >= 0.88 -> rejected
                track="ai_engineering",
                track_confidence=0.7,
                profile_fit_score=2.5,
            ),
            lead_closed.url: FullTextTriageResult(
                is_valid_single_posting_prob=0.99,
                is_open_prob=0.05,  # <= 0.12 -> emitted as closed candidate, skips Stage B
                track="ai_engineering",
                track_confidence=0.9,
                profile_fit_score=4.0,
            ),
            lead_no_borderline.url: FullTextTriageResult(
                is_valid_single_posting_prob=0.95,
                is_open_prob=0.95,
                # 0.90 >= 0.88 (English) but < 0.95 (non-English) -> MUST NOT be dropped!
                phd_required_prob=0.90,
                detected_non_english=True,
                track="ai_engineering",
                track_confidence=0.9,
                profile_fit_score=4.4,
            ),
            lead_low_fit.url: FullTextTriageResult(
                is_valid_single_posting_prob=0.98,
                is_open_prob=0.98,
                track="ai_engineering",
                track_confidence=0.8,
                profile_fit_score=3.1,
            ),
            lead_top_fit.url: FullTextTriageResult(
                is_valid_single_posting_prob=0.98,
                is_open_prob=0.98,
                track="ai_engineering",
                track_confidence=0.95,
                profile_fit_score=4.9,
            ),
        }
    )
    llm = FakeLLMClient()

    res = run_extraction_pipeline(
        [lead_frontend, lead_closed, lead_no_borderline, lead_low_fit, lead_top_fit],
        profile,
        llm,
        triage_client=triage,
    )

    assert res.triage is not None
    assert res.triage.pass2_rejected_by_reason == {"closed": 1, "pure_frontend": 1}
    # Stage B budget is 2 -> top_fit (4.9) and no_borderline (4.4) beat low_fit (3.1)!
    assert res.llm_calls == 2
    urls = {c.url for c in res.candidates}
    assert lead_frontend.url not in urls
    assert lead_low_fit.url not in urls
    assert lead_top_fit.url in urls
    assert lead_no_borderline.url in urls
    # Closed lead was recorded as closed VerifiedCandidate without spending Stage B LLM.
    closed_cands = [c for c in res.candidates if c.url == lead_closed.url]
    assert len(closed_cands) == 1
    assert closed_cands[0].open is False


def test_triage_fails_open_and_short_circuits_on_auth_error() -> None:
    profile = _profile(broad_recall=True, max_llm_extractions=5, concurrency=1)
    leads = [
        RawLead(
            title="Junior ML Engineer 1",
            company="Co1",
            location="Oslo",
            country="NO",
            url="https://example.com/jobs/1",
            source_id="greenhouse",
            description="PyTorch role 1",
        ),
        RawLead(
            title="Junior ML Engineer 2",
            company="Co2",
            location="Oslo",
            country="NO",
            url="https://example.com/jobs/2",
            source_id="greenhouse",
            description="PyTorch role 2",
        ),
    ]

    # Auth error on first lead aborts remaining Jev calls but fails open to Stage B.
    auth_triage = FakeTriageClient(
        full_by_url={
            leads[0].url: JevAuthenticationError("HTTP 401 rejected"),
            leads[1].url: JevAuthenticationError("should not be called"),
        }
    )
    llm = FakeLLMClient()
    res = run_extraction_pipeline(leads, profile, llm, triage_client=auth_triage)
    assert res.triage is not None
    assert res.triage.auth_failed is True
    assert res.triage.jev_warning is not None
    assert len(auth_triage.full_calls) == 1
    assert res.llm_calls == 2
    assert len(res.candidates) == 2

    # Transient JevError on one lead fails open without blocking the other.
    transient_triage = FakeTriageClient(
        full_by_url={leads[0].url: JevError("HTTP 529 overloaded")}
    )
    llm2 = FakeLLMClient()
    res2 = run_extraction_pipeline(leads, profile, llm2, triage_client=transient_triage)
    assert res2.triage is not None
    assert res2.triage.auth_failed is False
    assert res2.triage.fallback_count == 1
    assert res2.llm_calls == 2


def test_zero_extraction_budget_performs_no_triage_or_llm_calls() -> None:
    profile = _profile(broad_recall=True, max_llm_extractions=0)
    lead = RawLead(
        title="Junior ML Engineer",
        company="Co",
        location="Oslo",
        country="NO",
        url="https://example.com/jobs/zero",
        source_id="greenhouse",
        description="PyTorch role",
    )
    triage = FakeTriageClient()
    llm = FakeLLMClient()
    res = run_extraction_pipeline([lead], profile, llm, triage_client=triage)
    assert triage.full_calls == []
    assert llm.calls == []
    assert res.llm_calls == 0
    assert res.candidates == ()


def test_triage_enforces_bounded_concurrency_in_both_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    from concurrent.futures import ThreadPoolExecutor as RealThreadPoolExecutor

    import job_crawler.extraction.triage as triage_mod

    profile = _profile(broad_recall=True, max_llm_extractions=10, concurrency=2)
    recorded_max_workers: list[int | None] = []

    class SpyThreadPoolExecutor(RealThreadPoolExecutor):
        def __init__(self, max_workers: int | None = None, *args, **kwargs) -> None:
            recorded_max_workers.append(max_workers)
            super().__init__(max_workers=max_workers, *args, **kwargs)

    monkeypatch.setattr(triage_mod, "ThreadPoolExecutor", SpyThreadPoolExecutor)

    class SynchronizedTriageClient:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._pass1_in_flight = 0
            self.pass1_peak = 0
            self._pass2_in_flight = 0
            self.pass2_peak = 0
            self._pass1_barrier = threading.Barrier(2)
            self._pass2_barrier = threading.Barrier(2)
            self._pass1_entered = 0
            self._pass2_entered = 0

        @property
        def model(self) -> str:
            return "typesafe/jev-1.14"

        @property
        def endpoint(self) -> str:
            return "https://openrouter.ai/api/alpha/decisions"

        def triage_metadata(
            self, lead: RawLead, prof: CandidateProfile
        ) -> MetadataTriageResult:
            with self._lock:
                self._pass1_in_flight += 1
                self.pass1_peak = max(self.pass1_peak, self._pass1_in_flight)
                self._pass1_entered += 1
                should_sync = self._pass1_entered <= 2
            try:
                if should_sync:
                    self._pass1_barrier.wait(timeout=3.0)
                    time.sleep(0.02)
                return MetadataTriageResult(
                    is_plausible_match_prob=0.9,
                    is_senior_or_irrelevant_prob=0.05,
                    coarse_track="ai_engineering",
                    coarse_track_confidence=0.9,
                )
            finally:
                with self._lock:
                    self._pass1_in_flight -= 1

        def triage_full_text(
            self, lead: RawLead, posting_text: str, prof: CandidateProfile
        ) -> FullTextTriageResult:
            with self._lock:
                self._pass2_in_flight += 1
                self.pass2_peak = max(self.pass2_peak, self._pass2_in_flight)
                self._pass2_entered += 1
                should_sync = self._pass2_entered <= 2
            try:
                if should_sync:
                    self._pass2_barrier.wait(timeout=3.0)
                    time.sleep(0.02)
                return FullTextTriageResult(
                    is_valid_single_posting_prob=0.98,
                    is_open_prob=0.98,
                    track="ai_engineering",
                    track_confidence=0.92,
                    seniority="junior",
                    seniority_confidence=0.9,
                    profile_fit_score=4.5,
                    profile_fit_confidence=0.85,
                )
            finally:
                with self._lock:
                    self._pass2_in_flight -= 1

    leads = [
        RawLead(
            title=f"Graduate Engineer {i}",
            company=f"Co{i}",
            location="Oslo",
            country="NO",
            url=f"https://jobs.example.com/post/{i}",
            source_id="finn",
            description="Graduate role",
            needs_page_fetch=True,
        )
        for i in range(6)
    ]

    def http_handler(request: httpx.Request) -> httpx.Response:
        idx = request.url.path.rsplit("/", 1)[-1]
        html = (
            f"<html><body><main><h1>Graduate Engineer {idx}</h1>"
            "<p>Location: Oslo, Norway</p>"
            "<p>Responsibilities: Build ML pipelines with Python.</p>"
            "</main></body></html>"
        )
        return httpx.Response(200, text=html, headers={"content-type": "text/html"})

    sync_triage = SynchronizedTriageClient()
    llm = FakeLLMClient()
    with httpx.Client(transport=httpx.MockTransport(http_handler)) as client:
        res = run_extraction_pipeline(
            leads, profile, llm, http_client=client, triage_client=sync_triage
        )

    # Pass 1 metadata triage, concurrent page fetch, and Pass 2 full-text triage all cap at 2.
    assert recorded_max_workers == [2, 2, 2]
    assert sync_triage.pass1_peak == 2
    assert sync_triage.pass2_peak == 2
    assert res.llm_calls == 6


def test_normal_service_run_routes_zero_keyword_lead_through_jev_triage(tmp_path) -> None:
    from job_crawler.cli.app import CLIContext, RunOptions
    from job_crawler.cli.services import RuntimeFactories, build_default_services
    from job_crawler.cli.theme import build_console
    from job_crawler.config.loader import save_profile, save_sources
    from job_crawler.config.paths import resolve_paths
    from job_crawler.config.secrets import SecretsConfig
    from job_crawler.models.source import BindeleddetSourceConfig, SourcesConfig

    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    profile = _profile(broad_recall=True, max_llm_extractions=5, concurrency=1)
    sources = SourcesConfig(
        bindeleddet=BindeleddetSourceConfig(enabled=True),
        finn=FinnSourceConfig(enabled=False),
    )
    save_profile(profile, paths.profile_path)
    save_sources(sources, paths.sources_path)

    bindeleddet_payload = [
        {
            "id": 999,
            "title": "Utvikler - maskinlæring og analyse",
            "company": {"name": "NorskAI"},
            "locations": [{"name": "Oslo"}],
            "description": "Spennende nyutdannet stilling innen data og modeller i Oslo.",
            "url": "https://bindeleddet.no/jobs/999",
        }
    ]
    triage = FakeTriageClient()
    llm = FakeLLMClient()

    def discovery_client_factory() -> httpx.Client:
        return httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, json=bindeleddet_payload)
            )
        )

    services = build_default_services(
        RuntimeFactories(
            llm_client_factory=lambda _s: llm,
            triage_client_factory=lambda _s, _p: triage,
            discovery_http_client_factory=discovery_client_factory,
        )
    )
    ctx = CLIContext(
        paths=paths,
        secrets=SecretsConfig(openrouter_api_key="sk-or-test"),  # type: ignore[arg-type]
        plain=True,
        no_color=True,
        console=build_console(plain=True, no_color=True),
        err_console=build_console(plain=True, no_color=True, stderr=True),
        services=services,
    )
    assert services.run_handler is not None
    run_result = services.run_handler(ctx, RunOptions(dry_run=True, no_deliver=True))

    assert any(u.rstrip("/") == "https://bindeleddet.no/jobs/999" for u in triage.full_calls)
    assert len(llm.calls) == 1
    assert any(
        j.url.rstrip("/") == "https://bindeleddet.no/jobs/999"
        for j in run_result.artifact.selected_jobs
    )
