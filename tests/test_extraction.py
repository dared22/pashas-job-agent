"""Mocked unit tests for Stage A prefilter and Stage B fetcher/LLM evidence extraction."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import TypeVar

import httpx
import pytest
from pydantic import BaseModel

from job_crawler.extraction import (
    EVIDENCE_SYSTEM_PROMPT,
    canonicalize_url,
    compute_lead_content_hash,
    detect_closed_posting,
    extract_lead_evidence,
    extract_verified_candidates,
    fetch_posting_page,
    html_to_text,
    is_obvious_senior_title,
    is_public_ip,
    load_suppressed_urls,
    prefilter_leads,
    prefilter_leads_detailed,
    run_extraction_pipeline,
    validate_fetch_url,
)
from job_crawler.extraction.fetcher import _PublicOnlyNetworkBackend
from job_crawler.models import (
    CandidateProfile,
    EmployerTarget,
    GeographyConfig,
    HardGatesConfig,
    LimitsConfig,
    PostingEvidence,
    RawLead,
    SkillSignal,
    TrackConfig,
)

T = TypeVar("T", bound=BaseModel)


class FakeLLMClient:
    """Deterministic fake LLMClient recording prompts and returning canned evidence."""

    def __init__(
        self,
        responses: list[PostingEvidence | Exception],
        *,
        model: str = "fake-gpt",
        base_url: str | None = None,
    ) -> None:
        self._responses = list(responses)
        self._model = model
        self._base_url = base_url
        self.calls: list[tuple[str, str, type[BaseModel]]] = []

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str | None:
        return self._base_url

    def complete_json(
        self,
        system: str,
        user: str,
        response_model: type[T],
    ) -> T:
        self.calls.append((system, user, response_model))
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        assert isinstance(next_item, response_model)
        return next_item


def _profile(
    *,
    exclude_senior_titles: bool = True,
    max_llm_extractions: int = 50,
    remote_ok: bool = True,
) -> CandidateProfile:
    return CandidateProfile(
        tracks=(
            TrackConfig(
                id="climate_ml",
                name="Climate ML",
                icon="🌍",
                description="Weather and climate forecasting with deep learning",
                title_keywords=("climate ml", "forecasting scientist"),
                body_keywords=("forecasting", "time series", "pytorch"),
                search_queries=("climate ml intern",),
            ),
            TrackConfig(
                id="ai_engineering",
                name="AI Engineering",
                icon="🤖",
                description="Applied ML systems",
                title_keywords=("ai engineer", "ml engineer"),
                body_keywords=("machine learning", "llm", "cuda"),
                search_queries=("ai engineer graduate",),
            ),
        ),
        skill_signals=(
            SkillSignal(label="PyTorch", terms=("pytorch",), points=5),
            SkillSignal(label="Python", terms=("python",), points=3),
        ),
        geography=GeographyConfig(
            primary_countries=("NO", "NL"),
            secondary_countries=("UK",),
            remote_ok=remote_ok,
        ),
        hard_gates=HardGatesConfig(exclude_senior_titles=exclude_senior_titles),
        priority_employers=(
            EmployerTarget(name="Cognite", aliases=("Cognite AS",), markets=("NO",)),
        ),
        limits=LimitsConfig(max_llm_extractions=max_llm_extractions),
    )


def test_canonicalize_url_and_ledger_suppression(tmp_path: Path) -> None:
    assert (
        canonicalize_url("https://www.example.com/jobs/123/?utm_source=x&gh_src=y&role=ml")
        == "https://example.com/jobs/123?role=ml"
    )
    assert (
        canonicalize_url("https://no.linkedin.com/jobs/view/ml-intern-987654/?trk=abc")
        == "https://linkedin.com/jobs/view/987654"
    )
    assert (
        canonicalize_url("https://www.finn.no/job/fulltime/ad.html?finnkode=555111")
        == "https://finn.no/job/ad/555111"
    )
    assert canonicalize_url("https://bindeleddet.no/jobs/42/") == "https://bindeleddet.no/jobs/42"
    assert canonicalize_url("javascript:alert(1)") == ""
    assert canonicalize_url("file:///etc/passwd") == ""

    ledger_path = tmp_path / "jobs.json"
    ledger_path.write_text(
        json.dumps(
            {
                "version": 2,
                "jobs": {
                    "https://example.com/reported": {
                        "url": "https://example.com/reported",
                        "alternate_urls": ["https://no.linkedin.com/jobs/view/role-111"],
                        "status": "reported",
                    },
                    "https://example.com/legacy": {
                        "url": "https://example.com/legacy",
                        "status": "legacy_seen",
                    },
                    "https://example.com/pending": {
                        "url": "https://example.com/pending",
                        "status": "pending_delivery",
                    },
                    "https://example.com/unreported": {
                        "url": "https://example.com/unreported",
                        "status": "eligible_unreported",
                    },
                    "https://example.com/rejected": {
                        "url": "https://example.com/rejected",
                        "status": "rejected",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    suppressed = load_suppressed_urls(ledger_path)
    assert "https://example.com/reported" in suppressed
    assert "https://linkedin.com/jobs/view/111" in suppressed
    assert "https://example.com/legacy" in suppressed
    assert "https://example.com/pending" in suppressed
    assert "https://example.com/unreported" not in suppressed
    assert "https://example.com/rejected" not in suppressed

    # Fallback to seen_jobs.json when jobs.json is absent
    legacy_path = tmp_path / "seen_jobs.json"
    legacy_path.write_text(
        json.dumps(["https://bindeleddet.no/jobs/99/"]),
        encoding="utf-8",
    )
    legacy_suppressed = load_suppressed_urls(
        ledger_path=tmp_path / "missing_jobs.json",
        legacy_seen_path=legacy_path,
    )
    assert "https://bindeleddet.no/jobs/99" in legacy_suppressed


def test_senior_title_detection() -> None:
    for senior in (
        "Senior ML Engineer",
        "Sr. Research Scientist",
        "Staff AI Engineer",
        "Principal Scientist",
        "Team Lead - Machine Learning",
        "Head of AI",
        "VP of Engineering",
        "Vice President Data",
    ):
        assert is_obvious_senior_title(senior) is True, senior

    for early in (
        "ML Engineer Intern",
        "Graduate AI Engineer",
        "Junior Forecasting Scientist",
        "Leading Lab Research Intern",
    ):
        assert is_obvious_senior_title(early) is False, early


def test_prefilter_suppresses_filters_ranks_and_caps_shortlist() -> None:
    profile = _profile(exclude_senior_titles=True, max_llm_extractions=2)
    ledger = {
        "version": 2,
        "jobs": {
            "https://example.no/already-reported": {"status": "reported"},
            "https://example.no/in-flight": {"status": "pending_delivery"},
            "https://example.no/old-seen": {"status": "legacy_seen"},
            "https://example.no/retry-me": {"status": "eligible_unreported"},
        },
    }

    leads = [
        # Suppressed by ledger
        RawLead(
            title="Climate ML Intern",
            company="Cognite",
            country="NO",
            url="https://example.no/already-reported?utm_source=test",
            source_id="gh",
            description="PyTorch forecasting",
        ),
        RawLead(
            title="Climate ML Intern",
            company="Cognite",
            country="NO",
            url="https://example.no/in-flight",
            source_id="gh",
            description="PyTorch forecasting",
        ),
        RawLead(
            title="Climate ML Intern",
            company="Cognite",
            country="NO",
            url="https://example.no/old-seen",
            source_id="gh",
            description="PyTorch forecasting",
        ),
        # Filtered by country (US not in NO, NL, UK)
        RawLead(
            title="Climate ML Intern",
            company="USCorp",
            location="San Francisco, CA",
            country="US",
            url="https://example.com/us-role",
            source_id="gh",
            description="PyTorch forecasting",
        ),
        # Filtered by senior title
        RawLead(
            title="Senior Climate ML Engineer",
            company="Nordic AI",
            country="NO",
            url="https://example.no/senior",
            source_id="gh",
            description="PyTorch forecasting",
        ),
        # Filtered by no track keyword overlap
        RawLead(
            title="Office Waiter",
            company="Cafe",
            country="NO",
            url="https://example.no/waiter",
            source_id="gh",
            description="Serve coffee in Oslo.",
        ),
        # Survivor 1 (secondary country UK)
        RawLead(
            title="AI Engineer Graduate",
            company="LondonStartup",
            country="UK",
            url="https://example.uk/grad-ai",
            source_id="lever",
            description="Machine learning with Python",
        ),
        # Survivor 2 (primary country NO + priority employer Cognite -> should rank #1)
        # Also duplicated with a poorer Brave lead to verify merge prefers richer lead.
        RawLead(
            title="Climate ML Intern",
            company="",
            country="NO",
            url="https://example.no/retry-me?utm_campaign=brave",
            source_id="brave_search:no",
            description="forecasting snippet",
            needs_page_fetch=True,
        ),
        RawLead(
            title="Climate ML Intern",
            company="Cognite",
            country="NO",
            url="https://example.no/retry-me",
            source_id="bindeleddet",
            description="Full forecasting and time series PyTorch role in Oslo.",
            needs_page_fetch=False,
        ),
        # Survivor 3 (primary country NL -> should rank #2, pushing UK role out due to cap=2)
        RawLead(
            title="ML Engineer Intern",
            company="AmsterdamLab",
            country="NL",
            url="https://example.nl/ml-intern",
            source_id="gh",
            description="CUDA and LLM systems with PyTorch",
        ),
    ]

    result = prefilter_leads_detailed(leads, profile, ledger=ledger)
    assert result.suppressed_count == 3
    assert result.filtered_country_count == 1
    assert result.filtered_senior_count == 1
    assert result.filtered_keyword_count == 1
    assert result.deduplicated_count == 1
    assert result.truncated_count == 1
    assert len(result.shortlist) == 2

    # Priority employer in primary country NO ranked first, with merged full text retained
    assert result.shortlist[0].url == "https://example.no/retry-me"
    assert result.shortlist[0].needs_page_fetch is False
    assert result.shortlist[0].company == "Cognite"
    assert result.shortlist[1].url == "https://example.nl/ml-intern"

    # When exclude_senior_titles=False, senior roles are NOT filtered out
    allow_senior_profile = _profile(exclude_senior_titles=False)
    allowed = prefilter_leads(
        [
            RawLead(
                title="Senior Climate ML Engineer",
                company="Nordic AI",
                country="NO",
                url="https://example.no/senior",
                source_id="gh",
                description="PyTorch forecasting",
            )
        ],
        allow_senior_profile,
    )
    assert len(allowed) == 1


def test_fetcher_validates_schemes_follows_safe_redirects_and_detects_closed() -> None:
    with pytest.raises(ValueError):
        validate_fetch_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        validate_fetch_url("ftp://example.com/job")
    with pytest.raises(ValueError):
        validate_fetch_url("javascript:alert(1)")
    assert validate_fetch_url("https://example.com/job/1") == "https://example.com/job/1"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://example.no/redirect":
            return httpx.Response(302, headers={"Location": "/jobs/open"})
        if url == "https://example.no/jobs/open":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                text=(
                    "<html><head><style>body{}</style><script>bad()</script></head>"
                    "<body><h1>ML Intern</h1><p>Work with PyTorch &amp; Python.</p></body></html>"
                ),
            )
        if url == "https://example.no/jobs/closed":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text="<html><body><p>Sorry, we are no longer accepting applications.</p></body></html>",
            )
        if url == "https://example.no/bad-redirect":
            return httpx.Response(302, headers={"Location": "file:///etc/passwd"})
        if url == "https://example.no/missing":
            return httpx.Response(404, text="Not found")
        if url == "https://example.no/pdf":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/pdf"},
                content=b"%PDF-1.4",
            )
        return httpx.Response(500, text="error")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ok_page = fetch_posting_page("https://example.no/redirect", client=client)
        assert ok_page.ok is True
        assert ok_page.status_code == 200
        assert ok_page.final_url == "https://example.no/jobs/open"
        assert ok_page.text == "ML Intern Work with PyTorch & Python."
        assert ok_page.is_closed is False

        closed_page = fetch_posting_page("https://example.no/jobs/closed", client=client)
        assert closed_page.ok is True
        assert closed_page.is_closed is True
        assert closed_page.closed_phrase == "no longer accepting applications"

        unsafe_redirect = fetch_posting_page("https://example.no/bad-redirect", client=client)
        assert unsafe_redirect.ok is False
        assert "Unsafe redirect" in (unsafe_redirect.error or "")

        missing_page = fetch_posting_page("https://example.no/missing", client=client)
        assert missing_page.ok is False
        assert missing_page.status_code == 404
        assert missing_page.is_closed is True

        pdf_page = fetch_posting_page("https://example.no/pdf", client=client)
        assert pdf_page.ok is False
        assert "Unsupported content-type" in (pdf_page.error or "")

        unsafe_direct = fetch_posting_page("file:///etc/passwd", client=client)
        assert unsafe_direct.ok is False

    assert html_to_text("<p>Hello</p><script>x</script><p>World</p>") == "Hello World"
    assert detect_closed_posting("This role has been filled.") == "role has been filled"
    assert detect_closed_posting("Beklager, annonsen er utløpt.") == "annonsen er utløpt"
    assert detect_closed_posting("Denne stillingen er besatt.") == "stillingen er besatt"
    assert (
        detect_closed_posting("Søknadsfristen er utløpt for denne stillingen.")
        == "søknadsfristen er utløpt"
    )


def test_evidence_extraction_preserves_nulls_and_verifies_only_inspected_text() -> None:
    profile = _profile()
    sparse_evidence = PostingEvidence(
        open=True,
        deadline=None,
        rolling=None,
        phd_required=None,
        security_clearance=None,
        years_required=None,
        seniority="internship",
        lane="climate_ml",
        skills=None,
        language_requirement=None,
        work_authorization=None,
        compensation=None,
        compensation_basis=None,
        why="Explicitly focuses on PyTorch climate forecasting for interns.",
    )
    hallucinated_lane_evidence = PostingEvidence(
        open=True,
        lane="nonexistent_track",
        skills=("PyTorch", "Python"),
        compensation="NOK 650,000",
        compensation_basis="employer_disclosed",
    )

    llm = FakeLLMClient([sparse_evidence, hallucinated_lane_evidence])

    # 1. Lead with full text already present -> verified via LLM, missing fields stay None
    direct_lead = RawLead(
        title="Climate ML Intern",
        company="Cognite",
        location="Oslo",
        country="NO",
        url="https://example.no/jobs/1",
        source_id="greenhouse:cognite",
        description="Join our Oslo team building PyTorch climate forecasting models.",
        needs_page_fetch=False,
    )
    cand1, used_llm1 = extract_lead_evidence(direct_lead, profile, llm)
    assert used_llm1 is True
    assert cand1.evidence_verified is True
    assert cand1.lane == "climate_ml"
    assert cand1.skills is None
    assert cand1.rolling is None
    assert cand1.phd_required is None
    assert cand1.compensation is None
    assert cand1.compensation_source_url is None
    assert "MUST return null" in llm.calls[0][0]
    assert llm.calls[0][0] == EVIDENCE_SYSTEM_PROMPT
    assert "climate_ml" in llm.calls[0][1]

    # 2. Lead requiring page fetch -> HTTP 200 fetched, unknown lane stripped to None,
    #    disclosed compensation gets compensation_source_url
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://careers.example.nl/jobs/2":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    "<html><body><h1>AI Engineer Intern</h1>"
                    "<p>About the role: Location: Amsterdam, Netherlands. "
                    "Salary NOK 650,000. Requirements: PyTorch and Python.</p></body></html>"
                ),
            )
        if str(request.url) == "https://careers.example.nl/jobs/404":
            return httpx.Response(404, text="Not Found")
        if str(request.url) == "https://careers.example.nl/jobs/closed":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text="<html><body><p>This position is closed.</p></body></html>",
            )
        return httpx.Response(500, text="error")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        brave_lead = RawLead(
            title="AI Engineer Intern",
            company="DutchAI",
            location="Amsterdam",
            country="NL",
            url="https://careers.example.nl/jobs/2",
            source_id="brave_search:nl",
            description="short snippet only",
            needs_page_fetch=True,
        )
        cand2, used_llm2 = extract_lead_evidence(brave_lead, profile, llm, http_client=client)
        assert used_llm2 is True
        assert cand2.evidence_verified is True
        assert cand2.lane is None  # hallucinated track ID rejected
        assert cand2.skills == ("PyTorch", "Python")
        assert cand2.compensation == "NOK 650,000"
        assert cand2.compensation_source_url == "https://careers.example.nl/jobs/2"

        # 3. Failed page fetch -> evidence_verified MUST stay False and LLM is NOT called
        failed_lead = RawLead(
            title="Missing Role",
            company="DutchAI",
            country="NL",
            url="https://careers.example.nl/jobs/404",
            source_id="brave_search:nl",
            description="snippet",
            needs_page_fetch=True,
        )
        cand3, used_llm3 = extract_lead_evidence(failed_lead, profile, llm, http_client=client)
        assert used_llm3 is False
        assert cand3.evidence_verified is False
        assert cand3.open is False

        # 4. Closed page -> confirmed closed deterministically without calling LLM
        closed_lead = RawLead(
            title="Closed Role",
            company="DutchAI",
            country="NL",
            url="https://careers.example.nl/jobs/closed",
            source_id="brave_search:nl",
            needs_page_fetch=True,
        )
        cand4, used_llm4 = extract_lead_evidence(closed_lead, profile, llm, http_client=client)
        assert used_llm4 is False
        assert cand4.evidence_verified is True
        assert cand4.open is False

    # 5. Empty description with needs_page_fetch=False -> NOT verified, no LLM call
    empty_lead = RawLead(
        title="Empty Desc",
        company="NoText",
        country="NO",
        url="https://example.no/empty",
        source_id="gh",
        description="",
        needs_page_fetch=False,
    )
    cand5, used_llm5 = extract_lead_evidence(empty_lead, profile, llm)
    assert used_llm5 is False
    assert cand5.evidence_verified is False
    assert len(llm.calls) == 2


def test_extract_verified_candidates_isolates_llm_errors_and_enforces_budget() -> None:
    profile = _profile(max_llm_extractions=2)
    llm = FakeLLMClient(
        [
            RuntimeError("temporary LLM outage"),
            PostingEvidence(open=True, lane="climate_ml", seniority="internship"),
        ]
    )
    leads = [
        RawLead(
            title=f"Climate ML Intern {idx}",
            company="Cognite",
            country="NO",
            url=f"https://example.no/jobs/{idx}",
            source_id="gh",
            description="PyTorch climate forecasting role",
        )
        for idx in range(3)
    ]

    candidates = extract_verified_candidates(leads, profile, llm)
    assert len(llm.calls) == 2
    assert len(candidates) == 2
    assert candidates[0].evidence_verified is False  # LLM error isolated
    assert candidates[1].evidence_verified is True
    assert candidates[1].lane == "climate_ml"


def test_run_extraction_pipeline_end_to_end_stage_a_and_b() -> None:
    profile = _profile(max_llm_extractions=5)
    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("PyTorch", "Python"),
            ),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body><h1>Climate ML Intern</h1>"
                "<p>About the role: Join our Oslo team building PyTorch forecasting models. "
                "Requirements: Python and PyTorch.</p></body></html>"
            ),
        )

    leads = [
        RawLead(
            title="Senior Climate ML Lead",
            company="Cognite",
            country="NO",
            url="https://example.no/senior",
            source_id="gh",
            description="PyTorch forecasting",
        ),
        RawLead(
            title="Climate ML Intern",
            company="Cognite",
            country="NO",
            url="https://example.no/live-brave-hit",
            source_id="brave_search:no",
            description="PyTorch climate forecasting snippet",
            needs_page_fetch=True,
        ),
    ]

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = run_extraction_pipeline(leads, profile, llm, http_client=client)

    assert result.prefilter.filtered_senior_count == 1
    assert len(result.prefilter.shortlist) == 1
    assert result.llm_calls == 1
    assert result.verified_count == 1
    assert result.unverified_count == 0
    assert result.candidates[0].evidence_verified is True
    assert result.candidates[0].lane == "climate_ml"


def test_fetcher_ssrf_blocks_credentials_private_ips_and_dns_rebinding() -> None:
    assert is_public_ip("93.184.216.34") is True
    assert is_public_ip("127.0.0.1") is False
    assert is_public_ip("::1") is False
    assert is_public_ip("::ffff:127.0.0.1") is False
    assert is_public_ip("10.0.0.5") is False
    assert is_public_ip("169.254.169.254") is False

    for bad_url in (
        "https://user:pass@example.com/jobs/1",
        "http://127.0.0.1/jobs/1",
        "http://[::1]/jobs/1",
        "http://10.0.0.1/jobs/1",
        "http://192.168.1.10/jobs/1",
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost/jobs/1",
        "https://api.service.internal/jobs/1",
        "http://redis/jobs/1",
    ):
        with pytest.raises(ValueError):
            validate_fetch_url(bad_url)

    # DNS resolution to a private IP on initial request or redirect target must block
    # BEFORE any request hits that destination.
    called_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        if str(request.url) == "https://public.example.com/jobs/1":
            return httpx.Response(302, headers={"Location": "https://rebind.example.com/internal"})
        return httpx.Response(200, text="<p>secret internal data</p>")

    def fake_dns(host: str, port: int) -> list[str]:
        if host == "public.example.com":
            return ["93.184.216.34"]
        if host == "rebind.example.com":
            return ["169.254.169.254"]
        return ["127.0.0.1"]

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        blocked_initial = fetch_posting_page(
            "https://internal-dns.example.com/jobs/1",
            client=client,
            dns_resolver=fake_dns,
        )
        assert blocked_initial.ok is False
        assert "non-public" in (blocked_initial.error or "").lower()
        assert called_urls == []

        blocked_redirect = fetch_posting_page(
            "https://public.example.com/jobs/1",
            client=client,
            dns_resolver=fake_dns,
        )
        assert blocked_redirect.ok is False
        assert "non-public" in (blocked_redirect.error or "").lower()
        assert called_urls == ["https://public.example.com/jobs/1"]

    # Connection-time backend itself rejects non-public resolved IPs.
    backend = _PublicOnlyNetworkBackend(resolver=lambda host, port: ["10.1.2.3"])
    with pytest.raises(Exception, match="non-public"):
        backend.connect_tcp("sneaky.example.com", 443)


def test_fetcher_streaming_enforces_byte_limit_and_time_budget() -> None:
    chunks_yielded = 0
    stream_closed = False

    class CountingStream(httpx.SyncByteStream):
        def __iter__(self):
            nonlocal chunks_yielded
            for _ in range(100):
                chunks_yielded += 1
                yield b"<p>" + (b"a" * 100) + b"</p>"

        def close(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            stream=CountingStream(),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        page = fetch_posting_page(
            "https://example.no/jobs/huge",
            client=client,
            max_bytes=250,
        )

    assert page.ok is True
    assert page.truncated is True
    assert stream_closed is True
    assert chunks_yielded <= 4  # stopped streaming immediately after hitting max_bytes

    # Time budget cutoff during streaming
    ticks = iter([0.0, 0.1, 2.0, 3.0])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        timed_out = fetch_posting_page(
            "https://example.no/jobs/slow",
            client=client,
            timeout=1.0,
            time_fn=lambda: next(ticks, 5.0),
        )
    assert timed_out.ok is False
    assert "time budget" in (timed_out.error or "").lower()


def test_malformed_redirect_location_does_not_abort_remaining_leads() -> None:
    profile = _profile()
    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("PyTorch",),
            )
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://example.no/jobs/bad-loc":
            return httpx.Response(302, headers={"Location": "http://[malformed"})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body><h1>Climate ML Intern</h1>"
                "<p>About the role: Join our Oslo team building PyTorch forecasting models.</p>"
                "</body></html>"
            ),
        )

    leads = [
        RawLead(
            title="Climate ML Intern Broken Redirect",
            company="BrokenCo",
            country="NO",
            url="https://example.no/jobs/bad-loc",
            source_id="brave_search:no",
            needs_page_fetch=True,
        ),
        RawLead(
            title="Climate ML Intern",
            company="GoodCo",
            country="NO",
            url="https://example.no/jobs/good",
            source_id="brave_search:no",
            needs_page_fetch=True,
        ),
    ]

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        candidates = extract_verified_candidates(leads, profile, llm, http_client=client)

    assert len(candidates) == 2
    assert candidates[0].evidence_verified is False
    assert candidates[1].evidence_verified is True
    assert candidates[1].lane == "climate_ml"
    assert len(llm.calls) == 1


def test_evidence_rejects_generic_careers_homepage_signin_all_null_and_truncated() -> None:
    profile = _profile()
    # Provide one all-null response for the direct lead check; fetched generic/auth/truncated
    # pages must NOT even consume an LLM call.
    llm = FakeLLMClient([PostingEvidence()])

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://acme.example.com/jobs/expired-id":
            return httpx.Response(302, headers={"Location": "/careers"})
        if url == "https://acme.example.com/careers":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    "<html><body><h1>Careers at Acme</h1>"
                    "<p>Explore our culture, values, benefits, and open departments.</p>"
                    "</body></html>"
                ),
            )
        if url == "https://acme.example.com/jobs/auth":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text="<html><body><p>Please sign in to view this job posting.</p></body></html>",
            )
        if url == "https://acme.example.com/jobs/giant":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text="<html><body><h1>Climate ML Intern</h1><p>" + ("Oslo PyTorch " * 200) + "</p></body></html>",
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        # 1. Expired job redirecting to generic careers homepage -> unverified, no LLM call
        generic_lead = RawLead(
            title="Climate ML Intern",
            company="Acme",
            country="NO",
            url="https://acme.example.com/jobs/expired-id",
            source_id="brave_search:no",
            needs_page_fetch=True,
        )
        c_generic, used = extract_lead_evidence(generic_lead, profile, llm, http_client=client)
        assert used is False
        assert c_generic.evidence_verified is False

        # 2. Sign-in wall -> unverified, no LLM call
        auth_lead = RawLead(
            title="Climate ML Intern",
            company="Acme",
            country="NO",
            url="https://acme.example.com/jobs/auth",
            source_id="brave_search:no",
            needs_page_fetch=True,
        )
        c_auth, used = extract_lead_evidence(auth_lead, profile, llm, http_client=client)
        assert used is False
        assert c_auth.evidence_verified is False

        # 3. Truncated fetched page -> unverified, no LLM call
        giant_lead = RawLead(
            title="Climate ML Intern",
            company="Acme",
            country="NO",
            url="https://acme.example.com/jobs/giant",
            source_id="brave_search:no",
            needs_page_fetch=True,
        )
        c_trunc, used = extract_lead_evidence(
            giant_lead,
            profile,
            llm,
            http_client=client,
            max_response_bytes=300,
        )
        assert used is False
        assert c_trunc.evidence_verified is False

    # 4. Prompt-truncated direct posting -> unverified, no LLM call
    oversized_direct = RawLead(
        title="Climate ML Intern",
        company="Acme",
        country="NO",
        url="https://acme.example.com/jobs/long-direct",
        source_id="gh",
        description="Oslo PyTorch forecasting. " * 200,
        needs_page_fetch=False,
    )
    c_prompt_trunc, used = extract_lead_evidence(
        oversized_direct,
        profile,
        llm,
        max_prompt_text_chars=200,
    )
    assert used is False
    assert c_prompt_trunc.evidence_verified is False

    # 5. All-null PostingEvidence from LLM -> MUST remain evidence_verified=False
    direct_lead = RawLead(
        title="Climate ML Intern",
        company="Acme",
        country="NO",
        url="https://acme.example.com/jobs/all-null",
        source_id="gh",
        description="Climate ML Intern in Oslo using PyTorch.",
        needs_page_fetch=False,
    )
    c_null, used = extract_lead_evidence(direct_lead, profile, llm)
    assert used is True
    assert c_null.evidence_verified is False


def test_stage_b_filters_ambiguous_web_lead_resolving_outside_target_geography() -> None:
    profile = _profile()
    llm = FakeLLMClient([])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body><h1>Climate ML Intern</h1>"
                "<p>Location: San Francisco, CA, United States. Build PyTorch models.</p>"
                "</body></html>"
            ),
        )

    ambiguous_brave = RawLead(
        title="Climate ML Intern",
        company="",
        location="",
        country=None,
        url="https://careers.example.com/jobs/us-hidden",
        source_id="brave_search:no",
        description="Build PyTorch forecasting models.",
        needs_page_fetch=True,
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = run_extraction_pipeline([ambiguous_brave], profile, llm, http_client=client)

    assert len(result.prefilter.shortlist) == 1
    assert result.filtered_geography_count == 1
    assert result.candidates == ()
    assert result.llm_calls == 0


def test_prefilter_hash_aware_suppression_reconsiders_changed_reported_postings() -> None:
    profile = _profile()
    unchanged_lead = RawLead(
        title="Climate ML Intern",
        company="Cognite",
        location="Oslo",
        country="NO",
        url="https://example.no/jobs/unchanged",
        source_id="gh",
        description="Original PyTorch forecasting description.",
    )
    changed_before = RawLead(
        title="Climate ML Intern",
        company="Cognite",
        location="Oslo",
        country="NO",
        url="https://example.no/jobs/changed",
        source_id="gh",
        description="Old PyTorch forecasting description.",
    )
    changed_now = changed_before.model_copy(
        update={"description": "Updated PyTorch time series forecasting requirements."}
    )
    pending_lead = RawLead(
        title="Climate ML Intern",
        company="Cognite",
        location="Oslo",
        country="NO",
        url="https://example.no/jobs/pending",
        source_id="gh",
        description="Changed text while pending delivery must still be suppressed.",
    )
    needs_fetch_reported = RawLead(
        title="Climate ML Intern",
        company="Cognite",
        location="Oslo",
        country="NO",
        url="https://example.no/jobs/needs-fetch",
        source_id="brave_search:no",
        description="Short snippet about PyTorch forecasting.",
        needs_page_fetch=True,
    )

    ledger = {
        "version": 2,
        "jobs": {
            "https://example.no/jobs/unchanged": {
                "status": "reported",
                "content_hash": compute_lead_content_hash(unchanged_lead),
            },
            "https://example.no/jobs/changed": {
                "status": "reported",
                "content_hash": compute_lead_content_hash(changed_before),
            },
            "https://example.no/jobs/pending": {
                "status": "pending_delivery",
                "content_hash": "oldhash",
            },
            "https://example.no/jobs/needs-fetch": {
                "status": "reported",
                "content_hash": "prior-full-body-hash",
            },
        },
    }

    result = prefilter_leads_detailed(
        [unchanged_lead, changed_now, pending_lead, needs_fetch_reported],
        profile,
        ledger=ledger,
    )
    surviving_urls = {lead.url for lead in result.shortlist}
    assert result.suppressed_count == 2  # unchanged + pending_delivery
    assert "https://example.no/jobs/unchanged" not in surviving_urls
    assert "https://example.no/jobs/pending" not in surviving_urls
    assert "https://example.no/jobs/changed" in surviving_urls
    assert "https://example.no/jobs/needs-fetch" in surviving_urls


def test_max_extractions_override_is_clamped_to_profile_ceiling() -> None:
    profile = _profile(max_llm_extractions=2)
    leads = [
        RawLead(
            title=f"Climate ML Intern {idx}",
            company="Cognite",
            country="NO",
            url=f"https://example.no/jobs/cap-{idx}",
            source_id="gh",
            description="PyTorch climate forecasting role",
        )
        for idx in range(5)
    ]

    # Larger override (10) MUST be clamped to profile ceiling (2)
    shortlist_clamped = prefilter_leads(leads, profile, max_extractions=10)
    assert len(shortlist_clamped) == 2

    # Smaller override (1) lowers the cap to 1
    shortlist_lower = prefilter_leads(leads, profile, max_extractions=1)
    assert len(shortlist_lower) == 1

    llm = FakeLLMClient(
        [
            PostingEvidence(open=True, lane="climate_ml", seniority="internship"),
            PostingEvidence(open=True, lane="climate_ml", seniority="internship"),
        ]
    )
    candidates = extract_verified_candidates(leads, profile, llm, max_extractions=10)
    assert len(candidates) == 2
    assert len(llm.calls) == 2

    llm_pipe = FakeLLMClient(
        [
            PostingEvidence(open=True, lane="climate_ml", seniority="internship"),
            PostingEvidence(open=True, lane="climate_ml", seniority="internship"),
        ]
    )
    pipe_result = run_extraction_pipeline(leads, profile, llm_pipe, max_extractions=10)
    assert len(pipe_result.prefilter.shortlist) == 2
    assert pipe_result.llm_calls == 2


def test_ordinary_httpx_client_cannot_bypass_public_only_ssrf_transport() -> None:
    """Supplying an ordinary httpx.Client must still route through PublicOnlyHTTPTransport."""
    ordinary_called = False

    class ForbiddenLiveTransport(httpx.HTTPTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal ordinary_called
            ordinary_called = True
            return httpx.Response(200, text="should never execute")

    with httpx.Client(transport=ForbiddenLiveTransport()) as ordinary_client:
        page = fetch_posting_page(
            "https://rebind.example.com/jobs/1",
            client=ordinary_client,
            dns_resolver=lambda host, port: ["127.0.0.1"],
        )

    assert ordinary_called is False
    assert page.ok is False
    assert "non-public" in (page.error or "").lower()


def test_fetcher_absolute_deadline_covers_dns_headers_and_body_stalls() -> None:
    # 1. Stall before headers (handler advances clock past deadline)
    clock_val = [0.0]

    def stall_headers_handler(request: httpx.Request) -> httpx.Response:
        clock_val[0] = 2.5
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text="<p>late</p>")

    with httpx.Client(transport=httpx.MockTransport(stall_headers_handler)) as client:
        header_timeout = fetch_posting_page(
            "https://example.no/jobs/slow-headers",
            client=client,
            timeout=1.0,
            time_fn=lambda: clock_val[0],
        )
    assert header_timeout.ok is False
    assert "time budget" in (header_timeout.error or "").lower()

    # 2. Stall between body chunks
    body_clock = [0.0]

    class StallingBodyStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"<p>first chunk</p>"
            body_clock[0] = 2.0
            yield b"<p>second chunk after deadline</p>"

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                stream=StallingBodyStream(),
            )
        )
    ) as client:
        body_timeout = fetch_posting_page(
            "https://example.no/jobs/slow-body",
            client=client,
            timeout=1.0,
            time_fn=lambda: body_clock[0],
        )
    assert body_timeout.ok is False
    assert "time budget" in (body_timeout.error or "").lower()

    # 3. Stall during DNS resolution
    import threading as _threading

    release_dns = _threading.Event()

    def slow_dns(host: str, port: int) -> list[str]:
        release_dns.wait(timeout=2.0)
        return ["93.184.216.34"]

    try:
        with httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text="ok"))
        ) as client:
            dns_timeout = fetch_posting_page(
                "https://slow-dns.example.com/jobs/1",
                client=client,
                timeout=0.05,
                dns_resolver=slow_dns,
            )
    finally:
        release_dns.set()

    assert dns_timeout.ok is False
    assert "timed out" in (dns_timeout.error or "").lower()


def test_fetcher_bounds_compressed_gzip_decompression_and_rejects_unsupported_encoding() -> None:
    huge_html = b"<html><body><p>" + (b"PyTorch forecasting " * 5000) + b"</p></body></html>"
    compressed = gzip.compress(huge_html)
    assert len(compressed) < 2000  # small compressed payload expanding to ~100KB

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("accept-encoding") == "identity"
        if str(request.url).endswith("/gzip"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html", "Content-Encoding": "gzip"},
                stream=httpx.ByteStream(compressed),
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html", "Content-Encoding": "br"},
            stream=httpx.ByteStream(b"compressed-br"),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        gzip_page = fetch_posting_page(
            "https://example.no/jobs/gzip",
            client=client,
            max_bytes=256,
        )
        assert gzip_page.ok is True
        assert gzip_page.truncated is True
        assert len(gzip_page.text) <= 256

        br_page = fetch_posting_page(
            "https://example.no/jobs/br",
            client=client,
            max_bytes=256,
        )
        assert br_page.ok is False
        assert "content-encoding" in (br_page.error or "").lower()


def test_fetcher_invalid_url_and_html_parser_errors_do_not_abort_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile()
    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("PyTorch",),
            )
        ]
    )

    from job_crawler.extraction import fetcher as fetcher_mod

    real_parse = fetcher_mod._parse_html_single_pass

    def flaky_parse(raw: str) -> tuple[str, str, str, str]:
        if "TRIGGER_ASSERTION" in raw:
            raise AssertionError("simulated stdlib HTMLParser assertion")
        return real_parse(raw)

    monkeypatch.setattr(fetcher_mod, "_parse_html_single_pass", flaky_parse)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/raise-invalid-url"):
            raise httpx.InvalidURL("malformed redirect URL inside httpx")
        if url.endswith("/bad-html"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text="<html><body>TRIGGER_ASSERTION</body></html>",
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body><h1>Climate ML Intern</h1>"
                "<p>About the role: Location: Oslo, Norway. Requirements: PyTorch.</p>"
                "</body></html>"
            ),
        )

    leads = [
        RawLead(
            title="Climate ML Intern",
            company="BadRedirect",
            country="NO",
            url="https://example.no/jobs/raise-invalid-url",
            source_id="brave_search:no",
            needs_page_fetch=True,
        ),
        RawLead(
            title="Climate ML Intern",
            company="BadHtml",
            country="NO",
            url="https://example.no/jobs/bad-html",
            source_id="brave_search:no",
            needs_page_fetch=True,
        ),
        RawLead(
            title="Climate ML Intern",
            company="GoodCo",
            country="NO",
            url="https://example.no/jobs/good",
            source_id="brave_search:no",
            needs_page_fetch=True,
        ),
    ]

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        candidates = extract_verified_candidates(leads, profile, llm, http_client=client)

    assert len(candidates) == 3
    assert candidates[0].evidence_verified is False
    assert candidates[1].evidence_verified is False
    assert candidates[2].evidence_verified is True
    assert len(llm.calls) == 1


def test_careers_index_listing_exact_target_title_stays_unverified_while_jsonld_passes() -> None:
    profile = _profile()
    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("PyTorch",),
            )
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://acme.example.com/jobs/expired-42":
            return httpx.Response(302, headers={"Location": "/careers"})
        if url == "https://acme.example.com/careers":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    "<html><body><h1>Open Positions</h1>"
                    "<p>Filter by department: Climate ML Intern - Oslo | Backend Engineer - London | Sales Rep.</p>"
                    "</body></html>"
                ),
            )
        if url == "https://acme.example.com/open-roles":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    "<html><body><h1>Open Roles</h1>"
                    "<p>Browse jobs: Climate ML Intern, Product Manager, Account Executive.</p>"
                    "</body></html>"
                ),
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                '<html><head><script type="application/ld+json">'
                '{"@context":"https://schema.org","@type":"JobPosting",'
                '"title":"Climate ML Intern","jobLocation":{"@type":"Place","address":{"addressLocality":"Oslo","addressCountry":"NO"}}}'
                "</script></head><body><h1>Climate ML Intern</h1>"
                "<p>Work on weather forecasting with PyTorch.</p></body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        redirected_index = RawLead(
            title="Climate ML Intern",
            company="Acme",
            country="NO",
            url="https://acme.example.com/jobs/expired-42",
            source_id="brave_search:no",
            needs_page_fetch=True,
        )
        c1, used1 = extract_lead_evidence(redirected_index, profile, llm, http_client=client)
        assert used1 is False
        assert c1.evidence_verified is False

        direct_index = RawLead(
            title="Climate ML Intern",
            company="Acme",
            country="NO",
            url="https://acme.example.com/open-roles",
            source_id="brave_search:no",
            needs_page_fetch=True,
        )
        c2, used2 = extract_lead_evidence(direct_index, profile, llm, http_client=client)
        assert used2 is False
        assert c2.evidence_verified is False

        jsonld_posting = RawLead(
            title="Climate ML Intern",
            company="Acme",
            country=None,
            url="https://acme.example.com/jobs/jsonld-1",
            source_id="brave_search:no",
            needs_page_fetch=True,
        )
        c3, used3 = extract_lead_evidence(jsonld_posting, profile, llm, http_client=client)
        assert used3 is True
        assert c3.evidence_verified is True
        assert c3.country == "NO"


def test_fetched_posting_location_overrides_conflicting_discovery_snippet_and_footer() -> None:
    profile = _profile()
    llm = FakeLLMClient([])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body><h1>Climate ML Intern</h1>"
                "<p>Location: San Francisco, CA, United States. "
                "Responsibilities: Build PyTorch climate forecasting models.</p>"
                "<footer>Our global offices include Oslo and Amsterdam.</footer>"
                "</body></html>"
            ),
        )

    # Snippet hinted Norway (lead.country="NO"), but fetched posting explicitly places
    # the role in San Francisco, CA (with Oslo/Amsterdam only in the company footer).
    conflicting_brave = RawLead(
        title="Climate ML Intern",
        company="GlobalAI",
        location="",
        country="NO",
        url="https://globalai.example.com/jobs/sf-1",
        source_id="brave_search:no",
        description="Climate ML Intern — Norway search result snippet",
        needs_page_fetch=True,
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        cand, used_llm = extract_lead_evidence(
            conflicting_brave,
            profile,
            llm,
            http_client=client,
        )
        assert used_llm is False
        assert cand.country == "US"
        assert cand.rejection_reason == "outside_target_geography"
        assert cand.evidence_verified is False

        result = run_extraction_pipeline(
            [conflicting_brave],
            profile,
            llm,
            http_client=client,
        )
        assert result.filtered_geography_count == 1
        assert result.candidates == ()
        assert result.llm_calls == 0


def test_stage_b_suppresses_unchanged_reported_fetched_lead_and_extracts_changed_one() -> None:
    profile = _profile()
    unchanged_body = (
        "Climate ML Intern About the role: Location: Oslo, Norway. "
        "Requirements: Python and PyTorch forecasting."
    )
    changed_body = (
        "Climate ML Intern About the role: Location: Oslo, Norway. "
        "Updated requirements: Python, PyTorch, and JAX forecasting."
    )

    unchanged_lead = RawLead(
        title="Climate ML Intern",
        company="Cognite",
        location="Oslo",
        country="NO",
        url="https://example.no/jobs/unchanged-fetch",
        source_id="brave_search:no",
        description="Short snippet about PyTorch forecasting.",
        needs_page_fetch=True,
    )
    changed_lead = RawLead(
        title="Climate ML Intern",
        company="Cognite",
        location="Oslo",
        country="NO",
        url="https://example.no/jobs/changed-fetch",
        source_id="brave_search:no",
        description="Short snippet about PyTorch forecasting.",
        needs_page_fetch=True,
    )

    ledger = {
        "version": 2,
        "jobs": {
            "https://example.no/jobs/unchanged-fetch": {
                "status": "reported",
                "content_hash": compute_lead_content_hash(
                    unchanged_lead.model_copy(
                        update={"description": unchanged_body, "location": "Oslo, Norway"}
                    )
                ),
            },
            "https://example.no/jobs/changed-fetch": {
                "status": "reported",
                "content_hash": compute_lead_content_hash(
                    changed_lead.model_copy(
                        update={"description": unchanged_body, "location": "Oslo, Norway"}
                    )
                ),
            },
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/unchanged-fetch"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    "<html><body><h1>Climate ML Intern</h1>"
                    "<p>About the role: Location: Oslo, Norway. "
                    "Requirements: Python and PyTorch forecasting.</p></body></html>"
                ),
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body><h1>Climate ML Intern</h1>"
                "<p>About the role: Location: Oslo, Norway. "
                "Updated requirements: Python, PyTorch, and JAX forecasting.</p></body></html>"
            ),
        )

    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("Python", "PyTorch", "JAX"),
            )
        ]
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = run_extraction_pipeline(
            [unchanged_lead, changed_lead],
            profile,
            llm,
            ledger=ledger,
            http_client=client,
        )

    assert len(result.prefilter.shortlist) == 2
    assert result.suppressed_unchanged_count == 1
    assert result.llm_calls == 1
    assert len(result.candidates) == 1
    assert result.candidates[0].url == "https://example.no/jobs/changed-fetch"
    assert result.candidates[0].evidence_verified is True


def test_pooled_deadline_stream_uses_fresh_deadline_on_second_fetch() -> None:
    import httpcore

    from job_crawler.extraction.fetcher import (
        _FETCH_CLOCK,
        _FETCH_DEADLINE,
        _DeadlineNetworkStream,
    )

    class DummyStream(httpcore.NetworkStream):
        def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
            assert timeout is not None and timeout > 0
            return b"ok"

        def write(self, buffer: bytes, timeout: float | None = None) -> None:
            assert timeout is not None and timeout > 0

        def close(self) -> None:
            pass

    pooled = _DeadlineNetworkStream(DummyStream())

    # First fetch's deadline expires at t=1.0
    now = [0.0]
    t_clock = _FETCH_CLOCK.set(lambda: now[0])
    t_dead1 = _FETCH_DEADLINE.set(1.0)
    try:
        assert pooled.read(16) == b"ok"
        now[0] = 2.0  # first fetch's budget is now expired
        with pytest.raises(httpcore.ReadTimeout):
            pooled.read(16)
    finally:
        _FETCH_DEADLINE.reset(t_dead1)

    # Second fetch reuses the SAME pooled stream with a fresh deadline at t=5.0
    t_dead2 = _FETCH_DEADLINE.set(5.0)
    try:
        assert pooled.read(16) == b"ok"
    finally:
        _FETCH_DEADLINE.reset(t_dead2)
        _FETCH_CLOCK.reset(t_clock)


def test_fetcher_handles_multimember_gzip_and_rejects_incomplete_gzip_stream() -> None:
    part1 = b"<html><body><h1>Climate ML Intern</h1>"
    part2 = b"<p>Location: Oslo, Norway. Requirements: PyTorch.</p></body></html>"
    multi_gzip = gzip.compress(part1) + gzip.compress(part2)
    truncated_gzip = gzip.compress(part1 + part2)[:-6]

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/multi"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html", "Content-Encoding": "gzip"},
                stream=httpx.ByteStream(multi_gzip),
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html", "Content-Encoding": "gzip"},
            stream=httpx.ByteStream(truncated_gzip),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        multi_page = fetch_posting_page("https://example.no/jobs/multi", client=client)
        assert multi_page.ok is True
        assert multi_page.truncated is False
        assert "Climate ML Intern" in multi_page.text
        assert "PyTorch" in multi_page.text

        incomplete_page = fetch_posting_page("https://example.no/jobs/incomplete", client=client)
        assert incomplete_page.ok is False
        assert "incomplete" in (incomplete_page.error or "").lower()


def test_direct_index_with_requirements_and_multi_jobposting_schema_stay_unverified() -> None:
    profile = _profile()
    llm = FakeLLMClient([])

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/dir-index"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    "<html><body><h1>Open Positions</h1>"
                    "<p>General application requirements: CV and cover letter. "
                    "Browse jobs: Climate ML Intern, Backend Engineer, Sales Rep.</p>"
                    "</body></html>"
                ),
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                '<html><head><script type="application/ld+json">'
                '[{"@type":"JobPosting","title":"Climate ML Intern"},'
                '{"@type":"JobPosting","title":"Backend Engineer"}]'
                "</script></head><body><h1>Open Roles</h1>"
                "<p>Climate ML Intern and Backend Engineer.</p></body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        lead_index = RawLead(
            title="Climate ML Intern",
            company="Acme",
            country="NO",
            url="https://acme.example.com/dir-index",
            source_id="brave_search:no",
            needs_page_fetch=True,
        )
        c1, used1 = extract_lead_evidence(lead_index, profile, llm, http_client=client)
        assert used1 is False
        assert c1.evidence_verified is False

        lead_multi_schema = RawLead(
            title="Climate ML Intern",
            company="Acme",
            country="NO",
            url="https://acme.example.com/multi-schema",
            source_id="brave_search:no",
            needs_page_fetch=True,
        )
        c2, used2 = extract_lead_evidence(lead_multi_schema, profile, llm, http_client=client)
        assert used2 is False
        assert c2.evidence_verified is False


def test_decode_unicode_error_does_not_abort_batch() -> None:
    profile = _profile()
    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("PyTorch",),
            )
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/bad-codec"):
            # 'idna' codec raises UnicodeError even with errors='replace' on invalid labels.
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=idna"},
                stream=httpx.ByteStream(b"<html><body>" + (b"a" * 100) + b"</body></html>"),
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            text=(
                "<html><body><h1>Climate ML Intern</h1>"
                "<p>About the role: Job location: Oslo, Norway. Requirements: PyTorch.</p>"
                "</body></html>"
            ),
        )

    leads = [
        RawLead(
            title="Climate ML Intern",
            company="BadCodec",
            country="NO",
            url="https://example.no/jobs/bad-codec",
            source_id="brave_search:no",
            needs_page_fetch=True,
        ),
        RawLead(
            title="Climate ML Intern",
            company="GoodCo",
            country="NO",
            url="https://example.no/jobs/good-after-codec",
            source_id="brave_search:no",
            needs_page_fetch=True,
        ),
    ]

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        candidates = extract_verified_candidates(leads, profile, llm, http_client=client)

    assert len(candidates) == 2
    assert candidates[0].evidence_verified is False
    assert candidates[1].evidence_verified is True


def test_role_location_beats_office_boilerplate_and_stage_a_defers_web_geography() -> None:
    profile = _profile()
    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("PyTorch",),
            )
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/office-vs-role"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    "<html><body><h1>Climate ML Intern</h1>"
                    "<p>Office location: Oslo, Norway. "
                    "Job location: San Francisco, CA. "
                    "Requirements: PyTorch forecasting.</p></body></html>"
                ),
            )
        if url.endswith("/cambridge-us"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    '<html><head><script type="application/ld+json">'
                    '{"@type":"JobPosting","title":"Climate ML Intern",'
                    '"jobLocation":{"@type":"Place","address":{"addressLocality":"Cambridge","addressRegion":"MA","addressCountry":"US"}}}'
                    "</script></head><body><h1>Climate ML Intern</h1>"
                    "<p>Requirements: PyTorch.</p></body></html>"
                ),
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body><h1>Climate ML Intern</h1>"
                "<p>About the role: Job location: Oslo, Norway. "
                "Requirements: PyTorch forecasting.</p></body></html>"
            ),
        )

    # 1. Office boilerplate ("Office location: Oslo") before role location ("Job location: San Francisco, CA") -> US
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        c_office, used = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="GlobalAI",
                country="NO",
                url="https://global.example.com/jobs/office-vs-role",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used is False
        assert c_office.country == "US"
        assert c_office.rejection_reason == "outside_target_geography"

        # 2. Structured "Cambridge, MA, US" resolves to US (not UK)
        c_cambridge, used = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="USLab",
                country=None,
                url="https://uslab.example.com/jobs/cambridge-us",
                source_id="brave_search:uk",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used is False
        assert c_cambridge.country == "US"
        assert c_cambridge.rejection_reason == "outside_target_geography"

        # 3. Out-of-market discovery snippet ("San Francisco" -> US, needs_page_fetch=True)
        #    is NOT discarded by Stage A; Stage B fetches the real Oslo posting and verifies it!
        out_of_market_snippet_lead = RawLead(
            title="Climate ML Intern",
            company="NordicLab",
            location="San Francisco",
            country="US",
            url="https://nordic.example.no/jobs/really-oslo",
            source_id="brave_search:no",
            description="San Francisco HQ startup hiring Climate ML Intern for PyTorch forecasting.",
            needs_page_fetch=True,
        )
        result = run_extraction_pipeline(
            [out_of_market_snippet_lead],
            profile,
            llm,
            http_client=client,
        )
        assert len(result.prefilter.shortlist) == 1
        assert len(result.candidates) == 1
        assert result.candidates[0].evidence_verified is True
        assert result.candidates[0].country == "NO"
        assert "Oslo" in result.candidates[0].location
        assert "Country: NO" in llm.calls[0][1]


def test_multi_jobposting_with_requirements_and_marked_index_with_schema_stay_unverified() -> None:
    profile = _profile()
    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("PyTorch",),
            )
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/multi-with-reqs"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    '<html><head><script type="application/ld+json">'
                    '[{"@type":"JobPosting","title":"Climate ML Intern"},'
                    '{"@type":"JobPosting","title":"Backend Engineer"}]'
                    "</script></head><body><h1>Climate ML Intern</h1>"
                    "<p>Requirements: Python and PyTorch.</p></body></html>"
                ),
            )
        if url.endswith("/marked-index-schema"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    '<html><head><script type="application/ld+json">'
                    '{"@type":"JobPosting","title":"Climate ML Intern"}'
                    "</script></head><body><main><h1>Open Positions</h1>"
                    "<p>Browse jobs: Climate ML Intern, Sales Rep.</p></main></body></html>"
                ),
            )
        # Genuine detail page WITH a "View all jobs" navigation link inside <nav>
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body>"
                '<nav><a href="/jobs">View all jobs</a></nav>'
                "<main><h1>Climate ML Intern</h1>"
                "<p>Job location: Oslo, Norway</p>"
                "<p>Requirements: Python and PyTorch forecasting.</p></main>"
                "</body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        c_multi, used1 = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country="NO",
                url="https://acme.example.com/jobs/multi-with-reqs",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used1 is False
        assert c_multi.evidence_verified is False

        c_idx_schema, used2 = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country="NO",
                url="https://acme.example.com/jobs/marked-index-schema",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used2 is False
        assert c_idx_schema.evidence_verified is False

        c_nav_ok, used3 = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country="NO",
                url="https://acme.example.com/jobs/genuine-with-nav",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used3 is True
        assert c_nav_ok.evidence_verified is True


def test_prose_order_and_adjacent_html_paragraphs_preserve_accurate_role_location() -> None:
    profile = _profile()
    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("PyTorch",),
            )
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/prose-then-label"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    "<html><body><h1>Climate ML Intern</h1>"
                    "<p>We are an AI startup based in Boston, USA.</p>"
                    "<p>Job location: Oslo, Norway</p>"
                    "<p>Requirements: Python and PyTorch.</p></body></html>"
                ),
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body><h1>Climate ML Intern</h1>"
                "<p>Job location: Cambridge, MA, US</p>"
                "<p>Requirements: Python and PyTorch.</p></body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        c_oslo, used_oslo = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="GlobalAI",
                country=None,
                url="https://global.example.com/jobs/prose-then-label",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used_oslo is True
        assert c_oslo.evidence_verified is True
        assert c_oslo.country == "NO"
        assert "Oslo" in c_oslo.location

        c_cambridge, used_cam = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="USLab",
                country="UK",
                url="https://uslab.example.com/jobs/cambridge-adjacent",
                source_id="brave_search:uk",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used_cam is False
        assert c_cambridge.country == "US"
        assert c_cambridge.rejection_reason == "outside_target_geography"


def test_redirect_to_login_or_careers_never_added_as_job_alias() -> None:
    profile = _profile()
    llm = FakeLLMClient([])

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url in {"https://acme.example.com/jobs/1", "https://acme.example.com/jobs/2"}:
            return httpx.Response(302, headers={"Location": "https://acme.example.com/login"})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text="<html><body><p>Please sign in to view this role.</p></body></html>",
        )

    leads = [
        RawLead(
            title="Climate ML Intern",
            company="Acme",
            country="NO",
            url="https://acme.example.com/jobs/1",
            source_id="brave_search:no",
            needs_page_fetch=True,
        ),
        RawLead(
            title="AI Engineer Intern",
            company="Acme",
            country="NO",
            url="https://acme.example.com/jobs/2",
            source_id="brave_search:no",
            needs_page_fetch=True,
        ),
    ]

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        candidates = extract_verified_candidates(leads, profile, llm, http_client=client)

    assert len(candidates) == 2
    assert candidates[0].evidence_verified is False
    assert candidates[1].evidence_verified is False
    assert "https://acme.example.com/login" not in candidates[0].alternate_urls
    assert "https://acme.example.com/login" not in candidates[1].alternate_urls


def test_zero_byte_gzip_stream_fails_while_valid_empty_gzip_member_succeeds() -> None:
    empty_valid_gzip = gzip.compress(b"")

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/zero-bytes"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html", "Content-Encoding": "gzip"},
                stream=httpx.ByteStream(b""),
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html", "Content-Encoding": "gzip"},
            stream=httpx.ByteStream(empty_valid_gzip),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        zero_page = fetch_posting_page("https://example.no/jobs/zero-bytes", client=client)
        assert zero_page.ok is False
        assert "incomplete" in (zero_page.error or "").lower()

        empty_member_page = fetch_posting_page("https://example.no/jobs/empty-gzip", client=client)
        assert empty_member_page.ok is True
        assert empty_member_page.text == ""


def test_stage_b_suppresses_repeat_run_using_real_v2_pipeline_ledger_hash() -> None:
    import sys

    root = Path(__file__).resolve().parents[1]
    scripts_dir = str(root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import job_pipeline as pipeline

    profile = _profile()
    html_body = (
        "<html><body><h1>Climate ML Intern</h1>"
        "<p>Job location: Oslo, Norway</p>"
        "<p>Requirements: Python and PyTorch forecasting.</p></body></html>"
    )
    lead = RawLead(
        title="Climate ML Intern",
        company="Cognite",
        location="Oslo",
        country="NO",
        url="https://example.no/jobs/v2-repeat",
        source_id="brave_search:no",
        description="Short snippet about PyTorch forecasting.",
        needs_page_fetch=True,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text=html_body)

    # First run extracts verified candidate (resolved location becomes "Oslo, Norway")
    llm_first = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("Python", "PyTorch"),
            )
        ]
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first_run = run_extraction_pipeline([lead], profile, llm_first, http_client=client)
    assert first_run.llm_calls == 1
    cand = first_run.candidates[0]
    assert cand.location == "Oslo, Norway"

    # Persist into v2 ledger using the REAL scripts/job_pipeline.py content_hash
    v2_hash = pipeline.content_hash(cand.model_dump())
    ledger = {
        "version": 2,
        "jobs": {
            "https://example.no/jobs/v2-repeat": {
                "url": cand.url,
                "status": "reported",
                "content_hash": v2_hash,
            }
        },
    }

    # Repeat run with the same lead (still carrying discovery location="Oslo") MUST suppress
    # in Stage B with 0 LLM calls because resolved v2 hash matches the real ledger hash!
    llm_second = FakeLLMClient([])
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        second_run = run_extraction_pipeline(
            [lead],
            profile,
            llm_second,
            ledger=ledger,
            http_client=client,
        )
    assert second_run.suppressed_unchanged_count == 1
    assert second_run.llm_calls == 0
    assert second_run.candidates == ()

    # Repeat run when a deadline was learned during LLM extraction: final v2 hash check
    # still suppresses the unchanged candidate!
    llm_first_dl = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                deadline="2026-12-31",
                skills=("Python", "PyTorch"),
            )
        ]
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        dl_first = run_extraction_pipeline([lead], profile, llm_first_dl, http_client=client)
    dl_cand = dl_first.candidates[0]
    assert dl_cand.deadline == "2026-12-31"
    dl_ledger = {
        "version": 2,
        "jobs": {
            "https://example.no/jobs/v2-repeat": {
                "url": dl_cand.url,
                "status": "reported",
                "content_hash": pipeline.content_hash(dl_cand.model_dump()),
            }
        },
    }
    llm_second_dl = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                deadline="2026-12-31",
                skills=("Python", "PyTorch"),
            )
        ]
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        dl_second = run_extraction_pipeline(
            [lead],
            profile,
            llm_second_dl,
            ledger=dl_ledger,
            http_client=client,
        )
    assert dl_second.suppressed_unchanged_count == 1
    assert dl_second.candidates == ()


def test_redirect_to_generic_closure_or_different_requisition_not_verified_or_aliased() -> None:
    profile = _profile()
    llm = FakeLLMClient([])

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://acme.example.com/jobs/101":
            return httpx.Response(302, headers={"Location": "/job-closed"})
        if url == "https://acme.example.com/job-closed":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text="<html><body><p>This job is closed.</p></body></html>",
            )
        if url == "https://acme.example.com/jobs/102":
            return httpx.Response(302, headers={"Location": "/jobs/202"})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body><h1>Climate ML Intern</h1>"
                "<p>Job location: Oslo, Norway. Requirements: PyTorch.</p></body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        c_closed, used1 = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country="NO",
                url="https://acme.example.com/jobs/101",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used1 is False
        assert c_closed.evidence_verified is False
        assert "https://acme.example.com/job-closed" not in c_closed.alternate_urls

        c_diff_req, used2 = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country="NO",
                url="https://acme.example.com/jobs/102",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used2 is False
        assert c_diff_req.evidence_verified is False
        assert "https://acme.example.com/jobs/202" not in c_diff_req.alternate_urls


def test_nested_itemlist_jobposting_and_main_scoped_header_with_chrome_location() -> None:
    profile = _profile()
    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("PyTorch",),
            )
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/nested-itemlist"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    '<html><head><script type="application/ld+json">'
                    '{"@type":"ItemList","itemListElement":['
                    '{"@type":"ListItem","item":{"@type":"JobPosting","title":"Climate ML Intern"}},'
                    '{"@type":"ListItem","item":{"@type":"JobPosting","title":"Backend Engineer"}}]}'
                    "</script></head><body><h1>Climate ML Intern</h1>"
                    "<p>Requirements: Python and PyTorch.</p></body></html>"
                ),
            )
        # Site chrome header has conflicting NY location + nav has "View all jobs",
        # while the posting's own <main><header><h1> holds the title and body says Oslo!
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body>"
                "<header><p>Location: New York, USA</p></header>"
                '<nav><a href="/jobs">View all jobs</a></nav>'
                "<main>"
                "<header><h1>Climate ML Intern</h1></header>"
                "<p>This role is based in Oslo, Norway.</p>"
                "<p>Requirements: Python and PyTorch forecasting.</p>"
                "</main>"
                "</body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        c_nested, used1 = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country="NO",
                url="https://acme.example.com/jobs/nested-itemlist",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used1 is False
        assert c_nested.evidence_verified is False

        c_main_hdr, used2 = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country=None,
                url="https://acme.example.com/jobs/main-header",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used2 is True
        assert c_main_hdr.evidence_verified is True
        assert c_main_hdr.country == "NO"
        assert "Oslo" in c_main_hdr.location


def test_query_id_redirect_slug_closure_scoped_nav_chrome_auth_and_fq_schema_type() -> None:
    profile = _profile()
    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                lane="climate_ml",
                seniority="internship",
                skills=("PyTorch",),
            )
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://acme.example.com/careers/detail?jobId=101":
            return httpx.Response(302, headers={"Location": "/careers/detail?jobId=202"})
        if url == "https://acme.example.com/careers/detail?jobId=202":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    "<html><body><main><h1>Climate ML Intern</h1>"
                    "<p>Job location: Oslo, Norway. Requirements: PyTorch.</p></main></body></html>"
                ),
            )
        if url == "https://acme.example.com/careers/climate-ml-intern":
            return httpx.Response(302, headers={"Location": "/careers/no-longer-available"})
        if url == "https://acme.example.com/careers/no-longer-available":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text="<html><body><main><p>This job is no longer available.</p></main></body></html>",
            )
        if url.endswith("/fq-itemlist"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    '<html><head><script type="application/ld+json">'
                    '{"@type":"ItemList","itemListElement":['
                    '{"@type":"ListItem","item":{"@type":"https://schema.org/JobPosting","title":"Climate ML Intern"}},'
                    '{"@type":"ListItem","item":{"@type":"https://schema.org/JobPosting","title":"Backend Engineer"}}]}'
                    "</script></head><body><main><h1>Climate ML Intern</h1>"
                    "<p>Requirements: PyTorch.</p></main></body></html>"
                ),
            )
        if url.endswith("/chrome-only-location"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    '<html><head><script type="application/ld+json">'
                    '{"@type":"https://schema.org/JobPosting","title":"Climate ML Intern"}'
                    "</script></head><body>"
                    "<header><p>Location: United Kingdom</p></header>"
                    "</body></html>"
                ),
            )
        # Valid posting with "Please sign in" in site header AND role location inside <main><nav>
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><body>"
                "<header><p>Please sign in</p></header>"
                '<nav><a href="/jobs">View all jobs</a></nav>'
                "<main>"
                "<nav><p>Job location: Oslo, Norway</p></nav>"
                "<h1>Climate ML Intern</h1>"
                "<p>Requirements: Python and PyTorch forecasting.</p>"
                "</main>"
                "</body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        # 1. Query-only requisition ID change (?jobId=101 -> ?jobId=202) -> rejected, not aliased
        c_qid, used = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country="NO",
                url="https://acme.example.com/careers/detail?jobId=101",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used is False
        assert c_qid.evidence_verified is False
        assert "https://acme.example.com/careers/detail?jobId=202" not in c_qid.alternate_urls

        # 2. Slug-to-closure redirect -> not verified, not aliased
        c_slug, used = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country="NO",
                url="https://acme.example.com/careers/climate-ml-intern",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used is False
        assert c_slug.evidence_verified is False
        assert "https://acme.example.com/careers/no-longer-available" not in c_slug.alternate_urls

        # 3. Fully-qualified https://schema.org/JobPosting nested ItemList -> rejected
        c_fq, used = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country="NO",
                url="https://acme.example.com/jobs/fq-itemlist",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used is False
        assert c_fq.evidence_verified is False

        # 4. Page whose only visible location is in site chrome header does NOT inherit UK
        c_chrome_loc, used = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country=None,
                url="https://acme.example.com/jobs/chrome-only-location",
                source_id="brave_search:uk",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used is False
        assert c_chrome_loc.country != "UK"
        assert c_chrome_loc.rejection_reason == "outside_target_geography"

        # 5. Site header "Please sign in" ignored, posting-scoped <main><nav> location preserved
        c_ok, used = extract_lead_evidence(
            RawLead(
                title="Climate ML Intern",
                company="Acme",
                country=None,
                url="https://acme.example.com/jobs/scoped-nav-ok",
                source_id="brave_search:no",
                needs_page_fetch=True,
            ),
            profile,
            llm,
            http_client=client,
        )
        assert used is True
        assert c_ok.evidence_verified is True
        assert c_ok.country == "NO"
        assert "Oslo" in c_ok.location


def test_detect_closed_posting_norwegian_finn_phrases() -> None:
    assert detect_closed_posting("Beklager, annonsen er utløpt og kan ikke lenger søkes på.")
    assert detect_closed_posting("Stillingsannonsen er utløpt.")
    assert detect_closed_posting("Søknadsfristen er utløpt for denne stillingen.")
    assert detect_closed_posting("Denne stillingen er besatt.")
    assert detect_closed_posting("Denne annonsen er inaktiv.")
    assert detect_closed_posting("Vi søker en dyktig Machine Learning Engineer i Oslo.") is None
    assert (
        detect_closed_posting(
            "Vi vurderer søknader fortløpende og stillingen kan bli besatt før søknadsfristen er utløpt."
        )
        is None
    )


def test_fetch_posting_page_detects_unpunctuated_norwegian_closure_block() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/job/ad/expired":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                text=(
                    "<html><body><main>"
                    "<h1>Machine Learning Engineer</h1>"
                    "<p>Annonsen er utløpt</p>"
                    "<p>Se lignende stillinger i Oslo</p>"
                    "</main></body></html>"
                ),
            )
        if request.url.path == "/job/ad/expired_comma":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                text=(
                    "<html><body><main>"
                    "<h1>Machine Learning Engineer</h1>"
                    "<p>Denne annonsen er utløpt, og kan ikke lenger søkes på.</p>"
                    "</main></body></html>"
                ),
            )
        if request.url.path == "/job/ad/active":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                text=(
                    "<html><body><main>"
                    "<h1>Machine Learning Engineer</h1>"
                    "<p>Vi vurderer søknader fortløpende og stillingen kan bli besatt før\n"
                    "søknadsfristen er utløpt.</p>"
                    "</main></body></html>"
                ),
            )
        return httpx.Response(404, text="Not found")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        expired_page = fetch_posting_page("https://finn.no/job/ad/expired", client=client)
        assert expired_page.ok is True
        assert expired_page.is_closed is True
        assert expired_page.closed_phrase == "annonsen er utløpt"

        expired_comma_page = fetch_posting_page(
            "https://finn.no/job/ad/expired_comma", client=client
        )
        assert expired_comma_page.ok is True
        assert expired_comma_page.is_closed is True
        assert expired_comma_page.closed_phrase == "annonsen er utløpt"

        active_page = fetch_posting_page("https://finn.no/job/ad/active", client=client)
        assert active_page.ok is True
        assert active_page.is_closed is False
        assert active_page.closed_phrase is None
    # Active FINN ads frequently mention conditional/future hiring before the deadline.
    assert (
        detect_closed_posting(
            "Vi vurderer søknader fortløpende, og stillingen kan bli besatt før søknadsfristen er utløpt."
        )
        is None
    )
    assert (
        detect_closed_posting(
            "Når søknadsfristen er utløpt, går vi gjennom alle innkomne søknader."
        )
        is None
    )
    assert (
        detect_closed_posting(
            "Dersom stillingen er besatt før fristen, vil annonsen bli avpublisert."
        )
        is None
    )


def test_finn_norwegian_unicode_title_verification() -> None:
    profile = _profile()
    finn_html = (
        "<html><head>"
        '<script type="application/ld+json">'
        + json.dumps(
            {
                "script:ld+json": {
                    "@context": "https://schema.org",
                    "@type": "JobPosting",
                    # Decomposed NFD ("a" + combining ring) must match composed NFC discovery title.
                    "title": "Ra\u030adgiver maskinlæring",
                    "hiringOrganization": {"@type": "Organization", "name": "Nordisk AI AS"},
                    "jobLocation": {
                        "@type": "Place",
                        "address": {
                            "@type": "PostalAddress",
                            "addressLocality": "Oslo",
                            "addressCountry": "NO",
                        },
                    },
                    "url": "https://finn.no/job/ad/479708992",
                }
            }
        )
        + "</script></head><body><main>"
        "<h1>Rådgiver maskinlæring</h1>"
        "<p>Arbeidssted: Oslo, Norge. Vi søker en rådgiver maskinlæring med erfaring i "
        "Python, PyTorch og C++ / C# for tidsserieanalyse. Stillingen kan bli besatt før "
        "søknadsfristen er utløpt.</p>"
        "</main></body></html>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host in {"finn.no", "www.finn.no"}:
            return httpx.Response(
                200,
                text=finn_html,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        return httpx.Response(404)

    llm = FakeLLMClient(
        [
            PostingEvidence(
                open=True,
                deadline="2026-12-30",
                rolling=False,
                phd_required=False,
                security_clearance=False,
                years_required=0,
                seniority="junior",
                lane="climate_ml",
                skills=("Python", "PyTorch", "C++"),
                why="Strong Norwegian ML role matching Python and PyTorch experience.",
            )
        ]
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        candidate, used = extract_lead_evidence(
            RawLead(
                title="Rådgiver maskinlæring",
                company="Nordisk AI AS",
                location="Oslo",
                country="NO",
                url="https://finn.no/job/ad/479708992",
                source_id="finn",
                needs_page_fetch=True,
                evidence_verified=False,
            ),
            profile,
            llm,
            http_client=client,
        )
    assert used is True
    assert candidate.evidence_verified is True
    assert candidate.rejection_reason is None
    assert candidate.country == "NO"


def test_fetch_posting_page_detects_nbsp_norwegian_closure_and_preserves_pre_lines() -> None:
    profile = _profile()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/job/ad/expired_nbsp":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                text=(
                    "<html><body><main>"
                    "<h1>Machine Learning Engineer</h1>"
                    "<p>Annonsen&nbsp;er utløpt</p>"
                    "</main></body></html>"
                ),
            )
        if request.url.path == "/job/ad/pre_location":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                text=(
                    "<html><body><main>"
                    "<h1>Graduate Climate ML Engineer</h1>"
                    "<pre>Job location: Oslo\nOffice location: Switzerland</pre>"
                    "<p>Build climate ML models in Python and PyTorch.</p>"
                    "</main></body></html>"
                ),
            )
        return httpx.Response(404, text="Not found")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        nbsp_page = fetch_posting_page("https://finn.no/job/ad/expired_nbsp", client=client)
        assert nbsp_page.ok is True
        assert nbsp_page.is_closed is True
        assert nbsp_page.closed_phrase == "annonsen er utløpt"

        pre_page = fetch_posting_page("https://finn.no/job/ad/pre_location", client=client)
        assert pre_page.ok is True
        assert "Job location: Oslo\nOffice location: Switzerland" in pre_page.main_block_text

        llm = FakeLLMClient(
            [
                PostingEvidence(
                    open=True,
                    deadline="2026-12-30",
                    rolling=False,
                    phd_required=False,
                    security_clearance=False,
                    years_required=0,
                    seniority="graduate",
                    lane="climate_ml",
                    skills=("Python", "PyTorch"),
                    why="Climate ML role in Oslo using Python and PyTorch.",
                )
            ]
        )
        candidate, used = extract_lead_evidence(
            RawLead(
                title="Graduate Climate ML Engineer",
                company="Nordic Climate Lab",
                location="Oslo",
                country="NO",
                url="https://finn.no/job/ad/pre_location",
                source_id="finn",
                needs_page_fetch=True,
                evidence_verified=False,
            ),
            profile,
            llm,
            http_client=client,
        )
    assert used is True
    assert candidate.evidence_verified is True
    assert candidate.country == "NO"


def test_fetch_posting_page_finn_badge_br_comma_and_pre_line_location() -> None:
    profile = _profile()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/job/ad/fristen_badge":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                text=(
                    "<html><body><main>"
                    "<div><span>Fristen er utløpt</span></div>"
                    "<h1>Data Scientist</h1>"
                    "<dl><dt>Søknadsfrist</dt><dd>Snarest</dd></dl>"
                    "</main></body></html>"
                ),
            )
        if request.url.path == "/job/ad/comma_banner":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                text=(
                    "<html><body><main>"
                    "<h1>Data Scientist</h1>"
                    "<p>Annonsen er utløpt, se lignende stillinger.</p>"
                    "</main></body></html>"
                ),
            )
        if request.url.path == "/job/ad/active_br":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                text=(
                    "<html><body><main>"
                    "<h1>Machine Learning Engineer</h1>"
                    "<p>Vi vurderer søknader fortløpende og stillingen kan bli besatt før<br>"
                    "søknadsfristen er utløpt.</p>"
                    "</main></body></html>"
                ),
            )
        if request.url.path == "/job/ad/pre_line_loc":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                text=(
                    "<html><body><main>"
                    "<h1>Graduate Climate ML Engineer</h1>"
                    '<div style="white-space: pre-line">Location: Oslo\n'
                    "Company headquarters: Sweden</div>"
                    "<p>Build climate ML models in Python and PyTorch.</p>"
                    "</main></body></html>"
                ),
            )
        return httpx.Response(404, text="Not found")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        badge_page = fetch_posting_page("https://finn.no/job/ad/fristen_badge", client=client)
        assert badge_page.ok is True
        assert badge_page.is_closed is True
        assert badge_page.closed_phrase == "fristen er utløpt"

        comma_page = fetch_posting_page("https://finn.no/job/ad/comma_banner", client=client)
        assert comma_page.ok is True
        assert comma_page.is_closed is True
        assert comma_page.closed_phrase == "annonsen er utløpt"

        br_page = fetch_posting_page("https://finn.no/job/ad/active_br", client=client)
        assert br_page.ok is True
        assert br_page.is_closed is False
        assert br_page.closed_phrase is None

        pre_line_page = fetch_posting_page("https://finn.no/job/ad/pre_line_loc", client=client)
        assert pre_line_page.ok is True
        assert "Location: Oslo\nCompany headquarters: Sweden" in pre_line_page.main_block_text

        llm = FakeLLMClient(
            [
                PostingEvidence(
                    open=True,
                    deadline="2026-12-30",
                    rolling=False,
                    phd_required=False,
                    security_clearance=False,
                    years_required=0,
                    seniority="graduate",
                    lane="climate_ml",
                    skills=("Python", "PyTorch"),
                    why="Climate ML role in Oslo using Python and PyTorch.",
                )
            ]
        )
        candidate, used = extract_lead_evidence(
            RawLead(
                title="Graduate Climate ML Engineer",
                company="Nordic Climate Lab",
                location="Oslo",
                country="NO",
                url="https://finn.no/job/ad/pre_line_loc",
                source_id="finn",
                needs_page_fetch=True,
                evidence_verified=False,
            ),
            profile,
            llm,
            http_client=client,
        )
    assert used is True
    assert candidate.evidence_verified is True
    assert candidate.country == "NO"


def test_single_pass_html_preserves_flat_text_on_malformed_skip_tags_and_evidence_kwarg() -> None:
    from job_crawler.extraction import has_positive_evidence

    html = "<h1>ML Intern</h1><svg><template></svg></template><p>Requirements: Python</p>"
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"Content-Type": "text/html"}, text=html))) as client:
        page = fetch_posting_page("https://example.com/jobs/malformed", client=client)
    assert page.ok and page.text == "ML Intern Requirements: Python"
    assert has_positive_evidence(evidence=PostingEvidence(open=True, seniority="internship")) is True
