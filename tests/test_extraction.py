"""Mocked unit tests for Stage A prefilter and Stage B fetcher/LLM evidence extraction."""

from __future__ import annotations

import gzip
import json
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpcore
import httpx
import pytest

from _helpers import FakeLLMClient, html_response, make_http_client, make_lead, write_json
from job_crawler.extraction import (
    EVIDENCE_SYSTEM_PROMPT,
    canonicalize_url,
    compute_lead_content_hash,
    detect_closed_posting,
    extract_lead_evidence,
    extract_verified_candidates,
    fetch_posting_page,
    has_positive_evidence,
    html_to_text,
    is_obvious_senior_title,
    is_public_ip,
    load_suppressed_urls,
    prefilter_leads,
    prefilter_leads_detailed,
    run_extraction_pipeline,
    validate_fetch_url,
)
from job_crawler.extraction import fetcher as fetcher_mod
from job_crawler.extraction.fetcher import (
    _FETCH_CLOCK,
    _FETCH_DEADLINE,
    _DeadlineNetworkStream,
    _PublicOnlyNetworkBackend,
)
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

RouteTarget = str | int | Callable[[httpx.Request], httpx.Response]

_OSLO_POSTING_HTML = (
    "<html><body><h1>Climate ML Intern</h1>"
    "<p>About the role: Job location: Oslo, Norway. Requirements: Python and PyTorch forecasting.</p>"
    "</body></html>"
)


def _profile(
    *, exclude_senior_titles: bool = True, max_llm_extractions: int = 50, remote_ok: bool = True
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
            primary_countries=("NO", "NL"), secondary_countries=("UK",), remote_ok=remote_ok
        ),
        hard_gates=HardGatesConfig(exclude_senior_titles=exclude_senior_titles),
        priority_employers=(
            EmployerTarget(name="Cognite", aliases=("Cognite AS",), markets=("NO",)),
        ),
        limits=LimitsConfig(max_llm_extractions=max_llm_extractions),
    )


def _lead(url: str, **overrides: Any) -> RawLead:
    defaults: dict[str, Any] = {
        "title": "Climate ML Intern",
        "company": "Acme",
        "location": "",
        "country": "NO",
        "source_id": "brave_search:no",
        "description": None,
        "needs_page_fetch": True,
    }
    defaults.update(overrides)
    return make_lead(url=url, **defaults)


def _direct(
    url: str, description: str | None = "PyTorch climate forecasting role", **overrides: Any
) -> RawLead:
    defaults: dict[str, Any] = {
        "company": "Cognite",
        "source_id": "gh",
        "description": description,
        "needs_page_fetch": False,
    }
    defaults.update(overrides)
    return _lead(url, **defaults)


def _ev(**overrides: Any) -> PostingEvidence:
    defaults: dict[str, Any] = {"open": True, "lane": "climate_ml", "seniority": "internship"}
    defaults.update(overrides)
    return PostingEvidence(**defaults)


def _finn_grad_ev() -> PostingEvidence:
    return _ev(
        deadline="2026-12-30",
        rolling=False,
        phd_required=False,
        security_clearance=False,
        years_required=0,
        seniority="graduate",
        skills=("Python", "PyTorch"),
        why="Climate ML role in Oslo using Python and PyTorch.",
    )


def _redirect(location: str) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _req: httpx.Response(302, headers={"Location": location})


def _stream_resp(
    payload: bytes | httpx.SyncByteStream,
    *,
    content_type: str = "text/html",
    encoding: str | None = None,
) -> httpx.Response:
    headers = {"Content-Type": content_type, **({"Content-Encoding": encoding} if encoding else {})}
    return httpx.Response(
        200,
        headers=headers,
        stream=httpx.ByteStream(payload) if isinstance(payload, bytes) else payload,
    )


def _route_client(routes: dict[str, RouteTarget], *, default: RouteTarget = 404) -> httpx.Client:
    """Build a mock httpx.Client matching exact URLs, paths, or trailing path suffixes."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        target = routes.get(url)
        if target is None:
            target = routes.get(request.url.path)
        if target is None:
            target = next(
                (v for k, v in routes.items() if k.startswith("/") and url.endswith(k)), default
            )
        if callable(target):
            return target(request)
        if isinstance(target, int):
            return httpx.Response(target, text="Not found" if target == 404 else "error")
        return html_response(target)

    return make_http_client(handler)


def test_canonicalize_url_and_ledger_suppression(tmp_path: Path) -> None:
    for raw_url, expected in (
        (
            "https://www.example.com/jobs/123/?utm_source=x&gh_src=y&role=ml",
            "https://example.com/jobs/123?role=ml",
        ),
        (
            "https://no.linkedin.com/jobs/view/ml-intern-987654/?trk=abc",
            "https://linkedin.com/jobs/view/987654",
        ),
        (
            "https://www.finn.no/job/fulltime/ad.html?finnkode=555111",
            "https://finn.no/job/ad/555111",
        ),
        ("https://bindeleddet.no/jobs/42/", "https://bindeleddet.no/jobs/42"),
        ("javascript:alert(1)", ""),
        ("file:///etc/passwd", ""),
    ):
        assert canonicalize_url(raw_url) == expected

    ledger_path = write_json(
        tmp_path / "jobs.json",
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
        },
    )
    suppressed = load_suppressed_urls(ledger_path)
    for url in (
        "https://example.com/reported",
        "https://linkedin.com/jobs/view/111",
        "https://example.com/legacy",
        "https://example.com/pending",
    ):
        assert url in suppressed
    assert "https://example.com/unreported" not in suppressed
    assert "https://example.com/rejected" not in suppressed

    # Fallback to seen_jobs.json when jobs.json is absent
    legacy_path = write_json(tmp_path / "seen_jobs.json", ["https://bindeleddet.no/jobs/99/"])
    legacy_suppressed = load_suppressed_urls(
        ledger_path=tmp_path / "missing_jobs.json", legacy_seen_path=legacy_path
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
        _direct("https://example.no/already-reported?utm_source=test", "PyTorch forecasting"),
        _direct("https://example.no/in-flight", "PyTorch forecasting"),
        _direct("https://example.no/old-seen", "PyTorch forecasting"),
        # Filtered by country, senior title, and no track keyword overlap
        _direct(
            "https://example.com/us-role",
            "PyTorch forecasting",
            company="USCorp",
            location="San Francisco, CA",
            country="US",
        ),
        _direct(
            "https://example.no/senior",
            "PyTorch forecasting",
            title="Senior Climate ML Engineer",
            company="Nordic AI",
        ),
        _direct(
            "https://example.no/waiter",
            "Serve coffee in Oslo.",
            title="Office Waiter",
            company="Cafe",
        ),
        # Survivor 1 (secondary country UK)
        _direct(
            "https://example.uk/grad-ai",
            "Machine learning with Python",
            title="AI Engineer Graduate",
            company="LondonStartup",
            country="UK",
            source_id="lever",
        ),
        # Survivor 2 (primary NO + priority Cognite -> #1); duplicated with poorer Brave lead
        _lead(
            "https://example.no/retry-me?utm_campaign=brave",
            company="",
            description="forecasting snippet",
        ),
        _direct(
            "https://example.no/retry-me",
            "Full forecasting and time series PyTorch role in Oslo.",
            source_id="bindeleddet",
        ),
        # Survivor 3 (primary NL -> #2, pushing UK role out due to cap=2)
        _direct(
            "https://example.nl/ml-intern",
            "CUDA and LLM systems with PyTorch",
            title="ML Engineer Intern",
            company="AmsterdamLab",
            country="NL",
        ),
    ]

    result = prefilter_leads_detailed(leads, profile, ledger=ledger)
    assert (
        result.suppressed_count,
        result.filtered_country_count,
        result.filtered_senior_count,
    ) == (3, 1, 1)
    assert (result.filtered_keyword_count, result.deduplicated_count, result.truncated_count) == (
        1,
        1,
        1,
    )
    assert len(result.shortlist) == 2
    # Priority employer in primary country NO ranked first, with merged full text retained
    assert result.shortlist[0].url == "https://example.no/retry-me"
    assert result.shortlist[0].needs_page_fetch is False
    assert result.shortlist[0].company == "Cognite"
    assert result.shortlist[1].url == "https://example.nl/ml-intern"

    # When exclude_senior_titles=False, senior roles are NOT filtered out
    allowed = prefilter_leads(
        [
            _direct(
                "https://example.no/senior",
                "PyTorch forecasting",
                title="Senior Climate ML Engineer",
                company="Nordic AI",
            )
        ],
        _profile(exclude_senior_titles=False),
    )
    assert len(allowed) == 1


def test_fetcher_validates_schemes_follows_safe_redirects_and_detects_closed() -> None:
    for bad_scheme in ("file:///etc/passwd", "ftp://example.com/job", "javascript:alert(1)"):
        with pytest.raises(ValueError):
            validate_fetch_url(bad_scheme)
    assert validate_fetch_url("https://example.com/job/1") == "https://example.com/job/1"

    routes: dict[str, RouteTarget] = {
        "https://example.no/redirect": _redirect("/jobs/open"),
        "https://example.no/jobs/open": (
            "<html><head><style>body{}</style><script>bad()</script></head>"
            "<body><h1>ML Intern</h1><p>Work with PyTorch &amp; Python.</p></body></html>"
        ),
        "https://example.no/jobs/closed": "<html><body><p>Sorry, we are no longer accepting applications.</p></body></html>",
        "https://example.no/bad-redirect": _redirect("file:///etc/passwd"),
        "https://example.no/missing": 404,
        "https://example.no/pdf": lambda _r: httpx.Response(
            200, headers={"Content-Type": "application/pdf"}, content=b"%PDF-1.4"
        ),
    }
    with _route_client(routes, default=500) as client:
        ok_page = fetch_posting_page("https://example.no/redirect", client=client)
        assert ok_page.ok is True and ok_page.status_code == 200
        assert ok_page.final_url == "https://example.no/jobs/open"
        assert (
            ok_page.text == "ML Intern Work with PyTorch & Python." and ok_page.is_closed is False
        )

        closed_page = fetch_posting_page("https://example.no/jobs/closed", client=client)
        assert closed_page.ok is True and closed_page.is_closed is True
        assert closed_page.closed_phrase == "no longer accepting applications"

        unsafe_redirect = fetch_posting_page("https://example.no/bad-redirect", client=client)
        assert unsafe_redirect.ok is False and "Unsafe redirect" in (unsafe_redirect.error or "")

        missing_page = fetch_posting_page("https://example.no/missing", client=client)
        assert (
            missing_page.ok is False
            and missing_page.status_code == 404
            and missing_page.is_closed is True
        )

        pdf_page = fetch_posting_page("https://example.no/pdf", client=client)
        assert pdf_page.ok is False and "Unsupported content-type" in (pdf_page.error or "")

        assert fetch_posting_page("file:///etc/passwd", client=client).ok is False

    assert html_to_text("<p>Hello</p><script>x</script><p>World</p>") == "Hello World"
    for text, phrase in (
        ("This role has been filled.", "role has been filled"),
        ("Beklager, annonsen er utløpt.", "annonsen er utløpt"),
        ("Denne stillingen er besatt.", "stillingen er besatt"),
        ("Søknadsfristen er utløpt for denne stillingen.", "søknadsfristen er utløpt"),
    ):
        assert detect_closed_posting(text) == phrase


def test_evidence_extraction_preserves_nulls_and_verifies_only_inspected_text() -> None:
    profile = _profile()
    sparse = PostingEvidence(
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
    hallucinated_lane = PostingEvidence(
        open=True,
        lane="nonexistent_track",
        skills=("PyTorch", "Python"),
        compensation="NOK 650,000",
        compensation_basis="employer_disclosed",
    )
    llm = FakeLLMClient([sparse, hallucinated_lane])

    # 1. Lead with full text already present -> verified via LLM, missing fields stay None
    direct_lead = _direct(
        "https://example.no/jobs/1",
        "Join our Oslo team building PyTorch climate forecasting models.",
        location="Oslo",
        source_id="greenhouse:cognite",
    )
    cand1, used_llm1 = extract_lead_evidence(direct_lead, profile, llm)
    assert used_llm1 is True and cand1.evidence_verified is True and cand1.lane == "climate_ml"
    assert (
        cand1.skills,
        cand1.rolling,
        cand1.phd_required,
        cand1.compensation,
        cand1.compensation_source_url,
    ) == (None,) * 5
    assert "MUST return null" in llm.calls[0][0] and llm.calls[0][0] == EVIDENCE_SYSTEM_PROMPT
    assert "climate_ml" in llm.calls[0][1]

    # 2-4. Fetched pages: valid (unknown lane stripped + compensation URL), 404 failed, deterministic closed
    routes: dict[str, RouteTarget] = {
        "https://careers.example.nl/jobs/2": (
            "<html><body><h1>AI Engineer Intern</h1><p>About the role: Location: Amsterdam, Netherlands. "
            "Salary NOK 650,000. Requirements: PyTorch and Python.</p></body></html>"
        ),
        "https://careers.example.nl/jobs/404": 404,
        "https://careers.example.nl/jobs/closed": "<html><body><p>This position is closed.</p></body></html>",
    }
    with _route_client(routes, default=500) as client:
        brave_lead = _lead(
            "https://careers.example.nl/jobs/2",
            title="AI Engineer Intern",
            company="DutchAI",
            location="Amsterdam",
            country="NL",
            source_id="brave_search:nl",
            description="short snippet only",
        )
        cand2, used_llm2 = extract_lead_evidence(brave_lead, profile, llm, http_client=client)
        assert used_llm2 is True and cand2.evidence_verified is True and cand2.lane is None
        assert cand2.skills == ("PyTorch", "Python") and cand2.compensation == "NOK 650,000"
        assert cand2.compensation_source_url == "https://careers.example.nl/jobs/2"

        failed_lead = _lead(
            "https://careers.example.nl/jobs/404",
            title="Missing Role",
            company="DutchAI",
            country="NL",
            source_id="brave_search:nl",
            description="snippet",
        )
        cand3, used_llm3 = extract_lead_evidence(failed_lead, profile, llm, http_client=client)
        assert used_llm3 is False and cand3.evidence_verified is False and cand3.open is False

        closed_lead = _lead(
            "https://careers.example.nl/jobs/closed",
            title="Closed Role",
            company="DutchAI",
            country="NL",
            source_id="brave_search:nl",
        )
        cand4, used_llm4 = extract_lead_evidence(closed_lead, profile, llm, http_client=client)
        assert used_llm4 is False and cand4.evidence_verified is True and cand4.open is False

    # 5. Empty description with needs_page_fetch=False -> NOT verified, no LLM call
    cand5, used_llm5 = extract_lead_evidence(
        _direct("https://example.no/empty", "", title="Empty Desc", company="NoText"), profile, llm
    )
    assert used_llm5 is False and cand5.evidence_verified is False and len(llm.calls) == 2


def test_extract_verified_candidates_isolates_llm_errors_and_enforces_budget() -> None:
    profile = _profile(max_llm_extractions=2)
    llm = FakeLLMClient([RuntimeError("temporary LLM outage"), _ev()])
    leads = [
        _direct(f"https://example.no/jobs/{idx}", title=f"Climate ML Intern {idx}")
        for idx in range(3)
    ]

    candidates = extract_verified_candidates(leads, profile, llm)
    assert len(llm.calls) == 2 and len(candidates) == 2
    assert candidates[0].evidence_verified is False  # LLM error isolated
    assert candidates[1].evidence_verified is True and candidates[1].lane == "climate_ml"


def test_run_extraction_pipeline_end_to_end_stage_a_and_b() -> None:
    profile = _profile(max_llm_extractions=5)
    llm = FakeLLMClient([_ev(skills=("PyTorch", "Python"))])
    leads = [
        _direct("https://example.no/senior", "PyTorch forecasting", title="Senior Climate ML Lead"),
        _lead(
            "https://example.no/live-brave-hit",
            company="Cognite",
            description="PyTorch climate forecasting snippet",
        ),
    ]
    with _route_client({}, default=_OSLO_POSTING_HTML) as client:
        result = run_extraction_pipeline(leads, profile, llm, http_client=client)

    assert result.prefilter.filtered_senior_count == 1 and len(result.prefilter.shortlist) == 1
    assert (result.llm_calls, result.verified_count, result.unverified_count) == (1, 1, 0)
    assert (
        result.candidates[0].evidence_verified is True and result.candidates[0].lane == "climate_ml"
    )


def test_fetcher_ssrf_blocks_credentials_private_ips_and_dns_rebinding() -> None:
    assert is_public_ip("93.184.216.34") is True
    for private_ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "10.0.0.5", "169.254.169.254"):
        assert is_public_ip(private_ip) is False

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

    # DNS resolution to a private IP on initial request or redirect target blocks BEFORE hitting destination.
    called_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        if str(request.url) == "https://public.example.com/jobs/1":
            return httpx.Response(302, headers={"Location": "https://rebind.example.com/internal"})
        return httpx.Response(200, text="<p>secret internal data</p>")

    dns_map = {"public.example.com": ["93.184.216.34"], "rebind.example.com": ["169.254.169.254"]}
    fake_dns = lambda host, _port: dns_map.get(host, ["127.0.0.1"])

    with make_http_client(handler) as client:
        blocked_initial = fetch_posting_page(
            "https://internal-dns.example.com/jobs/1", client=client, dns_resolver=fake_dns
        )
        assert blocked_initial.ok is False and "non-public" in (blocked_initial.error or "").lower()
        assert called_urls == []

        blocked_redirect = fetch_posting_page(
            "https://public.example.com/jobs/1", client=client, dns_resolver=fake_dns
        )
        assert (
            blocked_redirect.ok is False and "non-public" in (blocked_redirect.error or "").lower()
        )
        assert called_urls == ["https://public.example.com/jobs/1"]

    # Connection-time backend itself rejects non-public resolved IPs.
    backend = _PublicOnlyNetworkBackend(resolver=lambda _host, _port: ["10.1.2.3"])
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

    handler = lambda _req: _stream_resp(CountingStream())
    with make_http_client(handler) as client:
        page = fetch_posting_page("https://example.no/jobs/huge", client=client, max_bytes=250)
    assert page.ok is True and page.truncated is True and stream_closed is True
    assert chunks_yielded <= 4  # stopped streaming immediately after hitting max_bytes

    ticks = iter([0.0, 0.1, 2.0, 3.0])
    with make_http_client(handler) as client:
        timed_out = fetch_posting_page(
            "https://example.no/jobs/slow",
            client=client,
            timeout=1.0,
            time_fn=lambda: next(ticks, 5.0),
        )
    assert timed_out.ok is False and "time budget" in (timed_out.error or "").lower()


def test_evidence_rejects_generic_careers_homepage_signin_all_null_and_truncated() -> None:
    profile = _profile()
    # One all-null response for the direct lead check; fetched generic/auth/truncated must NOT call LLM.
    llm = FakeLLMClient([PostingEvidence()])
    routes: dict[str, RouteTarget] = {
        "https://acme.example.com/jobs/expired-id": _redirect("/careers"),
        "https://acme.example.com/careers": (
            "<html><body><h1>Careers at Acme</h1>"
            "<p>Explore our culture, values, benefits, and open departments.</p></body></html>"
        ),
        "https://acme.example.com/jobs/auth": "<html><body><p>Please sign in to view this job posting.</p></body></html>",
        "https://acme.example.com/jobs/giant": (
            "<html><body><h1>Climate ML Intern</h1><p>"
            + ("Oslo PyTorch " * 200)
            + "</p></body></html>"
        ),
    }
    with _route_client(routes) as client:
        for url, extra_kwargs in (
            ("https://acme.example.com/jobs/expired-id", {}),
            ("https://acme.example.com/jobs/auth", {}),
            ("https://acme.example.com/jobs/giant", {"max_response_bytes": 300}),
        ):
            cand, used = extract_lead_evidence(
                _lead(url), profile, llm, http_client=client, **extra_kwargs
            )
            assert used is False and cand.evidence_verified is False

    # Prompt-truncated direct posting -> unverified, no LLM call
    oversized = _direct(
        "https://acme.example.com/jobs/long-direct",
        "Oslo PyTorch forecasting. " * 200,
        company="Acme",
    )
    c_prompt_trunc, used = extract_lead_evidence(oversized, profile, llm, max_prompt_text_chars=200)
    assert used is False and c_prompt_trunc.evidence_verified is False

    # All-null PostingEvidence from LLM -> MUST remain evidence_verified=False
    c_null, used = extract_lead_evidence(
        _direct(
            "https://acme.example.com/jobs/all-null",
            "Climate ML Intern in Oslo using PyTorch.",
            company="Acme",
        ),
        profile,
        llm,
    )
    assert used is True and c_null.evidence_verified is False


def test_prefilter_hash_aware_suppression_reconsiders_changed_reported_postings() -> None:
    profile = _profile()
    unchanged = _direct(
        "https://example.no/jobs/unchanged",
        "Original PyTorch forecasting description.",
        location="Oslo",
    )
    changed_before = _direct(
        "https://example.no/jobs/changed", "Old PyTorch forecasting description.", location="Oslo"
    )
    changed_now = changed_before.model_copy(
        update={"description": "Updated PyTorch time series forecasting requirements."}
    )
    pending = _direct(
        "https://example.no/jobs/pending",
        "Changed text while pending delivery must still be suppressed.",
        location="Oslo",
    )
    needs_fetch = _lead(
        "https://example.no/jobs/needs-fetch",
        company="Cognite",
        location="Oslo",
        description="Short snippet about PyTorch forecasting.",
    )
    ledger = {
        "version": 2,
        "jobs": {
            "https://example.no/jobs/unchanged": {
                "status": "reported",
                "content_hash": compute_lead_content_hash(unchanged),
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
        [unchanged, changed_now, pending, needs_fetch], profile, ledger=ledger
    )
    surviving = {lead.url for lead in result.shortlist}
    assert result.suppressed_count == 2  # unchanged + pending_delivery
    assert (
        "https://example.no/jobs/unchanged" not in surviving
        and "https://example.no/jobs/pending" not in surviving
    )
    assert (
        "https://example.no/jobs/changed" in surviving
        and "https://example.no/jobs/needs-fetch" in surviving
    )


def test_max_extractions_override_is_clamped_to_profile_ceiling() -> None:
    profile = _profile(max_llm_extractions=2)
    leads = [
        _direct(f"https://example.no/jobs/cap-{idx}", title=f"Climate ML Intern {idx}")
        for idx in range(5)
    ]

    assert len(prefilter_leads(leads, profile, max_extractions=10)) == 2
    assert len(prefilter_leads(leads, profile, max_extractions=1)) == 1

    llm = FakeLLMClient([_ev(), _ev()])
    candidates = extract_verified_candidates(leads, profile, llm, max_extractions=10)
    assert len(candidates) == 2 and len(llm.calls) == 2

    pipe_result = run_extraction_pipeline(
        leads, profile, FakeLLMClient([_ev(), _ev()]), max_extractions=10
    )
    assert len(pipe_result.prefilter.shortlist) == 2 and pipe_result.llm_calls == 2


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
            dns_resolver=lambda _h, _p: ["127.0.0.1"],
        )
    assert (
        ordinary_called is False and page.ok is False and "non-public" in (page.error or "").lower()
    )


def test_fetcher_absolute_deadline_covers_dns_headers_and_body_stalls() -> None:
    # 1. Stall before headers (handler advances clock past deadline)
    clock_val = [0.0]

    def stall_headers(_req: httpx.Request) -> httpx.Response:
        clock_val[0] = 2.5
        return html_response("<p>late</p>")

    with make_http_client(stall_headers) as client:
        hdr_timeout = fetch_posting_page(
            "https://example.no/jobs/slow-headers",
            client=client,
            timeout=1.0,
            time_fn=lambda: clock_val[0],
        )
    assert hdr_timeout.ok is False and "time budget" in (hdr_timeout.error or "").lower()

    # 2. Stall between body chunks
    body_clock = [0.0]

    class StallingBodyStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"<p>first chunk</p>"
            body_clock[0] = 2.0
            yield b"<p>second chunk after deadline</p>"

    with make_http_client(lambda _r: _stream_resp(StallingBodyStream())) as client:
        body_timeout = fetch_posting_page(
            "https://example.no/jobs/slow-body",
            client=client,
            timeout=1.0,
            time_fn=lambda: body_clock[0],
        )
    assert body_timeout.ok is False and "time budget" in (body_timeout.error or "").lower()

    # 3. Stall during DNS resolution
    release_dns = threading.Event()

    def slow_dns(_host: str, _port: int) -> list[str]:
        release_dns.wait(timeout=2.0)
        return ["93.184.216.34"]

    try:
        with make_http_client(lambda _r: httpx.Response(200, text="ok")) as client:
            dns_timeout = fetch_posting_page(
                "https://slow-dns.example.com/jobs/1",
                client=client,
                timeout=0.05,
                dns_resolver=slow_dns,
            )
    finally:
        release_dns.set()
    assert dns_timeout.ok is False and "timed out" in (dns_timeout.error or "").lower()


def test_fetcher_gzip_bounds_multimember_incomplete_zero_byte_and_unsupported_encoding() -> None:
    huge_html = b"<html><body><p>" + (b"PyTorch forecasting " * 5000) + b"</p></body></html>"
    compressed = gzip.compress(huge_html)
    assert len(compressed) < 2000  # small compressed payload expanding to ~100KB

    part1 = b"<html><body><h1>Climate ML Intern</h1>"
    part2 = b"<p>Location: Oslo, Norway. Requirements: PyTorch.</p></body></html>"
    multi_gzip = gzip.compress(part1) + gzip.compress(part2)
    truncated_gzip = gzip.compress(part1 + part2)[:-6]
    empty_valid_gzip = gzip.compress(b"")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("accept-encoding") == "identity"
        path = request.url.path
        if path.endswith("/gzip"):
            return _stream_resp(compressed, encoding="gzip")
        if path.endswith("/br"):
            return _stream_resp(b"compressed-br", encoding="br")
        if path.endswith("/multi"):
            return _stream_resp(multi_gzip, encoding="gzip")
        if path.endswith("/incomplete"):
            return _stream_resp(truncated_gzip, encoding="gzip")
        if path.endswith("/zero-bytes"):
            return _stream_resp(b"", encoding="gzip")
        return _stream_resp(empty_valid_gzip, encoding="gzip")

    with make_http_client(handler) as client:
        gzip_page = fetch_posting_page("https://example.no/jobs/gzip", client=client, max_bytes=256)
        assert gzip_page.ok is True and gzip_page.truncated is True and len(gzip_page.text) <= 256

        br_page = fetch_posting_page("https://example.no/jobs/br", client=client, max_bytes=256)
        assert br_page.ok is False and "content-encoding" in (br_page.error or "").lower()

        multi_page = fetch_posting_page("https://example.no/jobs/multi", client=client)
        assert multi_page.ok is True and multi_page.truncated is False
        assert "Climate ML Intern" in multi_page.text and "PyTorch" in multi_page.text

        for bad_path in ("/incomplete", "/zero-bytes"):
            bad_page = fetch_posting_page(f"https://example.no/jobs{bad_path}", client=client)
            assert bad_page.ok is False and "incomplete" in (bad_page.error or "").lower()

        empty_member = fetch_posting_page("https://example.no/jobs/empty-gzip", client=client)
        assert empty_member.ok is True and empty_member.text == ""


def test_fetcher_errors_malformed_redirect_invalid_url_html_parser_and_codec_do_not_abort_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile()
    llm = FakeLLMClient([_ev(skills=("PyTorch",))])
    real_parse = fetcher_mod._parse_html_single_pass

    def flaky_parse(raw: str) -> tuple[str, str, str, str]:
        if "TRIGGER_ASSERTION" in raw:
            raise AssertionError("simulated stdlib HTMLParser assertion")
        return real_parse(raw)

    monkeypatch.setattr(fetcher_mod, "_parse_html_single_pass", flaky_parse)

    def raise_invalid(_req: httpx.Request) -> httpx.Response:
        raise httpx.InvalidURL("malformed redirect URL inside httpx")

    routes: dict[str, RouteTarget] = {
        "/bad-loc": _redirect("http://[malformed"),
        "/raise-invalid-url": raise_invalid,
        "/bad-html": "<html><body>TRIGGER_ASSERTION</body></html>",
        # 'idna' codec raises UnicodeError even with errors='replace' on invalid labels.
        "/bad-codec": lambda _r: _stream_resp(
            b"<html><body>" + (b"a" * 100) + b"</body></html>",
            content_type="text/html; charset=idna",
        ),
    }
    leads = [
        _lead(
            "https://example.no/jobs/bad-loc",
            title="Climate ML Intern Broken Redirect",
            company="BrokenCo",
        ),
        _lead("https://example.no/jobs/raise-invalid-url", company="BadRedirect"),
        _lead("https://example.no/jobs/bad-html", company="BadHtml"),
        _lead("https://example.no/jobs/bad-codec", company="BadCodec"),
        _lead("https://example.no/jobs/good", company="GoodCo"),
    ]
    with _route_client(routes, default=_OSLO_POSTING_HTML) as client:
        candidates = extract_verified_candidates(leads, profile, llm, http_client=client)

    assert len(candidates) == 5
    assert all(
        c.evidence_verified is exp
        for c, exp in zip(candidates, (False, False, False, False, True), strict=True)
    )
    assert candidates[-1].lane == "climate_ml" and len(llm.calls) == 1


@pytest.mark.parametrize(
    ("req_url", "page_or_redir", "forbidden_alias"),
    [
        # Redirected and direct careers index pages mentioning exact target title
        (
            "https://acme.example.com/jobs/expired-42",
            (
                "/careers",
                "<html><body><h1>Open Positions</h1><p>Filter by department: Climate ML Intern - Oslo | Backend Engineer - London | Sales Rep.</p></body></html>",
            ),
            None,
        ),
        (
            "https://acme.example.com/open-roles",
            "<html><body><h1>Open Roles</h1><p>Browse jobs: Climate ML Intern, Product Manager, Account Executive.</p></body></html>",
            None,
        ),
        (
            "https://acme.example.com/dir-index",
            "<html><body><h1>Open Positions</h1><p>General application requirements: CV and cover letter. Browse jobs: Climate ML Intern, Backend Engineer, Sales Rep.</p></body></html>",
            None,
        ),
        # Multi-JobPosting and marked-index JSON-LD schemas (flat, with requirements, nested ItemList, FQ schema)
        (
            "https://acme.example.com/multi-schema",
            '<html><head><script type="application/ld+json">[{"@type":"JobPosting","title":"Climate ML Intern"},{"@type":"JobPosting","title":"Backend Engineer"}]</script></head><body><h1>Open Roles</h1><p>Climate ML Intern and Backend Engineer.</p></body></html>',
            None,
        ),
        (
            "https://acme.example.com/jobs/multi-with-reqs",
            '<html><head><script type="application/ld+json">[{"@type":"JobPosting","title":"Climate ML Intern"},{"@type":"JobPosting","title":"Backend Engineer"}]</script></head><body><h1>Climate ML Intern</h1><p>Requirements: Python and PyTorch.</p></body></html>',
            None,
        ),
        (
            "https://acme.example.com/jobs/marked-index-schema",
            '<html><head><script type="application/ld+json">{"@type":"JobPosting","title":"Climate ML Intern"}</script></head><body><main><h1>Open Positions</h1><p>Browse jobs: Climate ML Intern, Sales Rep.</p></main></body></html>',
            None,
        ),
        (
            "https://acme.example.com/jobs/nested-itemlist",
            '<html><head><script type="application/ld+json">{"@type":"ItemList","itemListElement":[{"@type":"ListItem","item":{"@type":"JobPosting","title":"Climate ML Intern"}},{"@type":"ListItem","item":{"@type":"JobPosting","title":"Backend Engineer"}}]}</script></head><body><h1>Climate ML Intern</h1><p>Requirements: Python and PyTorch.</p></body></html>',
            None,
        ),
        (
            "https://acme.example.com/jobs/fq-itemlist",
            '<html><head><script type="application/ld+json">{"@type":"ItemList","itemListElement":[{"@type":"ListItem","item":{"@type":"https://schema.org/JobPosting","title":"Climate ML Intern"}},{"@type":"ListItem","item":{"@type":"https://schema.org/JobPosting","title":"Backend Engineer"}}]}</script></head><body><main><h1>Climate ML Intern</h1><p>Requirements: PyTorch.</p></main></body></html>',
            None,
        ),
        # Unsafe redirects: generic closure, different requisition, query-ID change, slug-to-closure
        (
            "https://acme.example.com/jobs/101",
            ("/job-closed", "<html><body><p>This job is closed.</p></body></html>"),
            "https://acme.example.com/job-closed",
        ),
        (
            "https://acme.example.com/jobs/102",
            ("/jobs/202", _OSLO_POSTING_HTML),
            "https://acme.example.com/jobs/202",
        ),
        (
            "https://acme.example.com/careers/detail?jobId=101",
            (
                "/careers/detail?jobId=202",
                "<html><body><main><h1>Climate ML Intern</h1><p>Job location: Oslo, Norway. Requirements: PyTorch.</p></main></body></html>",
            ),
            "https://acme.example.com/careers/detail?jobId=202",
        ),
        (
            "https://acme.example.com/careers/climate-ml-intern",
            (
                "/careers/no-longer-available",
                "<html><body><main><p>This job is no longer available.</p></main></body></html>",
            ),
            "https://acme.example.com/careers/no-longer-available",
        ),
    ],
)
def test_index_multi_schema_and_unsafe_redirects_stay_unverified_and_unaliased(
    req_url: str, page_or_redir: str | tuple[str, str], forbidden_alias: str | None
) -> None:
    from urllib.parse import urljoin

    profile, llm, seen = _profile(), FakeLLMClient([]), []
    if isinstance(page_or_redir, tuple):
        redir_to, target_html = page_or_redir
        dest_url = urljoin(req_url, redir_to)
        expected_urls = [req_url, dest_url]

        def handler(req: httpx.Request) -> httpx.Response:
            seen.append(str(req.url))
            if str(req.url) == req_url:
                return httpx.Response(302, headers={"Location": redir_to})
            return html_response(target_html) if str(req.url) == dest_url else httpx.Response(404)
    else:
        expected_urls = [req_url]

        def handler(req: httpx.Request) -> httpx.Response:
            seen.append(str(req.url))
            return html_response(page_or_redir) if str(req.url) == req_url else httpx.Response(404)

    with make_http_client(handler) as client:
        cand, used = extract_lead_evidence(_lead(req_url), profile, llm, http_client=client)
    assert seen == expected_urls
    assert used is False and cand.evidence_verified is False
    if forbidden_alias is not None:
        assert forbidden_alias not in cand.alternate_urls


@pytest.mark.parametrize(
    ("url", "country", "html", "expect_oslo_loc"),
    [
        (
            "https://acme.example.com/jobs/jsonld-1",
            None,
            '<html><head><script type="application/ld+json">{"@context":"https://schema.org","@type":"JobPosting","title":"Climate ML Intern","jobLocation":{"@type":"Place","address":{"addressLocality":"Oslo","addressCountry":"NO"}}}</script></head><body><h1>Climate ML Intern</h1><p>Work on weather forecasting with PyTorch.</p></body></html>',
            False,
        ),
        (
            "https://acme.example.com/jobs/genuine-with-nav",
            "NO",
            '<html><body><nav><a href="/jobs">View all jobs</a></nav><main><h1>Climate ML Intern</h1><p>Job location: Oslo, Norway</p><p>Requirements: Python and PyTorch forecasting.</p></main></body></html>',
            True,
        ),
        (
            "https://acme.example.com/jobs/main-header",
            None,
            '<html><body><header><p>Location: New York, USA</p></header><nav><a href="/jobs">View all jobs</a></nav><main><header><h1>Climate ML Intern</h1></header><p>This role is based in Oslo, Norway.</p><p>Requirements: Python and PyTorch forecasting.</p></main></body></html>',
            True,
        ),
        (
            "https://acme.example.com/jobs/scoped-nav-ok",
            None,
            '<html><body><header><p>Please sign in</p></header><nav><a href="/jobs">View all jobs</a></nav><main><nav><p>Job location: Oslo, Norway</p></nav><h1>Climate ML Intern</h1><p>Requirements: Python and PyTorch forecasting.</p></main></body></html>',
            True,
        ),
        (
            "https://global.example.com/jobs/prose-then-label",
            None,
            "<html><body><h1>Climate ML Intern</h1><p>We are an AI startup based in Boston, USA.</p><p>Job location: Oslo, Norway</p><p>Requirements: Python and PyTorch.</p></body></html>",
            True,
        ),
    ],
)
def test_verified_detail_pages_preserve_role_location_over_chrome_and_prose(
    url: str, country: str | None, html: str, expect_oslo_loc: bool
) -> None:
    profile = _profile()
    llm = FakeLLMClient([_ev(skills=("PyTorch",))])
    with _route_client({}, default=html) as client:
        cand, used = extract_lead_evidence(
            _lead(url, country=country), profile, llm, http_client=client
        )
    assert used is True and cand.evidence_verified is True and cand.country == "NO"
    if expect_oslo_loc:
        assert "Oslo" in cand.location


def test_redirect_to_login_never_added_as_job_alias() -> None:
    profile = _profile()
    llm = FakeLLMClient([])
    login_redir = _redirect("https://acme.example.com/login")
    routes: dict[str, RouteTarget] = {
        "https://acme.example.com/jobs/1": login_redir,
        "https://acme.example.com/jobs/2": login_redir,
    }
    leads = [
        _lead("https://acme.example.com/jobs/1"),
        _lead("https://acme.example.com/jobs/2", title="AI Engineer Intern"),
    ]
    with _route_client(
        routes, default="<html><body><p>Please sign in to view this role.</p></body></html>"
    ) as client:
        candidates = extract_verified_candidates(leads, profile, llm, http_client=client)

    assert len(candidates) == 2
    for cand in candidates:
        assert cand.evidence_verified is False
        assert "https://acme.example.com/login" not in cand.alternate_urls


@pytest.mark.parametrize(
    ("lead_kwargs", "html", "expected_country", "check_pipeline"),
    [
        (
            {
                "url": "https://careers.example.com/jobs/us-hidden",
                "company": "",
                "country": None,
                "description": "Build PyTorch forecasting models.",
            },
            "<html><body><h1>Climate ML Intern</h1><p>Location: San Francisco, CA, United States. Build PyTorch models.</p></body></html>",
            "US",
            True,
        ),
        (
            {
                "url": "https://globalai.example.com/jobs/sf-1",
                "company": "GlobalAI",
                "country": "NO",
                "description": "Climate ML Intern — Norway search result snippet",
            },
            "<html><body><h1>Climate ML Intern</h1><p>Location: San Francisco, CA, United States. Responsibilities: Build PyTorch climate forecasting models.</p><footer>Our global offices include Oslo and Amsterdam.</footer></body></html>",
            "US",
            True,
        ),
        (
            {
                "url": "https://global.example.com/jobs/office-vs-role",
                "company": "GlobalAI",
                "country": "NO",
            },
            "<html><body><h1>Climate ML Intern</h1><p>Office location: Oslo, Norway. Job location: San Francisco, CA. Requirements: PyTorch forecasting.</p></body></html>",
            "US",
            False,
        ),
        (
            {
                "url": "https://uslab.example.com/jobs/cambridge-us",
                "company": "USLab",
                "country": None,
                "source_id": "brave_search:uk",
            },
            '<html><head><script type="application/ld+json">{"@type":"JobPosting","title":"Climate ML Intern","jobLocation":{"@type":"Place","address":{"addressLocality":"Cambridge","addressRegion":"MA","addressCountry":"US"}}}</script></head><body><h1>Climate ML Intern</h1><p>Requirements: PyTorch.</p></body></html>',
            "US",
            False,
        ),
        (
            {
                "url": "https://uslab.example.com/jobs/cambridge-adjacent",
                "company": "USLab",
                "country": "UK",
                "source_id": "brave_search:uk",
            },
            "<html><body><h1>Climate ML Intern</h1><p>Job location: Cambridge, MA, US</p><p>Requirements: Python and PyTorch.</p></body></html>",
            "US",
            False,
        ),
        (
            {
                "url": "https://acme.example.com/jobs/chrome-only-location",
                "country": None,
                "source_id": "brave_search:uk",
            },
            '<html><head><script type="application/ld+json">{"@type":"https://schema.org/JobPosting","title":"Climate ML Intern"}</script></head><body><header><p>Location: United Kingdom</p></header></body></html>',
            None,
            False,  # must NOT inherit UK from site chrome header
        ),
    ],
)
def test_stage_b_rejects_outside_target_geography_and_chrome_only_locations(
    lead_kwargs: dict[str, Any], html: str, expected_country: str | None, check_pipeline: bool
) -> None:
    profile = _profile()
    llm = FakeLLMClient([])
    lead = _lead(**lead_kwargs)
    with _route_client({}, default=html) as client:
        cand, used = extract_lead_evidence(lead, profile, llm, http_client=client)
        assert used is False and cand.evidence_verified is False
        assert cand.rejection_reason == "outside_target_geography"
        assert (
            (cand.country == expected_country)
            if expected_country is not None
            else (cand.country != "UK")
        )

        if check_pipeline:
            result = run_extraction_pipeline([lead], profile, llm, http_client=client)
            assert len(result.prefilter.shortlist) == 1
            assert result.filtered_geography_count == 1
            assert result.candidates == () and result.llm_calls == 0


def test_stage_a_defers_web_geography_so_stage_b_verifies_real_oslo_posting() -> None:
    profile = _profile()
    llm = FakeLLMClient([_ev(skills=("PyTorch",))])
    # Out-of-market discovery snippet ("San Francisco" -> US, needs_page_fetch=True)
    # is NOT discarded by Stage A; Stage B fetches the real Oslo posting and verifies it.
    out_of_market = _lead(
        "https://nordic.example.no/jobs/really-oslo",
        company="NordicLab",
        location="San Francisco",
        country="US",
        description="San Francisco HQ startup hiring Climate ML Intern for PyTorch forecasting.",
    )
    with _route_client({}, default=_OSLO_POSTING_HTML) as client:
        result = run_extraction_pipeline([out_of_market], profile, llm, http_client=client)

    assert len(result.prefilter.shortlist) == 1 and len(result.candidates) == 1
    assert result.candidates[0].evidence_verified is True
    assert result.candidates[0].country == "NO" and "Oslo" in result.candidates[0].location
    assert "Country: NO" in llm.calls[0][1]


def test_stage_b_suppresses_unchanged_reported_fetched_lead_and_extracts_changed_one() -> None:
    profile = _profile()
    unchanged_body = "Climate ML Intern About the role: Location: Oslo, Norway. Requirements: Python and PyTorch forecasting."
    unchanged_lead = _lead(
        "https://example.no/jobs/unchanged-fetch",
        company="Cognite",
        location="Oslo",
        description="Short snippet about PyTorch forecasting.",
    )
    changed_lead = _lead(
        "https://example.no/jobs/changed-fetch",
        company="Cognite",
        location="Oslo",
        description="Short snippet about PyTorch forecasting.",
    )
    ledger = {
        "version": 2,
        "jobs": {
            lead.url: {
                "status": "reported",
                "content_hash": compute_lead_content_hash(
                    lead.model_copy(
                        update={"description": unchanged_body, "location": "Oslo, Norway"}
                    )
                ),
            }
            for lead in (unchanged_lead, changed_lead)
        },
    }
    routes: dict[str, RouteTarget] = {
        "/unchanged-fetch": (
            "<html><body><h1>Climate ML Intern</h1><p>About the role: Location: Oslo, Norway. "
            "Requirements: Python and PyTorch forecasting.</p></body></html>"
        ),
    }
    changed_html = (
        "<html><body><h1>Climate ML Intern</h1><p>About the role: Location: Oslo, Norway. "
        "Updated requirements: Python, PyTorch, and JAX forecasting.</p></body></html>"
    )
    llm = FakeLLMClient([_ev(skills=("Python", "PyTorch", "JAX"))])

    with _route_client(routes, default=changed_html) as client:
        result = run_extraction_pipeline(
            [unchanged_lead, changed_lead], profile, llm, ledger=ledger, http_client=client
        )

    assert len(result.prefilter.shortlist) == 2 and result.suppressed_unchanged_count == 1
    assert result.llm_calls == 1 and len(result.candidates) == 1
    assert result.candidates[0].url == "https://example.no/jobs/changed-fetch"
    assert result.candidates[0].evidence_verified is True


def test_pooled_deadline_stream_uses_fresh_deadline_on_second_fetch() -> None:
    class DummyStream(httpcore.NetworkStream):
        def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
            assert timeout is not None and timeout > 0
            return b"ok"

        def write(self, buffer: bytes, timeout: float | None = None) -> None:
            assert timeout is not None and timeout > 0

        def close(self) -> None:
            pass

    pooled = _DeadlineNetworkStream(DummyStream())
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


def test_stage_b_suppresses_repeat_run_using_real_v2_pipeline_ledger_hash() -> None:
    from job_crawler.pipeline import content_hash as pipeline_content_hash

    profile = _profile()
    html_body = (
        "<html><body><h1>Climate ML Intern</h1><p>Job location: Oslo, Norway</p>"
        "<p>Requirements: Python and PyTorch forecasting.</p></body></html>"
    )
    lead = _lead(
        "https://example.no/jobs/v2-repeat",
        company="Cognite",
        location="Oslo",
        description="Short snippet about PyTorch forecasting.",
    )

    def _v2_ledger(cand: Any) -> dict[str, Any]:
        return {
            "version": 2,
            "jobs": {
                "https://example.no/jobs/v2-repeat": {
                    "url": cand.url,
                    "status": "reported",
                    "content_hash": pipeline_content_hash(cand.model_dump()),
                }
            },
        }

    # First run resolves location to "Oslo, Norway"; repeat run suppresses in Stage B with 0 LLM calls.
    with _route_client({}, default=html_body) as client:
        first = run_extraction_pipeline(
            [lead], profile, FakeLLMClient([_ev(skills=("Python", "PyTorch"))]), http_client=client
        )
        assert first.llm_calls == 1 and first.candidates[0].location == "Oslo, Norway"

        second = run_extraction_pipeline(
            [lead],
            profile,
            FakeLLMClient([]),
            ledger=_v2_ledger(first.candidates[0]),
            http_client=client,
        )
        assert (
            second.suppressed_unchanged_count == 1
            and second.llm_calls == 0
            and second.candidates == ()
        )

        # Repeat run when a deadline was learned during LLM extraction: final v2 hash check still suppresses!
        dl_ev = _ev(deadline="2026-12-31", skills=("Python", "PyTorch"))
        dl_first = run_extraction_pipeline(
            [lead], profile, FakeLLMClient([dl_ev]), http_client=client
        )
        assert dl_first.candidates[0].deadline == "2026-12-31"

        dl_second = run_extraction_pipeline(
            [lead],
            profile,
            FakeLLMClient([dl_ev]),
            ledger=_v2_ledger(dl_first.candidates[0]),
            http_client=client,
        )
        assert dl_second.suppressed_unchanged_count == 1 and dl_second.candidates == ()


def test_detect_closed_posting_norwegian_finn_phrases() -> None:
    for closed in (
        "Beklager, annonsen er utløpt og kan ikke lenger søkes på.",
        "Stillingsannonsen er utløpt.",
        "Søknadsfristen er utløpt for denne stillingen.",
        "Denne stillingen er besatt.",
        "Denne annonsen er inaktiv.",
    ):
        assert detect_closed_posting(closed)

    # Active FINN ads frequently mention conditional/future hiring before the deadline.
    for active in (
        "Vi søker en dyktig Machine Learning Engineer i Oslo.",
        "Vi vurderer søknader fortløpende og stillingen kan bli besatt før søknadsfristen er utløpt.",
        "Vi vurderer søknader fortløpende, og stillingen kan bli besatt før søknadsfristen er utløpt.",
        "Når søknadsfristen er utløpt, går vi gjennom alle innkomne søknader.",
        "Dersom stillingen er besatt før fristen, vil annonsen bli avpublisert.",
    ):
        assert detect_closed_posting(active) is None


@pytest.mark.parametrize(
    ("path", "html", "expected_closed", "expected_phrase"),
    [
        (
            "/job/ad/expired",
            "<html><body><main><h1>Machine Learning Engineer</h1><p>Annonsen er utløpt</p><p>Se lignende stillinger i Oslo</p></main></body></html>",
            True,
            "annonsen er utløpt",
        ),
        (
            "/job/ad/expired_comma",
            "<html><body><main><h1>Machine Learning Engineer</h1><p>Denne annonsen er utløpt, og kan ikke lenger søkes på.</p></main></body></html>",
            True,
            "annonsen er utløpt",
        ),
        (
            "/job/ad/active",
            "<html><body><main><h1>Machine Learning Engineer</h1><p>Vi vurderer søknader fortløpende og stillingen kan bli besatt før\nsøknadsfristen er utløpt.</p></main></body></html>",
            False,
            None,
        ),
        (
            "/job/ad/expired_nbsp",
            "<html><body><main><h1>Machine Learning Engineer</h1><p>Annonsen&nbsp;er utløpt</p></main></body></html>",
            True,
            "annonsen er utløpt",
        ),
        (
            "/job/ad/fristen_badge",
            "<html><body><main><div><span>Fristen er utløpt</span></div><h1>Data Scientist</h1><dl><dt>Søknadsfrist</dt><dd>Snarest</dd></dl></main></body></html>",
            True,
            "fristen er utløpt",
        ),
        (
            "/job/ad/comma_banner",
            "<html><body><main><h1>Data Scientist</h1><p>Annonsen er utløpt, se lignende stillinger.</p></main></body></html>",
            True,
            "annonsen er utløpt",
        ),
        (
            "/job/ad/active_br",
            "<html><body><main><h1>Machine Learning Engineer</h1><p>Vi vurderer søknader fortløpende og stillingen kan bli besatt før<br>søknadsfristen er utløpt.</p></main></body></html>",
            False,
            None,
        ),
    ],
)
def test_fetch_posting_page_norwegian_finn_closure_and_active_blocks(
    path: str, html: str, expected_closed: bool, expected_phrase: str | None
) -> None:
    with _route_client({path: html}) as client:
        page = fetch_posting_page(f"https://finn.no{path}", client=client)
    assert (
        page.ok is True
        and page.is_closed is expected_closed
        and page.closed_phrase == expected_phrase
    )


@pytest.mark.parametrize(
    ("path", "block_html", "expected_lines"),
    [
        (
            "/job/ad/pre_location",
            "<pre>Job location: Oslo\nOffice location: Switzerland</pre>",
            "Job location: Oslo\nOffice location: Switzerland",
        ),
        (
            "/job/ad/pre_line_loc",
            '<div style="white-space: pre-line">Location: Oslo\nCompany headquarters: Sweden</div>',
            "Location: Oslo\nCompany headquarters: Sweden",
        ),
    ],
)
def test_fetch_posting_page_preserves_pre_and_pre_line_location_lines(
    path: str, block_html: str, expected_lines: str
) -> None:
    profile = _profile()
    html = (
        f"<html><body><main><h1>Graduate Climate ML Engineer</h1>{block_html}"
        "<p>Build climate ML models in Python and PyTorch.</p></main></body></html>"
    )
    lead = _lead(
        f"https://finn.no{path}",
        title="Graduate Climate ML Engineer",
        company="Nordic Climate Lab",
        location="Oslo",
        source_id="finn",
        evidence_verified=False,
    )
    with _route_client({path: html}) as client:
        page = fetch_posting_page(f"https://finn.no{path}", client=client)
        assert page.ok is True and expected_lines in page.main_block_text

        candidate, used = extract_lead_evidence(
            lead, profile, FakeLLMClient([_finn_grad_ev()]), http_client=client
        )
    assert used is True and candidate.evidence_verified is True and candidate.country == "NO"


def test_finn_norwegian_unicode_title_verification() -> None:
    profile = _profile()
    schema_ld = {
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
    finn_html = (
        f'<html><head><script type="application/ld+json">{json.dumps(schema_ld)}</script></head>'
        "<body><main><h1>Rådgiver maskinlæring</h1>"
        "<p>Arbeidssted: Oslo, Norge. Vi søker en rådgiver maskinlæring med erfaring i "
        "Python, PyTorch og C++ / C# for tidsserieanalyse. Stillingen kan bli besatt før "
        "søknadsfristen er utløpt.</p></main></body></html>"
    )
    handler = lambda req: (
        html_response(finn_html)
        if req.url.host in {"finn.no", "www.finn.no"}
        else httpx.Response(404)
    )
    llm = FakeLLMClient(
        [
            _ev(
                deadline="2026-12-30",
                rolling=False,
                phd_required=False,
                security_clearance=False,
                years_required=0,
                seniority="junior",
                skills=("Python", "PyTorch", "C++"),
                why="Strong Norwegian ML role matching Python and PyTorch experience.",
            )
        ]
    )
    lead = _lead(
        "https://finn.no/job/ad/479708992",
        title="Rådgiver maskinlæring",
        company="Nordisk AI AS",
        location="Oslo",
        source_id="finn",
        evidence_verified=False,
    )
    with make_http_client(handler) as client:
        candidate, used = extract_lead_evidence(lead, profile, llm, http_client=client)
    assert used is True and candidate.evidence_verified is True
    assert candidate.rejection_reason is None and candidate.country == "NO"


def test_single_pass_html_preserves_flat_text_on_malformed_skip_tags_and_evidence_kwarg() -> None:
    html = "<h1>ML Intern</h1><svg><template></svg></template><p>Requirements: Python</p>"
    with _route_client({}, default=html) as client:
        page = fetch_posting_page("https://example.com/jobs/malformed", client=client)
    assert page.ok and page.text == "ML Intern Requirements: Python"
    assert (
        has_positive_evidence(evidence=PostingEvidence(open=True, seniority="internship")) is True
    )


def test_prefilter_drops_stale_undated_and_expired_leads_before_cap() -> None:
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
    profile = _profile(max_llm_extractions=10)
    leads = [
        _direct(
            "https://example.no/stale",
            "PyTorch forecasting",
            posted_at=(now - timedelta(days=90)).isoformat(),
        ),
        _direct(
            "https://example.no/expired",
            "PyTorch forecasting",
            deadline=(now - timedelta(days=1)).isoformat(),
        ),
        _direct(
            "https://example.no/fresh",
            "PyTorch forecasting",
            posted_at=(now - timedelta(days=10)).isoformat(),
        ),
        _direct(
            "https://example.no/old-with-future-dl",
            "PyTorch forecasting",
            posted_at=(now - timedelta(days=90)).isoformat(),
            deadline=(now + timedelta(days=15)).isoformat(),
        ),
        _direct(
            "https://example.no/old-rolling",
            "PyTorch forecasting",
            posted_at=(now - timedelta(days=90)).isoformat(),
            rolling=True,
        ),
    ]
    res = prefilter_leads_detailed(leads, profile, now=now)
    assert res.filtered_stale_count == 2
    assert {l.url for l in res.shortlist} == {
        "https://example.no/fresh",
        "https://example.no/old-with-future-dl",
        "https://example.no/old-rolling",
    }


def test_prefilter_suppresses_unchanged_deterministic_rejections_only() -> None:
    profile = _profile()
    unchanged_rej = _direct(
        "https://example.no/rej-unchanged", "PyTorch forecasting requires 8 years."
    )
    changed_rej_old = _direct(
        "https://example.no/rej-changed", "Old 8 years requirement PyTorch forecasting."
    )
    changed_rej_now = changed_rej_old.model_copy(
        update={"description": "New graduate PyTorch forecasting role."}
    )
    transient_rej = _direct(
        "https://example.no/rej-transient", "PyTorch forecasting transient timeout."
    )
    hashless_rej = _direct("https://example.no/rej-hashless", "PyTorch forecasting without hash.")
    ledger = {
        "version": 2,
        "jobs": {
            unchanged_rej.url: {
                "status": "rejected",
                "rejection_reason": "experience_5_plus",
                "source_content_hash": compute_lead_content_hash(unchanged_rej),
            },
            changed_rej_now.url: {
                "status": "rejected",
                "rejection_reason": "experience_5_plus",
                "source_content_hash": compute_lead_content_hash(changed_rej_old),
            },
            transient_rej.url: {
                "status": "rejected",
                "rejection_reason": "unverified_evidence",
                "source_content_hash": compute_lead_content_hash(transient_rej),
            },
            hashless_rej.url: {"status": "rejected", "rejection_reason": "experience_5_plus"},
        },
    }
    res = prefilter_leads_detailed(
        [unchanged_rej, changed_rej_now, transient_rej, hashless_rej], profile, ledger=ledger
    )
    assert res.suppressed_count == 1
    assert {l.url for l in res.shortlist} == {
        changed_rej_now.url,
        transient_rej.url,
        hashless_rej.url,
    }
    assert load_suppressed_urls(ledger=ledger) == set()


def test_prefilter_round_robin_fairness_prevents_single_source_starvation() -> None:
    profile = _profile(max_llm_extractions=6)
    gh_leads = [
        _direct(
            f"https://example.nl/gh-{i}",
            "PyTorch forecasting time series climate ml python",
            company="Cognite",
            country="NL",
            source_id="greenhouse:stripe",
        )
        for i in range(10)
    ]
    bind_leads = [
        _direct(
            f"https://bindeleddet.no/jobs/{i}",
            "PyTorch forecasting role",
            company="LocalNO",
            country="NO",
            source_id="bindeleddet",
        )
        for i in range(3)
    ]
    finn_leads = [
        _lead(
            f"https://finn.no/job/ad/{i}",
            title="Climate ML Intern",
            company="FinnCo",
            country="NO",
            source_id="finn",
            description="forecasting",
        )
        for i in range(3)
    ]
    res = prefilter_leads_detailed([*gh_leads, *bind_leads, *finn_leads], profile)
    sources = {l.source_id for l in res.shortlist}
    assert len(res.shortlist) == 6
    assert sources == {"greenhouse:stripe", "bindeleddet", "finn"}
    assert sum(1 for l in res.shortlist if l.source_id == "greenhouse:stripe") == 2
    assert sum(1 for l in res.shortlist if l.source_id == "bindeleddet") == 2
    assert sum(1 for l in res.shortlist if l.source_id == "finn") == 2
