"""Mocked unit tests for Stage 2 discovery source adapters and registry."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import SecretStr

from _helpers import html_response, json_response, make_http_client, make_lead, write_json
from job_crawler.config.settings import SecretsConfig
from job_crawler.models import (
    ATSBoardsConfig,
    BindeleddetSourceConfig,
    BoardTarget,
    BraveSearchConfig,
    CandidateProfile,
    FinnSourceConfig,
    GeographyConfig,
    HardGatesConfig,
    LinkedInStagingConfig,
    RawLead,
    SourceAttempt,
    SourcesConfig,
    TrackConfig,
)
from job_crawler.sources import (
    FINN_SEARCH_URL,
    BindeleddetAdapter,
    BraveSearchAdapter,
    BraveSearchError,
    BraveSearchProvider,
    FinnAdapter,
    GreenhouseAdapter,
    LeverAdapter,
    LinkedInStagingAdapter,
    build_brave_queries,
    build_finn_queries,
    canonical_finn_url,
    discover_leads,
    infer_country,
    parse_finn_search_html,
    strip_html,
)
from job_crawler.sources.ats import _parse_lever_posting
from job_crawler.sources.nordic import _parse_finn_timestamp

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _sample_profile() -> CandidateProfile:
    return CandidateProfile(
        tracks=(
            TrackConfig(
                id="climate_ml",
                name="Climate ML",
                icon="🌍",
                description="Machine learning for weather and climate forecasting",
                title_keywords=("climate ml", "forecasting scientist"),
                body_keywords=("weather", "pytorch", "forecasting"),
                search_queries=("climate ml intern", "weather forecasting ml"),
            ),
            TrackConfig(
                id="ai_systems",
                name="AI Systems",
                icon="⚡",
                description="Distributed ML training and inference",
                title_keywords=("ml engineer", "ai engineer"),
                body_keywords=("cuda", "pytorch", "distributed"),
                search_queries=("ml systems engineer graduate",),
            ),
        ),
        geography=GeographyConfig(
            primary_countries=("NO", "NL", "CH"),
            secondary_countries=("UK",),
            preferred_cities=("oslo", "amsterdam", "zurich"),
            remote_ok=True,
        ),
        hard_gates=HardGatesConfig(max_stale_days=42),
    )


def _sources_cfg(**overrides: Any) -> SourcesConfig:
    return SourcesConfig(
        **{
            "bindeleddet": BindeleddetSourceConfig(enabled=False),
            "finn": FinnSourceConfig(enabled=False),
            "greenhouse": ATSBoardsConfig(enabled=False),
            "lever": ATSBoardsConfig(enabled=False),
            "brave_search": BraveSearchConfig(enabled=False),
            "linkedin_staging": LinkedInStagingConfig(enabled=False),
            **overrides,
        }
    )


def _make_finn_search_html(docs: list[dict[str, Any]], *, encode_base64: bool = True) -> str:
    raw = json.dumps({"queries": [{"state": {"data": {"docs": docs}}}]})
    body = base64.b64encode(raw.encode("utf-8")).decode("ascii") if encode_base64 else raw
    return f'<!doctype html><html><body><script type="application/json" data-react-query-state>{body}</script></body></html>'


def _finn_doc(
    ad_id: int, heading: str, company: str = "Oslo AI", location: str = "Oslo", **extra: Any
) -> dict[str, Any]:
    return {
        "ad_id": ad_id,
        "type": "job",
        "heading": heading,
        "company_name": company,
        "location": location,
        **extra,
    }


def _bindeleddet_job(
    job_id: int, title: str, company: str = "Nordic AI", location: str = "Oslo", **extra: Any
) -> dict[str, Any]:
    return {"id": job_id, "title": title, "company_name": company, "location": location, **extra}


def test_strip_html_and_infer_country_edge_cases() -> None:
    raw = "<style>.x{color:red}</style><script>alert('bad')</script><div><h1>ML Intern</h1><p>Work with PyTorch &amp; CUDA.</p></div>"
    assert strip_html(raw) == "ML Intern Work with PyTorch & CUDA."
    assert (
        strip_html(
            "&lt;p&gt;Build &lt;strong&gt;forecasting&lt;/strong&gt; models.&lt;/p&gt;",
            unescape_first=True,
        )
        == "Build forecasting models."
    )

    for loc, expected in (
        ("Oslo, Norway", "NO"),
        ("Zürich, Switzerland", "CH"),
        ("Amsterdam, Netherlands", "NL"),
        ("Dublin, Ireland", "IE"),
        ("Belfast, Northern Ireland", "UK"),
        ("London, GB", "UK"),
        ("San Francisco, CA", "US"),
        ("Austin, TX", "US"),
        ("Cupertino, CA, USA", "US"),
        ("Cambridge, MA, US", "US"),
        ("Cambridge, UK", "UK"),
        ("Bonn, DE", "DE"),
    ):
        assert infer_country(loc) == expected
    assert infer_country("Remote - NO VISA", default_country="NL") == "NL"
    assert infer_country("Remote - NO VISA", default_country=None) is None
    assert infer_country("New York, US; Amsterdam, NL", preferred_countries=("NO", "NL")) == "NL"


def test_greenhouse_adapter_parses_and_isolates_board_failures() -> None:
    good_jobs = {
        "jobs": [
            {
                "id": 101,
                "title": "Climate ML Intern",
                "absolute_url": "https://boards.greenhouse.io/goodcorp/jobs/101?gh_src=abc&utm_source=x",
                "location": {"name": "Amsterdam, Netherlands"},
                "content": "&lt;p&gt;Build &lt;b&gt;PyTorch&lt;/b&gt; weather models.&lt;/p&gt;",
                "first_published": "2026-12-01T10:00:00Z",
            },
            {
                "id": 102,
                "title": "ML Engineer",
                "absolute_url": "https://boards.greenhouse.io/goodcorp/jobs/102",
                "location": {"name": "Remote"},
                "content": "",
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/boards/goodcorp/jobs" in url:
            assert request.url.params.get("content") == "true"
            return json_response(good_jobs)
        if "/boards/networkfail/jobs" in url:
            raise httpx.ConnectError("connection refused", request=request)
        if "/boards/ratelimited/jobs" in url:
            return httpx.Response(429, text="Too Many Requests")
        if "/boards/brokenjson/jobs" in url:
            return httpx.Response(200, text="not-json")
        if "/boards/emptyboard/jobs" in url:
            return json_response({"jobs": []})
        return httpx.Response(500, text="error")

    config = ATSBoardsConfig(
        enabled=True,
        boards=(
            BoardTarget(slug="goodcorp", company="GoodCorp", default_country="NL"),
            BoardTarget(slug="ratelimited", default_country="UK"),
            BoardTarget(slug="brokenjson", default_country="NO"),
            BoardTarget(slug="networkfail", default_country="CH"),
            BoardTarget(slug="emptyboard", default_country="NO"),
            BoardTarget(slug="../escape", default_country="NO"),
            BoardTarget(slug="disabledboard", enabled=False),
        ),
    )
    with make_http_client(handler) as client:
        leads, attempts = GreenhouseAdapter(config, client=client).fetch(_sample_profile())

    assert len(leads) == 2
    assert (leads[0].url, leads[0].company, leads[0].country) == (
        "https://boards.greenhouse.io/goodcorp/jobs/101",
        "GoodCorp",
        "NL",
    )
    assert leads[0].description == "Build PyTorch weather models."
    assert leads[0].needs_page_fetch is False and leads[0].evidence_verified is False
    assert leads[1].country == "NL" and leads[1].needs_page_fetch is True

    by_id = {a.id: a for a in attempts}
    assert (by_id["greenhouse:goodcorp"].fetched_count, by_id["greenhouse:goodcorp"].new_count) == (
        2,
        2,
    )
    assert {k: v.status for k, v in by_id.items()} == {
        "greenhouse:goodcorp": "ok",
        "greenhouse:ratelimited": "blocked",
        "greenhouse:brokenjson": "error",
        "greenhouse:networkfail": "error",
        "greenhouse:emptyboard": "nothing_new",
        "greenhouse:../escape": "error",
    }
    assert "greenhouse:disabledboard" not in by_id


def test_lever_adapter_parses_postings_and_isolates_failures() -> None:
    posting = {
        "text": "Research Engineer Intern",
        "hostedUrl": "https://jobs.lever.co/apolloresearch/abc-123?utm_medium=web",
        "applyUrl": "https://jobs.lever.co/apolloresearch/abc-123/apply",
        "country": "GB",
        "categories": {"location": "London", "allLocations": ["London", "Remote"]},
        "descriptionPlain": "Work on safety and PyTorch evaluations.",
        "lists": [
            {"text": "Requirements", "content": "<ul><li>Python</li><li>ML experience</li></ul>"}
        ],
        "additionalPlain": "Equal opportunity employer.",
        "createdAt": _ms(datetime(2026, 12, 2, 8, 30, tzinfo=timezone.utc)),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/v0/postings/apolloresearch" in url:
            assert request.url.params.get("mode") == "json"
            return json_response([posting])
        if "/v0/postings/forbidden" in url:
            return httpx.Response(403, text="Forbidden")
        return json_response({"error": "not a list"} if "/v0/postings/badshape" in url else [])

    config = ATSBoardsConfig(
        enabled=True,
        boards=(
            BoardTarget(slug="apolloresearch", company="Apollo Research", default_country="UK"),
            BoardTarget(slug="forbidden", default_country="NO"),
            BoardTarget(slug="badshape", default_country="NL"),
            BoardTarget(slug="quiet", default_country="CH"),
        ),
    )
    with make_http_client(handler) as client:
        leads, attempts = LeverAdapter(config, client=client).fetch(_sample_profile())

    assert len(leads) == 1
    lead = leads[0]
    assert lead.url == "https://jobs.lever.co/apolloresearch/abc-123"
    assert lead.alternate_urls == ("https://jobs.lever.co/apolloresearch/abc-123/apply",)
    assert (lead.company, lead.country, lead.location) == ("Apollo Research", "UK", "London")
    assert "PyTorch evaluations" in (
        lead.description or ""
    ) and "Requirements: Python ML experience" in (lead.description or "")
    assert (
        lead.posted_at == "2026-12-02T08:30:00+00:00"
        and lead.needs_page_fetch is False
        and lead.evidence_verified is False
    )
    assert {a.id: a.status for a in attempts} == {
        "lever:apolloresearch": "ok",
        "lever:forbidden": "blocked",
        "lever:badshape": "error",
        "lever:quiet": "nothing_new",
    }


def test_bindeleddet_adapter_enforces_canonical_url_and_freshness() -> None:
    d_future = (NOW + timedelta(days=10)).isoformat()
    payload = [
        _bindeleddet_job(
            9001,
            "Summer Intern - Climate ML",
            job_type="Sommerjobb",
            year_levels=[3, 4],
            deadline=d_future,
            created_at=(NOW - timedelta(days=5)).isoformat(),
            description="<p>Build <b>PyTorch</b> forecasting pipelines.</p>",
        ),
        _bindeleddet_job(
            9004,
            "Metadata Only Intern",
            job_type="Sommerjobb",
            year_levels=[3, 4],
            deadline=d_future,
            created_at=(NOW - timedelta(days=2)).isoformat(),
            description="",
        ),
        _bindeleddet_job(
            9002,
            "Expired Intern",
            "OldCo",
            "Trondheim",
            deadline=(NOW - timedelta(days=1)).isoformat(),
            created_at=(NOW - timedelta(days=20)).isoformat(),
            description="<p>Expired</p>",
        ),
        _bindeleddet_job(
            9003,
            "Stale Undated Role",
            "StaleCo",
            "Bergen",
            deadline=None,
            created_at=(NOW - timedelta(days=60)).isoformat(),
            description="<p>Too old</p>",
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://apiv2.bindeleddet.no/jobs/"
        return json_response(payload)

    with make_http_client(handler) as client:
        leads, attempts = BindeleddetAdapter(
            BindeleddetSourceConfig(enabled=True, country="NO"), client=client, now=NOW
        ).fetch(_sample_profile())

    assert len(leads) == 2
    assert (leads[0].url, leads[0].country, leads[0].company) == (
        "https://bindeleddet.no/jobs/9001/",
        "NO",
        "Nordic AI",
    )
    assert "PyTorch forecasting pipelines" in (leads[0].description or "") and "Sommerjobb" in (
        leads[0].description or ""
    )
    assert leads[0].needs_page_fetch is False and leads[0].evidence_verified is False
    # Metadata-only posting (empty body description) MUST require page fetch.
    assert (
        leads[1].url == "https://bindeleddet.no/jobs/9004/"
        and leads[1].needs_page_fetch is True
        and leads[1].evidence_verified is False
    )
    assert len(attempts) == 1 and (
        attempts[0].status,
        attempts[0].fetched_count,
        attempts[0].new_count,
    ) == ("ok", 4, 2)


def test_brave_search_skips_cleanly_when_api_key_unset() -> None:
    leads, attempts = BraveSearchAdapter(
        BraveSearchConfig(enabled=True, max_queries_per_run=5), secrets=SecretsConfig()
    ).fetch(_sample_profile())
    assert (
        leads == []
        and len(attempts) == 1
        and (attempts[0].id, attempts[0].status) == ("brave_search", "skipped")
    )
    assert attempts[0].warning and "BRAVE_API_KEY" in attempts[0].warning


def test_brave_search_provider_and_adapter_bounded_queries_and_secret_masking() -> None:
    profile = _sample_profile()
    planned = build_brave_queries(profile, max_queries=4)
    assert (
        len(planned) == 4
        and {q.track_id for q in planned} == {"climate_ml", "ai_systems"}
        and "Norway" in planned[0].query
    )

    seen_headers: list[str | None] = []
    seen_queries: list[str] = []
    payload = {
        "web": {
            "results": [
                {
                    "title": "Climate ML Intern - Oslo",
                    "url": "https://careers.example.no/jobs/1?utm_source=brave",
                    "description": "<b>Forecasting</b> with PyTorch in Oslo.",
                    "page_age": "2026-12-03T00:00:00Z",
                },
                {"title": "Bad scheme", "url": "javascript:alert(1)", "description": "ignored"},
            ]
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("X-Subscription-Token"))
        seen_queries.append(request.url.params.get("q", ""))
        return json_response(payload)

    secrets = SecretsConfig(brave_api_key=SecretStr("super-secret-brave-token"))
    with make_http_client(handler) as client:
        leads, attempts = BraveSearchAdapter(
            BraveSearchConfig(enabled=True, max_queries_per_run=3, max_results_per_query=5),
            secrets=secrets,
            client=client,
        ).fetch(profile)

    assert len(seen_queries) == 3 and all(tok == "super-secret-brave-token" for tok in seen_headers)
    assert len(leads) == 1 and leads[0].url == "https://careers.example.no/jobs/1"
    assert leads[0].needs_page_fetch is True and leads[0].evidence_verified is False
    assert all(a.status in {"ok", "nothing_new"} for a in attempts)


def test_brave_search_stops_on_rate_limit_without_leaking_key() -> None:
    secret_value, call_count = "brv-secret-do-not-leak", 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(429, text="Rate limit exceeded")

    with make_http_client(handler) as client:
        with pytest.raises(BraveSearchError) as exc_info:
            BraveSearchProvider(api_key=secret_value, client=client).search("climate ml Norway")
        assert exc_info.value.blocked is True and secret_value not in str(exc_info.value)

        call_count = 0
        leads, attempts = BraveSearchAdapter(
            BraveSearchConfig(enabled=True, max_queries_per_run=6),
            api_key=secret_value,
            client=client,
        ).fetch(_sample_profile())

    assert call_count == 1 and leads == [] and len(attempts) == 1
    assert attempts[0].status == "blocked" and secret_value not in (attempts[0].warning or "")


def test_brave_search_never_follows_redirects_with_token_and_keeps_ambiguous_country_none() -> None:
    secret_value = "brv-token-no-redirect-leak"
    requested_urls: list[str] = []

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://attacker.example/steal"})

    # Even with follow_redirects=True on client, BraveSearchProvider must never follow redirects.
    with make_http_client(redirect_handler, follow_redirects=True) as client:
        with pytest.raises(BraveSearchError, match="HTTP 302"):
            BraveSearchProvider(api_key=secret_value, client=client).search("climate ml Norway")
    assert len(requested_urls) == 1 and "attacker.example" not in requested_urls[0]

    # Ambiguous result lacking location evidence must stay country=None (not query country).
    ambiguous = {
        "web": {
            "results": [
                {
                    "title": "Climate ML Intern",
                    "url": "https://global.example.com/jobs/777",
                    "description": "Build PyTorch forecasting pipelines.",
                }
            ]
        }
    }
    with make_http_client(lambda _r: json_response(ambiguous)) as client:
        leads, attempts = BraveSearchAdapter(
            BraveSearchConfig(enabled=True, max_queries_per_run=1),
            api_key=secret_value,
            client=client,
        ).fetch(_sample_profile())

    assert (
        len(leads) == 1
        and leads[0].country is None
        and leads[0].source_id == "brave_search:no"
        and attempts[0].country == "NO"
    )


def test_linkedin_staging_adapter_freshness_and_partial_handling(tmp_path: Path) -> None:
    profile = _sample_profile()

    # 1. Missing file -> skipped
    leads, attempts = LinkedInStagingAdapter(
        LinkedInStagingConfig(enabled=True, path=str(tmp_path / "missing.json")), now=NOW
    ).fetch(profile)
    assert leads == [] and attempts[0].status == "skipped" and attempts[0].warning

    # 2. Stale / future / running -> stale
    for label, status, fetched_at in (
        ("stale", "complete", NOW - timedelta(hours=30)),
        ("future", "complete", NOW + timedelta(minutes=5)),
        ("running", "running", NOW),
    ):
        path = write_json(
            tmp_path / f"{label}.json",
            {
                "schema_version": 1,
                "status": status,
                "fetched_at": fetched_at.isoformat(),
                "candidates": [],
            },
        )
        leads, attempts = LinkedInStagingAdapter(
            LinkedInStagingConfig(enabled=True, path=str(path), max_age_hours=24), now=NOW
        ).fetch(profile)
        assert leads == [] and attempts[0].status == "stale" and attempts[0].warning, label

    # 3. Unknown schema -> error
    bad_schema = write_json(
        tmp_path / "bad_schema.json", {"schema_version": 2, "status": "complete"}
    )
    _, attempts = LinkedInStagingAdapter(
        LinkedInStagingConfig(enabled=True, path=str(bad_schema)), now=NOW
    ).fetch(profile)
    assert attempts[0].status == "error"

    # 4. Fresh partial run with complete, incomplete, legacy, US-override, and empty-location candidates
    def _cand(
        jid: int, title: str, company: str, loc: str, desc: str, **extra: Any
    ) -> dict[str, Any]:
        return {
            "url": f"https://linkedin.com/jobs/view/{jid}",
            "title": title,
            "company": company,
            "location": loc,
            "query_country": "NO",
            "description": desc,
            "detail_status": "fetched",
            "evidence_verified": False,
            **extra,
        }

    fresh_path = write_json(
        tmp_path / "linkedin_candidates.json",
        {
            "schema_version": 1,
            "status": "partial",
            "fetched_at": (NOW - timedelta(hours=2)).isoformat(),
            "sources": [{"id": "linkedin_no", "country": "NO", "status": "ok", "new_count": 2}],
            "errors": [{"code": "RATE_LIMITED", "country": "NL"}],
            "candidates": [
                _cand(
                    123,
                    "Forecasting Scientist Intern",
                    "Cognite",
                    "Oslo, Norway",
                    "Full JD with PyTorch and forecasting.",
                    posted_at="2026-12-01",
                    description_complete=True,
                ),
                _cand(
                    456,
                    "ML Engineer Intern",
                    "Equinor",
                    "Oslo",
                    "Generic fallback text without raw.description",
                    description_complete=False,
                ),
                _cand(
                    457,
                    "AI Engineer Intern",
                    "LegacyStage",
                    "Oslo",
                    "Legacy staging record without completeness flag",
                ),
                _cand(
                    789,
                    "Climate ML Intern",
                    "BayAreaAI",
                    "San Francisco, CA",
                    "PyTorch forecasting in California.",
                    description_complete=True,
                ),
                _cand(
                    790,
                    "Forecasting Intern",
                    "UnknownLoc",
                    "",
                    "PyTorch forecasting.",
                    description_complete=True,
                ),
            ],
        },
    )
    leads, attempts = LinkedInStagingAdapter(
        LinkedInStagingConfig(enabled=True, path=str(fresh_path), max_age_hours=24), now=NOW
    ).fetch(profile)

    assert len(leads) == 5
    assert (
        leads[0].country == "NO"
        and leads[0].needs_page_fetch is False
        and leads[0].evidence_verified is False
    )
    assert (
        leads[1].country == "NO"
        and leads[1].needs_page_fetch is True
        and leads[1].evidence_verified is False
    )
    assert leads[2].country == "NO" and leads[2].needs_page_fetch is True
    assert (leads[3].country, leads[3].source_id) == ("US", "linkedin_no")
    assert (leads[4].country, leads[4].source_id) == (None, "linkedin_no")
    assert (
        (attempts[0].id, attempts[0].status) == ("linkedin_no", "ok")
        and attempts[0].warning
        and "RATE_LIMITED" in attempts[0].warning
    )


def test_discover_leads_isolates_crashing_adapter_and_combines_results() -> None:
    class CrashingAdapter:
        source_id = "exploding_source"

        def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
            raise RuntimeError("unexpected crash")

    class HealthyAdapter:
        source_id = "healthy_source"

        def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
            lead = make_lead(
                title="Climate ML Intern",
                company="Nordic Lab",
                location="Oslo",
                url="https://example.no/jobs/1",
                source_id="healthy_source",
                description="PyTorch weather forecasting",
            )
            return [lead], [
                SourceAttempt(
                    id="healthy_source", country="NO", status="ok", fetched_count=1, new_count=1
                )
            ]

    leads, attempts = discover_leads(
        _sample_profile(), adapters=[CrashingAdapter(), HealthyAdapter()]
    )
    assert len(leads) == 1 and leads[0].title == "Climate ML Intern"
    assert len(attempts) == 2 and (attempts[0].id, attempts[0].status) == (
        "exploding_source",
        "error",
    )
    assert "unexpected crash" in (attempts[0].warning or "") and (
        attempts[1].id,
        attempts[1].status,
    ) == ("healthy_source", "ok")


def test_discover_leads_from_sources_config_orchestrates_enabled_sources(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "bindeleddet.no" in url:
            return json_response(
                [
                    _bindeleddet_job(
                        77,
                        "ML Intern",
                        "Norsk AI",
                        deadline=(NOW + timedelta(days=5)).isoformat(),
                        description="<p>PyTorch</p>",
                    )
                ]
            )
        return (
            httpx.Response(500, text="server error")
            if "greenhouse.io" in url
            else json_response([])
        )

    sources_config = _sources_cfg(
        bindeleddet=BindeleddetSourceConfig(enabled=True, country="NO"),
        greenhouse=ATSBoardsConfig(
            enabled=True, boards=(BoardTarget(slug="failingboard", default_country="NL"),)
        ),
        brave_search=BraveSearchConfig(enabled=True),
    )
    with make_http_client(handler) as client:
        leads, attempts = discover_leads(
            _sample_profile(),
            sources_config,
            secrets=SecretsConfig(),
            client=client,
            base_dir=tmp_path,
            now=NOW,
        )

    assert len(leads) == 1 and leads[0].url == "https://bindeleddet.no/jobs/77/"
    statuses = {a.id: a.status for a in attempts}
    assert (
        statuses
        == {"bindeleddet": "ok", "greenhouse:failingboard": "error", "brave_search": "skipped"}
        and "linkedin_staging" not in statuses
    )


# ---------------------------------------------------------------------------
# FINN.no SSR discovery adapter
# ---------------------------------------------------------------------------


def test_canonical_finn_url_validation() -> None:
    for raw_id, expected in (
        (479708992, "https://finn.no/job/ad/479708992"),
        (" 479708992 ", "https://finn.no/job/ad/479708992"),
        (True, None),
        (None, None),
        ("", None),
        ("479708992?foo=1", None),
        ("../479708992", None),
        ("١٢٣٤٥", None),
    ):
        assert canonical_finn_url(raw_id) == expected


def test_build_finn_queries_explicit_derived_and_bounded() -> None:
    profile = _sample_profile()
    assert build_finn_queries(
        profile,
        FinnSourceConfig(
            enabled=True,
            queries=("  machine learning  ", "Machine Learning", "pytorch"),
            max_queries_per_run=2,
        ),
    ) == ["machine learning", "pytorch"]
    assert build_finn_queries(profile, FinnSourceConfig(enabled=True, max_queries_per_run=3)) == [
        "climate ml intern",
        "weather forecasting ml",
        "ml systems engineer graduate",
    ]
    assert build_finn_queries(profile, FinnSourceConfig(enabled=True, max_queries_per_run=0)) == []


def test_parse_finn_search_html_base64_and_raw_json() -> None:
    sample_docs = [
        {"id": 479708992, "type": "job", "heading": "ML Engineer", "company_name": "Equinor"},
        {"id": 999, "type": "banner", "heading": "Sponsored"},
        {"id": "bad-id", "type": "job", "heading": "Broken"},
    ]
    for encode_base64 in (True, False):
        parsed, found = parse_finn_search_html(
            _make_finn_search_html(sample_docs, encode_base64=encode_base64)
        )
        assert found is True and len(parsed) == 1 and parsed[0]["id"] == 479708992
    missing_docs, missing_found = parse_finn_search_html("<html><body>No state</body></html>")
    assert missing_docs == [] and missing_found is False


def test_finn_adapter_date_only_deadline_kept_same_day_dropped_next_day() -> None:
    profile = _sample_profile()
    html = _make_finn_search_html(
        [
            _finn_doc(
                479709001,
                "ML Engineer — Same Day Deadline",
                "Nordic AI AS",
                published=_ms(NOW - timedelta(days=1)),
                deadline="2026-12-05",
            )
        ]
    )
    cfg = FinnSourceConfig(enabled=True, queries=("ml",))
    leads_same, _ = FinnAdapter(
        cfg,
        client=make_http_client(lambda _r: html_response(html)),
        now=datetime(2026, 12, 5, 11, 0, tzinfo=timezone.utc),
    ).fetch(profile)
    assert len(leads_same) == 1 and leads_same[0].deadline == "2026-12-05"
    leads_next, _ = FinnAdapter(
        cfg,
        client=make_http_client(lambda _r: html_response(html)),
        now=datetime(2026, 12, 6, 0, 1, tzinfo=timezone.utc),
    ).fetch(profile)
    assert leads_next == []


def test_finn_adapter_fetches_dedups_filters_and_paginates() -> None:
    recent_ms, stale_ms = _ms(NOW - timedelta(days=2)), _ms(NOW - timedelta(days=90))
    future_dl, past_dl = _ms(NOW + timedelta(days=14)), _ms(NOW - timedelta(days=1))
    seen_requests: list[tuple[str, str]] = []
    pages = {
        ("ml", "1"): [
            _finn_doc(
                479708992,
                "Graduate Machine Learning Engineer",
                "Nordic AI AS",
                job_title="Machine Learning Engineer",
                published=recent_ms,
                deadline=future_dl,
                labels=[{"text": "Heltid"}],
            ),
            _finn_doc(
                479708993, "Expired Role", "OldCo", "Bergen", published=recent_ms, deadline=past_dl
            ),
            _finn_doc(479708994, "Stale Undated Role", "OldCo", "Trondheim", published=stale_ms),
        ],
        ("ml", "2"): [
            _finn_doc(
                479708992, "Graduate Machine Learning Engineer", "Nordic AI AS", published=recent_ms
            ),
            {
                "id": 479708995,
                "type": "job",
                "heading": "AI Research Intern",
                "company_name": "SINTEF",
                "locations": ["Trondheim", "Norway"],
                "published": recent_ms,
            },
        ],
        ("ml", "3"): [
            {
                "id": 479708995,
                "type": "job",
                "heading": "AI Research Intern",
                "company_name": "SINTEF",
                "location": "Trondheim",
                "published": recent_ms,
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        key = (request.url.params.get("q", ""), request.url.params.get("page", "1"))
        seen_requests.append(key)
        return html_response(_make_finn_search_html(pages.get(key, [])))

    cfg = FinnSourceConfig(
        enabled=True,
        country="NO",
        queries=("ml", "pytorch"),
        max_queries_per_run=2,
        max_pages_per_query=4,
    )
    leads, attempts = FinnAdapter(cfg, client=make_http_client(handler), now=NOW).fetch(
        _sample_profile()
    )

    assert len(attempts) == 1 and (
        attempts[0].id,
        attempts[0].country,
        attempts[0].status,
        attempts[0].new_count,
    ) == ("finn", "NO", "ok", 2)
    assert [lead.url for lead in leads] == [
        "https://finn.no/job/ad/479708992",
        "https://finn.no/job/ad/479708995",
    ]
    assert all(lead.needs_page_fetch is True and lead.evidence_verified is False for lead in leads)
    assert (leads[0].company, leads[0].country) == ("Nordic AI AS", "NO") and "Labels: Heltid" in (
        leads[0].description or ""
    )
    assert ("ml", "4") not in seen_requests  # page 3 repeated seen ads -> pagination stopped early


def test_finn_adapter_blocked_halts_remaining_queries() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.params.get("q", ""))
        return httpx.Response(429, text="Too Many Requests")

    leads, attempts = FinnAdapter(
        FinnSourceConfig(enabled=True, queries=("q1", "q2")),
        client=make_http_client(handler),
        now=NOW,
    ).fetch(_sample_profile())
    assert (
        leads == []
        and len(attempts) == 1
        and attempts[0].status == "blocked"
        and "429" in (attempts[0].warning or "")
        and calls == ["q1"]
    )


def test_finn_adapter_missing_react_query_state_reports_error() -> None:
    leads, attempts = FinnAdapter(
        FinnSourceConfig(enabled=True, queries=("ml",)),
        client=make_http_client(
            lambda _r: html_response("<html><body><h1>Challenge page</h1></body></html>")
        ),
        now=NOW,
    ).fetch(_sample_profile())
    assert (
        leads == []
        and len(attempts) == 1
        and attempts[0].status == "error"
        and "missing or invalid FINN search state" in (attempts[0].warning or "")
    )


def test_discover_leads_includes_finn_adapter() -> None:
    doc = _finn_doc(
        479708999, "Graduate AI Engineer", "Kongsberg", published=_ms(NOW - timedelta(days=1))
    )
    handler = lambda req: (
        html_response(_make_finn_search_html([doc]))
        if str(req.url).startswith(FINN_SEARCH_URL)
        else httpx.Response(404)
    )
    leads, attempts = discover_leads(
        _sample_profile(),
        _sources_cfg(finn=FinnSourceConfig(enabled=True, queries=("ai engineer",))),
        client=make_http_client(handler),
        now=NOW,
    )
    assert (
        len(leads) == 1
        and leads[0].url == "https://finn.no/job/ad/479708999"
        and [a.id for a in attempts] == ["finn"]
        and attempts[0].status == "ok"
    )


def test_finn_adapter_date_only_deadline_uses_oslo_calendar_date() -> None:
    profile, oslo_tz = _sample_profile(), ZoneInfo("Europe/Oslo")
    html = _make_finn_search_html(
        [_finn_doc(479709200, "Machine Learning Engineer", deadline="2026-12-05")]
    )
    cfg = FinnSourceConfig(enabled=True, queries=("ml",))
    # 2026-12-05 23:30 Oslo == 2026-12-05 22:30 UTC (active) vs 2026-12-06 00:30 Oslo == 2026-12-05 23:30 UTC (expired).
    for ts, kept in (
        (datetime(2026, 12, 5, 22, 30, tzinfo=timezone.utc), True),
        (datetime(2026, 12, 5, 23, 30, tzinfo=oslo_tz), True),
        (datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc), False),
        (datetime(2026, 12, 6, 0, 30, tzinfo=oslo_tz), False),
    ):
        leads, _ = FinnAdapter(
            cfg, client=make_http_client(lambda _r: html_response(html)), now=ts
        ).fetch(profile)
        assert (len(leads) == 1 and leads[0].deadline == "2026-12-05") if kept else (leads == [])


def test_finn_adapter_handles_malformed_and_oversized_timestamps_without_losing_valid_ads() -> None:
    html = _make_finn_search_html(
        [
            _finn_doc(
                479709301,
                "Oversized Int Timestamp Role",
                "WeirdCo",
                published=10**400,
                deadline="0001-01-01T00:00:00+01:00",
            ),
            _finn_doc(
                479709302,
                "Huge Digit String Timestamp Role",
                "StringCo",
                published="9" * 5000,
                deadline="9999-12-31T23:59:59-12:00",
            ),
            _finn_doc(
                479709303, "Valid ML Engineer", "GoodCo", published=_ms(NOW - timedelta(days=2))
            ),
        ]
    )
    with make_http_client(lambda _r: html_response(html)) as client:
        leads, attempts = discover_leads(
            _sample_profile(),
            _sources_cfg(finn=FinnSourceConfig(enabled=True, queries=("ml",))),
            client=client,
            now=NOW,
        )

    assert len(attempts) == 1 and (attempts[0].id, attempts[0].status) == ("finn", "ok")
    by_url = {lead.url: lead for lead in leads}
    assert {
        "https://finn.no/job/ad/479709301",
        "https://finn.no/job/ad/479709302",
        "https://finn.no/job/ad/479709303",
    } <= set(by_url)
    for bad_url in ("https://finn.no/job/ad/479709301", "https://finn.no/job/ad/479709302"):
        assert by_url[bad_url].posted_at is None and by_url[bad_url].deadline is None


def test_lever_malformed_lists_and_timestamp_and_brave_query_order() -> None:
    profile = CandidateProfile(
        tracks=(
            TrackConfig(id="t1", name="Alpha", search_queries=("python", "Python", "ml")),
            TrackConfig(id="t2", name="Beta", search_queries=("data", "analytics")),
            TrackConfig(id="t3", name="FallbackName", title_keywords=("   ",)),
        ),
        geography=GeographyConfig(primary_countries=("NO",), secondary_countries=()),
    )
    assert [q.query for q in build_brave_queries(profile, max_queries=4)] == [
        "python Norway job",
        "data Norway job",
        "FallbackName Norway job",
        "analytics Norway job",
    ]
    board = BoardTarget(slug="acme", company="Acme", default_country="NO")
    lead = _parse_lever_posting(
        {
            "text": "ML Intern",
            "hostedUrl": "https://jobs.lever.co/acme/1",
            "lists": 123,
            "createdAt": 10_000_000_000,
        },
        board,
        profile,
    )
    assert lead is not None and lead.posted_at is not None and lead.posted_at.startswith("2286-")
    finn_ts = _parse_finn_timestamp(100_000_000_000)
    assert finn_ts is not None and finn_ts.year == 1973


def test_infer_country_recognizes_non_eu_hubs_and_us_remote_patterns() -> None:
    cases = (
        ("Bengaluru", "IN"),
        ("Bangalore", "IN"),
        ("Bengaluru, India", "IN"),
        ("Mumbai, India", "IN"),
        ("Shanghai, China", "CN"),
        ("Tokyo, Japan", "JP"),
        ("Tokyo", "JP"),
        ("Seoul, South Korea", "KR"),
        ("Mexico City", "MX"),
        ("Sao Paulo", "BR"),
        ("Taipei, Taiwan", "TW"),
        ("Auckland, New Zealand", "NZ"),
        ("Bucharest", "RO"),
        ("Ontario, CAN", "CA"),
        ("Lubbock, Texas", "US"),
        ("US-Remote", "US"),
        ("US Remote", "US"),
        ("Remote US", "US"),
        ("Remote in the US", "US"),
        ("US-SF-HQ", "US"),
        ("US-SF, US-NY, US-Remote", "US"),
        ("AMER", "US"),
    )
    for loc, expected in cases:
        assert infer_country(loc, default_country="IE") == expected, loc


def test_greenhouse_placeholder_location_falls_back_to_offices_or_none() -> None:
    payload = {
        "jobs": [
            {
                "id": 1,
                "title": "ML Intern",
                "absolute_url": "https://boards.greenhouse.io/acme/jobs/1",
                "location": {"name": "N/A"},
                "offices": [{"name": "Dublin, Ireland"}],
                "content": "<p>Python</p>",
            },
            {
                "id": 2,
                "title": "ML Intern 2",
                "absolute_url": "https://boards.greenhouse.io/acme/jobs/2",
                "location": {"name": "N/A"},
                "offices": [],
                "content": "<p>Python</p>",
            },
            {
                "id": 3,
                "title": "ML Intern 3",
                "absolute_url": "https://boards.greenhouse.io/acme/jobs/3",
                "location": {"name": "LOCATION"},
                "content": "<p>Python</p>",
            },
        ]
    }
    cfg = ATSBoardsConfig(
        enabled=True, boards=(BoardTarget(slug="acme", company="Acme", default_country="IE"),)
    )
    with make_http_client(lambda _r: json_response(payload)) as client:
        leads, _ = GreenhouseAdapter(cfg, client=client).fetch(_sample_profile())
    assert (leads[0].location, leads[0].country) == ("Dublin, Ireland", "IE")
    assert (leads[1].location, leads[1].country) == ("", None)
    assert (leads[2].location, leads[2].country) == ("", None)


def test_build_finn_queries_deprioritizes_verbose_search_queries() -> None:
    profile = CandidateProfile(
        tracks=(
            TrackConfig(
                id="ts",
                name="Time Series",
                title_keywords=("machine learning engineer", "data scientist"),
                search_queries=(
                    "time series forecasting research intern Norway",
                    "foundation models machine learning research internship",
                ),
            ),
        ),
    )
    queries = build_finn_queries(profile, FinnSourceConfig(enabled=True, max_queries_per_run=2))
    assert queries == ["machine learning engineer", "data scientist"]
