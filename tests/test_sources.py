"""Mocked unit tests for Stage 2 discovery source adapters and registry."""

from __future__ import annotations

import base64
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from job_crawler.config.secrets import SecretsConfig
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
    BindeleddetAdapter,
    BraveSearchAdapter,
    BraveSearchError,
    BraveSearchProvider,
    FINN_SEARCH_URL,
    FinnAdapter,
    GreenhouseAdapter,
    LeverAdapter,
    LinkedInStagingAdapter,
    SearchHit,
    build_brave_queries,
    build_finn_queries,
    canonical_finn_url,
    discover_leads,
    infer_country,
    parse_finn_search_html,
    strip_html,
)

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)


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


def test_strip_html_and_infer_country_edge_cases() -> None:
    raw = (
        "<style>.x{color:red}</style>"
        "<script>alert('bad')</script>"
        "<div><h1>ML Intern</h1><p>Work with PyTorch &amp; CUDA.</p></div>"
    )
    assert strip_html(raw) == "ML Intern Work with PyTorch & CUDA."

    escaped = "&lt;p&gt;Build &lt;strong&gt;forecasting&lt;/strong&gt; models.&lt;/p&gt;"
    assert strip_html(escaped, unescape_first=True) == "Build forecasting models."

    assert infer_country("Oslo, Norway") == "NO"
    assert infer_country("Zürich, Switzerland") == "CH"
    assert infer_country("Amsterdam, Netherlands") == "NL"
    assert infer_country("Dublin, Ireland") == "IE"
    assert infer_country("Belfast, Northern Ireland") == "UK"
    assert infer_country("London, GB") == "UK"
    assert infer_country("San Francisco, CA") == "US"
    assert infer_country("Austin, TX") == "US"
    assert infer_country("Cupertino, CA, USA") == "US"
    assert infer_country("Cambridge, MA, US") == "US"
    assert infer_country("Cambridge, UK") == "UK"
    assert infer_country("Bonn, DE") == "DE"
    assert infer_country("Remote - NO VISA", default_country="NL") == "NL"
    assert infer_country("Remote - NO VISA", default_country=None) is None
    assert (
        infer_country(
            "New York, US; Amsterdam, NL",
            preferred_countries=("NO", "NL"),
        )
        == "NL"
    )


def test_greenhouse_adapter_parses_and_isolates_board_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/boards/goodcorp/jobs" in url:
            assert request.url.params.get("content") == "true"
            return httpx.Response(
                200,
                json={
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
                },
            )
        if "/boards/ratelimited/jobs" in url:
            return httpx.Response(429, text="Too Many Requests")
        if "/boards/brokenjson/jobs" in url:
            return httpx.Response(200, text="not-json")
        if "/boards/networkfail/jobs" in url:
            raise httpx.ConnectError("connection refused", request=request)
        if "/boards/emptyboard/jobs" in url:
            return httpx.Response(200, json={"jobs": []})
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

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = GreenhouseAdapter(config, client=client)
        leads, attempts = adapter.fetch(_sample_profile())

    assert len(leads) == 2
    assert leads[0].url == "https://boards.greenhouse.io/goodcorp/jobs/101"
    assert leads[0].company == "GoodCorp"
    assert leads[0].country == "NL"
    assert leads[0].description == "Build PyTorch weather models."
    assert leads[0].needs_page_fetch is False
    assert leads[0].evidence_verified is False

    assert leads[1].country == "NL"  # falls back to board default_country on generic Remote
    assert leads[1].needs_page_fetch is True

    by_id = {attempt.id: attempt for attempt in attempts}
    assert by_id["greenhouse:goodcorp"].status == "ok"
    assert by_id["greenhouse:goodcorp"].fetched_count == 2
    assert by_id["greenhouse:goodcorp"].new_count == 2
    assert by_id["greenhouse:ratelimited"].status == "blocked"
    assert by_id["greenhouse:brokenjson"].status == "error"
    assert by_id["greenhouse:networkfail"].status == "error"
    assert by_id["greenhouse:emptyboard"].status == "nothing_new"
    assert by_id["greenhouse:../escape"].status == "error"
    assert "greenhouse:disabledboard" not in by_id


def test_lever_adapter_parses_postings_and_isolates_failures() -> None:
    created_ms = int(datetime(2026, 12, 2, 8, 30, tzinfo=timezone.utc).timestamp() * 1000)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/v0/postings/apolloresearch" in url:
            assert request.url.params.get("mode") == "json"
            return httpx.Response(
                200,
                json=[
                    {
                        "text": "Research Engineer Intern",
                        "hostedUrl": "https://jobs.lever.co/apolloresearch/abc-123?utm_medium=web",
                        "applyUrl": "https://jobs.lever.co/apolloresearch/abc-123/apply",
                        "country": "GB",
                        "categories": {
                            "location": "London",
                            "allLocations": ["London", "Remote"],
                        },
                        "descriptionPlain": "Work on safety and PyTorch evaluations.",
                        "lists": [
                            {
                                "text": "Requirements",
                                "content": "<ul><li>Python</li><li>ML experience</li></ul>",
                            }
                        ],
                        "additionalPlain": "Equal opportunity employer.",
                        "createdAt": created_ms,
                    }
                ],
            )
        if "/v0/postings/forbidden" in url:
            return httpx.Response(403, text="Forbidden")
        if "/v0/postings/badshape" in url:
            return httpx.Response(200, json={"error": "not a list"})
        return httpx.Response(200, json=[])

    config = ATSBoardsConfig(
        enabled=True,
        boards=(
            BoardTarget(slug="apolloresearch", company="Apollo Research", default_country="UK"),
            BoardTarget(slug="forbidden", default_country="NO"),
            BoardTarget(slug="badshape", default_country="NL"),
            BoardTarget(slug="quiet", default_country="CH"),
        ),
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = LeverAdapter(config, client=client)
        leads, attempts = adapter.fetch(_sample_profile())

    assert len(leads) == 1
    lead = leads[0]
    assert lead.url == "https://jobs.lever.co/apolloresearch/abc-123"
    assert lead.alternate_urls == ("https://jobs.lever.co/apolloresearch/abc-123/apply",)
    assert lead.company == "Apollo Research"
    assert lead.country == "UK"
    assert lead.location == "London"
    assert "PyTorch evaluations" in (lead.description or "")
    assert "Requirements: Python ML experience" in (lead.description or "")
    assert lead.posted_at == "2026-12-02T08:30:00+00:00"
    assert lead.needs_page_fetch is False
    assert lead.evidence_verified is False

    by_id = {attempt.id: attempt for attempt in attempts}
    assert by_id["lever:apolloresearch"].status == "ok"
    assert by_id["lever:forbidden"].status == "blocked"
    assert by_id["lever:badshape"].status == "error"
    assert by_id["lever:quiet"].status == "nothing_new"


def test_bindeleddet_adapter_enforces_canonical_url_and_freshness() -> None:
    payload = [
        {
            "id": 9001,
            "title": "Summer Intern - Climate ML",
            "company_name": "Nordic AI",
            "location": "Oslo",
            "job_type": "Sommerjobb",
            "year_levels": [3, 4],
            "deadline": (NOW + timedelta(days=10)).isoformat(),
            "created_at": (NOW - timedelta(days=5)).isoformat(),
            "description": "<p>Build <b>PyTorch</b> forecasting pipelines.</p>",
        },
        {
            "id": 9004,
            "title": "Metadata Only Intern",
            "company_name": "Nordic AI",
            "location": "Oslo",
            "job_type": "Sommerjobb",
            "year_levels": [3, 4],
            "deadline": (NOW + timedelta(days=10)).isoformat(),
            "created_at": (NOW - timedelta(days=2)).isoformat(),
            "description": "",
        },
        {
            "id": 9002,
            "title": "Expired Intern",
            "company_name": "OldCo",
            "location": "Trondheim",
            "deadline": (NOW - timedelta(days=1)).isoformat(),
            "created_at": (NOW - timedelta(days=20)).isoformat(),
            "description": "<p>Expired</p>",
        },
        {
            "id": 9003,
            "title": "Stale Undated Role",
            "company_name": "StaleCo",
            "location": "Bergen",
            "deadline": None,
            "created_at": (NOW - timedelta(days=60)).isoformat(),
            "description": "<p>Too old</p>",
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://apiv2.bindeleddet.no/jobs/"
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = BindeleddetAdapter(
            BindeleddetSourceConfig(enabled=True, country="NO"),
            client=client,
            now=NOW,
        )
        leads, attempts = adapter.fetch(_sample_profile())

    assert len(leads) == 2
    assert leads[0].url == "https://bindeleddet.no/jobs/9001/"
    assert leads[0].country == "NO"
    assert leads[0].company == "Nordic AI"
    assert "PyTorch forecasting pipelines" in (leads[0].description or "")
    assert "Sommerjobb" in (leads[0].description or "")
    assert leads[0].needs_page_fetch is False
    assert leads[0].evidence_verified is False

    # Metadata-only posting (empty body description) MUST require page fetch.
    assert leads[1].url == "https://bindeleddet.no/jobs/9004/"
    assert leads[1].needs_page_fetch is True
    assert leads[1].evidence_verified is False

    assert len(attempts) == 1
    assert attempts[0].status == "ok"
    assert attempts[0].fetched_count == 4
    assert attempts[0].new_count == 2


def test_bindeleddet_root_script_remains_compatible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("fetch_bindeleddet", root / "fetch_bindeleddet.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ledger_path = tmp_path / "jobs.json"
    out_path = tmp_path / "bindeleddet_candidates.json"
    future_deadline = (datetime.now(timezone.utc) + timedelta(days=14)).isoformat()

    unchanged_job = {
        "id": 11,
        "title": "Already Reported Unchanged",
        "company_name": "OldCo",
        "location": "Oslo",
        "deadline": future_deadline,
        "description": "<p>Unchanged description</p>",
    }
    changed_job = {
        "id": 14,
        "title": "Reported But Changed",
        "company_name": "UpdatedCo",
        "location": "Oslo",
        "deadline": future_deadline,
        "description": "<p>Brand new PyTorch requirements</p>",
    }
    adapter_hash_job = {
        "id": 15,
        "title": "Adapter Source Hash Match",
        "company_name": "NordicAI",
        "location": "Oslo",
        "job_type": "Sommerjobb",
        "year_levels": [3, 4],
        "deadline": future_deadline,
        "description": "<p>PyTorch forecasting</p>",
    }

    from job_crawler.extraction.prefilter import compute_lead_content_hash

    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=[adapter_hash_job]))
    ) as client:
        adapter_leads, _ = BindeleddetAdapter(
            BindeleddetSourceConfig(enabled=True, country="NO"),
            client=client,
            now=NOW,
        ).fetch(_sample_profile())
    adapter_source_hash = compute_lead_content_hash(adapter_leads[0])

    ledger_path.write_text(
        json.dumps(
            {
                "version": 2,
                "jobs": {
                    "https://bindeleddet.no/jobs/11": {
                        "status": "reported",
                        "source_content_hash": "stale-source-hash",
                        "content_hash": mod._job_content_hash(
                            unchanged_job,
                            mod.strip_html(unchanged_job["description"]),
                        ),
                    },
                    "https://bindeleddet.no/jobs/12/": {
                        "status": "pending_delivery",
                        "content_hash": "anyhash",
                    },
                    "https://bindeleddet.no/jobs/14": {
                        "status": "reported",
                        "content_hash": "previous-different-hash",
                    },
                    "https://bindeleddet.no/jobs/15": {
                        "status": "reported",
                        "source_content_hash": adapter_source_hash,
                        "content_hash": "different-reviewed-v2-hash",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    sample_jobs = [
        unchanged_job,
        {"id": 12, "title": "Pending Delivery", "deadline": future_deadline, "description": "<p>Changed while pending</p>"},
        changed_job,
        adapter_hash_job,
        {
            "id": 13,
            "title": "Fresh ML Role",
            "company_name": "Cognite",
            "location": "Oslo",
            "deadline": future_deadline,
            "description": "<p>Python &amp; PyTorch</p>",
        },
    ]

    monkeypatch.setattr(mod, "LEDGER_PATH", ledger_path)
    monkeypatch.setattr(mod, "SEEN_PATH", tmp_path / "missing_seen.json")
    monkeypatch.setattr(mod, "OUT_PATH", out_path)
    monkeypatch.setattr(mod, "fetch_jobs", lambda: sample_jobs)

    assert mod.main() == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    urls = [c["url"] for c in written["candidates"]]
    assert written["new_candidates"] == 2
    assert "https://bindeleddet.no/jobs/11/" not in urls  # reported unchanged (v2 hash)
    assert "https://bindeleddet.no/jobs/12/" not in urls  # pending_delivery unconditional
    assert "https://bindeleddet.no/jobs/15/" not in urls  # suppressed via BindeleddetAdapter source_content_hash
    assert "https://bindeleddet.no/jobs/14/" in urls      # reported changed -> reconsidered
    assert "https://bindeleddet.no/jobs/13/" in urls
    fresh_cand = next(c for c in written["candidates"] if c["id"] == 13)
    assert fresh_cand["description"] == "Python & PyTorch"


def test_brave_search_skips_cleanly_when_api_key_unset() -> None:
    adapter = BraveSearchAdapter(
        BraveSearchConfig(enabled=True, max_queries_per_run=5),
        secrets=SecretsConfig(),
    )
    leads, attempts = adapter.fetch(_sample_profile())
    assert leads == []
    assert len(attempts) == 1
    assert attempts[0].id == "brave_search"
    assert attempts[0].status == "skipped"
    assert attempts[0].warning and "BRAVE_API_KEY" in attempts[0].warning


def test_brave_search_provider_and_adapter_bounded_queries_and_secret_masking() -> None:
    profile = _sample_profile()
    planned = build_brave_queries(profile, max_queries=4)
    assert len(planned) == 4
    assert {q.track_id for q in planned} == {"climate_ml", "ai_systems"}
    assert "Norway" in planned[0].query

    seen_headers: list[str | None] = []
    seen_queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("X-Subscription-Token"))
        query = request.url.params.get("q", "")
        seen_queries.append(query)
        return httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {
                            "title": "Climate ML Intern - Oslo",
                            "url": "https://careers.example.no/jobs/1?utm_source=brave",
                            "description": "<b>Forecasting</b> with PyTorch in Oslo.",
                            "page_age": "2026-12-03T00:00:00Z",
                        },
                        {
                            "title": "Bad scheme",
                            "url": "javascript:alert(1)",
                            "description": "ignored",
                        },
                    ]
                }
            },
        )

    secrets = SecretsConfig(brave_api_key=SecretStr("super-secret-brave-token"))
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = BraveSearchAdapter(
            BraveSearchConfig(enabled=True, max_queries_per_run=3, max_results_per_query=5),
            secrets=secrets,
            client=client,
        )
        leads, attempts = adapter.fetch(profile)

    assert len(seen_queries) == 3
    assert all(tok == "super-secret-brave-token" for tok in seen_headers)
    # Same URL across queries is deduplicated to 1 RawLead
    assert len(leads) == 1
    assert leads[0].url == "https://careers.example.no/jobs/1"
    assert leads[0].needs_page_fetch is True
    assert leads[0].evidence_verified is False
    assert all(a.status in {"ok", "nothing_new"} for a in attempts)


def test_brave_search_stops_on_rate_limit_without_leaking_key() -> None:
    secret_value = "brv-secret-do-not-leak"
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(429, text="Rate limit exceeded")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = BraveSearchProvider(api_key=secret_value, client=client)
        with pytest.raises(BraveSearchError) as exc_info:
            provider.search("climate ml Norway")
        assert exc_info.value.blocked is True
        assert secret_value not in str(exc_info.value)

        call_count = 0
        adapter = BraveSearchAdapter(
            BraveSearchConfig(enabled=True, max_queries_per_run=6),
            api_key=secret_value,
            client=client,
        )
        leads, attempts = adapter.fetch(_sample_profile())

    assert call_count == 1  # aborted immediately after 429
    assert leads == []
    assert len(attempts) == 1
    assert attempts[0].status == "blocked"
    assert secret_value not in (attempts[0].warning or "")


def test_brave_search_never_follows_redirects_with_token_and_keeps_ambiguous_country_none() -> None:
    secret_value = "brv-token-no-redirect-leak"
    requested_urls: list[str] = []

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://attacker.example/steal"})

    # Even if a client has follow_redirects=True configured, BraveSearchProvider must
    # enforce follow_redirects=False so X-Subscription-Token is never sent to another origin.
    with httpx.Client(
        transport=httpx.MockTransport(redirect_handler),
        follow_redirects=True,
    ) as client:
        provider = BraveSearchProvider(api_key=secret_value, client=client)
        with pytest.raises(BraveSearchError, match="HTTP 302"):
            provider.search("climate ml Norway")

    assert len(requested_urls) == 1
    assert "attacker.example" not in requested_urls[0]

    # Ambiguous result lacking location evidence must stay country=None (not query country).
    def ambiguous_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {
                            "title": "Climate ML Intern",
                            "url": "https://global.example.com/jobs/777",
                            "description": "Build PyTorch forecasting pipelines.",
                        }
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(ambiguous_handler)) as client:
        adapter = BraveSearchAdapter(
            BraveSearchConfig(enabled=True, max_queries_per_run=1),
            api_key=secret_value,
            client=client,
        )
        leads, attempts = adapter.fetch(_sample_profile())

    assert len(leads) == 1
    assert leads[0].country is None
    assert leads[0].source_id == "brave_search:no"
    assert attempts[0].country == "NO"


def test_linkedin_staging_adapter_freshness_and_partial_handling(tmp_path: Path) -> None:
    profile = _sample_profile()

    # 1. Missing file -> skipped
    missing_adapter = LinkedInStagingAdapter(
        LinkedInStagingConfig(enabled=True, path=str(tmp_path / "missing.json")),
        now=NOW,
    )
    leads, attempts = missing_adapter.fetch(profile)
    assert leads == []
    assert attempts[0].status == "skipped"
    assert attempts[0].warning

    # 2. Stale / future / running -> stale
    for label, payload in (
        (
            "stale",
            {
                "schema_version": 1,
                "status": "complete",
                "fetched_at": (NOW - timedelta(hours=30)).isoformat(),
                "candidates": [],
            },
        ),
        (
            "future",
            {
                "schema_version": 1,
                "status": "complete",
                "fetched_at": (NOW + timedelta(minutes=5)).isoformat(),
                "candidates": [],
            },
        ),
        (
            "running",
            {
                "schema_version": 1,
                "status": "running",
                "fetched_at": NOW.isoformat(),
                "candidates": [],
            },
        ),
    ):
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        adapter = LinkedInStagingAdapter(
            LinkedInStagingConfig(enabled=True, path=str(path), max_age_hours=24),
            now=NOW,
        )
        leads, attempts = adapter.fetch(profile)
        assert leads == []
        assert attempts[0].status == "stale", label
        assert attempts[0].warning

    # 3. Unknown schema / invalid JSON -> error
    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(json.dumps({"schema_version": 2, "status": "complete"}), encoding="utf-8")
    _, attempts = LinkedInStagingAdapter(
        LinkedInStagingConfig(enabled=True, path=str(bad_schema)),
        now=NOW,
    ).fetch(profile)
    assert attempts[0].status == "error"

    # 4. Fresh partial run with one fetched and one pending candidate
    fresh_path = tmp_path / "linkedin_candidates.json"
    fresh_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "partial",
                "fetched_at": (NOW - timedelta(hours=2)).isoformat(),
                "sources": [
                    {"id": "linkedin_no", "country": "NO", "status": "ok", "new_count": 2}
                ],
                "errors": [{"code": "RATE_LIMITED", "country": "NL"}],
                "candidates": [
                    {
                        "url": "https://linkedin.com/jobs/view/123",
                        "title": "Forecasting Scientist Intern",
                        "company": "Cognite",
                        "location": "Oslo, Norway",
                        "query_country": "NO",
                        "posted_at": "2026-12-01",
                        "description": "Full JD with PyTorch and forecasting.",
                        "detail_status": "fetched",
                        "description_complete": True,
                        "evidence_verified": False,
                    },
                    {
                        "url": "https://linkedin.com/jobs/view/456",
                        "title": "ML Engineer Intern",
                        "company": "Equinor",
                        "location": "Oslo",
                        "query_country": "NO",
                        "description": "Generic fallback text without raw.description",
                        "detail_status": "fetched",
                        "description_complete": False,
                        "evidence_verified": False,
                    },
                    {
                        "url": "https://linkedin.com/jobs/view/457",
                        "title": "AI Engineer Intern",
                        "company": "LegacyStage",
                        "location": "Oslo",
                        "query_country": "NO",
                        "description": "Legacy staging record without completeness flag",
                        "detail_status": "fetched",
                        "evidence_verified": False,
                    },
                    {
                        "url": "https://linkedin.com/jobs/view/789",
                        "title": "Climate ML Intern",
                        "company": "BayAreaAI",
                        "location": "San Francisco, CA",
                        "query_country": "NO",
                        "description": "PyTorch forecasting in California.",
                        "detail_status": "fetched",
                        "description_complete": True,
                        "evidence_verified": False,
                    },
                    {
                        "url": "https://linkedin.com/jobs/view/790",
                        "title": "Forecasting Intern",
                        "company": "UnknownLoc",
                        "location": "",
                        "query_country": "NO",
                        "description": "PyTorch forecasting.",
                        "detail_status": "fetched",
                        "description_complete": True,
                        "evidence_verified": False,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    leads, attempts = LinkedInStagingAdapter(
        LinkedInStagingConfig(enabled=True, path=str(fresh_path), max_age_hours=24),
        now=NOW,
    ).fetch(profile)

    assert len(leads) == 5
    assert leads[0].country == "NO"
    assert leads[0].needs_page_fetch is False
    assert leads[0].evidence_verified is False
    # Nonempty fallback description (description_complete=False) MUST require page fetch.
    assert leads[1].country == "NO"
    assert leads[1].needs_page_fetch is True
    assert leads[1].evidence_verified is False
    # Unknown completeness (missing description_complete) MUST require page fetch.
    assert leads[2].country == "NO"
    assert leads[2].needs_page_fetch is True
    # Posting location overrides query_country ("San Francisco, CA" -> US, never NO).
    assert leads[3].country == "US"
    assert leads[3].source_id == "linkedin_no"
    # Missing location stays unresolved (None) instead of fabricating query_country.
    assert leads[4].country is None
    assert leads[4].source_id == "linkedin_no"
    assert attempts[0].id == "linkedin_no"
    assert attempts[0].status == "ok"
    assert attempts[0].warning and "RATE_LIMITED" in attempts[0].warning


def test_discover_leads_isolates_crashing_adapter_and_combines_results() -> None:
    profile = _sample_profile()

    class CrashingAdapter:
        source_id = "exploding_source"

        def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
            raise RuntimeError("unexpected crash")

    class HealthyAdapter:
        source_id = "healthy_source"

        def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
            return (
                [
                    RawLead(
                        title="Climate ML Intern",
                        company="Nordic Lab",
                        location="Oslo",
                        country="NO",
                        url="https://example.no/jobs/1",
                        source_id="healthy_source",
                        description="PyTorch weather forecasting",
                    )
                ],
                [
                    SourceAttempt(
                        id="healthy_source",
                        country="NO",
                        status="ok",
                        fetched_count=1,
                        new_count=1,
                    )
                ],
            )

    leads, attempts = discover_leads(
        profile,
        adapters=[CrashingAdapter(), HealthyAdapter()],
    )
    assert len(leads) == 1
    assert leads[0].title == "Climate ML Intern"
    assert len(attempts) == 2
    assert attempts[0].id == "exploding_source"
    assert attempts[0].status == "error"
    assert "unexpected crash" in (attempts[0].warning or "")
    assert attempts[1].id == "healthy_source"
    assert attempts[1].status == "ok"


def test_discover_leads_from_sources_config_orchestrates_enabled_sources(
    tmp_path: Path,
) -> None:
    profile = _sample_profile()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "bindeleddet.no" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 77,
                        "title": "ML Intern",
                        "company_name": "Norsk AI",
                        "location": "Oslo",
                        "deadline": (NOW + timedelta(days=5)).isoformat(),
                        "description": "<p>PyTorch</p>",
                    }
                ],
            )
        if "greenhouse.io" in url:
            return httpx.Response(500, text="server error")
        return httpx.Response(200, json=[])

    sources_config = SourcesConfig(
        bindeleddet=BindeleddetSourceConfig(enabled=True, country="NO"),
        greenhouse=ATSBoardsConfig(
            enabled=True,
            boards=(BoardTarget(slug="failingboard", default_country="NL"),),
        ),
        lever=ATSBoardsConfig(enabled=False),
        brave_search=BraveSearchConfig(enabled=True),
        linkedin_staging=LinkedInStagingConfig(enabled=False),
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        leads, attempts = discover_leads(
            profile,
            sources_config,
            secrets=SecretsConfig(),  # BRAVE_API_KEY unset -> skipped
            client=client,
            base_dir=tmp_path,
            now=NOW,
        )

    assert len(leads) == 1
    assert leads[0].url == "https://bindeleddet.no/jobs/77/"
    statuses = {a.id: a.status for a in attempts}
    assert statuses["bindeleddet"] == "ok"
    assert statuses["greenhouse:failingboard"] == "error"
    assert statuses["brave_search"] == "skipped"
    assert "linkedin_staging" not in statuses


def test_fetch_linkedin_verifies_detail_job_id_for_description_completeness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    root = Path(__file__).resolve().parents[1]
    scripts_dir = str(root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import fetch_linkedin as collector
    import job_pipeline as pipeline

    config = {
        "search_budget_seconds": 450,
        "results_per_query": 5,
        "max_details": 10,
        "countries": {"NO": "Norway"},
        "queries": [{"id": "ml", "query": "ml intern"}],
    }
    search_item = {
        "title": "Research Engineer Intern",
        "url": "https://www.linkedin.com/jobs/view/ml-intern-123",
        "raw": {"title": "Research Engineer Intern", "company": "Cognite", "location": "Oslo, Norway"},
    }
    monkeypatch.setattr(pipeline, "load_ledger", lambda *a, **kw: {"jobs": {}})

    # 1. Matching currentJobId + raw.description -> description_complete=True
    matching_detail = [
        {
            "url": "https://www.linkedin.com/jobs/search/?currentJobId=123",
            "text": "Full JD",
            "raw": {"description": "Full JD with PyTorch.", "company": "Cognite"},
        }
    ]
    responses = iter([[search_item], matching_detail])
    monkeypatch.setattr(collector, "call_reach", lambda *a, **kw: next(responses))
    report_ok = collector.collect(config, tmp_path / "ok.json", 900, executable="test")
    assert report_ok["candidates"][0]["detail_status"] == "fetched"
    assert report_ok["candidates"][0]["description_complete"] is True

    # 2. Mismatched currentJobId -> do NOT copy wrong job's description or metadata
    wrong_detail = [
        {
            "url": "https://www.linkedin.com/jobs/search/?currentJobId=999",
            "text": "Wrong job JD",
            "raw": {"description": "Wrong job JD", "company": "OtherCo"},
        }
    ]
    responses = iter([[search_item], wrong_detail])
    monkeypatch.setattr(collector, "call_reach", lambda *a, **kw: next(responses))
    report_mismatch = collector.collect(config, tmp_path / "mismatch.json", 900, executable="test")
    assert report_mismatch["candidates"][0]["detail_status"] == "incomplete"
    assert report_mismatch["candidates"][0]["description_complete"] is False
    assert report_mismatch["candidates"][0]["description"] == ""
    assert report_mismatch["candidates"][0]["company"] == "Cognite"

    # 3. Conflicting outer URL (currentJobId=123) vs raw.url (job 999) -> rejected
    conflicting_detail = [
        {
            "url": "https://www.linkedin.com/jobs/search/?currentJobId=123",
            "text": "Wrong job JD",
            "raw": {
                "url": "https://www.linkedin.com/jobs/view/other-role-999",
                "description": "Job 999 description",
                "company": "WrongCo",
            },
        }
    ]
    responses = iter([[search_item], conflicting_detail])
    monkeypatch.setattr(collector, "call_reach", lambda *a, **kw: next(responses))
    report_conflict = collector.collect(config, tmp_path / "conflict.json", 900, executable="test")
    assert report_conflict["candidates"][0]["detail_status"] == "incomplete"
    assert report_conflict["candidates"][0]["description_complete"] is False
    assert report_conflict["candidates"][0]["description"] == ""
    assert report_conflict["candidates"][0]["company"] == "Cognite"

    # 4. Conflicting HTTP raw.url (job 999) AND conflicting path+query IDs on same URL -> rejected
    http_conflict_detail = [
        {
            "url": "https://www.linkedin.com/jobs/search/?currentJobId=123",
            "text": "Wrong job JD",
            "raw": {
                "url": "http://www.linkedin.com/jobs/view/other-role-999",
                "description": "Job 999 description",
                "company": "WrongCo",
            },
        }
    ]
    responses = iter([[search_item], http_conflict_detail])
    monkeypatch.setattr(collector, "call_reach", lambda *a, **kw: next(responses))
    report_http = collector.collect(config, tmp_path / "http_conflict.json", 900, executable="test")
    assert report_http["candidates"][0]["detail_status"] == "incomplete"
    assert report_http["candidates"][0]["description_complete"] is False

    same_url_conflict = [
        {
            "url": "https://www.linkedin.com/jobs/view/123?currentJobId=999",
            "text": "Conflicting path vs query",
            "raw": {"description": "Conflicting path vs query"},
        }
    ]
    responses = iter([[search_item], same_url_conflict])
    monkeypatch.setattr(collector, "call_reach", lambda *a, **kw: next(responses))
    report_same = collector.collect(config, tmp_path / "same_conflict.json", 900, executable="test")
    assert report_same["candidates"][0]["detail_status"] == "incomplete"
    assert report_same["candidates"][0]["description_complete"] is False

    # 5. Generic fallback text without raw.description -> description_complete=False
    fallback_detail = [
        {
            "url": "https://www.linkedin.com/jobs/search/?currentJobId=123",
            "text": "Generic fallback text only",
            "raw": {},
        }
    ]
    responses = iter([[search_item], fallback_detail])
    monkeypatch.setattr(collector, "call_reach", lambda *a, **kw: next(responses))
    report_fb = collector.collect(config, tmp_path / "fb.json", 900, executable="test")
    assert report_fb["candidates"][0]["detail_status"] == "fetched"
    assert report_fb["candidates"][0]["description_complete"] is False


# ---------------------------------------------------------------------------
# FINN.no SSR discovery adapter
# ---------------------------------------------------------------------------


def _make_finn_search_html(
    docs: list[dict[str, Any]],
    *,
    encode_base64: bool = True,
) -> str:
    payload = {
        "queries": [
            {
                "state": {
                    "data": {
                        "docs": docs,
                    }
                }
            }
        ]
    }
    raw_json = json.dumps(payload)
    body = (
        base64.b64encode(raw_json.encode("utf-8")).decode("ascii")
        if encode_base64
        else raw_json
    )
    return (
        "<!doctype html><html><body>"
        f'<script type="application/json" data-react-query-state>{body}</script>'
        "</body></html>"
    )


def test_canonical_finn_url_validation() -> None:
    assert canonical_finn_url(479708992) == "https://finn.no/job/ad/479708992"
    assert canonical_finn_url(" 479708992 ") == "https://finn.no/job/ad/479708992"
    assert canonical_finn_url(True) is None
    assert canonical_finn_url(None) is None
    assert canonical_finn_url("") is None
    assert canonical_finn_url("479708992?foo=1") is None
    assert canonical_finn_url("../479708992") is None
    # Reject non-ASCII Unicode digits (e.g., Arabic-Indic digits).
    assert canonical_finn_url("١٢٣٤٥") is None


def test_build_finn_queries_explicit_derived_and_bounded() -> None:
    profile = _sample_profile()

    explicit_cfg = FinnSourceConfig(
        enabled=True,
        queries=("  machine learning  ", "Machine Learning", "pytorch"),
        max_queries_per_run=2,
    )
    assert build_finn_queries(profile, explicit_cfg) == ["machine learning", "pytorch"]

    derived_cfg = FinnSourceConfig(enabled=True, max_queries_per_run=3)
    assert build_finn_queries(profile, derived_cfg) == [
        "climate ml intern",
        "weather forecasting ml",
        "ml systems engineer graduate",
    ]

    zero_cfg = FinnSourceConfig(enabled=True, max_queries_per_run=0)
    assert build_finn_queries(profile, zero_cfg) == []


def test_parse_finn_search_html_base64_and_raw_json() -> None:
    sample_docs = [
        {"id": 479708992, "type": "job", "heading": "ML Engineer", "company_name": "Equinor"},
        {"id": 999, "type": "banner", "heading": "Sponsored"},
        {"id": "bad-id", "type": "job", "heading": "Broken"},
    ]
    parsed_b64, found_b64 = parse_finn_search_html(
        _make_finn_search_html(sample_docs, encode_base64=True)
    )
    assert found_b64 is True
    assert len(parsed_b64) == 1
    assert parsed_b64[0]["id"] == 479708992

    parsed_raw, found_raw = parse_finn_search_html(
        _make_finn_search_html(sample_docs, encode_base64=False)
    )
    assert found_raw is True
    assert len(parsed_raw) == 1
    assert parsed_raw[0]["id"] == 479708992

    parsed_missing, found_missing = parse_finn_search_html("<html><body>No state</body></html>")
    assert found_missing is False
    assert parsed_missing == []


def test_finn_adapter_date_only_deadline_kept_same_day_dropped_next_day() -> None:
    profile = _sample_profile()
    recent_ms = int((NOW - timedelta(days=1)).timestamp() * 1000)
    html = _make_finn_search_html(
        [
            {
                "ad_id": 479709001,
                "type": "job",
                "heading": "ML Engineer — Same Day Deadline",
                "company_name": "Nordic AI AS",
                "location": "Oslo",
                "published": recent_ms,
                "deadline": "2026-12-05",
            }
        ]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=html)

    cfg = FinnSourceConfig(enabled=True, queries=("ml",))
    same_day_adapter = FinnAdapter(
        cfg,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        now=datetime(2026, 12, 5, 11, 0, tzinfo=timezone.utc),
    )
    leads_same_day, _ = same_day_adapter.fetch(profile)
    assert len(leads_same_day) == 1
    assert leads_same_day[0].deadline == "2026-12-05"

    next_day_adapter = FinnAdapter(
        cfg,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        now=datetime(2026, 12, 6, 0, 1, tzinfo=timezone.utc),
    )
    leads_next_day, _ = next_day_adapter.fetch(profile)
    assert leads_next_day == []


def test_finn_adapter_fetches_dedups_filters_and_paginates() -> None:
    profile = _sample_profile()
    recent_ms = int((NOW - timedelta(days=2)).timestamp() * 1000)
    stale_ms = int((NOW - timedelta(days=90)).timestamp() * 1000)
    future_deadline_ms = int((NOW + timedelta(days=14)).timestamp() * 1000)
    past_deadline_ms = int((NOW - timedelta(days=1)).timestamp() * 1000)

    seen_requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params.get("q", "")
        page = request.url.params.get("page", "1")
        seen_requests.append((q, page))
        if q == "ml" and page == "1":
            return httpx.Response(
                200,
                text=_make_finn_search_html(
                    [
                        {
                            "ad_id": 479708992,
                            "type": "job",
                            "heading": "Graduate Machine Learning Engineer",
                            "job_title": "Machine Learning Engineer",
                            "company_name": "Nordic AI AS",
                            "location": "Oslo",
                            "published": recent_ms,
                            "deadline": future_deadline_ms,
                            "labels": [{"text": "Heltid"}],
                        },
                        {
                            "ad_id": 479708993,
                            "type": "job",
                            "heading": "Expired Role",
                            "company_name": "OldCo",
                            "location": "Bergen",
                            "published": recent_ms,
                            "deadline": past_deadline_ms,
                        },
                        {
                            "ad_id": 479708994,
                            "type": "job",
                            "heading": "Stale Undated Role",
                            "company_name": "OldCo",
                            "location": "Trondheim",
                            "published": stale_ms,
                        },
                    ]
                ),
            )
        if q == "ml" and page == "2":
            # Page 2 returns one new doc and repeats one already seen doc
            return httpx.Response(
                200,
                text=_make_finn_search_html(
                    [
                        {
                            "ad_id": 479708992,
                            "type": "job",
                            "heading": "Graduate Machine Learning Engineer",
                            "company_name": "Nordic AI AS",
                            "location": "Oslo",
                            "published": recent_ms,
                        },
                        {
                            "id": 479708995,
                            "type": "job",
                            "heading": "AI Research Intern",
                            "company_name": "SINTEF",
                            "locations": ["Trondheim", "Norway"],
                            "published": recent_ms,
                        },
                    ]
                ),
            )
        if q == "ml" and page == "3":
            # Page 3 repeats page 2 -> pagination must stop early
            return httpx.Response(
                200,
                text=_make_finn_search_html(
                    [
                        {
                            "id": 479708995,
                            "type": "job",
                            "heading": "AI Research Intern",
                            "company_name": "SINTEF",
                            "location": "Trondheim",
                            "published": recent_ms,
                        }
                    ]
                ),
            )
        return httpx.Response(200, text=_make_finn_search_html([]))

    cfg = FinnSourceConfig(
        enabled=True,
        country="NO",
        queries=("ml", "pytorch"),
        max_queries_per_run=2,
        max_pages_per_query=4,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = FinnAdapter(cfg, client=client, now=NOW)
    leads, attempts = adapter.fetch(profile)

    assert len(attempts) == 1
    assert attempts[0].id == "finn"
    assert attempts[0].country == "NO"
    assert attempts[0].status == "ok"
    assert attempts[0].new_count == 2
    assert [lead.url for lead in leads] == [
        "https://finn.no/job/ad/479708992",
        "https://finn.no/job/ad/479708995",
    ]
    assert all(lead.needs_page_fetch is True for lead in leads)
    assert all(lead.evidence_verified is False for lead in leads)
    assert leads[0].company == "Nordic AI AS"
    assert leads[0].country == "NO"
    assert "Labels: Heltid" in (leads[0].description or "")
    # Page 4 for "ml" was NOT requested because page 3 repeated seen ads.
    assert ("ml", "4") not in seen_requests


def test_finn_adapter_blocked_halts_remaining_queries() -> None:
    profile = _sample_profile()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.params.get("q", ""))
        return httpx.Response(429, text="Too Many Requests")

    cfg = FinnSourceConfig(enabled=True, queries=("q1", "q2"))
    adapter = FinnAdapter(cfg, client=httpx.Client(transport=httpx.MockTransport(handler)), now=NOW)
    leads, attempts = adapter.fetch(profile)

    assert leads == []
    assert len(attempts) == 1
    assert attempts[0].status == "blocked"
    assert "429" in (attempts[0].warning or "")
    assert calls == ["q1"]


def test_finn_adapter_missing_react_query_state_reports_error() -> None:
    profile = _sample_profile()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html><body><h1>Challenge page</h1></body></html>")

    cfg = FinnSourceConfig(enabled=True, queries=("ml",))
    adapter = FinnAdapter(cfg, client=httpx.Client(transport=httpx.MockTransport(handler)), now=NOW)
    leads, attempts = adapter.fetch(profile)

    assert leads == []
    assert len(attempts) == 1
    assert attempts[0].status == "error"
    assert "missing or invalid FINN search state" in (attempts[0].warning or "")


def test_discover_leads_includes_finn_adapter() -> None:
    profile = _sample_profile()
    recent_ms = int((NOW - timedelta(days=1)).timestamp() * 1000)

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith(FINN_SEARCH_URL):
            return httpx.Response(
                200,
                text=_make_finn_search_html(
                    [
                        {
                            "ad_id": 479708999,
                            "type": "job",
                            "heading": "Graduate AI Engineer",
                            "company_name": "Kongsberg",
                            "location": "Oslo",
                            "published": recent_ms,
                        }
                    ]
                ),
            )
        return httpx.Response(404)

    sources_cfg = SourcesConfig(
        bindeleddet=BindeleddetSourceConfig(enabled=False),
        finn=FinnSourceConfig(enabled=True, queries=("ai engineer",)),
        greenhouse=ATSBoardsConfig(enabled=False),
        lever=ATSBoardsConfig(enabled=False),
        brave_search=BraveSearchConfig(enabled=False),
        linkedin_staging=LinkedInStagingConfig(enabled=False),
    )
    leads, attempts = discover_leads(
        profile,
        sources_cfg,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        now=NOW,
    )
    assert len(leads) == 1
    assert leads[0].url == "https://finn.no/job/ad/479708999"
    assert [a.id for a in attempts] == ["finn"]
    assert attempts[0].status == "ok"


def test_finn_adapter_date_only_deadline_uses_oslo_calendar_date() -> None:
    from zoneinfo import ZoneInfo

    profile = _sample_profile()
    oslo_tz = ZoneInfo("Europe/Oslo")
    html = _make_finn_search_html(
        [
            {
                "ad_id": 479709200,
                "type": "job",
                "heading": "Machine Learning Engineer",
                "company_name": "Oslo AI",
                "location": "Oslo",
                "deadline": "2026-12-05",
            }
        ]
    )
    cfg = FinnSourceConfig(enabled=True, queries=("ml",))

    # 2026-12-05 23:30 Oslo == 2026-12-05 22:30 UTC -> still active in Oslo.
    for ts in (
        datetime(2026, 12, 5, 22, 30, tzinfo=timezone.utc),
        datetime(2026, 12, 5, 23, 30, tzinfo=oslo_tz),
    ):
        client = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=html)))
        leads, _ = FinnAdapter(cfg, client=client, now=ts).fetch(profile)
        assert len(leads) == 1
        assert leads[0].deadline == "2026-12-05"

    # 2026-12-06 00:30 Oslo == 2026-12-05 23:30 UTC -> expired in Oslo regardless of `now` tz.
    for ts in (
        datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc),
        datetime(2026, 12, 6, 0, 30, tzinfo=oslo_tz),
    ):
        client = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=html)))
        leads, _ = FinnAdapter(cfg, client=client, now=ts).fetch(profile)
        assert leads == []


def test_finn_adapter_handles_malformed_and_oversized_timestamps_without_losing_valid_ads() -> None:
    profile = _sample_profile()
    recent_ms = int((NOW - timedelta(days=2)).timestamp() * 1000)

    html = _make_finn_search_html(
        [
            {
                "ad_id": 479709301,
                "type": "job",
                "heading": "Oversized Int Timestamp Role",
                "company_name": "WeirdCo",
                "location": "Oslo",
                "published": 10**400,
                "deadline": "0001-01-01T00:00:00+01:00",
            },
            {
                "ad_id": 479709302,
                "type": "job",
                "heading": "Huge Digit String Timestamp Role",
                "company_name": "StringCo",
                "location": "Oslo",
                "published": "9" * 5000,
                "deadline": "9999-12-31T23:59:59-12:00",
            },
            {
                "ad_id": 479709303,
                "type": "job",
                "heading": "Valid ML Engineer",
                "company_name": "GoodCo",
                "location": "Oslo",
                "published": recent_ms,
            },
        ]
    )
    sources_cfg = SourcesConfig(
        bindeleddet=BindeleddetSourceConfig(enabled=False),
        finn=FinnSourceConfig(enabled=True, queries=("ml",)),
        greenhouse=ATSBoardsConfig(enabled=False),
        lever=ATSBoardsConfig(enabled=False),
        brave_search=BraveSearchConfig(enabled=False),
        linkedin_staging=LinkedInStagingConfig(enabled=False),
    )

    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=html))
    ) as client:
        leads, attempts = discover_leads(profile, sources_cfg, client=client, now=NOW)

    assert len(attempts) == 1
    assert attempts[0].id == "finn"
    assert attempts[0].status == "ok"
    urls = [lead.url for lead in leads]
    assert "https://finn.no/job/ad/479709303" in urls
    assert "https://finn.no/job/ad/479709301" in urls
    assert "https://finn.no/job/ad/479709302" in urls
    by_url = {lead.url: lead for lead in leads}
    assert by_url["https://finn.no/job/ad/479709301"].posted_at is None
    assert by_url["https://finn.no/job/ad/479709301"].deadline is None
    assert by_url["https://finn.no/job/ad/479709302"].posted_at is None
    assert by_url["https://finn.no/job/ad/479709302"].deadline is None


def test_lever_malformed_lists_and_timestamp_and_brave_query_order() -> None:
    from job_crawler.sources.finn import _parse_finn_timestamp
    from job_crawler.sources.lever import _parse_lever_posting

    profile = CandidateProfile(
        tracks=(
            TrackConfig(id="t1", name="Alpha", search_queries=("python", "Python", "ml")),
            TrackConfig(id="t2", name="Beta", search_queries=("data", "analytics")),
            TrackConfig(id="t3", name="FallbackName", title_keywords=("   ",)),
        ),
        geography=GeographyConfig(primary_countries=("NO",), secondary_countries=()),
    )
    qs = [q.query for q in build_brave_queries(profile, max_queries=4)]
    assert qs == ["python Norway job", "data Norway job", "FallbackName Norway job", "analytics Norway job"]

    board = BoardTarget(slug="acme", company="Acme", default_country="NO")
    lead = _parse_lever_posting({"text": "ML Intern", "hostedUrl": "https://jobs.lever.co/acme/1", "lists": 123, "createdAt": 10_000_000_000}, board, profile)
    assert lead is not None and lead.posted_at is not None and lead.posted_at.startswith("2286-")
    finn_ts = _parse_finn_timestamp(100_000_000_000)
    assert finn_ts is not None and finn_ts.year == 1973
