"""Offline end-to-end tests for the standalone PashasJobAgent CLI workflow."""

from __future__ import annotations

import base64
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from job_crawler.cli.app import create_app
from job_crawler.cli.services import RuntimeFactories, build_default_services
from job_crawler.config import load_profile, load_sources, save_profile, save_sources
from job_crawler.delivery import DeliveryStore, TelegramDeliveryChannel
from job_crawler.models.llm import PostingEvidence
from job_crawler.models.profile import CandidateProfile, DeliveryConfig, LimitsConfig, TrackConfig
from job_crawler.models.source import LinkedInStagingConfig, SourcesConfig
from job_crawler.onboarding.wizard import OnboardingCVAnalysis, OnboardingSuggestedTrack

T = TypeVar("T", bound=BaseModel)

FIXED_NOW = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class _ScriptedLLMClient:
    """Offline LLMClient returning CV analysis during init and PostingEvidence during run."""

    def __init__(self, cv_analysis: OnboardingCVAnalysis) -> None:
        self._cv_analysis = cv_analysis
        self.calls: list[str] = []

    @property
    def model(self) -> str:
        return "gpt-4o-mini"

    @property
    def base_url(self) -> str | None:
        return "https://api.openai.com/v1"

    def complete_json(
        self,
        system: str,
        user: str,
        response_model: type[T],
    ) -> T:
        _ = system
        self.calls.append(response_model.__name__)
        if issubclass(response_model, OnboardingCVAnalysis):
            return response_model.model_validate(self._cv_analysis.model_dump())
        if issubclass(response_model, PostingEvidence):
            return response_model.model_validate(
                {
                    "open": True,
                    "deadline": "2026-11-15",
                    "rolling": False,
                    "phd_required": False,
                    "security_clearance": False,
                    "years_required": 0,
                    "seniority": "graduate",
                    "lane": "ai_research",
                    "skills": ["Python", "PyTorch", "Time Series"],
                    "language_requirement": None,
                    "work_authorization": None,
                    "compensation": None,
                    "compensation_basis": None,
                    "why": (
                        "Strong early-career fit for PyTorch, probabilistic forecasting, "
                        "and applied machine learning research across European hubs."
                    ),
                }
            )
        raise AssertionError(f"Unexpected response_model: {response_model}")


def _sample_cv_analysis() -> OnboardingCVAnalysis:
    return OnboardingCVAnalysis(
        candidate_name="Ada Lovelace",
        summary="MSc AI & ML student focused on PyTorch, forecasting, and distributed systems.",
        graduation_year=2027,
        inferred_skills=("Python", "PyTorch", "forecasting"),
        languages=("English", "Norwegian"),
        suggested_seniority=("internship", "graduate", "junior"),
        suggested_tracks=(
            OnboardingSuggestedTrack(
                id="ai_research",
                name="AI Research",
                icon="🔬",
                description="Applied ML research and time-series forecasting.",
                base_points=27,
                title_keywords=("research engineer", "ml researcher", "forecasting"),
                body_keywords=("pytorch", "forecasting", "time series", "machine learning"),
                search_queries=("research engineer graduate",),
                cv_evidence=("PyTorch", "probabilistic time series forecasting"),
            ),
            OnboardingSuggestedTrack(
                id="ai_engineering",
                name="AI Engineering",
                icon="🤖",
                description="Production ML systems and Python infrastructure.",
                base_points=24,
                title_keywords=("ai engineer", "machine learning engineer"),
                body_keywords=("pytorch", "python", "machine learning"),
                search_queries=("machine learning engineer graduate",),
                cv_evidence=("Python", "distributed training"),
            ),
            OnboardingSuggestedTrack(
                id="quant_ml",
                name="Quant ML",
                icon="📈",
                description="Quantitative research and ML modeling.",
                base_points=26,
                title_keywords=("quantitative researcher", "quant developer"),
                body_keywords=("quantitative", "trading", "machine learning"),
                search_queries=("quantitative researcher graduate",),
                cv_evidence=("probabilistic time series forecasting", "Python"),
            ),
        ),
    )


def _build_discovery_transport() -> httpx.MockTransport:
    """Mock Greenhouse, Lever, Bindeleddet, and Brave Search APIs with 15+ jobs."""
    gh_jobs = [
        {
            "id": 1000 + i,
            "title": f"Graduate AI Research Engineer {i} — Time Series",
            "absolute_url": f"https://boards.greenhouse.io/optiverus/jobs/{1000 + i}",
            "location": {"name": "Amsterdam, Netherlands"},
            "updated_at": "2026-09-25T10:00:00Z",
            "content": (
                f"<p>Join our Amsterdam research team #{i} building PyTorch forecasting "
                "models for time series and machine learning in Python.</p>"
            ),
        }
        for i in range(1, 5)
    ]
    gh_stripe_jobs = [
        {
            "id": 2000 + i,
            "title": f"Machine Learning Engineer Graduate {i}",
            "absolute_url": f"https://boards.greenhouse.io/stripe/jobs/{2000 + i}",
            "location": {"name": "Dublin, Ireland"},
            "updated_at": "2026-09-26T10:00:00Z",
            "content": (
                f"<p>Dublin ML engineering role #{i} working on Python, PyTorch, "
                "and probabilistic time series forecasting pipelines.</p>"
            ),
        }
        for i in range(1, 5)
    ]
    lever_jobs = [
        {
            "id": f"lev-{i}",
            "text": f"Research Engineer Intern {i} — ML Safety",
            "hostedUrl": f"https://jobs.lever.co/apolloresearch/lev-{i}",
            "categories": {"location": "London, UK"},
            "createdAt": 1790330400000,
            "descriptionPlain": (
                f"London research engineering internship #{i} with Python, PyTorch, "
                "and machine learning forecasting."
            ),
        }
        for i in range(1, 5)
    ]
    bindeleddet_jobs = [
        {
            "id": 500 + i,
            "title": f"Graduate Machine Learning Researcher {i}",
            "company_name": f"Nordic AI Lab {i}",
            "location": "Oslo, Norway",
            "deadline": "2026-11-20T23:59:00+00:00",
            "created_at": "2026-09-24T09:00:00+00:00",
            "description": (
                f"<p>Oslo role #{i} building PyTorch time series forecasting "
                "and applied machine learning systems in Python.</p>"
            ),
        }
        for i in range(1, 5)
    ]
    finn_payload = {
        "queries": [
            {
                "state": {
                    "data": {
                        "docs": [
                            {
                                "ad_id": 479708992,
                                "type": "job",
                                "heading": "Graduate Machine Learning Engineer — Oslo",
                                "job_title": "Graduate Machine Learning Engineer",
                                "company_name": "Fjord AI AS",
                                "location": "Oslo",
                                "published": 1790330400000,
                                "deadline": 1794787140000,
                            }
                        ]
                    }
                }
            }
        ]
    }
    finn_html = (
        "<!doctype html><html><body>"
        '<script type="application/json" data-react-query-state>'
        + base64.b64encode(json.dumps(finn_payload).encode("utf-8")).decode("ascii")
        + "</script></body></html>"
    )
    brave_payload = {
        "web": {
            "results": [
                {
                    "title": "Graduate Research Engineer — Zurich AI Lab",
                    "url": "https://careers.zurich-ai.example/jobs/9001",
                    "description": "Zurich machine learning research role using PyTorch and Python.",
                }
            ]
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "boards-api.greenhouse.io/v1/boards/optiverus/jobs" in url:
            return httpx.Response(200, json={"jobs": gh_jobs})
        if "boards-api.greenhouse.io/v1/boards/stripe/jobs" in url:
            return httpx.Response(200, json={"jobs": gh_stripe_jobs})
        if "boards-api.greenhouse.io/v1/boards/anthropic/jobs" in url:
            return httpx.Response(200, json={"jobs": []})
        if "api.lever.co/v0/postings/apolloresearch" in url:
            return httpx.Response(200, json=lever_jobs)
        if "apiv2.bindeleddet.no/jobs" in url:
            return httpx.Response(200, json=bindeleddet_jobs)
        if "www.finn.no/job/search" in url:
            return httpx.Response(
                200,
                text=finn_html,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        if "api.search.brave.com/res/v1/web/search" in url:
            return httpx.Response(200, json=brave_payload)
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


def _build_extraction_transport() -> httpx.MockTransport:
    """Mock live HTML posting page fetch for Brave Search discovered leads."""
    html_page = (
        "<html><body><main>"
        "<h1>Graduate Research Engineer — Zurich AI Lab</h1>"
        "<p>Job location: Zurich, Switzerland</p>"
        "<p>Requirements: MSc student or recent graduate with strong Python, "
        "PyTorch, and time series forecasting experience. Apply by 2026-11-15.</p>"
        "</main></body></html>"
    )

    finn_ad_html = (
        "<html><head>"
        '<script type="application/ld+json">'
        + json.dumps(
            {
                "script:ld+json": {
                    "@context": "https://schema.org",
                    "@type": "JobPosting",
                    "title": "Graduate Machine Learning Engineer",
                    "hiringOrganization": {"@type": "Organization", "name": "Fjord AI AS"},
                    "jobLocation": {
                        "@type": "Place",
                        "address": {"@type": "PostalAddress", "addressLocality": "Oslo", "addressCountry": "NO"},
                    },
                    "datePosted": "2026-09-25",
                    "validThrough": "2026-11-15",
                    "url": "https://finn.no/job/ad/479708992",
                }
            }
        )
        + "</script></head><body><main>"
        "<h1>Graduate Machine Learning Engineer</h1>"
        "<p>Location: Oslo, Norway</p>"
        "<p>Join Fjord AI in Oslo building PyTorch time series forecasting "
        "and applied machine learning systems in Python. Apply by 2026-11-15.</p>"
        "</main></body></html>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "careers.zurich-ai.example":
            return httpx.Response(
                200,
                text=html_page,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        if request.url.host in {"finn.no", "www.finn.no"} and "/job/ad/479708992" in request.url.path:
            return httpx.Response(
                200,
                text=finn_ad_html,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        return httpx.Response(404, text="Not found")

    return httpx.MockTransport(handler)


def test_full_offline_standalone_e2e_flow(tmp_path: Path) -> None:
    """Verify init -> run (mid-digest failure) -> deliver --retry -> ledger promotion -> doctor -> schedule."""
    cfg_dir = tmp_path / "config"
    state_dir = tmp_path / "state"
    cv_file = tmp_path / "sample_cv.md"
    cv_file.write_text(
        "# Ada Lovelace\n\n"
        "MSc Artificial Intelligence (2027). Skills: Python, PyTorch, probabilistic "
        "time series forecasting, distributed training. Languages: English, Norwegian.\n",
        encoding="utf-8",
    )

    env = {
        "OPENAI_API_KEY": "sk-test-e2e-secret-999",
        "BRAVE_API_KEY": "brv-test-e2e-secret-888",
        "TELEGRAM_BOT_TOKEN": "123456:tg-test-e2e-secret-777",
        "TELEGRAM_CHAT_ID": "987654321",
    }

    llm_client = _ScriptedLLMClient(_sample_cv_analysis())

    # Track Telegram sendMessage payloads; fail the 2nd chunk once to test mid-digest recovery.
    telegram_sent_texts: list[str] = []
    fail_second_chunk_once = {"remaining": 1}
    msg_id_counter = {"next": 100}

    def telegram_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        text = body["text"]
        if len(telegram_sent_texts) == 1 and fail_second_chunk_once["remaining"] > 0:
            fail_second_chunk_once["remaining"] -= 1
            return httpx.Response(400, json={"ok": False, "description": "Simulated mid-digest failure"})
        telegram_sent_texts.append(text)
        msg_id_counter["next"] += 1
        return httpx.Response(
            200,
            json={"ok": True, "result": {"message_id": msg_id_counter["next"]}},
        )

    def make_telegram_channel(secrets: Any, store: DeliveryStore) -> TelegramDeliveryChannel:
        client = httpx.Client(transport=httpx.MockTransport(telegram_handler))
        return TelegramDeliveryChannel.from_secrets(
            secrets,
            client=client,
            sleep_fn=lambda _s: None,
            store=store,
        )

    def network_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/models" in url or "/getMe" in url or "bindeleddet.no" in url:
            return httpx.Response(200, json={"ok": True})
        if "www.finn.no/job/search" in url:
            empty_state = base64.b64encode(
                json.dumps({"queries": [{"state": {"data": {"docs": []}}}]}).encode("utf-8")
            ).decode("ascii")
            return httpx.Response(
                200,
                text=(
                    "<!doctype html><html><body>"
                    f'<script type="application/json" data-react-query-state>{empty_state}</script>'
                    "</body></html>"
                ),
                headers={"content-type": "text/html; charset=utf-8"},
            )
        return httpx.Response(404)

    factories = RuntimeFactories(
        llm_client_factory=lambda _secrets: llm_client,
        discovery_http_client_factory=lambda: httpx.Client(transport=_build_discovery_transport()),
        extraction_http_client_factory=lambda: httpx.Client(transport=_build_extraction_transport()),
        telegram_channel_factory=make_telegram_channel,
        network_http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(network_handler)),
        now_fn=lambda: FIXED_NOW,
    )

    cli_app = create_app(
        services=build_default_services(factories),
        env=env,
        home=tmp_path,
        is_tty=False,
    )
    runner = CliRunner()
    base_args = ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain"]

    # 1. `init --non-interactive` on sample CV
    init_res = runner.invoke(
        cli_app,
        [
            *base_args,
            "init",
            "--cv",
            str(cv_file),
            "--non-interactive",
            "--yes",
            "--accept-disclosure",
            "--countries",
            "NO,NL,CH,IE",
            "--delivery",
            "telegram",
        ],
    )
    assert init_res.exit_code == 0, init_res.output
    assert ANSI_RE.search(init_res.output) is None
    profile = load_profile(cfg_dir / "profile.yaml")
    sources = load_sources(cfg_dir / "sources.yaml")
    assert profile.delivery.default_channel == "telegram"
    assert [t.id for t in profile.tracks] == ["ai_research", "ai_engineering", "quant_ml"]
    assert sources.greenhouse.enabled is True
    assert sources.finn.enabled is True
    assert "sk-test-e2e-secret-999" not in (cfg_dir / "profile.yaml").read_text(encoding="utf-8")

    # 2. `run` with mocked Greenhouse/Lever/Bindeleddet/Brave/HTML/LLM/Telegram + mid-digest chunk failure
    run_res = runner.invoke(cli_app, [*base_args, "run"])
    assert run_res.exit_code == 1, run_res.output  # Partial Telegram send returns non-zero
    assert ANSI_RE.search(run_res.output) is None
    assert (state_dir / "last_digest.txt").is_file()
    assert (state_dir / "source_health.json").is_file()

    # Verify multi-chunk split (>4096 chars digest), Brave lead fetched & selected, and chunk 0 sent / chunk 1 failed.
    digest_text = (state_dir / "last_digest.txt").read_text(encoding="utf-8").strip()
    assert len(digest_text) > 4096
    assert "https://careers.zurich-ai.example/jobs/9001" in digest_text
    assert "https://finn.no/job/ad/479708992" in digest_text
    assert len(telegram_sent_texts) == 1

    store = DeliveryStore(state_dir / "deliveries.json")
    latest_delivery = store.latest()
    assert latest_delivery is not None
    assert latest_delivery.status == "partially_sent"
    assert len(latest_delivery.chunks) >= 2
    assert latest_delivery.chunks[0].status == "sent"
    assert latest_delivery.chunks[0].telegram_message_id == 101
    assert latest_delivery.chunks[1].status == "failed"

    # Ledger MUST keep selected jobs as pending_delivery (NOT reported) until all chunks succeed.
    ledger_mid = json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))
    selected_urls = list(latest_delivery.selected_urls)
    assert len(selected_urls) >= 12
    for url in selected_urls:
        assert ledger_mid["jobs"][url]["status"] == "pending_delivery"
        assert ledger_mid["jobs"][url]["reported_at"] is None

    # 3. `deliver --retry` resumes strictly from failed chunk 1 without re-sending chunk 0
    chunk_0_text = telegram_sent_texts[0]
    retry_res = runner.invoke(cli_app, [*base_args, "deliver", "--retry"])
    assert retry_res.exit_code == 0, retry_res.output
    assert ANSI_RE.search(retry_res.output) is None

    # Total Telegram sends == total chunks (chunk 0 was NOT re-sent).
    recovered_delivery = store.latest()
    assert recovered_delivery is not None
    assert recovered_delivery.status == "delivered"
    assert all(chunk.status == "sent" for chunk in recovered_delivery.chunks)
    assert len(telegram_sent_texts) == len(recovered_delivery.chunks)
    assert telegram_sent_texts.count(chunk_0_text) == 1

    # Ledger MUST now promote all selected URLs to `reported` with `reported_at` set.
    ledger_after = json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))
    for url in selected_urls:
        assert ledger_after["jobs"][url]["status"] == "reported"
        assert ledger_after["jobs"][url]["reported_at"] is not None

    # 3b. Repeat run on unchanged reported postings consumes ZERO LLM calls.
    llm_calls_before_repeat = len(llm_client.calls)
    repeat_res = runner.invoke(cli_app, [*base_args, "run", "--no-deliver"])
    assert repeat_res.exit_code == 0, repeat_res.output
    assert len(llm_client.calls) == llm_calls_before_repeat

    # 3c. Dry-run with --terminal does not mutate ledger or send Telegram messages.
    sent_before_dry_run = len(telegram_sent_texts)
    dry_res = runner.invoke(cli_app, [*base_args, "run", "--dry-run", "--terminal"])
    assert dry_res.exit_code == 0, dry_res.output
    assert len(telegram_sent_texts) == sent_before_dry_run
    assert json.loads((state_dir / "jobs.json").read_text(encoding="utf-8")) == ledger_after

    # 4. `doctor --check-network` validates config, secrets, ledger, deliveries, and connectivity without leaking keys
    doctor_res = runner.invoke(cli_app, [*base_args, "doctor", "--check-network"])
    assert doctor_res.exit_code == 0, doctor_res.output
    assert ANSI_RE.search(doctor_res.output) is None
    assert "Network: LLM" in doctor_res.output
    assert "Network: Telegram" in doctor_res.output
    assert "Network: FINN.no" in doctor_res.output
    for raw_secret in env.values():
        if "secret" in raw_secret:
            assert raw_secret not in doctor_res.output

    # 5. `schedule` emits valid copy-pasteable cron and macOS launchd snippets
    cron_res = runner.invoke(cli_app, [*base_args, "schedule", "--format", "cron"])
    assert cron_res.exit_code == 0, cron_res.output
    assert "--config-dir" in cron_res.output
    assert "--state-dir" in cron_res.output

    launchd_res = runner.invoke(cli_app, [*base_args, "schedule", "--format", "launchd"])
    assert launchd_res.exit_code == 0, launchd_res.output
    assert "com.pashasjobagent.job-crawler" in launchd_res.output
    assert "<plist" in launchd_res.output


def test_doctor_network_strips_basic_auth_from_httpx_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg_dir = tmp_path / "cfg"
    state_dir = tmp_path / "state"
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(200, json={"ok": True})

    factories = RuntimeFactories(
        network_http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    env = {
        "OPENAI_API_KEY": "sk-key-123",
        "OPENAI_BASE_URL": "https://alice:supersecret-pass@llm.example/v1",
    }
    cli_app = create_app(
        services=build_default_services(factories),
        env=env,
        home=tmp_path,
        is_tty=False,
    )
    runner = CliRunner()
    with caplog.at_level(logging.INFO, logger="httpx"):
        res = runner.invoke(
            cli_app,
            ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain", "doctor", "--check-network"],
        )
    # Profile is missing (exit 1), but network probe ran cleanly without leaking BasicAuth.
    assert "Network: LLM" in res.output
    assert len(seen_requests) >= 1
    llm_req = next(r for r in seen_requests if r.url.host == "llm.example")
    assert "supersecret-pass" not in str(llm_req.url)
    assert "alice" not in str(llm_req.url)
    assert "supersecret-pass" not in caplog.text
    assert "supersecret-pass" not in res.output


def test_deliver_latest_requires_valid_profile_and_honors_custom_max_digest_chars(
    tmp_path: Path,
) -> None:
    cfg_dir = tmp_path / "cfg"
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    digest_body = "💼 JOB RADAR · 1 OCT\n1 fresh matches · 🔬 1\n\n" + ("A" * 12_500) + "\n🔗 https://example.com/1\n"
    (state_dir / "last_digest.txt").write_text(digest_body, encoding="utf-8")

    telegram_calls: list[str] = []

    def tg_handler(request: httpx.Request) -> httpx.Response:
        telegram_calls.append(str(request.url))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    factories = RuntimeFactories(
        telegram_channel_factory=lambda secrets, store: TelegramDeliveryChannel.from_secrets(
            secrets,
            client=httpx.Client(transport=httpx.MockTransport(tg_handler)),
            sleep_fn=lambda _s: None,
            store=store,
        ),
        now_fn=lambda: FIXED_NOW,
    )
    env = {
        "TELEGRAM_BOT_TOKEN": "123:tg-secret",
        "TELEGRAM_CHAT_ID": "999",
    }
    cli_app = create_app(
        services=build_default_services(factories),
        env=env,
        home=tmp_path,
        is_tty=False,
    )
    runner = CliRunner()
    base_args = ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain"]

    # Missing/invalid profile.yaml must NOT fall back to Telegram.
    bad = runner.invoke(cli_app, [*base_args, "deliver", "--latest"])
    assert bad.exit_code == 1
    assert telegram_calls == []

    # Valid profile with max_digest_chars=15000 and terminal delivery resends >12,000-char digest cleanly.
    profile = CandidateProfile(
        tracks=(TrackConfig(id="ai_research", name="AI Research", icon="🔬"),),
        limits=LimitsConfig(max_digest_chars=15_000),
        delivery=DeliveryConfig(default_channel="terminal"),
    )
    save_profile(profile, cfg_dir / "profile.yaml")
    ok = runner.invoke(cli_app, [*base_args, "deliver", "--latest"])
    assert ok.exit_code == 0, ok.output
    assert telegram_calls == []


def test_corrupt_ledger_is_never_overwritten_and_no_deliver_is_recoverable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dir = tmp_path / "cfg"
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    profile = CandidateProfile(
        tracks=(
            TrackConfig(
                id="ai_research",
                name="AI Research",
                icon="🔬",
                title_keywords=("research engineer",),
                body_keywords=("pytorch", "python"),
            ),
        ),
        delivery=DeliveryConfig(default_channel="terminal"),
    )
    save_profile(profile, cfg_dir / "profile.yaml")
    save_sources(
        SourcesConfig(
            bindeleddet={"enabled": False},
            greenhouse={"enabled": False},
            lever={"enabled": False},
            brave_search={"enabled": False},
            linkedin_staging=LinkedInStagingConfig(enabled=True, path="state/linkedin_candidates.json"),
        ),
        cfg_dir / "sources.yaml",
    )

    # Place fresh LinkedIn staging in <cwd>/state/linkedin_candidates.json (matching fetch_linkedin.py).
    repo_state = tmp_path / "repo" / "state"
    repo_state.mkdir(parents=True)
    (repo_state / "linkedin_candidates.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "complete",
                "fetched_at": "2026-10-01T10:00:00Z",
                "sources": [{"id": "linkedin_no", "country": "NO", "status": "ok"}],
                "candidates": [
                    {
                        "title": "Graduate Research Engineer",
                        "company": "Nordic Lab",
                        "location": "Oslo, Norway",
                        "country": "NO",
                        "url": "https://linkedin.com/jobs/view/424242",
                        "description": "Graduate PyTorch and Python research engineer role in Oslo.",
                        "detail_status": "fetched",
                        "description_complete": True,
                        "source": "linkedin_no",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path / "repo")

    llm_client = _ScriptedLLMClient(_sample_cv_analysis())
    factories = RuntimeFactories(
        llm_client_factory=lambda _secrets: llm_client,
        now_fn=lambda: FIXED_NOW,
    )
    cli_app = create_app(
        services=build_default_services(factories),
        env={"OPENAI_API_KEY": "sk-test"},
        home=tmp_path,
        is_tty=False,
    )
    runner = CliRunner()
    base_args = ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain"]

    # 1. Corrupt jobs.json must fail cleanly without overwriting the file.
    corrupt_content = "{not valid json"
    (state_dir / "jobs.json").write_text(corrupt_content, encoding="utf-8")
    bad_run = runner.invoke(cli_app, [*base_args, "run", "--no-deliver"])
    assert bad_run.exit_code == 1
    assert (state_dir / "jobs.json").read_text(encoding="utf-8") == corrupt_content

    # 2. Remove corrupt file; run --no-deliver reads <cwd>/state/linkedin_candidates.json,
    # creates durable outbox record, and leaves job as pending_delivery.
    (state_dir / "jobs.json").unlink()
    deferred = runner.invoke(cli_app, [*base_args, "run", "--no-deliver"])
    assert deferred.exit_code == 0, deferred.output
    ledger_mid = json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))
    assert ledger_mid["jobs"]["https://linkedin.com/jobs/view/424242"]["status"] == "pending_delivery"
    store = DeliveryStore(state_dir / "deliveries.json")
    assert len(store.list_pending()) == 1

    # 3. `deliver --retry` delivers the deferred outbox record and promotes jobs.json to reported.
    recovered = runner.invoke(cli_app, [*base_args, "deliver", "--retry"])
    assert recovered.exit_code == 0, recovered.output
    ledger_after = json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))
    assert ledger_after["jobs"]["https://linkedin.com/jobs/view/424242"]["status"] == "reported"


def test_failed_terminal_write_keeps_job_pending_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_dir = tmp_path / "cfg"
    state_dir = tmp_path / "state"
    profile = CandidateProfile(
        tracks=(
            TrackConfig(
                id="ai_research",
                name="AI Research",
                icon="🔬",
                title_keywords=("research engineer",),
                body_keywords=("pytorch", "python"),
            ),
        ),
        delivery=DeliveryConfig(default_channel="terminal"),
    )
    save_profile(profile, cfg_dir / "profile.yaml")
    save_sources(
        SourcesConfig(
            bindeleddet={"enabled": False},
            greenhouse={"enabled": False},
            lever={"enabled": False},
            brave_search={"enabled": False},
            linkedin_staging=LinkedInStagingConfig(enabled=True, path="state/linkedin_candidates.json"),
        ),
        cfg_dir / "sources.yaml",
    )
    repo_state = tmp_path / "repo2" / "state"
    repo_state.mkdir(parents=True)
    (repo_state / "linkedin_candidates.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "complete",
                "fetched_at": "2026-10-01T10:00:00Z",
                "sources": [{"id": "linkedin_no", "country": "NO", "status": "ok"}],
                "candidates": [
                    {
                        "title": "Graduate Research Engineer",
                        "company": "Nordic Lab",
                        "location": "Oslo, Norway",
                        "country": "NO",
                        "url": "https://linkedin.com/jobs/view/535353",
                        "description": "Graduate PyTorch and Python research engineer role in Oslo.",
                        "detail_status": "fetched",
                        "description_complete": True,
                        "source": "linkedin_no",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path / "repo2")

    # Simulate a broken stdout pipe during terminal delivery rendering.
    from job_crawler.cli import services as services_mod

    orig_resolve = services_mod._resolve_channel

    def failing_terminal_channel(*args: Any, **kwargs: Any) -> Any:
        if args and args[0] == "terminal":
            def _boom(_text: str) -> None:
                raise BrokenPipeError("simulated stdout failure")
            kwargs["terminal_render_fn"] = _boom
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(services_mod, "_resolve_channel", failing_terminal_channel)

    llm_client = _ScriptedLLMClient(_sample_cv_analysis())
    factories = RuntimeFactories(
        llm_client_factory=lambda _secrets: llm_client,
        now_fn=lambda: FIXED_NOW,
    )
    cli_app = create_app(
        services=build_default_services(factories),
        env={"OPENAI_API_KEY": "sk-test"},
        home=tmp_path,
        is_tty=False,
    )
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain", "run"],
    )
    assert res.exit_code == 1
    # Must NOT render job cards a second time after a failed terminal delivery.
    assert "https://linkedin.com/jobs/view/535353" not in res.output
    ledger = json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))
    assert ledger["jobs"]["https://linkedin.com/jobs/view/535353"]["status"] == "pending_delivery"
    store = DeliveryStore(state_dir / "deliveries.json")
    latest = store.latest()
    assert latest is not None
    assert latest.status == "failed"


def test_round2_regressions_outbox_recovery_strict_records_flush_latest_and_repo_linkedin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from job_crawler.cli import services as services_mod
    from job_crawler.pipeline import update_ledger

    cfg_dir = tmp_path / "cfg"
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    profile = CandidateProfile(
        tracks=(
            TrackConfig(
                id="ai_research",
                name="AI Research",
                icon="🔬",
                title_keywords=("research engineer",),
                body_keywords=("pytorch", "python"),
            ),
        ),
        delivery=DeliveryConfig(default_channel="terminal"),
    )
    save_profile(profile, cfg_dir / "profile.yaml")
    save_sources(
        SourcesConfig(
            bindeleddet={"enabled": False},
            greenhouse={"enabled": False},
            lever={"enabled": False},
            brave_search={"enabled": False},
            linkedin_staging=LinkedInStagingConfig(enabled=True, path="state/linkedin_candidates.json"),
        ),
        cfg_dir / "sources.yaml",
    )

    # 1. LinkedIn default path resolves to REPO_ROOT even when cwd is outside the checkout.
    fake_repo = tmp_path / "fake_checkout"
    (fake_repo / "state").mkdir(parents=True)
    (fake_repo / "state" / "linkedin_candidates.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "complete",
                "fetched_at": "2026-10-01T10:00:00Z",
                "sources": [{"id": "linkedin_no", "country": "NO", "status": "ok"}],
                "candidates": [
                    {
                        "title": "Graduate Research Engineer",
                        "company": "Nordic Lab",
                        "location": "Oslo, Norway",
                        "country": "NO",
                        "url": "https://linkedin.com/jobs/view/717171",
                        "description": "Graduate PyTorch and Python research engineer role in Oslo.",
                        "detail_status": "fetched",
                        "description_complete": True,
                        "source": "linkedin_no",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    outside_dir = tmp_path / "elsewhere"
    (outside_dir / "state").mkdir(parents=True)
    # Place a decoy default-path file in cwd to verify REPO_ROOT takes precedence for default path.
    (outside_dir / "state" / "linkedin_candidates.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "complete",
                "fetched_at": "2026-10-01T10:00:00Z",
                "sources": [{"id": "linkedin_no", "country": "NO", "status": "ok"}],
                "candidates": [
                    {
                        "title": "Decoy CWD Research Engineer",
                        "company": "Decoy Corp",
                        "location": "Oslo, Norway",
                        "country": "NO",
                        "url": "https://linkedin.com/jobs/view/999999",
                        "description": "Graduate PyTorch and Python decoy role.",
                        "detail_status": "fetched",
                        "description_complete": True,
                        "source": "linkedin_no",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(outside_dir)
    monkeypatch.setattr(services_mod, "REPO_ROOT", fake_repo)

    llm_client = _ScriptedLLMClient(_sample_cv_analysis())
    factories = RuntimeFactories(
        llm_client_factory=lambda _secrets: llm_client,
        now_fn=lambda: FIXED_NOW,
    )
    cli_app = create_app(
        services=build_default_services(factories),
        env={"OPENAI_API_KEY": "sk-test"},
        home=tmp_path,
        is_tty=False,
    )
    runner = CliRunner()
    base_args = ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain"]

    # 2. Valid JSON ledger with an invalid LedgerRecord status is rejected byte-for-byte unchanged.
    invalid_record_text = json.dumps(
        {"version": 2, "jobs": {"https://example.com/bad": {"url": "https://example.com/bad", "status": "bogus"}}}
    )
    (state_dir / "jobs.json").write_text(invalid_record_text, encoding="utf-8")
    bad_rec_res = runner.invoke(cli_app, [*base_args, "run", "--no-deliver"])
    assert bad_rec_res.exit_code == 1
    assert (state_dir / "jobs.json").read_text(encoding="utf-8") == invalid_record_text
    (state_dir / "jobs.json").unlink()

    # 3. Failing save_ledger after journal+outbox creation leaves durable journal;
    #    deliver --retry recovers over an existing older `reported` version and promotes.
    old_reported = {
        "version": 2,
        "jobs": {
            "https://linkedin.com/jobs/view/717171": {
                "url": "https://linkedin.com/jobs/view/717171",
                "title": "Old Version",
                "company": "Nordic Lab",
                "country": "NO",
                "lane": "ai_research",
                "score": 80,
                "status": "reported",
                "content_hash": "older_reported_hash",
                "source_content_hash": "older_source_hash",
                "first_seen": "2026-09-01T10:00:00+00:00",
                "last_seen": "2026-09-01T10:00:00+00:00",
                "reported_at": "2026-09-01T10:00:00+00:00",
            }
        },
    }
    real_save_ledger = services_mod.save_ledger
    real_save_ledger(state_dir / "jobs.json", old_reported)
    fail_once = {"remaining": 1}

    def flaky_save_ledger(path: Path, ledger: dict[str, Any]) -> None:
        if fail_once["remaining"] > 0:
            fail_once["remaining"] -= 1
            raise OSError("simulated disk error during save_ledger")
        real_save_ledger(path, ledger)

    monkeypatch.setattr(services_mod, "save_ledger", flaky_save_ledger)
    crash_res = runner.invoke(cli_app, [*base_args, "run"])
    assert crash_res.exit_code == 1
    assert (state_dir / ".pending_ledger_commit.json").exists()

    retry_res = runner.invoke(cli_app, [*base_args, "deliver", "--retry"])
    assert retry_res.exit_code == 0, retry_res.output
    assert not (state_dir / ".pending_ledger_commit.json").exists()
    ledger_recovered = json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))
    assert "https://linkedin.com/jobs/view/999999" not in ledger_recovered["jobs"]
    assert ledger_recovered["jobs"]["https://linkedin.com/jobs/view/717171"]["status"] == "reported"
    assert ledger_recovered["jobs"]["https://linkedin.com/jobs/view/717171"]["content_hash"] != "older_reported_hash"

    # 4. Failed deliver --latest replay followed by deliver --retry NEVER promotes pending jobs.
    ledger_recovered["jobs"]["https://linkedin.com/jobs/view/717171"]["status"] = "pending_delivery"
    ledger_recovered["jobs"]["https://linkedin.com/jobs/view/717171"]["reported_at"] = None
    real_save_ledger(state_dir / "jobs.json", ledger_recovered)
    (state_dir / "last_digest.txt").write_text(
        "💼 JOB RADAR · 1 OCT\n1 fresh matches · 🔬 1\n\n"
        "🥇 🔬 Graduate Research Engineer\n"
        "🔗 https://linkedin.com/jobs/view/717171\n",
        encoding="utf-8",
    )

    from rich.console import Console
    from job_crawler.cli import app as cli_app_mod

    class _FlushFailStream:
        def __init__(self, *, fail_flush: bool) -> None:
            self.fail_flush = fail_flush
            self.chunks: list[str] = []

        def write(self, s: str) -> int:
            self.chunks.append(s)
            return len(s)

        def flush(self) -> None:
            if self.fail_flush:
                raise BrokenPipeError("flush failed")

        def isatty(self) -> bool:
            return False

    # 5. Exercise the REAL _write_and_flush_terminal with a stream whose write() succeeds and flush() raises.
    failing_stream = _FlushFailStream(fail_flush=True)
    orig_build_console = cli_app_mod.build_console

    def console_with_failing_stdout(*args: Any, stderr: bool = False, **kwargs: Any) -> Console:
        if not stderr:
            return Console(file=failing_stream, no_color=True, highlight=False, markup=False)
        return orig_build_console(*args, stderr=stderr, **kwargs)

    monkeypatch.setattr(cli_app_mod, "build_console", console_with_failing_stdout)
    failed_replay = runner.invoke(cli_app, [*base_args, "deliver", "--latest"])
    assert failed_replay.exit_code == 1
    assert len(failing_stream.chunks) >= 1  # write() succeeded; flush() raised!

    # Now restore working console and retry that failed replay; ledger must STILL stay pending_delivery!
    monkeypatch.setattr(cli_app_mod, "build_console", orig_build_console)
    retry_replay = runner.invoke(cli_app, [*base_args, "deliver", "--retry"])
    assert retry_replay.exit_code == 0, retry_replay.output
    ledger_post_replay = json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))
    assert ledger_post_replay["jobs"]["https://linkedin.com/jobs/view/717171"]["status"] == "pending_delivery"

    # 6. deliver --retry against an invalid ledger record sends NOTHING and preserves ledger bytes.
    store = DeliveryStore(state_dir / "deliveries.json")
    store.create_record(
        "💼 JOB RADAR · 1 OCT\n1 fresh matches · 🔬 1\n\n🔗 https://linkedin.com/jobs/view/717171",
        channel="terminal",
        selected_urls=("https://linkedin.com/jobs/view/717171",),
        created_at=FIXED_NOW.isoformat(),
    )
    missing_url_ledger = json.dumps(
        {"version": 2, "jobs": {"https://linkedin.com/jobs/view/717171": {"status": "pending_delivery"}}}
    )
    (state_dir / "jobs.json").write_text(missing_url_ledger, encoding="utf-8")
    invalid_retry = runner.invoke(cli_app, [*base_args, "deliver", "--retry"])
    assert invalid_retry.exit_code == 1
    assert "🔗 https://linkedin.com/jobs/view/717171" not in invalid_retry.output
    assert (state_dir / "jobs.json").read_text(encoding="utf-8") == missing_url_ledger

    # 7. Overlapping update_ledger preserves original pending_delivery source_content_hash.
    mem_ledger: dict[str, Any] = {
        "version": 2,
        "jobs": {
            "https://example.com/job/1": {
                "url": "https://example.com/job/1",
                "status": "pending_delivery",
                "content_hash": "old_v2_hash",
                "source_content_hash": "old_src_hash",
            }
        },
    }
    update_ledger(
        mem_ledger,
        [
            {
                "url": "https://example.com/job/1",
                "status": "pending_delivery",
                "content_hash": "old_v2_hash",
                "source_content_hash": "new_changed_src_hash",
                "_previous_keys": ["https://example.com/job/1"],
            }
        ],
        [],
        FIXED_NOW,
        selected_status="pending_delivery",
    )
    assert mem_ledger["jobs"]["https://example.com/job/1"]["source_content_hash"] == "old_src_hash"


def test_round3_regressions_stale_retry_dir_fsync_alias_removal_and_terminal_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from job_crawler.cli import services as services_mod
    from job_crawler.delivery import TerminalDeliveryChannel

    cfg_dir = tmp_path / "cfg"
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    profile = CandidateProfile(
        tracks=(TrackConfig(id="ai_research", name="AI Research", icon="🔬"),),
        delivery=DeliveryConfig(default_channel="terminal"),
    )
    save_profile(profile, cfg_dir / "profile.yaml")

    # 1. Stale retry on an already-delivered & cleared record must NOT promote a newer pending job.
    ledger_path = state_dir / "jobs.json"
    store = DeliveryStore(state_dir / "deliveries.json")
    rec_a = store.create_record(
        "💼 JOB RADAR · 1 OCT\n1 fresh matches · 🔬 1\n\n🔗 https://example.com/jobs/1",
        channel="terminal",
        selected_urls=("https://example.com/jobs/1",),
        created_at=FIXED_NOW.isoformat(),
    )
    ledger_path.write_text(
        json.dumps(
            {
                "version": 2,
                "jobs": {
                    "https://example.com/jobs/1": {
                        "url": "https://example.com/jobs/1",
                        "status": "pending_delivery",
                        "content_hash": "hash_v1",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    # Process 1 delivers A and clears its promotion marker.
    delivered_a = store.deliver_record(
        rec_a,
        TerminalDeliveryChannel(render_fn=lambda _t: None, store=store),
        ledger_path=ledger_path,
        now=FIXED_NOW,
    )
    assert delivered_a.delivered is True
    # Process 2 stages a newer changed version at the same URL as pending_delivery.
    ledger_path.write_text(
        json.dumps(
            {
                "version": 2,
                "jobs": {
                    "https://example.com/jobs/1": {
                        "url": "https://example.com/jobs/1",
                        "status": "pending_delivery",
                        "content_hash": "hash_v2",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    # Stale retry of rec_a must return immediately without promoting hash_v2!
    stale_res = store.deliver_record(
        rec_a,
        TerminalDeliveryChannel(render_fn=lambda _t: None, store=store),
        ledger_path=ledger_path,
        now=FIXED_NOW,
    )
    assert stale_res.delivered is True
    assert json.loads(ledger_path.read_text(encoding="utf-8"))["jobs"][
        "https://example.com/jobs/1"
    ]["status"] == "pending_delivery"

    # 2. Recovery fsyncs ledger parent dir BEFORE unlinking journal even when entries already match,
    #    AND removes superseded alias keys recorded in removed_keys.
    ledger_path.write_text(
        json.dumps(
            {
                "version": 2,
                "jobs": {
                    "https://old.example/jobs/1": {
                        "url": "https://old.example/jobs/1",
                        "status": "reported",
                        "content_hash": "old_alias_hash",
                    },
                    "https://new.example/jobs/1": {
                        "url": "https://new.example/jobs/1",
                        "alternate_urls": ["https://old.example/jobs/1"],
                        "status": "pending_delivery",
                        "content_hash": "new_canon_hash",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    journal_path = state_dir / ".pending_ledger_commit.json"
    journal_path.write_text(
        json.dumps(
            {
                "entries": {
                    "https://new.example/jobs/1": {
                        "url": "https://new.example/jobs/1",
                        "alternate_urls": ["https://old.example/jobs/1"],
                        "status": "pending_delivery",
                        "content_hash": "new_canon_hash",
                    }
                },
                "expected_prior_hashes": {"https://new.example/jobs/1": None},
                "removed_keys": {"https://old.example/jobs/1": "old_alias_hash"},
            }
        ),
        encoding="utf-8",
    )
    events: list[str] = []
    real_fsync_dir = services_mod._fsync_directory
    real_unlink_durable = services_mod._unlink_durable

    def track_fsync(d: Path) -> None:
        events.append("fsync_dir")
        real_fsync_dir(d)

    def track_unlink(p: Path) -> None:
        events.append("unlink_journal")
        real_unlink_durable(p)

    monkeypatch.setattr(services_mod, "_fsync_directory", track_fsync)
    monkeypatch.setattr(services_mod, "_unlink_durable", track_unlink)
    services_mod._reconcile_pending_commit_unlocked(store, ledger_path, state_dir / "seen.json")
    assert "fsync_dir" in events and "unlink_journal" in events
    assert events.index("fsync_dir") < events.index("unlink_journal")
    reconciled_jobs = json.loads(ledger_path.read_text(encoding="utf-8"))["jobs"]
    assert "https://old.example/jobs/1" not in reconciled_jobs
    assert "https://new.example/jobs/1" in reconciled_jobs

    # Also verify fsync_dir runs before unlink_journal when changed == False (already-saved ledger).
    events.clear()
    journal_path.write_text(
        json.dumps(
            {
                "entries": {
                    "https://new.example/jobs/1": {
                        "url": "https://new.example/jobs/1",
                        "alternate_urls": ["https://old.example/jobs/1"],
                        "status": "pending_delivery",
                        "content_hash": "new_canon_hash",
                    }
                },
                "expected_prior_hashes": {"https://new.example/jobs/1": None},
                "removed_keys": {},
            }
        ),
        encoding="utf-8",
    )
    services_mod._reconcile_pending_commit_unlocked(store, ledger_path, state_dir / "seen.json")
    assert events.index("fsync_dir") < events.index("unlink_journal")

    # 3. Terminal delivery redacts credential-bearing URLs before writing to stdout.
    (state_dir / "last_digest.txt").write_text(
        "💼 JOB RADAR · 1 OCT\n1 fresh matches · 🔬 1\n\n"
        "💡 See https://alice:top-secret-pw@internal.example/jobs/1\n"
        "🔗 https://example.com/jobs/1\n",
        encoding="utf-8",
    )
    cli_app = create_app(
        services=build_default_services(RuntimeFactories(now_fn=lambda: FIXED_NOW)),
        env={"OPENAI_API_KEY": "sk-test-secret-xyz"},
        home=tmp_path,
        is_tty=False,
    )
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain", "deliver", "--latest"],
    )
    assert res.exit_code == 0, res.output
    assert "top-secret-pw" not in res.output
    assert "alice:top-secret-pw" not in res.output
    assert "internal.example/jobs/1" in res.output


def test_interactive_tty_terminal_delivery_renders_job_cards(tmp_path: Path) -> None:
    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    state_dir.mkdir(parents=True)
    save_profile(
        CandidateProfile(
            tracks=(TrackConfig(id="ai_research", name="AI Research", icon="🔬", title_keywords=("research engineer",), body_keywords=("pytorch", "python")),),
            delivery=DeliveryConfig(default_channel="terminal"),
        ),
        cfg_dir / "profile.yaml",
    )
    staging = tmp_path / "li.json"
    staging.write_text(
        json.dumps({
            "schema_version": 1, "status": "complete", "fetched_at": "2026-10-01T10:00:00Z",
            "sources": [{"id": "linkedin_no", "country": "NO", "status": "ok"}],
            "candidates": [{
                "title": "Graduate Research Engineer", "company": "Nordic Lab", "location": "Oslo, Norway",
                "country": "NO", "url": "https://linkedin.com/jobs/view/828282",
                "description": "Graduate PyTorch and Python research engineer role in Oslo.",
                "detail_status": "fetched", "description_complete": True, "source": "linkedin_no",
            }],
        }),
        encoding="utf-8",
    )
    save_sources(
        SourcesConfig(
            bindeleddet={"enabled": False}, greenhouse={"enabled": False}, lever={"enabled": False},
            brave_search={"enabled": False}, linkedin_staging=LinkedInStagingConfig(enabled=True, path=str(staging)),
        ),
        cfg_dir / "sources.yaml",
    )
    factories = RuntimeFactories(llm_client_factory=lambda _s: _ScriptedLLMClient(_sample_cv_analysis()), now_fn=lambda: FIXED_NOW)
    cli_app = create_app(services=build_default_services(factories), env={"OPENAI_API_KEY": "sk-test"}, home=tmp_path, is_tty=True)
    res = CliRunner().invoke(cli_app, ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "run"])
    assert res.exit_code == 0, res.output
    assert "Graduate Research Engineer" in res.output
    assert "Nordic Lab" in res.output
    assert "https://linkedin.com/jobs/view/828282" in res.output
    ledger = json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))
    assert ledger["jobs"]["https://linkedin.com/jobs/view/828282"]["status"] == "reported"
    latest = DeliveryStore(state_dir / "deliveries.json").latest()
    assert latest is not None and latest.status == "delivered"

