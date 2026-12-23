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

from _helpers import html_response, json_response, make_http_client, write_json
from job_crawler.cli.app import create_app
from job_crawler.cli.services import RuntimeFactories, build_default_services
from job_crawler.config import load_profile, load_sources, save_profile, save_sources
from job_crawler.delivery import DeliveryStore, TelegramDeliveryChannel
from job_crawler.models import PostingEvidence
from job_crawler.models import CandidateProfile, DeliveryConfig, LimitsConfig, TrackConfig
from job_crawler.models import LinkedInStagingConfig, SourcesConfig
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

    def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
        _ = (system, user)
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
                    "why": "Strong early-career fit for PyTorch, probabilistic forecasting, and applied machine learning research across European hubs.",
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


def _setup_li_workspace(cfg_dir: Path, staging_path: str) -> None:
    save_profile(
        CandidateProfile(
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
        ),
        cfg_dir / "profile.yaml",
    )
    save_sources(
        SourcesConfig(
            bindeleddet={"enabled": False},
            greenhouse={"enabled": False},
            lever={"enabled": False},
            brave_search={"enabled": False},
            linkedin_staging=LinkedInStagingConfig(enabled=True, path=staging_path),
        ),
        cfg_dir / "sources.yaml",
    )


def _write_li_staging(
    path: Path,
    job_id: int,
    *,
    title: str = "Graduate Research Engineer",
    company: str = "Nordic Lab",
) -> None:
    write_json(
        path,
        {
            "schema_version": 1,
            "status": "complete",
            "fetched_at": "2026-10-01T10:00:00Z",
            "sources": [{"id": "linkedin_no", "country": "NO", "status": "ok"}],
            "candidates": [
                {
                    "title": title,
                    "company": company,
                    "location": "Oslo, Norway",
                    "country": "NO",
                    "url": f"https://linkedin.com/jobs/view/{job_id}",
                    "description": "Graduate PyTorch and Python research engineer role in Oslo.",
                    "detail_status": "fetched",
                    "description_complete": True,
                    "source": "linkedin_no",
                }
            ],
        },
    )


def _finn_state_html(docs: list[dict[str, Any]]) -> str:
    b64 = base64.b64encode(
        json.dumps({"queries": [{"state": {"data": {"docs": docs}}}]}).encode("utf-8")
    ).decode("ascii")
    return f'<!doctype html><html><body><script type="application/json" data-react-query-state>{b64}</script></body></html>'


def _build_discovery_transport() -> httpx.MockTransport:
    gh_jobs = [
        {
            "id": 1000 + i,
            "title": f"Graduate AI Research Engineer {i} — Time Series",
            "absolute_url": f"https://boards.greenhouse.io/optiverus/jobs/{1000 + i}",
            "location": {"name": "Amsterdam, Netherlands"},
            "updated_at": "2026-09-25T10:00:00Z",
            "content": f"<p>Join our Amsterdam research team #{i} building PyTorch forecasting models for time series and machine learning in Python.</p>",
        }
        for i in range(1, 5)
    ]
    gh_stripe = [
        {
            "id": 2000 + i,
            "title": f"Machine Learning Engineer Graduate {i}",
            "absolute_url": f"https://boards.greenhouse.io/stripe/jobs/{2000 + i}",
            "location": {"name": "Dublin, Ireland"},
            "updated_at": "2026-09-26T10:00:00Z",
            "content": f"<p>Dublin ML engineering role #{i} working on Python, PyTorch, and probabilistic time series forecasting pipelines.</p>",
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
            "descriptionPlain": f"London research engineering internship #{i} with Python, PyTorch, and machine learning forecasting.",
        }
        for i in range(1, 5)
    ]
    bind_jobs = [
        {
            "id": 500 + i,
            "title": f"Graduate Machine Learning Researcher {i}",
            "company_name": f"Nordic AI Lab {i}",
            "location": "Oslo, Norway",
            "deadline": "2026-11-20T23:59:00+00:00",
            "created_at": "2026-09-24T09:00:00+00:00",
            "description": f"<p>Oslo role #{i} building PyTorch time series forecasting and applied machine learning systems in Python.</p>",
        }
        for i in range(1, 5)
    ]
    finn_html = _finn_state_html(
        [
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
    )
    brave = {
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

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "GET", f"Unexpected method: {req.method} {req.url}"
        raw_path = req.url.raw_path.partition(b"?")[0].decode("ascii")
        origin_path = (req.url.scheme, req.url.host, req.url.port, raw_path)
        q_items = sorted(req.url.params.multi_items())
        exact_routes: dict[
            tuple[str, str, int | None, str], tuple[list[tuple[str, str]], httpx.Response]
        ] = {
            ("https", "boards-api.greenhouse.io", None, "/v1/boards/optiverus/jobs"): (
                [("content", "true")],
                json_response({"jobs": gh_jobs}),
            ),
            ("https", "boards-api.greenhouse.io", None, "/v1/boards/stripe/jobs"): (
                [("content", "true")],
                json_response({"jobs": gh_stripe}),
            ),
            ("https", "boards-api.greenhouse.io", None, "/v1/boards/anthropic/jobs"): (
                [("content", "true")],
                json_response({"jobs": []}),
            ),
            ("https", "api.lever.co", None, "/v0/postings/apolloresearch"): (
                [("mode", "json")],
                json_response(lever_jobs),
            ),
            ("https", "apiv2.bindeleddet.no", None, "/jobs/"): ([], json_response(bind_jobs)),
        }
        if origin_path in exact_routes:
            exp_items, resp = exact_routes[origin_path]
            if q_items == exp_items:
                return resp
        if (
            origin_path == ("https", "www.finn.no", None, "/job/search")
            and len(q_items) == 1
            and q_items[0][0] == "q"
            and q_items[0][1].strip()
        ):
            return html_response(finn_html)
        if (
            origin_path == ("https", "api.search.brave.com", None, "/res/v1/web/search")
            and len(q_items) == 2
            and q_items[0] == ("count", "10")
            and q_items[1][0] == "q"
            and q_items[1][1].strip()
        ):
            return json_response(brave)
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


def _build_extraction_transport() -> httpx.MockTransport:
    zurich_html = "<html><body><main><h1>Graduate Research Engineer — Zurich AI Lab</h1><p>Job location: Zurich, Switzerland</p><p>Requirements: MSc student or recent graduate with strong Python, PyTorch, and time series forecasting experience. Apply by 2026-11-15.</p></main></body></html>"
    finn_ld = json.dumps(
        {
            "script:ld+json": {
                "@context": "https://schema.org",
                "@type": "JobPosting",
                "title": "Graduate Machine Learning Engineer",
                "hiringOrganization": {"@type": "Organization", "name": "Fjord AI AS"},
                "jobLocation": {
                    "@type": "Place",
                    "address": {
                        "@type": "PostalAddress",
                        "addressLocality": "Oslo",
                        "addressCountry": "NO",
                    },
                },
                "datePosted": "2026-09-25",
                "validThrough": "2026-11-15",
                "url": "https://finn.no/job/ad/479708992",
            }
        }
    )
    finn_html = f'<html><head><script type="application/ld+json">{finn_ld}</script></head><body><main><h1>Graduate Machine Learning Engineer</h1><p>Location: Oslo, Norway</p><p>Join Fjord AI in Oslo building PyTorch time series forecasting and applied machine learning systems in Python. Apply by 2026-11-15.</p></main></body></html>'

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "GET", f"Unexpected method: {req.method} {req.url}"
        if str(req.url) == "https://careers.zurich-ai.example/jobs/9001":
            return html_response(zurich_html)
        if str(req.url) == "https://finn.no/job/ad/479708992":
            return html_response(finn_html)
        raise AssertionError(f"Unexpected extraction request: {req.method} {req.url}")

    return httpx.MockTransport(handler)


def test_full_offline_standalone_e2e_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify init -> run (mid-digest failure) -> deliver --retry -> ledger promotion -> doctor -> schedule."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    cfg_dir, state_dir, cv_file = tmp_path / "config", tmp_path / "state", tmp_path / "sample_cv.md"
    cv_file.write_text(
        "# Ada Lovelace\n\nMSc Artificial Intelligence (2027). Skills: Python, PyTorch, probabilistic time series forecasting, distributed training. Languages: English, Norwegian.\n",
        encoding="utf-8",
    )
    env = {
        "OPENAI_API_KEY": "sk-test-e2e-secret-999",
        "BRAVE_API_KEY": "brv-test-e2e-secret-888",
        "TELEGRAM_BOT_TOKEN": "123456:tg-test-e2e-secret-777",
        "TELEGRAM_CHAT_ID": "987654321",
    }
    llm_client = _ScriptedLLMClient(_sample_cv_analysis())

    tg_sent: list[str] = []
    fail_second, msg_id = {"remaining": 1}, {"next": 100}

    def tg_handler(req: httpx.Request) -> httpx.Response:
        assert (
            req.method == "POST"
            and str(req.url)
            == "https://api.telegram.org/bot123456:tg-test-e2e-secret-777/sendMessage"
        )
        text = json.loads(req.content.decode("utf-8"))["text"]
        if len(tg_sent) == 1 and fail_second["remaining"] > 0:
            fail_second["remaining"] -= 1
            return httpx.Response(
                400, json={"ok": False, "description": "Simulated mid-digest failure"}
            )
        tg_sent.append(text)
        msg_id["next"] += 1
        return json_response({"ok": True, "result": {"message_id": msg_id["next"]}})

    def net_handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "GET", f"Unexpected method: {req.method} {req.url}"
        u = str(req.url)
        if u in {
            "https://api.openai.com/v1/models",
            "https://api.telegram.org/bot123456:tg-test-e2e-secret-777/getMe",
            "https://apiv2.bindeleddet.no/jobs/",
        }:
            return json_response({"ok": True})
        if u == "https://www.finn.no/job/search?q=developer":
            return html_response(_finn_state_html([]))
        raise AssertionError(f"Unexpected doctor network request: {req.method} {u}")

    factories = RuntimeFactories(
        llm_client_factory=lambda _s: llm_client,
        discovery_http_client_factory=lambda: httpx.Client(transport=_build_discovery_transport()),
        extraction_http_client_factory=lambda: httpx.Client(
            transport=_build_extraction_transport()
        ),
        telegram_channel_factory=lambda s, st: TelegramDeliveryChannel.from_secrets(
            s, client=make_http_client(tg_handler), sleep_fn=lambda _x: None, store=st
        ),
        network_http_client_factory=lambda: make_http_client(net_handler),
        now_fn=lambda: FIXED_NOW,
    )
    cli_app = create_app(
        services=build_default_services(factories), env=env, home=tmp_path, is_tty=False
    )
    runner, base = (
        CliRunner(),
        ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain"],
    )

    # 1. init --non-interactive
    init_res = runner.invoke(
        cli_app,
        [
            *base,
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
    assert init_res.exit_code == 0 and ANSI_RE.search(init_res.output) is None, init_res.output
    prof, srcs = load_profile(cfg_dir / "profile.yaml"), load_sources(cfg_dir / "sources.yaml")
    assert prof.delivery.default_channel == "telegram" and [t.id for t in prof.tracks] == [
        "ai_research",
        "ai_engineering",
        "quant_ml",
    ]
    assert srcs.greenhouse.enabled is True and srcs.finn.enabled is True
    assert "sk-test-e2e-secret-999" not in (cfg_dir / "profile.yaml").read_text(encoding="utf-8")

    # 2. run with mid-digest failure
    run_res = runner.invoke(cli_app, [*base, "run"])
    assert run_res.exit_code == 1 and ANSI_RE.search(run_res.output) is None
    assert (state_dir / "last_digest.txt").is_file() and (
        state_dir / "source_health.json"
    ).is_file()
    digest = (state_dir / "last_digest.txt").read_text(encoding="utf-8").strip()
    assert (
        len(digest) > 4096
        and "https://careers.zurich-ai.example/jobs/9001" in digest
        and "https://finn.no/job/ad/479708992" in digest
        and len(tg_sent) == 1
    )

    store = DeliveryStore(state_dir / "deliveries.json")
    latest = store.latest()
    assert latest is not None and latest.status == "partially_sent" and len(latest.chunks) >= 2
    assert (
        latest.chunks[0].status == "sent"
        and latest.chunks[0].telegram_message_id == 101
        and latest.chunks[1].status == "failed"
    )

    ledger_mid = json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))
    selected_urls = list(latest.selected_urls)
    assert len(selected_urls) >= 12
    for u in selected_urls:
        assert (
            ledger_mid["jobs"][u]["status"] == "pending_delivery"
            and ledger_mid["jobs"][u]["reported_at"] is None
        )

    # 3. deliver --retry resumes from chunk 1 without re-sending chunk 0
    chunk0 = tg_sent[0]
    retry_res = runner.invoke(cli_app, [*base, "deliver", "--retry"])
    assert retry_res.exit_code == 0 and ANSI_RE.search(retry_res.output) is None, retry_res.output
    rec = store.latest()
    assert (
        rec is not None
        and rec.status == "delivered"
        and all(c.status == "sent" for c in rec.chunks)
    )
    assert len(tg_sent) == len(rec.chunks) and tg_sent.count(chunk0) == 1
    ledger_after = json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))
    for u in selected_urls:
        assert (
            ledger_after["jobs"][u]["status"] == "reported"
            and ledger_after["jobs"][u]["reported_at"] is not None
        )

    # 3b/3c. Repeat run (0 LLM calls) and dry-run --terminal (no mutation)
    calls_before = len(llm_client.calls)
    assert (
        runner.invoke(cli_app, [*base, "run", "--no-deliver"]).exit_code == 0
        and len(llm_client.calls) == calls_before
    )
    sent_before = len(tg_sent)
    assert runner.invoke(cli_app, [*base, "run", "--dry-run", "--terminal"]).exit_code == 0
    assert (
        len(tg_sent) == sent_before
        and json.loads((state_dir / "jobs.json").read_text(encoding="utf-8")) == ledger_after
    )

    # 4. doctor --check-network & 5. schedule
    doc_res = runner.invoke(cli_app, [*base, "doctor", "--check-network"])
    assert doc_res.exit_code == 0 and ANSI_RE.search(doc_res.output) is None
    for tok in ("Network: LLM", "Network: Telegram", "Network: FINN.no"):
        assert tok in doc_res.output
    for raw in env.values():
        if "secret" in raw:
            assert raw not in doc_res.output
    cron_res = runner.invoke(cli_app, [*base, "schedule", "--format", "cron"])
    assert (
        cron_res.exit_code == 0
        and "--config-dir" in cron_res.output
        and "--state-dir" in cron_res.output
    )
    launchd_res = runner.invoke(cli_app, [*base, "schedule", "--format", "launchd"])
    assert (
        launchd_res.exit_code == 0
        and "com.pashasjobagent.job-crawler" in launchd_res.output
        and "<plist" in launchd_res.output
    )


def test_doctor_network_strips_basic_auth_from_httpx_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    seen: list[httpx.Request] = []

    def _doc_handler(r: httpx.Request) -> httpx.Response:
        assert r.method == "GET" and str(r.url) in {
            "https://llm.example/v1/models",
            "https://apiv2.bindeleddet.no/jobs/",
        }
        seen.append(r)
        return json_response({"ok": True})

    factories = RuntimeFactories(network_http_client_factory=lambda: make_http_client(_doc_handler))
    cli_app = create_app(
        services=build_default_services(factories),
        env={
            "OPENAI_API_KEY": "sk-key-123",
            "OPENAI_BASE_URL": "https://alice:supersecret-pass@llm.example/v1",
        },
        home=tmp_path,
        is_tty=False,
    )
    with caplog.at_level(logging.INFO, logger="httpx"):
        res = CliRunner().invoke(
            cli_app,
            [
                "--config-dir",
                str(tmp_path / "cfg"),
                "--state-dir",
                str(tmp_path / "state"),
                "--plain",
                "doctor",
                "--check-network",
            ],
        )
    assert "Network: LLM" in res.output and len(seen) >= 1
    llm_req = next(r for r in seen if r.url.host == "llm.example")
    assert "supersecret-pass" not in str(llm_req.url) and "alice" not in str(llm_req.url)
    assert "supersecret-pass" not in caplog.text and "supersecret-pass" not in res.output


def test_deliver_latest_requires_valid_profile_and_honors_custom_max_digest_chars(
    tmp_path: Path,
) -> None:
    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "last_digest.txt").write_text(
        "💼 JOB RADAR · 1 OCT\n1 fresh matches · 🔬 1\n\n"
        + ("A" * 12_500)
        + "\n🔗 https://example.com/1\n",
        encoding="utf-8",
    )
    tg_calls: list[str] = []
    factories = RuntimeFactories(
        telegram_channel_factory=lambda s, st: TelegramDeliveryChannel.from_secrets(
            s,
            client=make_http_client(
                lambda r: (
                    tg_calls.append(str(r.url)),
                    json_response({"ok": True, "result": {"message_id": 1}}),
                )[1]
            ),
            sleep_fn=lambda _x: None,
            store=st,
        ),
        now_fn=lambda: FIXED_NOW,
    )
    cli_app = create_app(
        services=build_default_services(factories),
        env={"TELEGRAM_BOT_TOKEN": "123:tg-secret", "TELEGRAM_CHAT_ID": "999"},
        home=tmp_path,
        is_tty=False,
    )
    runner, base = (
        CliRunner(),
        ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain"],
    )

    assert runner.invoke(cli_app, [*base, "deliver", "--latest"]).exit_code == 1 and tg_calls == []
    save_profile(
        CandidateProfile(
            tracks=(TrackConfig(id="ai_research", name="AI Research", icon="🔬"),),
            limits=LimitsConfig(max_digest_chars=15_000),
            delivery=DeliveryConfig(default_channel="terminal"),
        ),
        cfg_dir / "profile.yaml",
    )
    assert runner.invoke(cli_app, [*base, "deliver", "--latest"]).exit_code == 0 and tg_calls == []


def test_corrupt_ledger_is_never_overwritten_and_no_deliver_is_recoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    state_dir.mkdir(parents=True)
    _setup_li_workspace(cfg_dir, "state/linkedin_candidates.json")
    _write_li_staging(tmp_path / "repo" / "state" / "linkedin_candidates.json", 424242)
    monkeypatch.chdir(tmp_path / "repo")

    factories = RuntimeFactories(
        llm_client_factory=lambda _s: _ScriptedLLMClient(_sample_cv_analysis()),
        now_fn=lambda: FIXED_NOW,
    )
    cli_app = create_app(
        services=build_default_services(factories),
        env={"OPENAI_API_KEY": "sk-test"},
        home=tmp_path,
        is_tty=False,
    )
    runner, base = (
        CliRunner(),
        ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain"],
    )

    (state_dir / "jobs.json").write_text("{not valid json", encoding="utf-8")
    assert runner.invoke(cli_app, [*base, "run", "--no-deliver"]).exit_code == 1
    assert (state_dir / "jobs.json").read_text(encoding="utf-8") == "{not valid json"

    (state_dir / "jobs.json").unlink()
    assert runner.invoke(cli_app, [*base, "run", "--no-deliver"]).exit_code == 0
    assert (
        json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))["jobs"][
            "https://linkedin.com/jobs/view/424242"
        ]["status"]
        == "pending_delivery"
    )
    assert len(DeliveryStore(state_dir / "deliveries.json").list_pending()) == 1

    assert runner.invoke(cli_app, [*base, "deliver", "--retry"]).exit_code == 0
    assert (
        json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))["jobs"][
            "https://linkedin.com/jobs/view/424242"
        ]["status"]
        == "reported"
    )


def test_failed_terminal_write_keeps_job_pending_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from job_crawler.cli import services as services_mod

    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    _setup_li_workspace(cfg_dir, "state/linkedin_candidates.json")
    _write_li_staging(tmp_path / "repo2" / "state" / "linkedin_candidates.json", 535353)
    monkeypatch.chdir(tmp_path / "repo2")

    orig_resolve = services_mod._resolve_channel

    def failing_ch(*args: Any, **kwargs: Any) -> Any:
        if args and args[0] == "terminal":
            kwargs["terminal_render_fn"] = lambda _t: (_ for _ in ()).throw(
                BrokenPipeError("simulated stdout failure")
            )
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(services_mod, "_resolve_channel", failing_ch)

    factories = RuntimeFactories(
        llm_client_factory=lambda _s: _ScriptedLLMClient(_sample_cv_analysis()),
        now_fn=lambda: FIXED_NOW,
    )
    cli_app = create_app(
        services=build_default_services(factories),
        env={"OPENAI_API_KEY": "sk-test"},
        home=tmp_path,
        is_tty=False,
    )
    res = CliRunner().invoke(
        cli_app, ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain", "run"]
    )
    assert res.exit_code == 1 and "https://linkedin.com/jobs/view/535353" not in res.output
    assert (
        json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))["jobs"][
            "https://linkedin.com/jobs/view/535353"
        ]["status"]
        == "pending_delivery"
    )
    latest = DeliveryStore(state_dir / "deliveries.json").latest()
    assert latest is not None and latest.status == "failed"


def test_round2_regressions_outbox_recovery_strict_records_flush_latest_and_repo_linkedin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console
    from job_crawler.cli import app as cli_app_mod, services as services_mod
    from job_crawler.pipeline import update_ledger

    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    state_dir.mkdir(parents=True)
    _setup_li_workspace(cfg_dir, "state/linkedin_candidates.json")
    fake_repo, outside = tmp_path / "fake_checkout", tmp_path / "elsewhere"
    _write_li_staging(fake_repo / "state" / "linkedin_candidates.json", 717171)
    _write_li_staging(
        outside / "state" / "linkedin_candidates.json",
        999999,
        title="Decoy CWD Research Engineer",
        company="Decoy Corp",
    )
    monkeypatch.chdir(outside)
    monkeypatch.setattr(services_mod, "REPO_ROOT", fake_repo)

    factories = RuntimeFactories(
        llm_client_factory=lambda _s: _ScriptedLLMClient(_sample_cv_analysis()),
        now_fn=lambda: FIXED_NOW,
    )
    cli_app = create_app(
        services=build_default_services(factories),
        env={"OPENAI_API_KEY": "sk-test"},
        home=tmp_path,
        is_tty=False,
    )
    runner, base = (
        CliRunner(),
        ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "--plain"],
    )

    # Invalid LedgerRecord status rejected byte-for-byte unchanged
    bad_txt = json.dumps(
        {
            "version": 2,
            "jobs": {
                "https://example.com/bad": {"url": "https://example.com/bad", "status": "bogus"}
            },
        }
    )
    (state_dir / "jobs.json").write_text(bad_txt, encoding="utf-8")
    assert runner.invoke(cli_app, [*base, "run", "--no-deliver"]).exit_code == 1
    assert (state_dir / "jobs.json").read_text(encoding="utf-8") == bad_txt
    (state_dir / "jobs.json").unlink()

    # Failing save_ledger leaves durable journal; deliver --retry recovers & promotes over older reported version
    real_save = services_mod.save_ledger
    real_save(
        state_dir / "jobs.json",
        {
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
        },
    )
    fail_once = {"remaining": 1}

    def flaky_save(path: Path, ledger: dict[str, Any]) -> None:
        if fail_once["remaining"] > 0:
            fail_once["remaining"] -= 1
            raise OSError("simulated disk error during save_ledger")
        real_save(path, ledger)

    monkeypatch.setattr(services_mod, "save_ledger", flaky_save)
    assert (
        runner.invoke(cli_app, [*base, "run"]).exit_code == 1
        and (state_dir / ".pending_ledger_commit.json").exists()
    )

    assert runner.invoke(cli_app, [*base, "deliver", "--retry"]).exit_code == 0
    assert not (state_dir / ".pending_ledger_commit.json").exists()
    rec_ledger = json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))
    assert "https://linkedin.com/jobs/view/999999" not in rec_ledger["jobs"]
    assert rec_ledger["jobs"]["https://linkedin.com/jobs/view/717171"]["status"] == "reported"
    assert (
        rec_ledger["jobs"]["https://linkedin.com/jobs/view/717171"]["content_hash"]
        != "older_reported_hash"
    )

    # Failed deliver --latest (flush raises) + retry NEVER promotes pending_delivery jobs
    rec_ledger["jobs"]["https://linkedin.com/jobs/view/717171"].update(
        status="pending_delivery", reported_at=None
    )
    real_save(state_dir / "jobs.json", rec_ledger)
    (state_dir / "last_digest.txt").write_text(
        "💼 JOB RADAR · 1 OCT\n1 fresh matches · 🔬 1\n\n🥇 🔬 Graduate Research Engineer\n🔗 https://linkedin.com/jobs/view/717171\n",
        encoding="utf-8",
    )

    class _FlushFailStream:
        def __init__(self) -> None:
            self.chunks: list[str] = []

        def write(self, s: str) -> int:
            self.chunks.append(s)
            return len(s)

        def flush(self) -> None:
            raise BrokenPipeError("flush failed")

        def isatty(self) -> bool:
            return False

    failing_stream, orig_bc = _FlushFailStream(), cli_app_mod.build_console
    monkeypatch.setattr(
        cli_app_mod,
        "build_console",
        lambda *a, stderr=False, **kw: (
            orig_bc(*a, stderr=stderr, **kw)
            if stderr
            else Console(file=failing_stream, no_color=True, highlight=False, markup=False)
        ),
    )
    assert (
        runner.invoke(cli_app, [*base, "deliver", "--latest"]).exit_code == 1
        and len(failing_stream.chunks) >= 1
    )
    monkeypatch.setattr(cli_app_mod, "build_console", orig_bc)
    assert runner.invoke(cli_app, [*base, "deliver", "--retry"]).exit_code == 0
    assert (
        json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))["jobs"][
            "https://linkedin.com/jobs/view/717171"
        ]["status"]
        == "pending_delivery"
    )

    # deliver --retry against invalid ledger sends NOTHING and preserves bytes
    DeliveryStore(state_dir / "deliveries.json").create_record(
        "💼 JOB RADAR · 1 OCT\n1 fresh matches · 🔬 1\n\n🔗 https://linkedin.com/jobs/view/717171",
        channel="terminal",
        selected_urls=("https://linkedin.com/jobs/view/717171",),
        created_at=FIXED_NOW.isoformat(),
    )
    missing_url = json.dumps(
        {
            "version": 2,
            "jobs": {"https://linkedin.com/jobs/view/717171": {"status": "pending_delivery"}},
        }
    )
    (state_dir / "jobs.json").write_text(missing_url, encoding="utf-8")
    inv = runner.invoke(cli_app, [*base, "deliver", "--retry"])
    assert inv.exit_code == 1 and "🔗 https://linkedin.com/jobs/view/717171" not in inv.output
    assert (state_dir / "jobs.json").read_text(encoding="utf-8") == missing_url

    # Overlapping update_ledger preserves original pending_delivery source_content_hash
    mem = {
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
        mem,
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
    assert mem["jobs"]["https://example.com/job/1"]["source_content_hash"] == "old_src_hash"


def test_round3_regressions_stale_retry_dir_fsync_alias_removal_and_terminal_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from job_crawler.cli import services as services_mod
    from job_crawler.delivery import TerminalDeliveryChannel

    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    state_dir.mkdir(parents=True)
    save_profile(
        CandidateProfile(
            tracks=(TrackConfig(id="ai_research", name="AI Research", icon="🔬"),),
            delivery=DeliveryConfig(default_channel="terminal"),
        ),
        cfg_dir / "profile.yaml",
    )

    # 1. Stale retry on already-delivered record must NOT promote newer pending job
    ledger_path, store = state_dir / "jobs.json", DeliveryStore(state_dir / "deliveries.json")
    rec_a = store.create_record(
        "💼 JOB RADAR · 1 OCT\n1 fresh matches · 🔬 1\n\n🔗 https://example.com/jobs/1",
        channel="terminal",
        selected_urls=("https://example.com/jobs/1",),
        created_at=FIXED_NOW.isoformat(),
    )
    write_json(
        ledger_path,
        {
            "version": 2,
            "jobs": {
                "https://example.com/jobs/1": {
                    "url": "https://example.com/jobs/1",
                    "status": "pending_delivery",
                    "content_hash": "hash_v1",
                }
            },
        },
    )
    assert (
        store.deliver_record(
            rec_a,
            TerminalDeliveryChannel(render_fn=lambda _t: None, store=store),
            ledger_path=ledger_path,
            now=FIXED_NOW,
        ).delivered
        is True
    )
    write_json(
        ledger_path,
        {
            "version": 2,
            "jobs": {
                "https://example.com/jobs/1": {
                    "url": "https://example.com/jobs/1",
                    "status": "pending_delivery",
                    "content_hash": "hash_v2",
                }
            },
        },
    )
    assert (
        store.deliver_record(
            rec_a,
            TerminalDeliveryChannel(render_fn=lambda _t: None, store=store),
            ledger_path=ledger_path,
            now=FIXED_NOW,
        ).delivered
        is True
    )
    assert (
        json.loads(ledger_path.read_text(encoding="utf-8"))["jobs"]["https://example.com/jobs/1"][
            "status"
        ]
        == "pending_delivery"
    )

    # 2. Recovery fsyncs ledger parent dir BEFORE unlinking journal & removes superseded alias
    new_entry = {
        "url": "https://new.example/jobs/1",
        "alternate_urls": ["https://old.example/jobs/1"],
        "status": "pending_delivery",
        "content_hash": "new_canon_hash",
    }
    write_json(
        ledger_path,
        {
            "version": 2,
            "jobs": {
                "https://old.example/jobs/1": {
                    "url": "https://old.example/jobs/1",
                    "status": "reported",
                    "content_hash": "old_alias_hash",
                },
                "https://new.example/jobs/1": new_entry,
            },
        },
    )
    journal_path = state_dir / ".pending_ledger_commit.json"
    write_json(
        journal_path,
        {
            "entries": {"https://new.example/jobs/1": new_entry},
            "expected_prior_hashes": {"https://new.example/jobs/1": None},
            "removed_keys": {"https://old.example/jobs/1": "old_alias_hash"},
        },
    )

    events: list[str] = []
    real_fsync, real_unlink = services_mod._fsync_directory, services_mod._unlink_durable
    monkeypatch.setattr(
        services_mod, "_fsync_directory", lambda d: (events.append("fsync_dir"), real_fsync(d))
    )
    monkeypatch.setattr(
        services_mod, "_unlink_durable", lambda p: (events.append("unlink_journal"), real_unlink(p))
    )
    services_mod._reconcile_pending_commit_unlocked(store, ledger_path, state_dir / "seen.json")
    assert events.index("fsync_dir") < events.index("unlink_journal")
    jobs_after = json.loads(ledger_path.read_text(encoding="utf-8"))["jobs"]
    assert (
        "https://old.example/jobs/1" not in jobs_after
        and "https://new.example/jobs/1" in jobs_after
    )

    events.clear()
    write_json(
        journal_path,
        {
            "entries": {"https://new.example/jobs/1": new_entry},
            "expected_prior_hashes": {"https://new.example/jobs/1": None},
            "removed_keys": {},
        },
    )
    services_mod._reconcile_pending_commit_unlocked(store, ledger_path, state_dir / "seen.json")
    assert events.index("fsync_dir") < events.index("unlink_journal")

    # 3. Terminal delivery redacts credential-bearing URLs
    (state_dir / "last_digest.txt").write_text(
        "💼 JOB RADAR · 1 OCT\n1 fresh matches · 🔬 1\n\n💡 See https://alice:top-secret-pw@internal.example/jobs/1\n🔗 https://example.com/jobs/1\n",
        encoding="utf-8",
    )
    cli_app = create_app(
        services=build_default_services(RuntimeFactories(now_fn=lambda: FIXED_NOW)),
        env={"OPENAI_API_KEY": "sk-test-secret-xyz"},
        home=tmp_path,
        is_tty=False,
    )
    res = CliRunner().invoke(
        cli_app,
        [
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "--plain",
            "deliver",
            "--latest",
        ],
    )
    assert (
        res.exit_code == 0
        and "top-secret-pw" not in res.output
        and "alice:top-secret-pw" not in res.output
        and "internal.example/jobs/1" in res.output
    )


def test_interactive_tty_terminal_delivery_renders_job_cards(tmp_path: Path) -> None:
    cfg_dir, state_dir, staging = tmp_path / "cfg", tmp_path / "state", tmp_path / "li.json"
    state_dir.mkdir(parents=True)
    _setup_li_workspace(cfg_dir, str(staging))
    _write_li_staging(staging, 828282)
    factories = RuntimeFactories(
        llm_client_factory=lambda _s: _ScriptedLLMClient(_sample_cv_analysis()),
        now_fn=lambda: FIXED_NOW,
    )
    cli_app = create_app(
        services=build_default_services(factories),
        env={"OPENAI_API_KEY": "sk-test"},
        home=tmp_path,
        is_tty=True,
    )
    res = CliRunner().invoke(
        cli_app, ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "run"]
    )
    assert res.exit_code == 0, res.output
    assert (
        "Graduate Research Engineer" in res.output
        and "Nordic Lab" in res.output
        and "Apply:" in res.output
        and "https://linkedin.com/jobs/view/828282" in res.output
    )
    assert (
        json.loads((state_dir / "jobs.json").read_text(encoding="utf-8"))["jobs"][
            "https://linkedin.com/jobs/view/828282"
        ]["status"]
        == "reported"
    )
    latest = DeliveryStore(state_dir / "deliveries.json").latest()
    assert latest is not None and latest.status == "delivered"
