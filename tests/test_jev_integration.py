"""Integration tests for Jev CLI flags, doctor checks, TUI settings, and eval harness."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from textual.widgets import Switch
from typer.testing import CliRunner

from _helpers import FakeLLMClient, html_response, json_response, make_http_client
from job_crawler.cli.app import (
    CLIContext,
    CLIServices,
    DoctorCheck,
    RunOptions,
    RunResult,
    _redact_secrets,
    _sanitize_artifact,
    create_app,
    run_builtin_doctor_checks,
)
from job_crawler.cli.services import RuntimeFactories, build_default_services
from job_crawler.cli.theme import build_console
from job_crawler.config.io import default_sources_config, legacy_default_profile
from job_crawler.config.io import load_profile, save_profile, save_sources
from job_crawler.config.settings import AppPaths, resolve_paths
from job_crawler.config.settings import OPENROUTER_BASE_URL, OPENROUTER_DECISIONS_URL, SecretsConfig
from job_crawler.llm import OpenRouterJevClient
from job_crawler.models import DigestArtifact, SelectedJob
from job_crawler.models import FullTextTriageResult, PostingEvidence
from job_crawler.models import CoverageConfig, JevConfig
from job_crawler.models import BindeleddetSourceConfig, FinnSourceConfig, SourcesConfig
from job_crawler.sources import BINDELEDDET_API_URL, FINN_SEARCH_URL
from job_crawler.tui.app import PashasJobAgentApp
from job_crawler.tui.backend import TUIBackend

_DOCTOR_NET_ROUTES: dict[str, list[tuple[str, str]]] = {
    f"{OPENROUTER_BASE_URL}/models": [],
    BINDELEDDET_API_URL: [],
    FINN_SEARCH_URL: [("q", "developer")],
}
_JEV_PING_OK = {"answers": {"ping": {"type": "noul", "noul": 0.9}}}


def _ctx(
    paths: AppPaths, secrets: SecretsConfig, services: CLIServices | None = None
) -> CLIContext:
    return CLIContext(
        paths=paths,
        secrets=secrets,
        plain=True,
        no_color=True,
        console=build_console(plain=True, no_color=True),
        err_console=build_console(plain=True, no_color=True, stderr=True),
        services=services or CLIServices(),
    )


def _check(checks: list[DoctorCheck], name: str) -> DoctorCheck:
    return next(c for c in checks if c.name == name)


def _doc_net_handler(
    req: httpx.Request, extra_params: list[tuple[str, str]] | None = None
) -> httpx.Response:
    base = str(req.url.copy_with(query=None))
    assert req.method == "GET" and base in _DOCTOR_NET_ROUTES, f"Unexpected {req.method} {req.url}"
    assert sorted(req.url.params.multi_items()) == sorted(
        [*_DOCTOR_NET_ROUTES[base], *(extra_params or [])]
    ), f"Unexpected params: {req.url}"
    return json_response({"data": []})


def _post_transport(
    url: str, resp: httpx.Response | Callable[[httpx.Request], httpx.Response]
) -> httpx.MockTransport:
    def _handle(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST" and str(req.url) == url, f"Unexpected {req.method} {req.url}"
        return resp(req) if callable(resp) else resp

    return httpx.MockTransport(_handle)


def test_cli_run_parses_jev_flags_and_renders_funnel_and_warning(tmp_path: Path) -> None:
    captured: list[RunOptions] = []

    def fake_run(_ctx: CLIContext, opts: RunOptions) -> RunResult:
        captured.append(opts)
        return RunResult(
            artifact=DigestArtifact(
                generated_at="2026-12-08T12:00:00+00:00", message="💼 No new job matches this week."
            ),
            dry_run=opts.dry_run,
            triage_summary="Discovered 40 -> Stage A 35 (+10 broad-recall) -> Stage B 5 extracted",
            jev_warning="Jev sample warning",
        )

    res = CliRunner().invoke(
        create_app(CLIServices(run_handler=fake_run)),
        [
            "--config-dir",
            str(tmp_path / "cfg"),
            "--state-dir",
            str(tmp_path / "state"),
            "--plain",
            "run",
            "--dry-run",
            "--jev",
            "--broad-recall",
            "--max-triage",
            "250",
        ],
    )
    assert res.exit_code == 0 and len(captured) == 1
    assert (
        captured[0].use_jev is True
        and captured[0].broad_recall is True
        and captured[0].max_triage == 250
    )
    assert "Jev Triage Funnel" in res.output and "Discovered 40" in res.output


def test_doctor_checks_jev_status_invalid_url_redaction_and_network_probe(tmp_path: Path) -> None:
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    prof_enabled = legacy_default_profile().model_copy(update={"jev": JevConfig(enabled=True)})
    save_profile(prof_enabled, paths.profile_path)
    save_sources(default_sources_config(), paths.sources_path)

    assert (
        _check(
            run_builtin_doctor_checks(_ctx(paths, SecretsConfig(openai_api_key="sk-openai-only"))),
            "Jev triage (OpenRouter)",
        ).status
        == "warn"
    )  # type: ignore[arg-type]

    bad_url = "https://user:secretpass@openrouter.ai/api/alpha/decisions?token=leakme"
    sec_bad = SecretsConfig(openrouter_api_key="sk-or-secret-1", jev_api_url=bad_url)  # type: ignore[arg-type]
    checks_bad = run_builtin_doctor_checks(_ctx(paths, sec_bad))
    assert (
        _check(checks_bad, "Jev triage (OpenRouter)").status == "error"
        and _check(checks_bad, "JEV_API_URL").status == "error"
    )

    ok_sec = SecretsConfig(openrouter_api_key="sk-or-secret-1")  # type: ignore[arg-type]
    for flag in (True, False):
        save_profile(
            legacy_default_profile().model_copy(
                update={"jev": JevConfig(enabled=flag, max_triage_leads=0)}
            ),
            paths.profile_path,
        )
        zc = _check(run_builtin_doctor_checks(_ctx(paths, ok_sec)), "Jev triage (OpenRouter)")
        assert zc.status == "warn" and "max_triage_leads=0" in zc.detail
    save_profile(prof_enabled, paths.profile_path)

    redacted = _redact_secrets(
        f"Failed at {bad_url} with sk-or-secret-1; unrelated word user and leakme stay intact",
        sec_bad,
    )
    assert "secretpass" not in redacted and "sk-or-secret-1" not in redacted
    assert (
        "Failed at [REDACTED] with [REDACTED];" in redacted
        and "unrelated word user and leakme stay intact" in redacted
    )

    probed: list[httpx.Request] = []

    class _CloseTrack(httpx.BaseTransport):
        def __init__(self) -> None:
            self.closed = False

        def handle_request(self, req: httpx.Request) -> httpx.Response:
            if self.closed:
                raise RuntimeError("Transport was closed prematurely!")
            return _doc_net_handler(req, extra_params=[("shared_token", "must-not-leak")])

        def close(self) -> None:
            self.closed = True

    prof_dis = legacy_default_profile().model_copy(update={"jev": JevConfig(enabled=False)})
    tracker = _CloseTrack()
    svcs = build_default_services(
        RuntimeFactories(
            network_http_client_factory=lambda: httpx.Client(
                headers={"X-API-Key": "shared-client-secret"},
                params={"shared_token": "must-not-leak"},
                transport=tracker,
            ),
            jev_probe_transport_factory=lambda: _post_transport(
                OPENROUTER_DECISIONS_URL,
                lambda r: (probed.append(r), json_response(_JEV_PING_OK))[1],
            ),
        )
    )
    assert svcs.doctor_network_checker is not None
    net_checks = svcs.doctor_network_checker(
        _ctx(paths, ok_sec, svcs), prof_dis, default_sources_config()
    )
    assert (
        _check(net_checks, "Network: Jev (OpenRouter)").status == "ok"
        and _check(net_checks, "Network: Bindeleddet").status == "ok"
    )
    assert len(probed) == 1 and probed[0].headers.get("Authorization") == "Bearer sk-or-secret-1"
    assert "x-api-key" not in {k.lower() for k in probed[0].headers} and str(
        probed[0].url
    ).endswith("/api/alpha/decisions")
    assert not probed[0].url.query and tracker.closed is True

    for bad_resp in (
        html_response("<html>Not Decisions JSON</html>"),
        json_response({"answers": {}}),
    ):
        bs = build_default_services(
            RuntimeFactories(
                network_http_client_factory=lambda: make_http_client(_doc_net_handler),
                jev_probe_transport_factory=lambda r=bad_resp: _post_transport(
                    OPENROUTER_DECISIONS_URL, r
                ),
            )
        )
        assert bs.doctor_network_checker is not None
        assert (
            _check(
                bs.doctor_network_checker(
                    _ctx(paths, ok_sec, bs), prof_dis, default_sources_config()
                ),
                "Network: Jev (OpenRouter)",
            ).status
            == "warn"
        )

    redir_calls: list[str] = []
    rs = build_default_services(
        RuntimeFactories(
            network_http_client_factory=lambda: make_http_client(_doc_net_handler),
            jev_probe_transport_factory=lambda: _post_transport(
                OPENROUTER_DECISIONS_URL,
                lambda r: (
                    redir_calls.append(str(r.url)),
                    httpx.Response(307, headers={"Location": "https://evil.example/steal"}),
                )[1],
            ),
        )
    )
    assert rs.doctor_network_checker is not None
    rj = _check(
        rs.doctor_network_checker(_ctx(paths, ok_sec, rs), prof_dis, default_sources_config()),
        "Network: Jev (OpenRouter)",
    )
    assert (
        rj.status == "error"
        and "redirect" in rj.detail.lower()
        and len(redir_calls) == 1
        and not any("evil.example" in u for u in redir_calls)
    )


def test_path_credential_in_custom_jev_url_is_scrubbed_everywhere() -> None:
    tok = "super-secret-path-token-xyz"
    custom_url = f"https://gateway.example.com/{tok}/decisions"
    sec = SecretsConfig(openrouter_api_key="sk-or-test-key", jev_api_url=custom_url)  # type: ignore[arg-type]

    with OpenRouterJevClient(
        api_key="sk-or-test-key",
        api_url=custom_url,
        transport=_post_transport(custom_url, httpx.Response(401, text="Unauthorized")),
    ) as client:
        assert tok not in repr(client)
        with pytest.raises(Exception) as exc_info:
            client.decide(state="hi", questions={"p": {"type": "noul", "instructions": "q"}})
        assert tok not in str(exc_info.value)

    assert tok not in _redact_secrets(f"Error calling {custom_url}", sec)

    pfx_sec = SecretsConfig(
        openrouter_api_key="sk-or-test-key", jev_api_url="https://GATEWAY.example/api"
    )  # type: ignore[arg-type]
    mixed = _redact_secrets(
        "Jev https://gateway.example/api failed; same-host https://gateway.example/api-careers/posting/123 ok; "
        "semi-path https://gateway.example/api;posting/123 ok; longer-host https://gateway.example.jobs/posting/123 ok; "
        "other-host https://jobs.example/api/posting/123 ok",
        pfx_sec,
    )
    for exp in (
        "Jev [REDACTED] failed;",
        "https://gateway.example/api-careers/posting/123",
        "https://gateway.example/api;posting/123",
        "https://gateway.example.jobs/posting/123",
        "https://jobs.example/api/posting/123",
    ):
        assert exp in mixed

    for jev_url, sample, forb, subs, exact in (
        (
            "http://[::1]:8080/secret-ipv6",
            "Failed calling http://[::1]:8080/secret-ipv6 (ok) and http://[::1]:8080/other",
            "secret-ipv6",
            ("Failed calling [REDACTED] (ok)", "http://[::1]:8080/other"),
            None,
        ),
        (
            "https://gateway.example/secret-bang!",
            "Failed calling https://gateway.example/secret-bang! now",
            "secret-bang",
            (),
            "Failed calling [REDACTED] now",
        ),
        (
            "https://gateway.example/o'reilly/secret",
            "Error calling https://gateway.example/o'reilly/secret in triage",
            "o'reilly",
            (),
            "Error calling [REDACTED] in triage",
        ),
        (
            "https://gateway.example/secret-path",
            "endpoint='https://gateway.example/secret-path'; retry",
            "secret-path",
            (),
            "endpoint='[REDACTED]'; retry",
        ),
        (
            "https://GATEWAY.example",
            "Jev https://gateway.example failed; job https://gateway.example.jobs/posting/123 ok",
            None,
            ("Jev [REDACTED] failed;", "https://gateway.example.jobs/posting/123"),
            None,
        ),
    ):
        out = _redact_secrets(
            sample, SecretsConfig(openrouter_api_key="sk-or-test-key", jev_api_url=jev_url)
        )  # type: ignore[arg-type]
        if forb is not None:
            assert forb not in out
        for sub in subs:
            assert sub in out
        if exact is not None:
            assert out == exact

    mal_sec = SecretsConfig(openrouter_api_key="sk-or-test-key", jev_api_url="http://[bad-jev")  # type: ignore[arg-type]
    assert (
        _redact_secrets("https://jobs.example/post?ref=http://[bad-jev", mal_sec, whole_url=True)
        == "https://jobs.example/post?ref=http://[bad-jev"
    )
    assert _redact_secrets("http://[bad-jev", mal_sec, whole_url=True) == "[REDACTED]"

    art = DigestArtifact(
        generated_at="2026-12-08T12:00:00+00:00",
        message="💼 JOB RADAR\n🔗 https://gateway.example/api;\n🔗 https://gateway.example/api\n",
        selected_urls=("https://gateway.example/api;",),
        selected_jobs=(
            SelectedJob(
                title="ML Role",
                company="Co",
                location="Oslo",
                country="NO",
                url="https://gateway.example/api;",
                alternate_urls=(
                    "https://gateway.example/api",
                    "https://gateway.example/api-careers/1",
                ),
                lane="ai_engineering",
                score=80,
            ),
        ),
    )
    safe = _sanitize_artifact(art, pfx_sec)
    assert (
        safe.selected_urls == ("https://gateway.example/api;",)
        and safe.selected_jobs[0].url == "https://gateway.example/api;"
    )
    assert safe.selected_jobs[0].alternate_urls == (
        "[REDACTED]",
        "https://gateway.example/api-careers/1",
    )
    assert "🔗 https://gateway.example/api;\n" in safe.message and "🔗 [REDACTED]\n" in safe.message

    captured: list[str] = []

    class _H(logging.Handler):
        def emit(self, r: logging.LogRecord) -> None:
            captured.append(r.getMessage())

    root_l, hx_l = logging.getLogger(), logging.getLogger("httpx")
    prev = (root_l.level, hx_l.level)
    h = _H()
    h.setLevel(logging.INFO)
    root_l.addHandler(h)
    root_l.setLevel(logging.INFO)
    hx_l.setLevel(logging.INFO)
    try:
        hx_l.info("outside-jev-info-visible")
        with OpenRouterJevClient(
            api_key="sk-or-test-key",
            api_url=custom_url,
            transport=_post_transport(
                custom_url, json_response({"answers": {"p": {"type": "noul", "noul": 0.9}}})
            ),
        ) as client:
            client.decide(state="hi", questions={"p": {"type": "noul", "instructions": "q"}})
        hx_l.info("after-jev-info-visible")
    finally:
        root_l.removeHandler(h)
        root_l.setLevel(prev[0])
        hx_l.setLevel(prev[1])
    assert (
        "outside-jev-info-visible" in captured
        and "after-jev-info-visible" in captured
        and all(tok not in m for m in captured)
    )


def test_max_triage_zero_skips_jev_and_overrides_replace_zero_profile_cap(tmp_path: Path) -> None:
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    save_sources(
        SourcesConfig(
            bindeleddet=BindeleddetSourceConfig(enabled=True), finn=FinnSourceConfig(enabled=False)
        ),
        paths.sources_path,
    )
    payload = [
        {
            "id": i,
            "title": f"Junior AI Engineer {i}",
            "company": {"name": f"Co{i}"},
            "locations": [{"name": "Oslo"}],
            "description": "PyTorch machine learning graduate role in Oslo.",
            "url": f"https://bindeleddet.no/jobs/{i}",
        }
        for i in range(1, 5)
    ]

    class _CountingTriage:
        model, endpoint = "typesafe/jev-1.14", OPENROUTER_DECISIONS_URL

        def __init__(self) -> None:
            self.full_calls: list[str] = []

        def triage_metadata(self, lead, prof):
            raise AssertionError("Inline Bindeleddet leads skip Pass 1")

        def triage_full_text(self, lead, posting_text, prof):
            self.full_calls.append(lead.url)
            return FullTextTriageResult(
                is_valid_single_posting_prob=0.98,
                is_open_prob=0.98,
                track="ai_engineering",
                track_confidence=0.9,
                seniority="junior",
                seniority_confidence=0.9,
                profile_fit_score=4.5,
            )

    def _bind_get(req: httpx.Request) -> httpx.Response:
        assert req.method == "GET" and str(req.url) == BINDELEDDET_API_URL
        return json_response(payload)

    ev = PostingEvidence(open=True, lane="ai_engineering", seniority="junior", why="Fit.")

    def _run_with(
        cap: int, max_t: int | None, *, use_jev: bool | None = None
    ) -> tuple[_CountingTriage, FakeLLMClient]:
        save_profile(
            legacy_default_profile().model_copy(
                update={
                    "coverage": CoverageConfig(mode="warn"),
                    "jev": JevConfig(
                        enabled=True, broad_recall=True, max_triage_leads=cap, concurrency=1
                    ),
                }
            ),
            paths.profile_path,
        )
        tr, llm = _CountingTriage(), FakeLLMClient([ev] * 4)
        svcs = build_default_services(
            RuntimeFactories(
                llm_client_factory=lambda _s: llm,
                triage_client_factory=lambda _s, _p: tr,
                discovery_http_client_factory=lambda: make_http_client(_bind_get),
            )
        )
        assert svcs.run_handler is not None
        svcs.run_handler(
            _ctx(paths, SecretsConfig(openrouter_api_key="sk-or-test"), svcs),
            RunOptions(dry_run=True, no_deliver=True, use_jev=use_jev, max_triage=max_t),
        )  # type: ignore[arg-type]
        return tr, llm

    for cap, max_t, use_j, exp_tr, exp_llm in (
        (0, None, None, 0, 4),
        (0, 2, True, 2, 2),
        (10, 0, None, 0, 4),
    ):
        tr_i, llm_i = _run_with(cap, max_t, use_jev=use_j)
        assert len(tr_i.full_calls) == exp_tr and len(llm_i.calls) == exp_llm


def test_run_service_warns_when_jev_requested_without_openrouter_key(tmp_path: Path) -> None:
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    save_profile(
        legacy_default_profile().model_copy(update={"coverage": CoverageConfig(mode="warn")}),
        paths.profile_path,
    )
    save_sources(
        SourcesConfig(
            bindeleddet=BindeleddetSourceConfig(enabled=False), finn=FinnSourceConfig(enabled=False)
        ),
        paths.sources_path,
    )
    svcs = build_default_services(RuntimeFactories(llm_client_factory=lambda _s: FakeLLMClient([])))
    assert svcs.run_handler is not None
    res = svcs.run_handler(
        _ctx(paths, SecretsConfig(openai_api_key="sk-openai-only"), svcs),
        RunOptions(dry_run=True, no_deliver=True, use_jev=True, broad_recall=True),
    )  # type: ignore[arg-type]
    assert res.jev_warning is not None and "OPENROUTER_API_KEY" in res.jev_warning


def test_tui_profile_form_persists_jev_toggles(tmp_path: Path) -> None:
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state", home=tmp_path)
    save_profile(
        legacy_default_profile().model_copy(
            update={"jev": JevConfig(enabled=False, broad_recall=False, max_triage_leads=450)}
        ),
        paths.profile_path,
    )
    save_sources(default_sources_config(), paths.sources_path)
    app = PashasJobAgentApp(backend=TUIBackend(paths=paths))

    async def _run() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.switch_view("profile")
            await pilot.pause()
            jev_sw, broad_sw = (
                app.query_one("#prof-jev-enabled", Switch),
                app.query_one("#prof-jev-broad", Switch),
            )
            assert jev_sw.value is False and broad_sw.value is False
            jev_sw.value = broad_sw.value = True
            app._save_profile_from_form()
            await pilot.pause()

    asyncio.run(_run())
    saved = load_profile(paths.profile_path)
    assert (
        saved.jev.enabled is True
        and saved.jev.broad_recall is True
        and saved.jev.max_triage_leads == 450
    )


def test_eval_jev_script_evaluates_english_norwegian_tracks_and_missing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    spec = importlib.util.spec_from_file_location(
        "eval_jev", Path(__file__).resolve().parents[1] / "scripts" / "eval_jev.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    responses = iter(
        [
            json_response(
                {
                    "answers": {
                        "is_open": {"type": "noul", "noul": 0.98},
                        "phd_required": {"type": "refusal"},
                        "track": {"type": "choice", "choice": "ai_engineering", "confidence": 0.9},
                    }
                }
            ),
            json_response(
                {
                    "answers": {
                        "is_open": {"type": "noul", "noul": 0.98},
                        "phd_required": {"type": "noul", "noul": 0.90},
                        "track": {"type": "choice", "choice": "data_science", "confidence": 0.8},
                    }
                }
            ),
        ]
    )
    records = [
        {
            "title": "Junior ML Engineer",
            "posting_text": "PyTorch forecasting role in Oslo.",
            "language": "en",
            "labels": {"is_open": True, "phd_required": False, "track": "ai_engineering"},
        },
        {
            "title": "Utvikler maskinlæring",
            "posting_text": "Vi søker nyutdannet utvikler. Arbeidsoppgaver inkluderer maskinlæring.",
            "language": "no",
            "labels": {"is_open": True, "phd_required": False, "track": "ai_engineering"},
        },
    ]
    prof = legacy_default_profile().model_copy(
        update={"jev": JevConfig(reject_threshold=0.88, non_english_reject_threshold=0.95)}
    )
    with OpenRouterJevClient(
        api_key="sk-or-test",
        transport=_post_transport(OPENROUTER_DECISIONS_URL, lambda _r: next(responses)),
    ) as client:
        s = mod.evaluate_dataset(records, client=client, profile=prof)
    assert (s["count"], s["threshold"], s["non_english_threshold"]) == (2, 0.88, 0.95)
    assert (
        s["fields"]["is_open"]["labeled"],
        s["fields"]["is_open"]["answered"],
        s["fields"]["is_open"]["missing"],
    ) == (2, 2, 0)
    assert (
        s["fields"]["phd_required"]["labeled"],
        s["fields"]["phd_required"]["answered"],
        s["fields"]["phd_required"]["missing"],
        s["fields"]["phd_required"]["accuracy"],
    ) == (2, 1, 1, 1.0)
    assert s["fields"]["track"] == {
        "labeled": 2,
        "answered": 2,
        "missing": 0,
        "correct": 1,
        "accuracy": 0.5,
    }
    assert set(s["languages"]) == {"en", "non_en"}

    ds = tmp_path / "sample.jsonl"
    ds.write_text('{"title": "Job", "posting_text": "Text"}\n', encoding="utf-8")
    for bad in (
        ["--dataset", str(ds), "--profile", str(tmp_path / "nope.yaml")],
        ["--dataset", str(ds), "--threshold", "nan"],
        ["--dataset", str(ds), "--threshold", "0.2"],
        ["--dataset", str(ds), "--non-english-threshold", "1.5"],
    ):
        assert mod.main(bad) == 2

    called = False

    def _hit(_r: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return json_response({"answers": {}})

    with OpenRouterJevClient(
        api_key="sk-or-test", transport=_post_transport(OPENROUTER_DECISIONS_URL, _hit)
    ) as client:
        with pytest.raises(FileNotFoundError):
            mod.evaluate_dataset(records, client=client, profile_path=tmp_path / "nope.yaml")
        with pytest.raises(ValueError):
            mod.evaluate_dataset(records, client=client, profile=prof, threshold=float("nan"))
    assert called is False

    dh = tmp_path / "default_eval_home"
    save_profile(
        legacy_default_profile().model_copy(
            update={"jev": JevConfig(reject_threshold=0.91, non_english_reject_threshold=0.96)}
        ),
        resolve_paths(env={"JOB_CRAWLER_HOME": str(dh)}).profile_path,
    )
    monkeypatch.setenv("JOB_CRAWLER_HOME", str(dh))
    with OpenRouterJevClient(
        api_key="sk-or-test",
        transport=_post_transport(
            OPENROUTER_DECISIONS_URL,
            json_response({"answers": {"is_open": {"type": "noul", "noul": 0.99}}}),
        ),
    ) as client:
        ds_sum = mod.evaluate_dataset(records[:1], client=client)
    assert (ds_sum["threshold"], ds_sum["non_english_threshold"]) == (0.91, 0.96)

    real_send = httpx.Client.send
    monkeypatch.setattr(
        httpx.Client,
        "send",
        lambda self, req, *a, **kw: (
            real_send(self, req, *a, **kw)
            if isinstance(self._transport, httpx.MockTransport)
            else (_ for _ in ()).throw(
                AssertionError(f"Unexpected real network request to {req.url}")
            )
        ),
    )

    for fname, bad_line in (("bad_syntax.jsonl", "{not valid json\n"), ("non_obj.jsonl", "null\n")):
        f = tmp_path / fname
        f.write_text('{"title": "Ok"}\n' + bad_line, encoding="utf-8")
        assert mod.main(["--dataset", str(f)]) == 2
        err = capsys.readouterr().err
        assert str(f) in err and ":2" in err

    monkeypatch.setattr(
        mod,
        "load_secrets",
        lambda paths=None: SecretsConfig(
            openrouter_api_key=None, jev_api_url="https://gw.example.com/secret-eval-path/decisions"
        ),
    )
    assert mod.main(["--dataset", str(ds), "--model", "typesafe/jev-latest"]) == 1
    assert "secret-eval-path" not in capsys.readouterr().err
