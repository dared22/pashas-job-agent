"""Integration tests for Jev CLI flags, doctor checks, TUI settings, and eval harness."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import httpx
from textual.widgets import Switch
from typer.testing import CliRunner

from job_crawler.cli.app import (
    CLIContext,
    CLIServices,
    RunOptions,
    RunResult,
    _redact_secrets,
    create_app,
    run_builtin_doctor_checks,
)
from job_crawler.cli.services import RuntimeFactories, build_default_services
from job_crawler.cli.theme import build_console
from job_crawler.config.defaults import default_sources_config, legacy_default_profile
from job_crawler.config.loader import load_profile, save_profile, save_sources
from job_crawler.config.paths import resolve_paths
from job_crawler.config.secrets import SecretsConfig
from job_crawler.llm import OpenRouterJevClient
from job_crawler.models.job import DigestArtifact
from job_crawler.models.profile import CoverageConfig, JevConfig
from job_crawler.models.source import BindeleddetSourceConfig, FinnSourceConfig, SourcesConfig
from job_crawler.tui.app import PashasJobAgentApp
from job_crawler.tui.backend import TUIBackend


def test_cli_run_parses_jev_flags_and_renders_funnel_and_warning(tmp_path: Path) -> None:
    captured: list[RunOptions] = []

    def fake_run(_ctx: CLIContext, opts: RunOptions) -> RunResult:
        captured.append(opts)
        return RunResult(
            artifact=DigestArtifact(
                generated_at="2026-12-08T12:00:00+00:00",
                message="💼 No new job matches this week.",
            ),
            dry_run=opts.dry_run,
            triage_summary="Discovered 40 -> Stage A 35 (+10 broad-recall) -> Stage B 5 extracted",
            jev_warning="Jev sample warning",
        )

    app = create_app(CLIServices(run_handler=fake_run))
    runner = CliRunner()
    res = runner.invoke(
        app,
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
    assert res.exit_code == 0, res.output
    assert len(captured) == 1
    assert captured[0].use_jev is True
    assert captured[0].broad_recall is True
    assert captured[0].max_triage == 250
    assert "Jev Triage Funnel" in res.output
    assert "Discovered 40" in res.output


def test_doctor_checks_jev_status_invalid_url_redaction_and_network_probe(tmp_path: Path) -> None:
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    prof_enabled = legacy_default_profile().model_copy(update={"jev": JevConfig(enabled=True)})
    save_profile(prof_enabled, paths.profile_path)
    save_sources(default_sources_config(), paths.sources_path)

    def _make_ctx(secrets: SecretsConfig, services: CLIServices | None = None) -> CLIContext:
        return CLIContext(
            paths=paths,
            secrets=secrets,
            plain=True,
            no_color=True,
            console=build_console(plain=True, no_color=True),
            err_console=build_console(plain=True, no_color=True, stderr=True),
            services=services or CLIServices(),
        )

    # Enabled in profile without OPENROUTER_API_KEY -> warn.
    checks_missing = run_builtin_doctor_checks(
        _make_ctx(SecretsConfig(openai_api_key="sk-openai-only"))  # type: ignore[arg-type]
    )
    jev_check = next(c for c in checks_missing if c.name == "Jev triage (OpenRouter)")
    assert jev_check.status == "warn"

    # Configured OPENROUTER_API_KEY + invalid JEV_API_URL -> BOTH JEV_API_URL and readiness are error.
    bad_url = "https://user:secretpass@openrouter.ai/api/alpha/decisions?token=leakme"
    secrets_bad = SecretsConfig(
        openrouter_api_key="sk-or-secret-1",  # type: ignore[arg-type]
        jev_api_url=bad_url,
    )
    checks_bad = run_builtin_doctor_checks(_make_ctx(secrets_bad))
    assert next(c for c in checks_bad if c.name == "Jev triage (OpenRouter)").status == "error"
    assert next(c for c in checks_bad if c.name == "JEV_API_URL").status == "error"

    # Configured OPENROUTER_API_KEY + valid URL + max_triage_leads=0 -> warn regardless of enabled switch.
    for enabled_flag in (True, False):
        prof_zero_cap = legacy_default_profile().model_copy(
            update={"jev": JevConfig(enabled=enabled_flag, max_triage_leads=0)}
        )
        save_profile(prof_zero_cap, paths.profile_path)
        checks_zero = run_builtin_doctor_checks(
            _make_ctx(SecretsConfig(openrouter_api_key="sk-or-secret-1"))  # type: ignore[arg-type]
        )
        zero_check = next(c for c in checks_zero if c.name == "Jev triage (OpenRouter)")
        assert zero_check.status == "warn"
        assert "max_triage_leads=0" in zero_check.detail
    save_profile(prof_enabled, paths.profile_path)

    redacted = _redact_secrets(
        f"Failed at {bad_url} with sk-or-secret-1; unrelated word user and leakme stay intact",
        secrets_bad,
    )
    assert "secretpass" not in redacted
    assert "sk-or-secret-1" not in redacted
    assert "Failed at [REDACTED] with [REDACTED];" in redacted
    # Rejected JEV_API_URL credentials must NOT globally corrupt unrelated prose/URLs.
    assert "unrelated word user and leakme stay intact" in redacted

    # Network probe via doctor_network_checker runs even when profile.jev.enabled is False,
    # uses its own isolated Jev client (never inheriting default headers/query params from
    # the shared network client and never closing the shared transport early), and rejects
    # malformed HTTP 200 responses that lack a valid Decisions answer.
    probed_requests: list[httpx.Request] = []

    class _CloseTrackingTransport(httpx.BaseTransport):
        def __init__(self) -> None:
            self.closed = False

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            if self.closed:
                raise RuntimeError("Transport was closed prematurely!")
            return httpx.Response(200, json={"data": []})

        def close(self) -> None:
            self.closed = True

    def jev_probe_ok(request: httpx.Request) -> httpx.Response:
        probed_requests.append(request)
        return httpx.Response(200, json={"answers": {"ping": {"type": "noul", "noul": 0.9}}})

    prof_disabled = legacy_default_profile().model_copy(update={"jev": JevConfig(enabled=False)})
    tracking_transport = _CloseTrackingTransport()
    services = build_default_services(
        RuntimeFactories(
            network_http_client_factory=lambda: httpx.Client(
                headers={"X-API-Key": "shared-client-secret"},
                params={"shared_token": "must-not-leak"},
                transport=tracking_transport,
            ),
            jev_probe_transport_factory=lambda: httpx.MockTransport(jev_probe_ok),
        )
    )
    ctx = _make_ctx(SecretsConfig(openrouter_api_key="sk-or-secret-1"), services)  # type: ignore[arg-type]
    assert services.doctor_network_checker is not None
    net_checks = services.doctor_network_checker(ctx, prof_disabled, default_sources_config())
    jev_net = next(c for c in net_checks if c.name == "Network: Jev (OpenRouter)")
    bindeleddet_net = next(c for c in net_checks if c.name == "Network: Bindeleddet")
    assert jev_net.status == "ok"
    assert bindeleddet_net.status == "ok"
    assert len(probed_requests) == 1
    assert probed_requests[0].headers.get("Authorization") == "Bearer sk-or-secret-1"
    assert "x-api-key" not in {k.lower() for k in probed_requests[0].headers}
    assert str(probed_requests[0].url).endswith("/api/alpha/decisions")
    assert not probed_requests[0].url.query
    assert tracking_transport.closed is True

    # HTTP 200 HTML page or empty answers object must NOT pass as ok.
    for bad_resp in (
        httpx.Response(200, text="<html>Not Decisions JSON</html>"),
        httpx.Response(200, json={"answers": {}}),
    ):
        bad_services = build_default_services(
            RuntimeFactories(
                network_http_client_factory=lambda: httpx.Client(
                    transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"data": []}))
                ),
                jev_probe_transport_factory=lambda r=bad_resp: httpx.MockTransport(
                    lambda _req, resp=r: resp
                ),
            )
        )
        bad_ctx = _make_ctx(SecretsConfig(openrouter_api_key="sk-or-secret-1"), bad_services)  # type: ignore[arg-type]
        assert bad_services.doctor_network_checker is not None
        bad_checks = bad_services.doctor_network_checker(bad_ctx, prof_disabled, default_sources_config())
        bad_jev = next(c for c in bad_checks if c.name == "Network: Jev (OpenRouter)")
        assert bad_jev.status == "warn"

    # Jev probe must reject 307 redirects without sending a follow-up request.
    redirect_calls: list[str] = []

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        redirect_calls.append(str(request.url))
        return httpx.Response(307, headers={"Location": "https://evil.example/steal"})

    redir_services = build_default_services(
        RuntimeFactories(
            network_http_client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"data": []}))
            ),
            jev_probe_transport_factory=lambda: httpx.MockTransport(redirect_handler),
        )
    )
    redir_ctx = _make_ctx(SecretsConfig(openrouter_api_key="sk-or-secret-1"), redir_services)  # type: ignore[arg-type]
    assert redir_services.doctor_network_checker is not None
    redir_checks = redir_services.doctor_network_checker(
        redir_ctx, prof_disabled, default_sources_config()
    )
    redir_jev = next(c for c in redir_checks if c.name == "Network: Jev (OpenRouter)")
    assert redir_jev.status == "error"
    assert "redirect" in redir_jev.detail.lower()
    assert len(redirect_calls) == 1
    assert not any("evil.example" in u for u in redirect_calls)


def test_path_credential_in_custom_jev_url_is_scrubbed_everywhere(tmp_path: Path) -> None:
    path_token = "super-secret-path-token-xyz"
    custom_url = f"https://gateway.example.com/{path_token}/decisions"
    secrets = SecretsConfig(
        openrouter_api_key="sk-or-test-key",  # type: ignore[arg-type]
        jev_api_url=custom_url,
    )

    # 1. OpenRouterJevClient auth error never includes the secret path.
    with OpenRouterJevClient(
        api_key="sk-or-test-key",
        api_url=custom_url,
        transport=httpx.MockTransport(lambda _r: httpx.Response(401, text="Unauthorized")),
    ) as client:
        assert path_token not in repr(client)
        try:
            client.decide(state="hi", questions={"p": {"type": "noul", "instructions": "q"}})
        except Exception as exc:
            assert path_token not in str(exc)
        else:
            raise AssertionError("Expected JevAuthenticationError")

    # 2. _redact_secrets scrubs the full custom Jev URL in URL context while
    # preserving unrelated job URLs that share the same path prefix.
    redacted = _redact_secrets(f"Error calling {custom_url}", secrets)
    assert path_token not in redacted

    prefix_secrets = SecretsConfig(
        openrouter_api_key="sk-or-test-key",  # type: ignore[arg-type]
        jev_api_url="https://GATEWAY.example/api",
    )
    mixed = (
        "Jev https://gateway.example/api failed; "
        "same-host https://gateway.example/api-careers/posting/123 ok; "
        "semi-path https://gateway.example/api;posting/123 ok; "
        "longer-host https://gateway.example.jobs/posting/123 ok; "
        "other-host https://jobs.example/api/posting/123 ok"
    )
    redacted_mixed = _redact_secrets(mixed, prefix_secrets)
    assert "Jev [REDACTED] failed;" in redacted_mixed
    assert "https://gateway.example/api-careers/posting/123" in redacted_mixed
    assert "https://gateway.example/api;posting/123" in redacted_mixed
    assert "https://gateway.example.jobs/posting/123" in redacted_mixed
    assert "https://jobs.example/api/posting/123" in redacted_mixed

    # Bracketed IPv6 endpoint and exact endpoint ending in '!' are fully redacted.
    ipv6_secrets = SecretsConfig(
        openrouter_api_key="sk-or-test-key",  # type: ignore[arg-type]
        jev_api_url="http://[::1]:8080/secret-ipv6",
    )
    ipv6_redacted = _redact_secrets(
        "Failed calling http://[::1]:8080/secret-ipv6 (ok) and http://[::1]:8080/other",
        ipv6_secrets,
    )
    assert "secret-ipv6" not in ipv6_redacted
    assert "Failed calling [REDACTED] (ok)" in ipv6_redacted
    assert "http://[::1]:8080/other" in ipv6_redacted

    bang_secrets = SecretsConfig(
        openrouter_api_key="sk-or-test-key",  # type: ignore[arg-type]
        jev_api_url="https://gateway.example/secret-bang!",
    )
    bang_redacted = _redact_secrets(
        "Failed calling https://gateway.example/secret-bang! now", bang_secrets
    )
    assert "secret-bang" not in bang_redacted
    assert "Failed calling [REDACTED] now" == bang_redacted

    # Apostrophe in a valid Jev endpoint path AND quoted endpoint followed by `;` are both redacted.
    apos_secrets = SecretsConfig(
        openrouter_api_key="sk-or-test-key",  # type: ignore[arg-type]
        jev_api_url="https://gateway.example/o'reilly/secret",
    )
    apos_redacted = _redact_secrets(
        "Error calling https://gateway.example/o'reilly/secret in triage",
        apos_secrets,
    )
    assert "o'reilly" not in apos_redacted
    assert apos_redacted == "Error calling [REDACTED] in triage"

    quoted_secrets = SecretsConfig(
        openrouter_api_key="sk-or-test-key",  # type: ignore[arg-type]
        jev_api_url="https://gateway.example/secret-path",
    )
    quoted_redacted = _redact_secrets(
        "endpoint='https://gateway.example/secret-path'; retry",
        quoted_secrets,
    )
    assert "secret-path" not in quoted_redacted
    assert quoted_redacted == "endpoint='[REDACTED]'; retry"

    # Malformed JEV_API_URL redacts exact matches without corrupting distinct whole-URL fields
    # that embed the malformed string inside a query parameter.
    malformed_secrets = SecretsConfig(
        openrouter_api_key="sk-or-test-key",  # type: ignore[arg-type]
        jev_api_url="http://[bad-jev",
    )
    assert (
        _redact_secrets("https://jobs.example/post?ref=http://[bad-jev", malformed_secrets, whole_url=True)
        == "https://jobs.example/post?ref=http://[bad-jev"
    )
    assert _redact_secrets("http://[bad-jev", malformed_secrets, whole_url=True) == "[REDACTED]"

    # _sanitize_artifact compares job/alternate/selected URLs AND standalone digest
    # `🔗 <url>` lines as whole URLs so terminal `;` in distinct job links is preserved.
    from job_crawler.cli.app import _sanitize_artifact
    from job_crawler.models.job import SelectedJob

    art = DigestArtifact(
        generated_at="2026-12-08T12:00:00+00:00",
        message=(
            "💼 JOB RADAR\n"
            "🔗 https://gateway.example/api;\n"
            "🔗 https://gateway.example/api\n"
        ),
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
    safe_art = _sanitize_artifact(art, prefix_secrets)
    assert safe_art.selected_urls == ("https://gateway.example/api;",)
    assert safe_art.selected_jobs[0].url == "https://gateway.example/api;"
    assert safe_art.selected_jobs[0].alternate_urls == (
        "[REDACTED]",
        "https://gateway.example/api-careers/1",
    )
    assert "🔗 https://gateway.example/api;\n" in safe_art.message
    assert "🔗 [REDACTED]\n" in safe_art.message

    host_only_secrets = SecretsConfig(
        openrouter_api_key="sk-or-test-key",  # type: ignore[arg-type]
        jev_api_url="https://GATEWAY.example",
    )
    host_mixed = "Jev https://gateway.example failed; job https://gateway.example.jobs/posting/123 ok"
    redacted_host = _redact_secrets(host_mixed, host_only_secrets)
    assert "Jev [REDACTED] failed;" in redacted_host
    assert "https://gateway.example.jobs/posting/123" in redacted_host

    # 3. HTTPX INFO request logs never emit the path credential during Jev calls,
    # while unrelated INFO logs outside Jev remain visible.
    import logging

    captured_info: list[str] = []

    class _InfoHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_info.append(record.getMessage())

    root_logger = logging.getLogger()
    httpx_logger = logging.getLogger("httpx")
    prev_root_level = root_logger.level
    prev_httpx_level = httpx_logger.level
    info_handler = _InfoHandler()
    info_handler.setLevel(logging.INFO)
    root_logger.addHandler(info_handler)
    root_logger.setLevel(logging.INFO)
    httpx_logger.setLevel(logging.INFO)
    try:
        httpx_logger.info("outside-jev-info-visible")
        with OpenRouterJevClient(
            api_key="sk-or-test-key",
            api_url=custom_url,
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200, json={"answers": {"p": {"type": "noul", "noul": 0.9}}}
                )
            ),
        ) as client:
            client.decide(state="hi", questions={"p": {"type": "noul", "instructions": "q"}})
        httpx_logger.info("after-jev-info-visible")
    finally:
        root_logger.removeHandler(info_handler)
        root_logger.setLevel(prev_root_level)
        httpx_logger.setLevel(prev_httpx_level)

    assert "outside-jev-info-visible" in captured_info
    assert "after-jev-info-visible" in captured_info
    assert all(path_token not in msg for msg in captured_info)


def test_max_triage_zero_skips_jev_and_overrides_replace_zero_profile_cap(tmp_path: Path) -> None:
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    save_sources(
        SourcesConfig(
            bindeleddet=BindeleddetSourceConfig(enabled=True),
            finn=FinnSourceConfig(enabled=False),
        ),
        paths.sources_path,
    )

    bindeleddet_payload = [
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
        model = "typesafe/jev-1.14"
        endpoint = "https://openrouter.ai/api/alpha/decisions"

        def __init__(self) -> None:
            self.full_calls: list[str] = []

        def triage_metadata(self, lead, prof):
            raise AssertionError("Inline Bindeleddet leads skip Pass 1")

        def triage_full_text(self, lead, posting_text, prof):
            from job_crawler.models.llm import FullTextTriageResult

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

    class _CountingLLM:
        model = "fake"
        base_url = None

        def __init__(self) -> None:
            self.calls = 0

        def complete_json(self, system, user, response_model):
            from job_crawler.models.llm import PostingEvidence

            self.calls += 1
            return PostingEvidence(open=True, lane="ai_engineering", seniority="junior", why="Fit.")

    def _run_with(
        profile_cap: int,
        max_triage: int | None,
        *,
        use_jev: bool | None = None,
    ) -> tuple[_CountingTriage, _CountingLLM]:
        profile = legacy_default_profile().model_copy(
            update={
                "coverage": CoverageConfig(mode="warn"),
                "jev": JevConfig(
                    enabled=True,
                    broad_recall=True,
                    max_triage_leads=profile_cap,
                    concurrency=1,
                ),
            }
        )
        save_profile(profile, paths.profile_path)
        triage = _CountingTriage()
        llm = _CountingLLM()
        services = build_default_services(
            RuntimeFactories(
                llm_client_factory=lambda _s: llm,
                triage_client_factory=lambda _s, _p: triage,
                discovery_http_client_factory=lambda: httpx.Client(
                    transport=httpx.MockTransport(
                        lambda _r: httpx.Response(200, json=bindeleddet_payload)
                    )
                ),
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
        services.run_handler(
            ctx,
            RunOptions(dry_run=True, no_deliver=True, use_jev=use_jev, max_triage=max_triage),
        )
        return triage, llm

    # 1. Zero profile cap without override disables Jev cleanly without suppressing Stage A/B.
    triage_prof_zero, llm_prof_zero = _run_with(profile_cap=0, max_triage=None)
    assert triage_prof_zero.full_calls == []
    assert llm_prof_zero.calls == 4

    # 2. Positive override replaces a zero profile cap so `--jev --max-triage 2` works!
    triage_override, llm_override = _run_with(profile_cap=0, max_triage=2, use_jev=True)
    assert len(triage_override.full_calls) == 2
    assert llm_override.calls == 2

    # 3. Explicit max_triage=0 disables Jev without suppressing standard Stage A/B extraction.
    triage_zero, llm_zero = _run_with(profile_cap=10, max_triage=0)
    assert triage_zero.full_calls == []
    assert llm_zero.calls == 4


def test_run_service_warns_when_jev_requested_without_openrouter_key(tmp_path: Path) -> None:
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    save_profile(
        legacy_default_profile().model_copy(update={"coverage": CoverageConfig(mode="warn")}),
        paths.profile_path,
    )
    save_sources(
        SourcesConfig(
            bindeleddet=BindeleddetSourceConfig(enabled=False),
            finn=FinnSourceConfig(enabled=False),
        ),
        paths.sources_path,
    )

    class _NoOpLLM:
        model = "fake"
        base_url = None

        def complete_json(self, system, user, response_model):
            raise AssertionError("No leads to extract")

    services = build_default_services(
        RuntimeFactories(llm_client_factory=lambda _s: _NoOpLLM())
    )
    ctx = CLIContext(
        paths=paths,
        secrets=SecretsConfig(openai_api_key="sk-openai-only"),  # type: ignore[arg-type]
        plain=True,
        no_color=True,
        console=build_console(plain=True, no_color=True),
        err_console=build_console(plain=True, no_color=True, stderr=True),
        services=services,
    )
    assert services.run_handler is not None
    res = services.run_handler(
        ctx,
        RunOptions(dry_run=True, no_deliver=True, use_jev=True, broad_recall=True),
    )
    assert res.jev_warning is not None
    assert "OPENROUTER_API_KEY" in res.jev_warning


def test_tui_profile_form_persists_jev_toggles(tmp_path: Path) -> None:
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state", home=tmp_path)
    initial_prof = legacy_default_profile().model_copy(
        update={"jev": JevConfig(enabled=False, broad_recall=False, max_triage_leads=450)}
    )
    save_profile(initial_prof, paths.profile_path)
    save_sources(default_sources_config(), paths.sources_path)

    backend = TUIBackend(paths=paths)
    app = PashasJobAgentApp(backend=backend)

    async def _run() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.switch_view("profile")
            await pilot.pause()
            jev_sw = app.query_one("#prof-jev-enabled", Switch)
            broad_sw = app.query_one("#prof-jev-broad", Switch)
            assert jev_sw.value is False
            assert broad_sw.value is False
            jev_sw.value = True
            broad_sw.value = True
            app._save_profile_from_form()
            await pilot.pause()

    asyncio.run(_run())
    saved = load_profile(paths.profile_path)
    assert saved.jev.enabled is True
    assert saved.jev.broad_recall is True
    # Non-UI Jev config fields must be preserved when saving the profile form.
    assert saved.jev.max_triage_leads == 450


def test_eval_jev_script_evaluates_english_norwegian_tracks_and_missing(tmp_path: Path, monkeypatch, capsys) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_jev.py"
    spec = importlib.util.spec_from_file_location("eval_jev", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    call_idx = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "is_open": {"type": "noul", "noul": 0.98},
                        "phd_required": {"type": "refusal"},  # missing answer!
                        "track": {"type": "choice", "choice": "ai_engineering", "confidence": 0.9},
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "answers": {
                    "is_open": {"type": "noul", "noul": 0.98},
                    "phd_required": {"type": "noul", "noul": 0.90},  # < 0.95 non-en thresh -> False
                    "track": {"type": "choice", "choice": "data_science", "confidence": 0.8},  # wrong!
                }
            },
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
        transport=httpx.MockTransport(handler),
    ) as client:
        summary = mod.evaluate_dataset(records, client=client, profile=prof)

    assert summary["count"] == 2
    assert summary["threshold"] == 0.88
    assert summary["non_english_threshold"] == 0.95
    assert summary["fields"]["is_open"]["labeled"] == 2
    assert summary["fields"]["is_open"]["answered"] == 2
    assert summary["fields"]["is_open"]["missing"] == 0
    # Refusal on record 1 must show missing == 1 (coverage visible, never hidden).
    assert summary["fields"]["phd_required"]["labeled"] == 2
    assert summary["fields"]["phd_required"]["answered"] == 1
    assert summary["fields"]["phd_required"]["missing"] == 1
    assert summary["fields"]["phd_required"]["accuracy"] == 1.0
    # Track: 1 right, 1 wrong -> accuracy == 0.5.
    assert summary["fields"]["track"] == {
        "labeled": 2,
        "answered": 2,
        "missing": 0,
        "correct": 1,
        "accuracy": 0.5,
    }
    assert set(summary["languages"].keys()) == {"en", "non_en"}

    # CLI entry point catches Jev errors cleanly without leaking custom path credentials,
    # and rejects missing explicit --profile or out-of-range/NaN thresholds before any API call.
    dataset_file = tmp_path / "sample.jsonl"
    dataset_file.write_text('{"title": "Job", "posting_text": "Text"}\n', encoding="utf-8")

    # Missing explicit --profile fails with exit code 2 before any request.
    rc_missing_prof = mod.main(
        ["--dataset", str(dataset_file), "--profile", str(tmp_path / "does_not_exist.yaml")]
    )
    assert rc_missing_prof == 2

    # Invalid thresholds (NaN, out-of-range) fail with exit code 2 before any request.
    for bad_args in (
        ["--dataset", str(dataset_file), "--threshold", "nan"],
        ["--dataset", str(dataset_file), "--threshold", "0.2"],
        ["--dataset", str(dataset_file), "--non-english-threshold", "1.5"],
    ):
        assert mod.main(bad_args) == 2

    # evaluate_dataset also fails before calling the client on missing profile or invalid threshold.
    called_on_invalid = False

    def fail_transport(_req: httpx.Request) -> httpx.Response:
        nonlocal called_on_invalid
        called_on_invalid = True
        return httpx.Response(200, json={"answers": {}})

    with OpenRouterJevClient(
        api_key="sk-or-test",
        transport=httpx.MockTransport(fail_transport),
    ) as client:
        try:
            mod.evaluate_dataset(records, client=client, profile_path=tmp_path / "nope.yaml")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Expected FileNotFoundError for missing explicit profile_path")

        try:
            mod.evaluate_dataset(records, client=client, profile=prof, threshold=float("nan"))
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for NaN threshold")
    assert called_on_invalid is False

    # Direct evaluate_dataset() call with no profile args resolves the configured default profile.
    default_home = tmp_path / "default_eval_home"
    default_paths = resolve_paths(env={"JOB_CRAWLER_HOME": str(default_home)})
    save_profile(
        legacy_default_profile().model_copy(
            update={"jev": JevConfig(reject_threshold=0.91, non_english_reject_threshold=0.96)}
        ),
        default_paths.profile_path,
    )
    monkeypatch.setenv("JOB_CRAWLER_HOME", str(default_home))
    with OpenRouterJevClient(
        api_key="sk-or-test",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"answers": {"is_open": {"type": "noul", "noul": 0.99}}})
        ),
    ) as client:
        default_summary = mod.evaluate_dataset(records[:1], client=client)
    assert default_summary["threshold"] == 0.91
    assert default_summary["non_english_threshold"] == 0.96

    # Block any accidental real network call during CLI main() tests.
    real_send = httpx.Client.send

    def _forbid_real_network(self, request, *args, **kwargs):
        if isinstance(self._transport, httpx.MockTransport):
            return real_send(self, request, *args, **kwargs)
        raise AssertionError(f"Unexpected real network request to {request.url}")

    monkeypatch.setattr(httpx.Client, "send", _forbid_real_network)

    # Bad JSONL rows (malformed JSON or non-object JSON after a valid row) fail BEFORE any API call.
    bad_syntax_file = tmp_path / "bad_syntax.jsonl"
    bad_syntax_file.write_text('{"title": "Ok"}\n{not valid json\n', encoding="utf-8")
    assert mod.main(["--dataset", str(bad_syntax_file)]) == 2
    err_syntax = capsys.readouterr().err
    assert str(bad_syntax_file) in err_syntax and ":2" in err_syntax

    non_obj_file = tmp_path / "non_obj.jsonl"
    non_obj_file.write_text('{"title": "Ok"}\nnull\n', encoding="utf-8")
    assert mod.main(["--dataset", str(non_obj_file)]) == 2
    err_non_obj = capsys.readouterr().err
    assert str(non_obj_file) in err_non_obj and ":2" in err_non_obj

    # Inject fixed SecretsConfig (never reads host .env) and verify secret path never leaks.
    fixed_secrets = SecretsConfig(
        openrouter_api_key=None,
        jev_api_url="https://gw.example.com/secret-eval-path/decisions",
    )
    monkeypatch.setattr(mod, "load_secrets", lambda paths=None: fixed_secrets)
    rc = mod.main(["--dataset", str(dataset_file), "--model", "typesafe/jev-latest"])
    assert rc == 1
    err_out = capsys.readouterr().err
    assert "secret-eval-path" not in err_out
