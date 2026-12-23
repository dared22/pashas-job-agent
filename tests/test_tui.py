"""Headless Textual pilot tests for the PashasJobAgent TUI and CLI launcher."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest
from textual.widgets import Button, ContentSwitcher, DataTable, Input, ListView, Select, Static
from typer.testing import CliRunner

from _helpers import json_response, make_http_client
from job_crawler.cli.app import (
    CLIContext,
    CLIServices,
    DeliverOptions,
    RunOptions,
    RunResult,
    _redact_secrets,
    create_app,
)
from job_crawler.cli.components import DoctorCheck
from job_crawler.config.io import default_sources_config, legacy_default_profile
from job_crawler.config.io import load_profile, load_sources, save_profile, save_sources
from job_crawler.config.settings import resolve_paths
from job_crawler.config.settings import OPENROUTER_BASE_URL, load_secrets
from job_crawler.delivery.store import build_delivery_record
from job_crawler.delivery.store import DeliveryStore
from job_crawler.llm import OpenAICompatClient
from job_crawler.models import DeliveryResult
from job_crawler.models import DigestArtifact, SelectedJob
from job_crawler.models import SourceAttempt
from job_crawler.tui.app import PashasJobAgentApp, ViewId
from job_crawler.tui.backend import (
    TUIBackend,
    detect_pasted_api_key,
    inspect_path_input,
    normalize_dropped_path,
)
from job_crawler.tui.modals import CVFileBrowserModal, CVOnboardingModal, ModelPickerModal
from job_crawler.tui.theme import render_brand_logo

_SAMPLE_URL = "https://finn.no/job/ad/479708992"


def _file_mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def _rendered(widget: Static) -> str:
    return str(widget.render())


async def _click(pilot: Any, root: Any, btn_id: str, *, wait_workers: bool = False) -> None:
    root.query_one(btn_id, Button).press()
    if wait_workers:
        await pilot.app.workers.wait_for_complete()
    await pilot.pause()


async def _go(pilot: Any, view: ViewId) -> None:
    pilot.app.switch_view(view)
    await pilot.pause()


async def _press(pilot: Any, key: str) -> None:
    await pilot.press(key)
    await pilot.pause()


async def _home_cmd(pilot: Any, text: str) -> None:
    pilot.app.query_one("#home-search-input", Input).value = text
    await pilot.pause()
    await _press(pilot, "enter")


def _sample_run(dry_run: bool = False) -> RunResult:
    job = SelectedJob(
        title="Graduate Machine Learning Engineer",
        company="Fjord AI AS",
        location="Oslo, Norway",
        country="NO",
        url=_SAMPLE_URL,
        source="finn",
        lane="ai_engineering",
        seniority="graduate",
        score=88,
        signals=("PyTorch", "Python", "time series"),
        deadline="2026-11-20",
        why="Strong PyTorch and time-series forecasting fit in Oslo.",
    )
    art = DigestArtifact(
        generated_at="2026-10-15T10:00:00+00:00",
        message=f"💼 JOB RADAR · 15 OCT\n1 fresh match\n\n🔗 {_SAMPLE_URL}",
        selected_urls=(job.url,),
        selected_jobs=(job,),
        sources=(
            SourceAttempt(id="finn", country="NO", status="ok", fetched_count=12, new_count=1),
        ),
        warnings=(),
    )
    rec = build_delivery_record(
        art.message, delivery_id="deliv-001", channel="telegram", selected_urls=(job.url,)
    )
    return RunResult(
        artifact=art,
        dry_run=dry_run,
        delivery_result=None
        if dry_run
        else DeliveryResult(
            record=rec, delivered=True, sent_chunks=1, failed_chunks=0, total_chunks=1
        ),
    )


def _setup_workspace(tmp_path: Path) -> tuple[TUIBackend, list[RunOptions], list[DeliverOptions]]:
    paths = resolve_paths(
        config_dir=tmp_path / "config", state_dir=tmp_path / "state", home=tmp_path
    )
    save_profile(legacy_default_profile(), paths.profile_path)
    save_sources(default_sources_config(), paths.sources_path)
    paths.last_digest_path.parent.mkdir(parents=True, exist_ok=True)
    paths.last_digest_path.write_text(
        f"💼 JOB RADAR · 15 OCT\n🔗 {_SAMPLE_URL}\n", encoding="utf-8"
    )
    rec = build_delivery_record(
        f"💼 JOB RADAR · 15 OCT\n🔗 {_SAMPLE_URL}",
        delivery_id="deliv-existing",
        channel="telegram",
        selected_urls=(_SAMPLE_URL,),
    )
    DeliveryStore(paths.deliveries_path).upsert(rec)

    run_calls: list[RunOptions] = []
    deliv_calls: list[DeliverOptions] = []
    svcs = CLIServices(
        run_handler=lambda _c, o: (run_calls.append(o), _sample_run(dry_run=o.dry_run))[1],
        deliver_handler=lambda _c, o: (
            deliv_calls.append(o),
            DeliveryResult(
                record=rec, delivered=True, sent_chunks=1, failed_chunks=0, total_chunks=1
            ),
        )[1],
        doctor_network_checker=lambda _c, _p, _s: [
            DoctorCheck("Network: FINN.no", "ok", "Job search reachable (HTTP 200)"),
            DoctorCheck("Network: LLM", "ok", "Reachable (HTTP 200)"),
        ],
    )
    return (
        TUIBackend(
            paths=paths,
            services=svcs,
            env={"OPENAI_API_KEY": "sk-test-tui", "OPENAI_MODEL": "gpt-4o-mini"},
            home=tmp_path,
        ),
        run_calls,
        deliv_calls,
    )


def test_brand_logo_responsive_tiers() -> None:
    wide, medium, compact = (
        render_brand_logo(120).plain,
        render_brand_logo(65).plain,
        render_brand_logo(40).plain,
    )
    assert "█" in wide and len(wide.splitlines()) == 5
    assert "█" in medium and len(medium.splitlines()) > 5
    assert "PashasJobAgent" in compact


def test_tui_navigation_home_quick_bar_and_crawl_flow(tmp_path: Path) -> None:
    backend, run_calls, deliv_calls = _setup_workspace(tmp_path)

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(120, 38)) as pilot:
            sw = app.query_one("#main-switcher", ContentSwitcher)
            assert app.current_view == "home" and sw.current == "view-home"

            app.query_one("#home-search-input", Input).value = "finn"
            await pilot.pause()
            assert len(app.query_one("#home-results-list", ListView).children) >= 1
            await _press(pilot, "enter")
            assert app.current_view == "sources" and sw.current == "view-sources"

            app.query_one("#src-finn-queries", Input).value = "machine learning, pytorch"
            await _click(pilot, app, "#btn-sources-save")
            src = load_sources(backend.paths.sources_path)
            assert src.finn.enabled is True and src.finn.queries == ("machine learning", "pytorch")

            await _go(pilot, "discover")
            await _click(pilot, app, "#btn-run-dry", wait_workers=True)
            assert (
                len(run_calls) == 1
                and run_calls[0].dry_run is True
                and app.query_one("#discover-table", DataTable).row_count == 1
            )
            det = _rendered(app.query_one("#discover-detail", Static))
            assert "Graduate Machine Learning Engineer" in det and _SAMPLE_URL in det

            await _go(pilot, "home")
            await _home_cmd(pilot, "Fjord")
            assert app.current_view == "discover"

            await _go(pilot, "profile")
            app.query_one("#prof-primary-countries", Input).value = "NO, NL, CH"
            await _click(pilot, app, "#btn-profile-save")
            assert load_profile(backend.paths.profile_path).geography.primary_countries == (
                "NO",
                "NL",
                "CH",
            )

            await _go(pilot, "deliveries")
            assert app.query_one("#deliveries-table", DataTable).row_count == 1
            await _click(pilot, app, "#btn-deliv-retry", wait_workers=True)
            assert len(deliv_calls) == 1 and deliv_calls[0].retry is True
            assert "Delivered (1)" in _rendered(app.query_one("#status-pill-box", Static))

            await _go(pilot, "doctor")
            await _click(pilot, app, "#btn-doc-network", wait_workers=True)
            assert app.query_one("#doctor-table", DataTable).row_count >= 2

            app.query_one("#env-openai-model", Input).value = "gpt-4.1-mini"
            app.query_one("#env-tg-chat", Input).value = "123456789"
            await _click(pilot, app, "#btn-env-save")
            ef = backend.paths.config_env_path
            assert ef.exists() and _file_mode(ef) == 0o600
            txt = ef.read_text(encoding="utf-8")
            assert "OPENAI_MODEL=gpt-4.1-mini" in txt and "TELEGRAM_CHAT_ID=123456789" in txt

            await _go(pilot, "schedule")
            await _click(pilot, app, "#btn-sched-launchd")
            assert "com.pashasjobagent.job-crawler" in _rendered(
                app.query_one("#sched-output", Static)
            )

    asyncio.run(_run())


def test_bare_cli_launches_tui_in_tty_and_prints_help_in_plain_mode(tmp_path: Path) -> None:
    runner, launched = CliRunner(), []
    svcs = CLIServices(tui_handler=lambda ctx: launched.append(ctx.paths.config_dir))
    tty_app = create_app(services=svcs, env={}, home=tmp_path, is_tty=True)
    assert runner.invoke(tty_app, []).exit_code == 0 and len(launched) == 1
    assert runner.invoke(tty_app, ["tui"]).exit_code == 0 and len(launched) == 2
    plain_res = runner.invoke(create_app(services=svcs, env={}, home=tmp_path, is_tty=False), [])
    assert plain_res.exit_code == 0 and "Usage:" in plain_res.output and len(launched) == 2


def test_tui_modals_and_keyboard_navigation(tmp_path: Path) -> None:
    backend, _, _ = _setup_workspace(tmp_path)
    cv = tmp_path / "sample_cv.md"
    cv.write_text("# Pasha\nMSc AI & ML student. PyTorch, Python, time series.\n", encoding="utf-8")

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(120, 38)) as pilot:
            await _press(pilot, "tab")
            assert app.current_view == "discover"
            await _press(pilot, "3")
            assert app.current_view == "sources"

            before_gh = app.query_one("#src-gh-table", DataTable).row_count
            await _click(pilot, app, "#btn-gh-add")
            app.screen.query_one("#board-slug", Input).value = "deepmindtest"
            app.screen.query_one("#board-company", Input).value = "DeepMind Test"
            app.screen.query_one("#board-country", Input).value = "UK"
            await _click(pilot, app.screen, "#board-save")
            assert app.query_one("#src-gh-table", DataTable).row_count == before_gh + 1

            await _go(pilot, "profile")
            before_tr = app.query_one("#prof-tracks-table", DataTable).row_count
            await _click(pilot, app, "#btn-track-add")
            app.screen.query_one("#track-name", Input).value = "Robotics ML"
            app.screen.query_one("#track-title-kw", Input).value = "robotics engineer, autonomy"
            app.screen.query_one("#track-queries", Input).value = "robotics ml intern"
            await _click(pilot, app.screen, "#track-save")
            assert app.query_one("#prof-tracks-table", DataTable).row_count == before_tr + 1

            await _click(pilot, app, "#btn-cv-onboarding")
            app.screen.query_one("#cv-path", Input).value = str(cv)
            await _click(pilot, app.screen, "#cv-preview")
            assert "sample_cv.md" in _rendered(app.screen.query_one("#cv-disclosure-box", Static))
            assert app.screen.query_one("#cv-run", Button).disabled is False
            await _click(pilot, app.screen, "#cv-cancel")
            await _press(pilot, "escape")
            assert app.current_view == "home"

    asyncio.run(_run())


def test_tui_model_switcher_chinese_models_and_openrouter_key(tmp_path: Path) -> None:
    backend, _, _ = _setup_workspace(tmp_path)

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(120, 38)) as pilot:
            await _home_cmd(pilot, "deepseek")
            app.screen.query_one("#model-filter", Input).value = "china"
            await pilot.pause()
            assert app.screen.query_one("#model-picker-table", DataTable).row_count >= 10
            app.screen.query_one("#model-custom-id", Input).value = "deepseek/deepseek-v4.1-flash"
            app.screen.query_one("#model-openrouter-key", Input).value = "sk-or-v1-secret-test-123"
            await _click(pilot, app.screen, "#model-save")

            meta = _rendered(app.query_one("#home-meta-bar", Static))
            assert (
                "deepseek/deepseek-v4.1-flash" in meta
                and "OpenRouter" in meta
                and _file_mode(backend.paths.config_env_path) == 0o600
            )
            loaded = load_secrets(paths=backend.paths, env={}, home=tmp_path)
            assert (
                loaded.openai_model == "deepseek/deepseek-v4.1-flash"
                and loaded.uses_openrouter is True
            )
            assert (
                loaded.effective_llm_base_url() == OPENROUTER_BASE_URL
                and loaded.effective_llm_api_key() == "sk-or-v1-secret-test-123"
            )
            assert "sk-or-v1-secret-test-123" not in _redact_secrets(
                "leak sk-or-v1-secret-test-123 here", loaded
            )

            client = OpenAICompatClient.from_secrets(loaded)
            try:
                assert (
                    client.model == "deepseek/deepseek-v4.1-flash"
                    and "openrouter.ai" in client.base_url
                )
            finally:
                client.close()

            await _go(pilot, "doctor")
            oi = app.query_one("#env-openrouter-key", Input)
            assert oi.value == "" and "Configured" in oi.placeholder

            app.query_one("#doctor-table", DataTable).focus()
            await _press(pilot, "m")
            app.screen.query_one("#model-custom-id", Input).value = "qwen/qwen4-max"
            await _click(pilot, app.screen, "#model-save")
            assert (
                app.snapshot.secrets.openai_model == "qwen/qwen4-max"
                and app.snapshot.secrets.uses_openrouter is True
            )

            app.action_open_model_picker()
            await pilot.pause()
            app.screen.query_one("#model-custom-id", Input).value = "gpt-4.1-mini"
            app.screen.query_one("#model-provider", Select).value = "openai"
            await _click(pilot, app.screen, "#model-save")
            rel = load_secrets(paths=backend.paths, env={}, home=tmp_path)
            assert (
                rel.openai_model == "gpt-4.1-mini"
                and rel.openai_base_url is None
                and rel.uses_openrouter is False
            )

    asyncio.run(_run())


def test_fetch_openrouter_models_merges_live_catalog_and_excludes_batch_tee(tmp_path: Path) -> None:
    backend, _, _ = _setup_workspace(tmp_path)

    def handler(req: httpx.Request) -> httpx.Response:
        assert (req.method, str(req.url)) == ("GET", f"{OPENROUTER_BASE_URL}/models")
        return json_response(
            {
                "data": [
                    {"id": "qwen/qwen4-max", "name": "Qwen 4 Max", "context_length": 256000},
                    {
                        "id": "qwen/qwen4-next-custom",
                        "name": "Qwen 4 Next",
                        "context_length": 131072,
                    },
                    {"id": "deepseek/deepseek-v4.1-flash:batch", "name": "Ignore Batch"},
                    {"id": "qwen/qwen4-35b-a3b:tee", "name": "Ignore TEE"},
                ]
            }
        )

    with make_http_client(handler) as client:
        by_id = {m.model_id: m for m in backend.fetch_openrouter_models(client=client)}
    for k in ("deepseek/deepseek-v4.1-flash", "qwen/qwen4-max", "qwen/qwen4-next-custom"):
        assert k in by_id
    for k in ("deepseek/deepseek-v4.1-flash:batch", "qwen/qwen4-35b-a3b:tee"):
        assert k not in by_id
    assert (
        by_id["qwen/qwen4-next-custom"].origin == "China"
        and "131k ctx" in by_id["qwen/qwen4-next-custom"].notes
    )


def test_tui_worker_errors_stay_inline_without_crashing(tmp_path: Path) -> None:
    backend, _, _ = _setup_workspace(tmp_path)
    cv = tmp_path / "cv.md"
    cv.write_text("# Candidate\nPython PyTorch ML\n", encoding="utf-8")
    backend.services = CLIServices(
        init_handler=lambda _c, _o: (_ for _ in ()).throw(RuntimeError("model not found 404")),  # type: ignore[arg-type]
        run_handler=backend.services.run_handler,
        deliver_handler=backend.services.deliver_handler,
        doctor_network_checker=backend.services.doctor_network_checker,
    )

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(120, 38)) as pilot:
            app.action_open_cv_onboarding()
            await pilot.pause()
            app.screen.query_one("#cv-path", Input).value = str(cv)
            await _click(pilot, app.screen, "#cv-preview")
            await _click(pilot, app.screen, "#cv-run", wait_workers=True)
            assert "model not found 404" in _rendered(app.screen.query_one("#cv-status", Static))
            assert app.screen.query_one("#cv-run", Button).disabled is False

    asyncio.run(_run())


def test_tui_telegram_guided_setup_detect_and_test(tmp_path: Path) -> None:
    backend, _, _ = _setup_workspace(tmp_path)
    sent: list[dict[str, object]] = []
    tg_base = "https://api.telegram.org/bot123456:SECRET_TOK"

    def handler(req: httpx.Request) -> httpx.Response:
        key = (req.method, str(req.url))
        if key == ("GET", f"{tg_base}/getMe"):
            return json_response({"ok": True, "result": {"username": "pashas_job_bot"}})
        if key == ("GET", f"{tg_base}/getUpdates?limit=20"):
            return json_response(
                {
                    "ok": True,
                    "result": [
                        {
                            "update_id": 1,
                            "message": {
                                "chat": {"id": 987654321, "first_name": "Pasha"},
                                "text": "/start",
                            },
                        }
                    ],
                }
            )
        if key == ("POST", f"{tg_base}/sendMessage"):
            sent.append(json.loads(req.content.decode("utf-8")))
            return json_response({"ok": True, "result": {"message_id": 42}})
        raise AssertionError(f"Unexpected Telegram request: {req.method} {req.url}")

    with make_http_client(handler) as client:
        bot, cid, msg = backend.detect_telegram_chat("123456:SECRET_TOK", client=client)
        assert bot == "pashas_job_bot" and cid == "987654321" and "@pashas_job_bot" in msg
        assert "987654321" in backend.send_telegram_test_message(
            bot_token="123456:SECRET_TOK", chat_id=cid, client=client
        )
        assert sent[0]["chat_id"] == "987654321"

    def fail_handler(req: httpx.Request) -> httpx.Response:
        assert (req.method, str(req.url)) == (
            "GET",
            "https://api.telegram.org/bot999999:NEVER_LEAK_THIS/getMe",
        )
        return httpx.Response(401, json={"ok": False, "description": "Unauthorized"})

    with make_http_client(fail_handler) as client:
        with pytest.raises(RuntimeError) as exc:
            backend.detect_telegram_chat("999999:NEVER_LEAK_THIS", client=client)
        assert "NEVER_LEAK_THIS" not in str(exc.value)

    def ok_false_handler(req: httpx.Request) -> httpx.Response:
        assert (req.method, str(req.url)) == (
            "GET",
            "https://api.telegram.org/bot999999:NEVER_LEAK_THIS/getMe",
        )
        return json_response({"ok": False, "description": "Bad request for 999999:NEVER_LEAK_THIS"})

    with make_http_client(ok_false_handler) as client:
        with pytest.raises(RuntimeError) as exc:
            backend.detect_telegram_chat("999999:NEVER_LEAK_THIS", client=client)
        assert "[REDACTED]" in str(exc.value) and "NEVER_LEAK_THIS" not in str(exc.value)

    backend.detect_telegram_chat = lambda _tok=None, **_kw: (
        "pashas_job_bot",
        "987654321",
        "Connected to @pashas_job_bot — detected Chat ID 987654321 (Pasha).",
    )  # type: ignore[method-assign]
    backend.send_telegram_test_message = lambda **_kw: "Test message sent to Chat ID 987654321!"  # type: ignore[method-assign]

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(120, 38)) as pilot:
            await _home_cmd(pilot, "telegram")
            guide = _rendered(app.screen.query_one("#tg-guide", Static))
            for tok in ("@BotFather", "/newbot", "/start"):
                assert tok in guide
            app.screen.query_one("#tg-bot-token", Input).value = "123456:TEST_BOT_TOKEN"
            await _click(pilot, app.screen, "#tg-detect", wait_workers=True)
            assert app.screen.query_one("#tg-chat-id", Input).value == "987654321"
            await _click(pilot, app.screen, "#tg-save-test", wait_workers=True)
            loaded = load_secrets(paths=backend.paths, env={}, home=tmp_path)
            assert (
                loaded.get_telegram_bot_token() == "123456:TEST_BOT_TOKEN"
                and loaded.telegram_chat_id == "987654321"
            )
            assert (
                loaded.has_telegram is True and _file_mode(backend.paths.config_env_path) == 0o600
            )

    asyncio.run(_run())


def test_path_normalization_and_cv_inspection(tmp_path: Path) -> None:
    cv_dir = tmp_path / "My Resumes"
    cv_dir.mkdir()
    cv_file = cv_dir / "Pasha CV (2026).md"
    cv_file.write_text("# Pasha\nML Engineer\n", encoding="utf-8")
    docx_file = cv_dir / "old_resume.docx"
    docx_file.write_text("binary", encoding="utf-8")

    # Finder backslash escapes, quotes, file:// URIs
    escaped = str(cv_file).replace(" ", r"\ ").replace("(", r"\(").replace(")", r"\)")
    assert normalize_dropped_path(escaped) == str(cv_file)
    assert normalize_dropped_path(f"'{cv_file}'") == str(cv_file)
    assert normalize_dropped_path(f'"{cv_file}"') == str(cv_file)
    assert normalize_dropped_path(f"file://{cv_file}".replace(" ", "%20")) == str(cv_file)
    assert normalize_dropped_path(f"file://localhost{cv_file}".replace(" ", "%20")) == str(cv_file)

    # CV detection, unsupported file, directory, partial autocomplete, and non-path commands
    assert inspect_path_input(escaped, home=tmp_path) is not None
    assert inspect_path_input(escaped, home=tmp_path).kind == "cv_file"  # type: ignore[union-attr]
    assert inspect_path_input("~/My Resumes/Pasha CV (2026).md", home=tmp_path).kind == "cv_file"  # type: ignore[union-attr]
    assert inspect_path_input(str(docx_file), home=tmp_path).kind == "unsupported_file"  # type: ignore[union-attr]

    dir_res = inspect_path_input(str(cv_dir), home=tmp_path)
    assert dir_res is not None and dir_res.kind == "directory" and cv_file in dir_res.candidates
    assert docx_file not in dir_res.candidates

    partial_res = inspect_path_input(str(cv_dir / "Pash"), home=tmp_path)
    assert (
        partial_res is not None
        and partial_res.kind == "partial"
        and cv_file in partial_res.candidates
    )

    for cmd in ("finn", "profile", "deepseek", "run", "Fjord"):
        assert inspect_path_input(cmd, home=tmp_path) is None

    # OpenRouter API key detection masks secret
    key_info = detect_pasted_api_key("sk-or-v1-abcdef1234567890wxyz")
    assert (
        key_info is not None
        and key_info[0] == "openrouter"
        and "abcdef1234567890" not in key_info[1]
    )
    assert detect_pasted_api_key("hello world") is None


def test_home_main_box_accepts_cv_path_and_auto_previews(tmp_path: Path) -> None:
    backend, _, _ = _setup_workspace(tmp_path)
    cv_dir = tmp_path / "CV Folder"
    cv_dir.mkdir()
    cv = cv_dir / "My CV 2026.md"
    cv.write_text("# Pasha\nMSc AI & ML. PyTorch, Python, forecasting.\n", encoding="utf-8")

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(120, 38)) as pilot:
            # Drop Finder-escaped path with spaces into the main Home box
            escaped = str(cv).replace(" ", r"\ ")
            app.query_one("#home-search-input", Input).value = escaped
            await pilot.pause()
            assert app._home_suggestions and app._home_suggestions[0].kind == "cv_file"
            assert "My CV 2026.md" in app._home_suggestions[0].label
            # Press Enter -> opens CVOnboardingModal pre-filled & auto-previewed!
            await _press(pilot, "enter")
            assert isinstance(app.screen, CVOnboardingModal)
            assert app.screen.query_one("#cv-path", Input).value == str(cv)
            assert "My CV 2026.md" in _rendered(app.screen.query_one("#cv-disclosure-box", Static))
            assert app.screen.query_one("#cv-run", Button).disabled is False
            await _click(pilot, app.screen, "#cv-cancel")

            # Folder path drills into files and selects the CV
            app.query_one("#home-search-input", Input).value = str(cv_dir)
            await pilot.pause()
            assert app._home_suggestions and app._home_suggestions[0].kind == "cv_file"
            await _press(pilot, "enter")
            assert isinstance(app.screen, CVOnboardingModal)
            await _click(pilot, app.screen, "#cv-cancel")

            # Pasted OpenRouter API key offers masked shortcut into ModelPickerModal
            secret_key = "sk-or-v1-testsecret999988887777"
            app.query_one("#home-search-input", Input).value = secret_key
            await pilot.pause()
            assert app._home_suggestions and app._home_suggestions[0].kind == "api_key"
            assert secret_key not in app._home_suggestions[0].label
            await _press(pilot, "enter")
            assert isinstance(app.screen, ModelPickerModal)
            assert app.screen.query_one("#model-openrouter-key", Input).value == secret_key
            await _click(pilot, app.screen, "#model-cancel")

    asyncio.run(_run())


def test_guided_first_run_setup_checklist_file_browser_and_schedule_presets(tmp_path: Path) -> None:
    paths = resolve_paths(
        config_dir=tmp_path / "config", state_dir=tmp_path / "state", home=tmp_path
    )
    backend = TUIBackend(paths=paths, env={}, home=tmp_path)

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(120, 38)) as pilot:
            # Step 0/2: Setup card visible, Quick Actions hidden, Step 1 highlighted
            assert app.query_one("#home-setup-card").display is True
            assert app.query_one("#home-quick-actions").display is False
            assert app.query_one("#btn-step-model", Button).variant == "primary"
            assert "Setup 0/2" in _rendered(app.query_one("#status-pill-box", Static))

            # Browse CV button opens visual file browser
            await _click(pilot, app, "#btn-home-browse-cv")
            assert isinstance(app.screen, CVFileBrowserModal)
            await _click(pilot, app.screen, "#fb-cancel")

            # CV modal shows inline AI-key banner when no key is configured yet
            await _click(pilot, app, "#btn-step-cv")
            assert isinstance(app.screen, CVOnboardingModal)
            assert app.screen.query_one("#cv-key-banner").display is True
            await _click(pilot, app.screen, "#cv-cancel")

            # Complete Step 1 (AI key) -> Step 2 (Import CV) becomes primary
            await _click(pilot, app, "#btn-step-model")
            assert isinstance(app.screen, ModelPickerModal)
            app.screen.query_one("#model-custom-id", Input).value = "deepseek/deepseek-v4.1-flash"
            app.screen.query_one(
                "#model-openrouter-key", Input
            ).value = "sk-or-v1-setupkey1234567890"
            await _click(pilot, app.screen, "#model-save")
            assert app.query_one("#home-setup-card").display is True
            assert app.query_one("#btn-step-model", Button).has_class("-step-done")
            assert app.query_one("#btn-step-cv", Button).variant == "primary"
            assert "1 of 2" in _rendered(app.query_one("#home-setup-title", Static))
            assert "deepseek/deepseek-v4.1-flash" in _rendered(
                app.query_one("#status-pill-box", Static)
            )

            # Complete Step 2 (save profile) -> Setup card collapses into Ready Quick Actions
            save_profile(legacy_default_profile(), paths.profile_path)
            save_sources(default_sources_config(), paths.sources_path)
            app._refresh_all_views()
            await pilot.pause()
            assert app.query_one("#home-setup-card").display is False
            assert app.query_one("#home-quick-actions").display is True

            # Schedule quick preset buttons fill cron expression automatically
            await _go(pilot, "schedule")
            await _click(pilot, app, "#btn-sched-daily")
            assert app.query_one("#sched-cron-input", Input).value == "0 8 * * *"
            await _click(pilot, app, "#btn-sched-weekdays")
            assert app.query_one("#sched-cron-input", Input).value == "0 8 * * 1-5"

    asyncio.run(_run())
