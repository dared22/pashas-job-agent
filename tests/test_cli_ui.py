"""Unit tests for Module 5: PashasJobAgent CLI, theme, banner, components, and examples."""

from __future__ import annotations

import io
import os
import re
import shlex
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import pytest
import typer.rich_utils as rich_utils
from rich.text import Text
from typer.testing import CliRunner

from _helpers import write_json
from job_crawler import __version__
from job_crawler.cli import (
    AMBER_WARNING,
    BRAND_NAME,
    CORAL_ERROR,
    CYAN_ACCENT,
    MINT_SUCCESS,
    MUTED_GRAY,
    ORCHID_ACCENT,
    PINK_PRIMARY,
    QUESTIONARY_STYLE,
    RICH_THEME,
    BannerMetadata,
    CLIContext,
    CLIServices,
    DeliverOptions,
    DoctorCheck,
    InitOptions,
    InitResult,
    RunOptions,
    RunResult,
    ScheduleOptions,
    build_console,
    create_app,
    create_progress,
    render_banner,
    render_delivery_result,
    render_doctor_checks,
    render_job_cards,
    render_match_summary,
    render_message_panel,
    render_snippet,
    render_source_health,
    render_summary_panel,
    should_use_plain,
    status_spinner,
)
from job_crawler.config import (
    default_sources_config,
    legacy_default_profile,
    load_profile,
    load_secrets,
    load_sources,
    save_profile,
    save_sources,
)
from job_crawler.models import (
    DeliveryChunk,
    DeliveryRecord,
    DeliveryResult,
    DigestArtifact,
    SelectedJob,
    SourceAttempt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b")
runner = CliRunner()


def _assert_no_ansi(text: str) -> None:
    assert not ANSI_ESCAPE_RE.search(text), f"Unexpected ANSI escape found in: {text!r}"


def _setup_cfg_state(tmp_path: Path) -> tuple[Path, Path]:
    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    cfg_dir.mkdir()
    state_dir.mkdir()
    save_profile(legacy_default_profile(), cfg_dir / "profile.yaml")
    save_sources(default_sources_config(), cfg_dir / "sources.yaml")
    return cfg_dir, state_dir


def _sample_artifact() -> DigestArtifact:
    job = SelectedJob(
        title="ML Research Engineer Intern",
        company="Optiver",
        location="Amsterdam",
        country="NL",
        url="https://boards.greenhouse.io/optiverus/jobs/12345",
        lane="ai_research",
        seniority="internship",
        score=88,
        signals=("PyTorch", "time series", "ML∩quant"),
        why="Strong match for probabilistic forecasting and PyTorch systems.",
        deadline="2026-11-30",
        compensation="€5,500/mo",
        compensation_basis="employer_disclosed",
        source="greenhouse:optiverus",
    )
    return DigestArtifact(
        generated_at="2026-10-15T08:00:00Z",
        message=(
            "💼 PashasJobAgent Digest — 2026-10-15\n\n"
            "🔬 ML Research Engineer Intern — Optiver (Amsterdam, NL)\n"
            "Score: 88 | Deadline: 2026-11-30\n"
            "https://boards.greenhouse.io/optiverus/jobs/12345"
        ),
        selected_urls=(job.url,),
        selected_jobs=(job,),
        sources=(
            SourceAttempt(
                id="greenhouse:optiverus", country="NL", status="ok", fetched_count=14, new_count=2
            ),
            SourceAttempt(
                id="brave_search",
                country="EU",
                status="skipped",
                fetched_count=0,
                new_count=0,
                warning="BRAVE_API_KEY not configured",
            ),
        ),
        coverage_warnings=("NO had 0 verified postings (minimum 1).",),
        digest_hash="deadbeef01",
    )


def _sample_delivery_result(*, delivered: bool = True) -> DeliveryResult:
    err = None if delivered else "HTTP 429 rate limited"
    record = DeliveryRecord(
        delivery_id="del-2026-10-15-01",
        created_at="2026-10-15T08:01:00Z",
        channel="telegram",
        digest_hash="deadbeef01",
        selected_urls=("https://boards.greenhouse.io/optiverus/jobs/12345",),
        chunks=(
            DeliveryChunk(
                index=0,
                text="chunk 0",
                job_urls=("https://boards.greenhouse.io/optiverus/jobs/12345",),
                status="sent",
                attempts=1,
                telegram_message_id=101,
            ),
            DeliveryChunk(
                index=1,
                text="chunk 1",
                job_urls=(),
                status="sent" if delivered else "failed",
                attempts=1,
                telegram_message_id=102 if delivered else None,
                last_error=err,
            ),
        ),
        status="delivered" if delivered else "partially_sent",
    )
    return DeliveryResult(
        record=record,
        delivered=delivered,
        sent_chunks=2 if delivered else 1,
        failed_chunks=0 if delivered else 1,
        total_chunks=2,
        error=err,
    )


def _plist_entry(xml_text: str, key: str) -> tuple[list[ET.Element], ET.Element]:
    top = ET.fromstring(xml_text.strip()).find("dict")
    assert top is not None
    elems = list(top)
    return elems, elems[[e.text for e in elems].index(key) + 1]


def _plist_int_dict(elem: ET.Element) -> dict[str | None, int]:
    return {elem[i].text: int(elem[i + 1].text or "-1") for i in range(0, len(elem), 2)}


def _simulate_cron_unescape(cmd: str, *, apple_cron: bool) -> str:
    """Simulate crontab(5) command unescaping for Apple cron or Cronie."""
    out: list[str] = []
    i = 0
    while i < len(cmd):
        ch = cmd[i]
        if ch == "\\":
            if i + 1 < len(cmd) and (cmd[i + 1] == "%" or (apple_cron and cmd[i + 1] == "\\")):
                out.append(cmd[i + 1])
                i += 2
                continue
            out.append("\\")
        elif ch == "%":
            break
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def test_theme_palette_and_questionary_style() -> None:
    assert (BRAND_NAME, PINK_PRIMARY, CYAN_ACCENT, ORCHID_ACCENT) == (
        "PashasJobAgent",
        "#FF4FD8",
        "#38BDF8",
        "#C084FC",
    )
    assert (MINT_SUCCESS, AMBER_WARNING, CORAL_ERROR, MUTED_GRAY) == (
        "#4ADE80",
        "#FBBF24",
        "#FB7185",
        "bright_black",
    )
    for style_name in ("brand", "step", "track", "success", "warning", "error"):
        assert style_name in RICH_THEME.styles
    rules = dict(QUESTIONARY_STYLE.style_rules)
    for key in ("qmark", "pointer", "selected"):
        assert PINK_PRIMARY in rules[key]
    assert CYAN_ACCENT in rules["instruction"]


def test_should_use_plain_matrix() -> None:
    assert should_use_plain(plain_flag=True, is_tty=True, env={}) is True
    assert should_use_plain(no_color_flag=True, is_tty=True, env={}) is True
    assert should_use_plain(is_tty=True, env={"NO_COLOR": "1"}) is True
    assert should_use_plain(is_tty=True, env={"NO_COLOR": "anything"}) is True
    assert should_use_plain(is_tty=True, env={"TERM": "dumb"}) is True
    assert should_use_plain(is_tty=False, env={}) is True
    # Per no-color.org, empty NO_COLOR does not disable color on an interactive TTY.
    assert should_use_plain(is_tty=True, env={"NO_COLOR": ""}) is False
    assert should_use_plain(is_tty=True, env={}) is False


def test_banner_renders_in_rich_tty_and_skips_in_plain_no_color_and_non_tty() -> None:
    meta = BannerMetadata(
        version=__version__,
        config_path=Path("/tmp/jc-config"),
        llm_model="gpt-4.1-mini",
        delivery_mode="telegram",
    )
    rich_buf = io.StringIO()
    rich_console = build_console(is_tty=True, env={}, file=rich_buf, width=100)
    assert render_banner(rich_console, meta) is True
    rich_out = rich_buf.getvalue()
    # Hot pink #FF4FD8 in 24-bit ANSI truecolor RGB(255, 79, 216)
    for expected in (
        "PashasJobAgent",
        __version__,
        "/tmp/jc-config",
        "gpt-4.1-mini",
        "telegram",
        "255;79;216",
    ):
        assert expected in rich_out

    for kwargs in (
        {"plain": True, "is_tty": True, "env": {}},
        {"no_color": True, "is_tty": True, "env": {}},
        {"is_tty": True, "env": {"NO_COLOR": "1"}},
        {"is_tty": False, "env": {}},
    ):
        buf = io.StringIO()
        assert render_banner(build_console(file=buf, **kwargs), meta) is False
        assert buf.getvalue() == ""


def test_components_emit_zero_ansi_in_plain_mode_and_render_richly_in_tty() -> None:
    profile, artifact, delivery = (
        legacy_default_profile(),
        _sample_artifact(),
        _sample_delivery_result(delivered=True),
    )
    checks = [
        DoctorCheck("profile.yaml", "ok", "4 tracks configured"),
        DoctorCheck("BRAVE_API_KEY", "skip", "optional"),
        DoctorCheck("Ledger", "warn", "1 pending"),
        DoctorCheck("OPENAI_API_KEY", "error", "missing"),
    ]

    plain_buf = io.StringIO()
    plain_console = build_console(plain=True, is_tty=True, env={}, file=plain_buf)
    with status_spinner(plain_console, "Fetching Greenhouse boards"):
        pass
    with create_progress(plain_console) as progress:
        progress.advance(progress.add_task("Extracting evidence", total=2), 2)
    render_summary_panel(plain_console, "Summary", [("Tracks", "4"), ("Mode", "plain")])
    render_message_panel(plain_console, "Notice", "All good", level="success")
    render_doctor_checks(plain_console, checks)
    render_source_health(plain_console, artifact.sources)
    render_match_summary(plain_console, artifact, profile=profile)
    render_job_cards(
        plain_console, artifact.selected_jobs, profile=profile, plain_digest_text=artifact.message
    )
    render_delivery_result(plain_console, delivery)
    render_snippet(plain_console, "Cron", "0 8 * * * job-crawler run")

    plain_out = plain_buf.getvalue()
    _assert_no_ansi(plain_out)
    for expected in (
        "Fetching Greenhouse boards",
        "ML Research Engineer Intern",
        artifact.message,
        "del-2026-10-15-01",
        "0 8 * * * job-crawler run",
    ):
        assert expected in plain_out

    rich_buf = io.StringIO()
    rich_console = build_console(is_tty=True, env={}, file=rich_buf, width=110)
    render_summary_panel(rich_console, "Summary", [("Tracks", "4")])
    render_doctor_checks(rich_console, checks)
    render_source_health(rich_console, artifact.sources)
    render_match_summary(rich_console, artifact, profile=profile)
    render_job_cards(rich_console, artifact.selected_jobs, profile=profile)
    render_delivery_result(rich_console, delivery)
    render_snippet(rich_console, "Cron", "0 8 * * * job-crawler run", note="Paste into crontab")

    rich_out = rich_buf.getvalue()
    assert ANSI_ESCAPE_RE.search(rich_out) is not None
    for expected in ("255;79;216", "Optiver", "ML Research Engineer Intern", "Paste into crontab"):
        assert expected in rich_out


def test_cli_help_and_version() -> None:
    cli_app = create_app(env={})
    help_res = runner.invoke(cli_app, ["--help"])
    assert help_res.exit_code == 0
    for token in ("init", "run", "deliver", "doctor", "schedule", "PashasJobAgent"):
        assert token in help_res.output
    root_help = " ".join(help_res.output.split())
    assert "Override configuration directory (profile.yaml, sources.yaml)." in root_help
    assert "Print copy-pasteable cron or macOS launchd scheduling snippets." in root_help

    run_help = runner.invoke(cli_app, ["run", "--help"])
    assert run_help.exit_code == 0
    assert "Run discovery and ranking without persisting ledger updates or delivering." in " ".join(
        run_help.output.split()
    )

    ver_res = runner.invoke(cli_app, ["--version"])
    assert ver_res.exit_code == 0
    assert f"PashasJobAgent {__version__}" in ver_res.output


def test_cli_init_command_options_validation_and_injection(tmp_path: Path) -> None:
    cv_file = tmp_path / "resume.md"
    cv_file.write_text("# Candidate CV\nPyTorch and Time Series\n", encoding="utf-8")
    captured: list[tuple[CLIContext, InitOptions]] = []

    def fake_init(cli_ctx: CLIContext, options: InitOptions) -> InitResult:
        captured.append((cli_ctx, options))
        return InitResult(
            profile=legacy_default_profile(),
            sources=default_sources_config(),
            profile_path=cli_ctx.paths.profile_path,
            sources_path=cli_ctx.paths.sources_path,
            notes=("Edit profile.yaml anytime to refine tracks.",),
        )

    cli_app = create_app(CLIServices(init_handler=fake_init), env={}, home=tmp_path)
    blocked = runner.invoke(cli_app, ["init", "--cv", str(cv_file), "--non-interactive", "--yes"])
    assert blocked.exit_code == 2 and "accept-disclosure" in blocked.output and captured == []

    base_args = ["init", "--cv", str(cv_file), "--non-interactive", "--accept-disclosure"]
    assert (
        runner.invoke(cli_app, [*base_args, "--countries", "ZZ"]).exit_code == 2 and captured == []
    )
    assert runner.invoke(cli_app, [*base_args, "--delivery", "slack"]).exit_code == 2

    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    ok = runner.invoke(
        cli_app,
        [
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "--plain",
            *base_args,
            "--yes",
            "--countries",
            "no,gb",
            "--countries",
            "NL",
            "--seniority",
            "Internship,graduate",
            "--delivery",
            "telegram",
        ],
    )
    assert ok.exit_code == 0, ok.output
    _assert_no_ansi(ok.output)
    assert len(captured) == 1
    ctx_seen, opts_seen = captured[0]
    assert ctx_seen.paths.config_dir == cfg_dir and ctx_seen.paths.state_dir == state_dir
    assert opts_seen == InitOptions(
        cv_path=cv_file,
        non_interactive=True,
        yes=True,
        accept_disclosure=True,
        countries=("NO", "UK", "NL"),
        seniority=("internship", "graduate"),
        delivery="telegram",
    )
    assert "Onboarding Complete" in ok.output


def test_cli_run_command_flags_plain_and_failure_exit(tmp_path: Path) -> None:
    artifact, profile = _sample_artifact(), legacy_default_profile()
    seen_opts: list[RunOptions] = []

    def fake_run(_ctx: CLIContext, options: RunOptions) -> RunResult:
        seen_opts.append(options)
        return RunResult(
            artifact=artifact,
            profile=profile,
            delivery_result=_sample_delivery_result(delivered=not options.strict_coverage),
            dry_run=options.dry_run,
            delivered_via="terminal" if options.terminal else "telegram",
        )

    cli_app = create_app(CLIServices(run_handler=fake_run), env={}, home=tmp_path)
    res = runner.invoke(
        cli_app,
        ["run", "--dry-run", "--no-deliver", "--terminal", "--max-extractions", "15", "--plain"],
    )
    assert res.exit_code == 0, res.output
    _assert_no_ansi(res.output)
    assert seen_opts == [
        RunOptions(
            dry_run=True, no_deliver=True, terminal=True, strict_coverage=False, max_extractions=15
        )
    ]
    for expected in ("Dry Run", "greenhouse:optiverus", "Coverage Warning", artifact.message):
        assert expected in res.output

    fail_res = runner.invoke(cli_app, ["run", "--strict-coverage"])
    assert fail_res.exit_code == 1 and "partially_sent" in fail_res.output


def test_cli_deliver_command_modes_and_exit_codes(tmp_path: Path) -> None:
    seen: list[DeliverOptions] = []

    def fake_deliver(_ctx: CLIContext, options: DeliverOptions) -> DeliveryResult:
        seen.append(options)
        return _sample_delivery_result(delivered=options.retry)

    cli_app = create_app(CLIServices(deliver_handler=fake_deliver), env={}, home=tmp_path)
    assert runner.invoke(cli_app, ["deliver", "--retry", "--latest"]).exit_code == 2 and seen == []

    default_res = runner.invoke(cli_app, ["deliver"])
    assert default_res.exit_code == 0 and seen[-1] == DeliverOptions(retry=True, latest=False)

    latest_res = runner.invoke(cli_app, ["deliver", "--latest", "--plain"])
    assert latest_res.exit_code == 1 and seen[-1] == DeliverOptions(retry=False, latest=True)
    _assert_no_ansi(latest_res.output)


def test_cli_doctor_inspects_config_state_network_and_never_leaks_secrets(tmp_path: Path) -> None:
    cfg_dir, state_dir = _setup_cfg_state(tmp_path)
    write_json(
        state_dir / "jobs.json",
        {
            "version": 2,
            "jobs": {
                "https://example.com/1": {"url": "https://example.com/1", "status": "reported"}
            },
        },
    )
    write_json(
        state_dir / "deliveries.json",
        [
            {
                "delivery_id": "del-1",
                "created_at": "2026-10-15T08:00:00Z",
                "channel": "telegram",
                "digest_hash": "abc123",
                "status": "delivered",
            }
        ],
    )

    secret_values = {
        "OPENAI_API_KEY": "openai-super-secret-value-9911",
        "OPENAI_BASE_URL": "https://usersecret:passsecret@llm.example.com:8443/v1?api_key=leakme",
        "OPENAI_MODEL": "gpt-4.1-mini",
        "BRAVE_API_KEY": "brave-super-secret-value-8822",
        "TELEGRAM_BOT_TOKEN": "987654321:telegram-secret-token-7733",
        "TELEGRAM_CHAT_ID": "-1009988776655",
    }
    forbidden = (
        "openai-super-secret-value-9911",
        "usersecret",
        "passsecret",
        "leakme",
        "brave-super-secret-value-8822",
        "987654321:telegram-secret-token-7733",
        "-1009988776655",
    )
    network_calls: list[bool] = []

    def fake_network_checker(_ctx: CLIContext, loaded_profile, loaded_sources) -> list[DoctorCheck]:
        network_calls.append(True)
        assert loaded_profile is not None and loaded_sources is not None
        return [DoctorCheck("Network: Greenhouse API", "ok", "HTTP 200 (42ms)")]

    for is_tty_mode in (False, True):
        cli_app = create_app(
            CLIServices(doctor_network_checker=fake_network_checker),
            env=secret_values,
            home=tmp_path,
            is_tty=is_tty_mode,
        )
        res = runner.invoke(
            cli_app,
            [
                "--config-dir",
                str(cfg_dir),
                "--state-dir",
                str(state_dir),
                "doctor",
                "--check-network",
            ],
        )
        assert res.exit_code == 0, res.output
        cleaned = ANSI_ESCAPE_RE.sub("", res.output)
        collapsed = re.sub(r"[│\s]+", "", cleaned)
        for token in ("profile.yaml", "sources.yaml", "HTTP 200 (42ms)"):
            assert token in cleaned
        assert "Network:Greenhouse" in collapsed and "https://llm.example.com:8443" in collapsed
        for secret in forbidden:
            assert secret not in res.output and secret not in collapsed, f"Secret leaked: {secret}"
        if not is_tty_mode:
            _assert_no_ansi(res.output)
    assert len(network_calls) == 2

    bad = runner.invoke(
        create_app(env={}, home=tmp_path),
        [
            "--config-dir",
            str(tmp_path / "empty_cfg"),
            "--state-dir",
            str(tmp_path / "empty_state"),
            "doctor",
            "--plain",
        ],
    )
    assert bad.exit_code == 1
    _assert_no_ansi(bad.output)
    assert "[ERROR] profile.yaml" in bad.output and "[ERROR] OPENAI_API_KEY" in bad.output


def test_cli_schedule_cron_launchd_and_custom_hook(tmp_path: Path) -> None:
    cfg_dir, state_dir, log_file = (
        tmp_path / "cfg & team",
        tmp_path / "state",
        tmp_path / "logs" / "agent.log",
    )
    cli_app = create_app(env={}, home=tmp_path)
    base_flags = [
        "--config-dir",
        str(cfg_dir),
        "--state-dir",
        str(state_dir),
        "--plain",
        "schedule",
    ]

    cron_res = runner.invoke(
        cli_app,
        [*base_flags, "--format", "cron", "--cron", "30 7 * * 1-5", "--log-file", str(log_file)],
    )
    assert cron_res.exit_code == 0, cron_res.output
    _assert_no_ansi(cron_res.output)
    for token in ("30 7 * * 1-5", "--plain", str(log_file)):
        assert token in cron_res.output

    launchd_res = runner.invoke(
        cli_app,
        [*base_flags, "--format", "launchd", "--cron", "15 9 * * *", "--log-file", str(log_file)],
    )
    assert launchd_res.exit_code == 0, launchd_res.output
    _assert_no_ansi(launchd_res.output)
    root = ET.fromstring(launchd_res.output.strip())
    assert root.tag == "plist"
    strings = [e.text for e in root.iter("string")]
    for expected in (str(cfg_dir), str(state_dir), str(log_file)):
        assert expected in strings

    assert runner.invoke(cli_app, ["schedule", "--format", "systemd"]).exit_code == 2
    for bad_cron in ("not-valid", "*/0 * * * *", "60 8 * * *", "5-2 * * * *", "1,,2 * * * *"):
        assert runner.invoke(cli_app, ["schedule", "--cron", bad_cron]).exit_code == 2

    custom_seen: list[ScheduleOptions] = []

    def fake_schedule(_ctx: CLIContext, options: ScheduleOptions) -> str:
        custom_seen.append(options)
        return f"custom:{options.format}:{options.cron_expression}"

    custom_app = create_app(CLIServices(schedule_handler=fake_schedule), env={}, home=tmp_path)
    custom_res = runner.invoke(
        custom_app, ["schedule", "--format", "cron", "--cron", "0 6 * * *", "--plain"]
    )
    assert custom_res.exit_code == 0 and custom_res.output.strip() == "custom:cron:0 6 * * *"
    assert custom_seen == [
        ScheduleOptions(format="cron", cron_expression="0 6 * * *", log_file=None)
    ]


def test_schedule_banner_shows_profile_delivery_channel(tmp_path: Path) -> None:
    profile = legacy_default_profile()
    profile = profile.model_copy(
        update={"delivery": profile.delivery.model_copy(update={"default_channel": "telegram"})}
    )
    save_profile(profile, tmp_path / "profile.yaml")
    result = runner.invoke(
        create_app(env={}, home=tmp_path, is_tty=True),
        ["--config-dir", str(tmp_path), "schedule"],
        env={"COLUMNS": "160"},
        color=True,
    )

    assert result.exit_code == 0, result.output
    assert "delivery telegram" in Text.from_ansi(result.output).plain


def test_no_color_env_disables_ansi_even_on_tty(tmp_path: Path) -> None:
    res = runner.invoke(
        create_app(env={"NO_COLOR": "1"}, home=tmp_path, is_tty=True),
        ["schedule", "--format", "cron"],
    )
    assert res.exit_code == 0
    _assert_no_ansi(res.output)
    assert "◆ PashasJobAgent" not in res.output


def test_example_configs_validate_and_contain_no_real_secrets(tmp_path: Path) -> None:
    examples = REPO_ROOT / "docs" / "examples"
    profile_path, sources_path = examples / "profile.yaml", examples / "sources.yaml"
    profile = load_profile(profile_path)
    assert (
        profile.version == 1
        and len(profile.tracks) >= 3
        and "NO" in profile.geography.primary_countries
    )
    assert profile.coverage.mode == "warn" and profile.delivery.default_channel == "terminal"
    assert '"NO"' in profile_path.read_text(encoding="utf-8")

    sources = load_sources(sources_path)
    assert (
        sources.version == 1
        and sources.bindeleddet.enabled is True
        and sources.bindeleddet.country == "NO"
    )
    assert len(sources.greenhouse.boards) >= 1 and len(sources.lever.boards) >= 1
    assert sources.linkedin_staging.enabled is False
    assert '"NO"' in sources_path.read_text(encoding="utf-8")

    env_text = (examples / ".env.example").read_text(encoding="utf-8")
    for key in (
        "OPENAI_API_KEY=",
        "OPENAI_MODEL=",
        "# BRAVE_API_KEY=",
        "# TELEGRAM_BOT_TOKEN=",
        "# TELEGRAM_CHAT_ID=",
        "export JOB_CRAWLER_HOME=",
        "export NO_COLOR=1",
    ):
        assert key in env_text
    assert not re.search(r"sk-[A-Za-z0-9]{16,}", env_text)
    assert not re.search(r"\b\d{8,}:[A-Za-z0-9_-]{20,}\b", env_text)

    (tmp_path / ".env").write_text(env_text, encoding="utf-8")
    loaded = load_secrets(paths=None, cwd=tmp_path, env={}, home=tmp_path / "home")
    assert loaded.has_openai is False and loaded.has_brave is False and loaded.has_telegram is False
    assert loaded.openai_model == "gpt-4o-mini"


def test_package_import_does_not_shadow_cli_app_submodule() -> None:
    import job_crawler.cli  # noqa: F401
    import job_crawler.cli.app as cli_module

    for attr in ("configure_services", "create_app", "app"):
        assert hasattr(cli_module, attr)
    assert not hasattr(job_crawler.cli, "app") or job_crawler.cli.app is cli_module


def test_progress_handles_bracketed_markup_and_snippet_preserves_long_lines() -> None:
    rich_console = build_console(is_tty=True, env={}, file=io.StringIO(), width=80)
    with create_progress(rich_console) as progress:
        task_id = progress.add_task("Fetching [greenhouse] [/invalid] board", total=1)
        assert (
            progress.columns[1].render(progress.tasks[task_id]).plain
            == "Fetching [greenhouse] [/invalid] board"
        )
        progress.advance(task_id, 1)

    long_cron = (
        "0 8 * * * /Users/example/project/.venv/bin/job-crawler --plain "
        "--config-dir /Users/example/very/long/configuration/directory/path "
        "--state-dir /Users/example/very/long/state/directory/path run "
        ">> /Users/example/very/long/state/directory/path/job-crawler.log 2>&1"
    )
    long_path_line = "    <string>/Users/example/very/long/nested/workspace/config/directory/for/pashasjobagent</string>"
    for title, content, expected_line in (
        ("Schedule Snippet (cron)", long_cron, long_cron),
        ("Schedule Snippet (launchd)", f"<array>\n{long_path_line}\n</array>", long_path_line),
    ):
        buf = io.StringIO()
        render_snippet(build_console(is_tty=True, env={}, file=buf, width=80), title, content)
        assert expected_line in ANSI_ESCAPE_RE.sub("", buf.getvalue()).splitlines()


def test_service_exceptions_redact_configured_credentials(tmp_path: Path) -> None:
    cv_file = tmp_path / "cv.md"
    cv_file.write_text("# CV\n", encoding="utf-8")
    env_secrets = {
        "OPENAI_API_KEY": "sk-dummy-openai-secret-1111",
        "OPENAI_BASE_URL": "https://user-secret:pass-secret@llm.example.com/v1?token=query-secret",
        "BRAVE_API_KEY": "brv-dummy-brave-secret-2222",
        "TELEGRAM_BOT_TOKEN": "123456789:tg-dummy-token-3333",
        "TELEGRAM_CHAT_ID": "-10044445555",
    }
    leak_msg = (
        "Upstream error with openai=sk-dummy-openai-secret-1111 brave=brv-dummy-brave-secret-2222 "
        "tg=123456789:tg-dummy-token-3333 chat=-10044445555 "
        "url=https://user-secret:pass-secret@llm.example.com/v1?token=query-secret"
    )

    def boom(*_args):
        raise RuntimeError(leak_msg)

    cli_app = create_app(
        CLIServices(
            init_handler=boom, run_handler=boom, deliver_handler=boom, doctor_network_checker=boom
        ),
        env=env_secrets,
        home=tmp_path,
    )
    forbidden = (
        "sk-dummy-openai-secret-1111",
        "brv-dummy-brave-secret-2222",
        "123456789:tg-dummy-token-3333",
        "-10044445555",
        "user-secret",
        "pass-secret",
        "query-secret",
    )
    for argv in (
        ["init", "--cv", str(cv_file), "--non-interactive", "--accept-disclosure", "--plain"],
        ["run", "--plain"],
        ["deliver", "--retry", "--plain"],
        ["doctor", "--check-network", "--plain"],
    ):
        res = runner.invoke(cli_app, argv)
        assert res.exit_code == 1 and "[REDACTED]" in res.output
        for token in forbidden:
            assert token not in res.output, f"Credential leaked for {argv}: {token}"


def test_doctor_handles_malformed_base_url_and_corrupt_state_stores(tmp_path: Path) -> None:
    cfg_dir, state_dir = _setup_cfg_state(tmp_path)
    write_json(
        state_dir / "jobs.json", {"version": 2, "jobs": {"https://example.com/1": ["corrupt"]}}
    )
    write_json(state_dir / "deliveries.json", [{"delivery_id": "del-1", "status": ["unhashable"]}])

    cli_app = create_app(
        env={
            "OPENAI_API_KEY": "sk-dummy-valid-key",
            "OPENAI_BASE_URL": "https://user:supersecret@example.invalid:oops/v1",
        },
        home=tmp_path,
    )
    res = runner.invoke(
        cli_app, ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "doctor", "--plain"]
    )
    assert res.exit_code == 1
    _assert_no_ansi(res.output)
    for err in (
        "[ERROR] OPENAI_BASE_URL",
        "[ERROR] Ledger (jobs.json)",
        "[ERROR] Delivery store (deliveries.json)",
    ):
        assert err in res.output
    assert "supersecret" not in res.output and "sk-dummy-valid-key" not in res.output


def test_schedule_launchd_cadence_translation_and_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    fake_bin = tmp_path / "fake_venv" / "bin"
    fake_bin.mkdir(parents=True)
    fake_python, fake_cli = fake_bin / "python", fake_bin / "job-crawler"
    fake_python.write_text("", encoding="utf-8")
    fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr("job_crawler.delivery.schedule.sys.executable", str(fake_python))
    monkeypatch.setattr("job_crawler.delivery.schedule.sys.argv", ["pytest"])
    monkeypatch.setattr("job_crawler.delivery.schedule.shutil.which", lambda _name: None)

    cli_app = create_app(env={}, home=tmp_path)
    cron_res = runner.invoke(
        cli_app,
        [
            "--config-dir",
            "./rel_cfg",
            "--state-dir",
            "./rel_state",
            "--plain",
            "schedule",
            "--format",
            "cron",
            "--log-file",
            "./rel_logs/run.log",
        ],
    )
    assert cron_res.exit_code == 0, cron_res.output
    for expected in (
        fake_cli,
        tmp_path / "rel_cfg",
        tmp_path / "rel_state",
        tmp_path / "rel_logs" / "run.log",
    ):
        assert str(expected.resolve(strict=False)) in cron_res.output

    # Every-minute (* * * * *) aligns to clock minutes via empty StartCalendarInterval <dict/> and preserves WorkingDirectory.
    every_min = runner.invoke(
        cli_app, ["--plain", "schedule", "--format", "launchd", "--cron", "* * * * *"]
    )
    assert every_min.exit_code == 0, every_min.output
    elems, cal = _plist_entry(every_min.output, "StartCalendarInterval")
    assert cal.tag == "dict" and list(cal) == []
    assert "StartInterval" not in [e.text for e in elems]
    assert _plist_entry(every_min.output, "WorkingDirectory")[1].text == str(
        tmp_path.resolve(strict=False)
    )

    # Day + Weekday single values emit one calendar dict with both Day and Weekday (OR semantics).
    dom_and_dow = runner.invoke(
        cli_app, ["--plain", "schedule", "--format", "launchd", "--cron", "0 8 1 * 1"]
    )
    assert dom_and_dow.exit_code == 0, dom_and_dow.output
    dd_cal = _plist_entry(dom_and_dow.output, "StartCalendarInterval")[1]
    assert dd_cal.tag == "dict" and _plist_int_dict(dd_cal) == {
        "Day": 1,
        "Weekday": 1,
        "Hour": 8,
        "Minute": 0,
    }

    # Multi-value Day + Weekday emits union of Day-only and Weekday-only calendar dicts.
    multi_dd = runner.invoke(
        cli_app, ["--plain", "schedule", "--format", "launchd", "--cron", "0 8 1,15 * 1,5"]
    )
    assert multi_dd.exit_code == 0, multi_dd.output
    mdd_arr = _plist_entry(multi_dd.output, "StartCalendarInterval")[1]
    assert mdd_arr.tag == "array"
    assert [_plist_int_dict(d) for d in mdd_arr.findall("dict")] == [
        {"Day": 1, "Hour": 8, "Minute": 0},
        {"Day": 15, "Hour": 8, "Minute": 0},
        {"Weekday": 1, "Hour": 8, "Minute": 0},
        {"Weekday": 5, "Hour": 8, "Minute": 0},
    ]

    # Stepped (*/15 * * * *) translates to 4 dicts at Minute 0, 15, 30, 45; excessive (>60) fails loudly.
    stepped = runner.invoke(
        cli_app, ["--plain", "schedule", "--format", "launchd", "--cron", "*/15 * * * *"]
    )
    assert stepped.exit_code == 0, stepped.output
    stepped_arr = _plist_entry(stepped.output, "StartCalendarInterval")[1]
    assert stepped_arr.tag == "array"
    assert [int(d.findall("integer")[0].text or "-1") for d in stepped_arr.findall("dict")] == [
        0,
        15,
        30,
        45,
    ]
    assert (
        runner.invoke(
            cli_app, ["--plain", "schedule", "--format", "launchd", "--cron", "*/2 */2 * * *"]
        ).exit_code
        == 2
    )


def test_schedule_cron_escapes_percent_creates_log_dir_preserves_cwd_and_rejects_newlines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_dir = tmp_path / "team%hq"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)
    cli_app = create_app(env={}, home=tmp_path)

    fresh_state, custom_log = (
        tmp_path / "fresh%state",
        tmp_path / "missing%logs" / "nested" / "run%daily.log",
    )
    cron_res = runner.invoke(
        cli_app,
        [
            "--config-dir",
            str(work_dir / "cfg"),
            "--state-dir",
            str(fresh_state),
            "--plain",
            "schedule",
            "--format",
            "cron",
            "--log-file",
            str(custom_log),
        ],
    )
    assert cron_res.exit_code == 0, cron_res.output
    cron_lines = [
        line for line in cron_res.output.splitlines() if not line.startswith("#") and line.strip()
    ]
    assert len(cron_lines) == 1
    entry = cron_lines[0]
    assert re.search(r"(?<!\\)%", entry) is None and r"\%" in entry
    assert "cd " in entry and "mkdir -p " in entry and "missing''\\%''logs/nested" in entry

    tricky_log = tmp_path / "team--ops & logs" / "agent.log"
    launchd_res = runner.invoke(
        cli_app,
        [
            "--state-dir",
            str(fresh_state),
            "--plain",
            "schedule",
            "--format",
            "launchd",
            "--log-file",
            str(tricky_log),
        ],
    )
    assert launchd_res.exit_code == 0 and "StandardOutPath" in launchd_res.output
    comments = re.findall(r"<!--(.*?)-->", launchd_res.output, flags=re.DOTALL)
    assert len(comments) == 1 and "- -" not in comments[0] and "&amp;" not in comments[0]
    assert str(tricky_log.resolve(strict=False)) in [
        e.text for e in ET.fromstring(launchd_res.output.strip()).iter("string")
    ]

    assert (
        runner.invoke(
            cli_app,
            [
                "--state-dir",
                str(tmp_path / "bad\nstate"),
                "--plain",
                "schedule",
                "--format",
                "cron",
            ],
        ).exit_code
        == 2
    )


def test_schedule_cron_backslashes_tabs_and_launchd_stepped_wildcards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tricky_cwd = tmp_path / "dir\twith\\slash\\%and\\\\double"
    tricky_cwd.mkdir()
    tricky_log = tricky_cwd / "sub\tlog" / "run\\%\\\\daily.log"
    monkeypatch.chdir(tricky_cwd)
    cli_app = create_app(env={}, home=tmp_path)

    cron_res = runner.invoke(
        cli_app, ["--plain", "schedule", "--format", "cron", "--log-file", str(tricky_log)]
    )
    assert cron_res.exit_code == 0, cron_res.output
    cron_lines = [
        line for line in cron_res.output.splitlines() if not line.startswith("#") and line.strip()
    ]
    assert len(cron_lines) == 1
    cmd_part = cron_lines[0].split(None, 5)[5]
    expected_cwd, expected_log = (
        str(tricky_cwd.resolve(strict=False)),
        str(tricky_log.resolve(strict=False)),
    )
    assert "\t" in cmd_part

    for is_apple in (True, False):
        tokens = shlex.split(_simulate_cron_unescape(cmd_part, apple_cron=is_apple))
        assert tokens[0] == "cd" and tokens[1] == expected_cwd and tokens[-2] == expected_log

    rich_buf = io.StringIO()
    render_snippet(
        build_console(is_tty=True, env={}, file=rich_buf, width=80), "Cron", cron_lines[0]
    )
    assert "\t" in rich_buf.getvalue()

    launchd_res = runner.invoke(
        cli_app, ["--plain", "schedule", "--format", "launchd", "--log-file", str(tricky_log)]
    )
    assert launchd_res.exit_code == 0, launchd_res.output
    plist_strings = [e.text for e in ET.fromstring(launchd_res.output.strip()).iter("string")]
    assert expected_cwd in plist_strings and expected_log in plist_strings

    for intersection_expr in ("0 8 */2 * 1", "0 8 1 * */2", "0 8 */2 * */2"):
        bad = runner.invoke(
            cli_app, ["--plain", "schedule", "--format", "launchd", "--cron", intersection_expr]
        )
        assert bad.exit_code == 2 and "--format cron" in bad.output

    for valid_stepped in ("0 8 */2 * *", "0 8 * * */2"):
        ok = runner.invoke(
            cli_app, ["--plain", "schedule", "--format", "launchd", "--cron", valid_stepped]
        )
        assert ok.exit_code == 0, ok.output
        ET.fromstring(ok.output.strip())


def test_run_redacts_secrets_in_source_and_coverage_warnings(tmp_path: Path) -> None:
    env_secrets = {
        "OPENAI_API_KEY": "sk-run-secret-key-9999",
        "OPENAI_BASE_URL": "https://runuser:runpass@llm.example.com/v1?key=runquery",
        "BRAVE_API_KEY": "brv-run-secret-8888",
    }
    leaky_artifact = DigestArtifact(
        generated_at="2026-10-15T08:00:00Z",
        message="Digest with brv-run-secret-8888",
        sources=(
            SourceAttempt(
                id="brave_search",
                country="EU",
                status="error",
                fetched_count=0,
                new_count=0,
                warning="Auth failed for brv-run-secret-8888 at https://runuser:runpass@llm.example.com/v1?key=runquery",
            ),
        ),
        coverage_warnings=(
            "Coverage shortfall after error with sk-run-secret-key-9999 and brv-run-secret-8888",
        ),
    )

    for is_tty_mode in (False, True):
        cli_app = create_app(
            CLIServices(
                run_handler=lambda _ctx, _opts: RunResult(
                    artifact=leaky_artifact, delivered_via="terminal"
                )
            ),
            env=env_secrets,
            home=tmp_path,
            is_tty=is_tty_mode,
        )
        res = runner.invoke(cli_app, ["run", "--terminal"])
        assert res.exit_code == 0 and "[REDACTED]" in res.output
        for secret in (
            "sk-run-secret-key-9999",
            "brv-run-secret-8888",
            "runuser",
            "runpass",
            "runquery",
        ):
            assert secret not in res.output

    malformed_url = "https://baduser:badpass@bad host:oops/v1?api_key=malformed_query_secret"
    malformed_artifact = DigestArtifact(
        generated_at="2026-10-15T08:00:00Z",
        message=f"Plain digest mentioning {malformed_url}",
        sources=(
            SourceAttempt(
                id="openai_extract",
                country="EU",
                status="error",
                fetched_count=0,
                new_count=0,
                warning=f"Failed contacting {malformed_url}",
            ),
        ),
        coverage_warnings=(f"Coverage note with {malformed_url}",),
    )
    malformed_app = create_app(
        CLIServices(
            run_handler=lambda _ctx, _opts: RunResult(
                artifact=malformed_artifact, delivered_via="terminal"
            )
        ),
        env={"OPENAI_API_KEY": "sk-key", "OPENAI_BASE_URL": malformed_url},
        home=tmp_path,
    )
    malformed_res = runner.invoke(malformed_app, ["run", "--terminal", "--plain"])
    assert malformed_res.exit_code == 0 and malformed_res.output.count("[REDACTED]") >= 3
    for secret in ("malformed_query_secret", "baduser", "badpass", "api_key="):
        assert secret not in malformed_res.output


def test_doctor_validates_endpoint_hosts_ipv6_models_and_permission_errors(tmp_path: Path) -> None:
    cfg_dir, state_dir = _setup_cfg_state(tmp_path)
    doc_args = ["--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "doctor", "--plain"]

    for bad_url in (
        "https://bad host/v1",
        "https://user:secret@bad host/v1",
        "https://[::1]suffix:443/v1",
        "https://example.com:/v1",
        "https://[::1]:/v1",
        "https://[not-ipv6]:443/v1",
        "https://example.invalid:0/v1",
        "https://example.invalid:99999/v1",
        "ftp://example.com/v1",
    ):
        bad_res = runner.invoke(
            create_app(
                env={"OPENAI_API_KEY": "sk-test-key", "OPENAI_BASE_URL": bad_url}, home=tmp_path
            ),
            doc_args,
        )
        assert (
            bad_res.exit_code == 1
            and "[ERROR] OPENAI_BASE_URL" in bad_res.output
            and "secret" not in bad_res.output
        )

    ipv6_app = create_app(
        env={
            "OPENAI_API_KEY": "sk-test-key",
            "OPENAI_BASE_URL": "https://u:ipv6secret@[2001:db8::1]:8443/v1",
            "TELEGRAM_BOT_TOKEN": "123456:tg-token",
            "TELEGRAM_CHAT_ID": "9999",
        },
        home=tmp_path,
    )
    ipv6_res = runner.invoke(ipv6_app, doc_args)
    assert (
        ipv6_res.exit_code == 0
        and "https://[2001:db8::1]:8443" in ipv6_res.output
        and "ipv6secret" not in ipv6_res.output
    )

    write_json(
        state_dir / "jobs.json",
        {
            "version": 2,
            "jobs": {"https://example.com/1": {"url": "https://example.com/1", "status": None}},
        },
    )
    write_json(state_dir / "deliveries.json", [{"status": "delivered"}])
    model_res = runner.invoke(ipv6_app, doc_args)
    assert (
        model_res.exit_code == 1
        and "[ERROR] Ledger (jobs.json)" in model_res.output
        and "[ERROR] Delivery store (deliveries.json)" in model_res.output
    )

    write_json(
        state_dir / "deliveries.json",
        [
            {
                "delivery_id": "del-1",
                "created_at": "2026-10-15T08:00:00Z",
                "channel": "telegram",
                "digest_hash": "abc",
                "status": "delivered",
                "chunks": [{"index": -1, "text": "bad"}],
            }
        ],
    )
    chunk_res = runner.invoke(ipv6_app, doc_args)
    assert (
        chunk_res.exit_code == 1 and "[ERROR] Delivery store (deliveries.json)" in chunk_res.output
    )

    if hasattr(os, "geteuid") and os.geteuid() != 0:
        locked_cfg, locked_state = tmp_path / "locked_cfg", tmp_path / "locked_state"
        locked_cfg.mkdir()
        locked_state.mkdir()
        (locked_cfg / "profile.yaml").write_text("version: 1\n", encoding="utf-8")
        (locked_state / "jobs.json").write_text("{}", encoding="utf-8")
        os.chmod(locked_cfg, 0o000)
        os.chmod(locked_state, 0o000)
        try:
            perm_res = runner.invoke(
                ipv6_app,
                [
                    "--config-dir",
                    str(locked_cfg),
                    "--state-dir",
                    str(locked_state),
                    "doctor",
                    "--plain",
                ],
            )
            assert perm_res.exit_code == 1
            for err in (
                "[ERROR] profile.yaml",
                "[ERROR] sources.yaml",
                "[ERROR] Ledger (jobs.json)",
                "[ERROR] Delivery store (deliveries.json)",
            ):
                assert err in perm_res.output
        finally:
            os.chmod(locked_cfg, 0o700)
            os.chmod(locked_state, 0o700)

    real_lstat, real_stat = os.lstat, os.stat
    perm_targets, perm_env = (
        {state_dir / "jobs.json", state_dir / "deliveries.json"},
        cfg_dir / ".env",
    )

    def fake_lstat(p, *args, **kwargs):
        if Path(p) in perm_targets:
            raise PermissionError(13, "Permission denied", str(p))
        return real_lstat(p, *args, **kwargs)

    def fake_stat(p, *args, **kwargs):
        if Path(p) == perm_env:
            raise PermissionError(13, "Permission denied", str(p))
        return real_stat(p, *args, **kwargs)

    with (
        mock.patch("job_crawler.cli.app.os.lstat", side_effect=fake_lstat),
        mock.patch("job_crawler.cli.app.os.stat", side_effect=fake_stat),
    ):
        mock_perm_res = runner.invoke(ipv6_app, doc_args)
    assert mock_perm_res.exit_code == 1
    for msg in (
        "[ERROR] Ledger (jobs.json)",
        "[ERROR] Delivery store (deliveries.json)",
        "[WARN] .env files",
    ):
        assert msg in mock_perm_res.output

    dangling_state = tmp_path / "dangling_state"
    dangling_state.mkdir()
    (dangling_state / "jobs.json").symlink_to(dangling_state / "missing_target.json")
    dangling_res = runner.invoke(
        ipv6_app,
        ["--config-dir", str(cfg_dir), "--state-dir", str(dangling_state), "doctor", "--plain"],
    )
    assert dangling_res.exit_code == 1 and "[ERROR] Ledger (jobs.json)" in dangling_res.output


def test_typer_help_and_parse_errors_honor_plain_and_no_color_on_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rich_utils, "FORCE_TERMINAL", True)
    monkeypatch.setattr(rich_utils, "COLOR_SYSTEM", "truecolor")

    tty_app = create_app(env={"FORCE_COLOR": "1"}, home=tmp_path, is_tty=True)
    styled = runner.invoke(tty_app, ["--help"], color=True)
    assert styled.exit_code == 0 and ANSI_ESCAPE_RE.search(styled.output) is not None

    for argv in (
        ["--plain", "--help"],
        ["--no-color", "run", "--help"],
        ["run", "--plain", "--help"],
        ["--", "run", "--plain", "--help"],
        ["--", "run", "--no-color", "--bad"],
        ["--plain", "--unknown-flag"],
        ["--no-color", "run", "--unknown-flag"],
    ):
        _assert_no_ansi(runner.invoke(tty_app, argv, color=True).output)

    unknown_opt_res = runner.invoke(tty_app, ["--", "run", "--cron", "--plain"], color=True)
    assert unknown_opt_res.exit_code == 2
    _assert_no_ansi(unknown_opt_res.output)

    positional_res = runner.invoke(tty_app, ["run", "--", "--plain"], color=True)
    assert (
        positional_res.exit_code == 2 and ANSI_ESCAPE_RE.search(positional_res.output) is not None
    )

    no_color_app = create_app(env={"FORCE_COLOR": "1", "NO_COLOR": "1"}, home=tmp_path, is_tty=True)
    for argv in (["--help"], ["run", "--help"], ["--unknown-flag"], ["run", "--unknown-flag"]):
        _assert_no_ansi(runner.invoke(no_color_app, argv, color=True).output)
