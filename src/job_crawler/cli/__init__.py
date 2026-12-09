"""PashasJobAgent Typer CLI and bright-pink Rich terminal UI."""

from __future__ import annotations

from job_crawler.cli.app import (
    CLIContext, CLIServices, DeliverOptions, InitOptions, InitResult, RunOptions, RunResult,
    ScheduleFormat, ScheduleOptions, build_default_schedule_snippet, configure_services,
    create_app, get_default_services, main, run_builtin_doctor_checks,
)
from job_crawler.cli.banner import BannerMetadata, build_banner, render_banner
from job_crawler.cli.components import (
    DoctorCheck, DoctorStatus, MessageLevel, build_doctor_table, build_job_card,
    build_match_summary_table, build_source_health_table, create_progress, render_delivery_result,
    render_doctor_checks, render_job_cards, render_match_summary, render_message_panel,
    render_snippet, render_source_health, render_summary_panel, status_spinner,
)
from job_crawler.cli.theme import (
    AMBER_WARNING, BRAND_NAME, CORAL_ERROR, CYAN_ACCENT, MINT_SUCCESS, MUTED_GRAY, ORCHID_ACCENT,
    PALETTE, PINK_PRIMARY, QUESTIONARY_STYLE, RICH_THEME, build_console, is_plain_console,
    should_use_plain,
)

__all__ = [
    "AMBER_WARNING", "BRAND_NAME", "BannerMetadata", "CLIContext", "CLIServices", "CORAL_ERROR",
    "CYAN_ACCENT", "DeliverOptions", "DoctorCheck", "DoctorStatus", "InitOptions", "InitResult",
    "MINT_SUCCESS", "MUTED_GRAY", "MessageLevel", "ORCHID_ACCENT", "PALETTE", "PINK_PRIMARY",
    "QUESTIONARY_STYLE", "RICH_THEME", "RunOptions", "RunResult", "ScheduleFormat",
    "ScheduleOptions", "build_banner", "build_console", "build_default_schedule_snippet",
    "build_doctor_table", "build_job_card", "build_match_summary_table",
    "build_source_health_table", "configure_services", "create_app", "create_progress",
    "get_default_services", "is_plain_console", "main", "render_banner", "render_delivery_result",
    "render_doctor_checks", "render_job_cards", "render_match_summary", "render_message_panel",
    "render_snippet", "render_source_health", "render_summary_panel", "run_builtin_doctor_checks",
    "should_use_plain", "status_spinner",
]
