"""Reusable Rich and plain-text terminal components for PashasJobAgent."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn, TimeElapsedColumn
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from job_crawler.cli.theme import (
    AMBER_WARNING, CORAL_ERROR, CYAN_ACCENT, MINT_SUCCESS, MUTED_GRAY, ORCHID_ACCENT, PINK_PRIMARY, is_plain_console,
)
from job_crawler.models.delivery import DeliveryResult
from job_crawler.models.job import DigestArtifact, SelectedJob
from job_crawler.models.profile import CandidateProfile, TrackConfig
from job_crawler.models.source import SourceAttempt, SourceStatus

DoctorStatus = Literal["ok", "warn", "error", "skip"]
MessageLevel = Literal["info", "success", "warning", "error"]


@dataclass(frozen=True)
class DoctorCheck:
    """Single diagnostic check displayed by `job-crawler doctor`."""

    name: str
    status: DoctorStatus
    detail: str


_DOCTOR_BADGES: Mapping[DoctorStatus, tuple[str, str]] = {
    "ok": ("✓ OK", f"bold {MINT_SUCCESS}"),
    "warn": ("! WARN", f"bold {AMBER_WARNING}"),
    "error": ("✗ ERROR", f"bold {CORAL_ERROR}"),
    "skip": ("– SKIP", MUTED_GRAY),
}
_SOURCE_STATUS_STYLES: Mapping[SourceStatus, tuple[str, str]] = {
    "ok": ("ok", f"bold {MINT_SUCCESS}"),
    "nothing_new": ("nothing_new", CYAN_ACCENT),
    "blocked": ("blocked", f"bold {AMBER_WARNING}"),
    "stale": ("stale", f"bold {AMBER_WARNING}"),
    "error": ("error", f"bold {CORAL_ERROR}"),
    "skipped": ("skipped", MUTED_GRAY),
}
_LEVEL_STYLES: Mapping[MessageLevel, tuple[str, str]] = {
    "info": ("INFO", PINK_PRIMARY), "success": ("OK", MINT_SUCCESS),
    "warning": ("WARN", AMBER_WARNING), "error": ("ERROR", CORAL_ERROR),
}


def _resolve_plain(console: Console, plain: bool | None) -> bool:
    return is_plain_console(console) if plain is None else bool(plain)


def _print_plain(console: Console, text: str) -> None:
    console.print(text, markup=False, highlight=False, emoji=False)


def _styled_table(title: str) -> Table:
    return Table(
        title=Text(title, style=f"bold {PINK_PRIMARY}"), box=box.ROUNDED,
        border_style=PINK_PRIMARY, header_style=f"bold {CYAN_ACCENT}", expand=True,
    )


def _styled_panel(body: Any, *, title: str | None = None, border_style: str = PINK_PRIMARY) -> Panel:
    return Panel(
        body, title=Text(title, style=f"bold {border_style}") if title is not None else None,
        title_align="left", box=box.ROUNDED, border_style=border_style, padding=(0, 1),
    )


@contextmanager
def status_spinner(
    console: Console, message: str, *, plain: bool | None = None, quiet_plain: bool = False,
) -> Iterator[None]:
    """Show a hot-pink Rich spinner interactively, or a clean status line in plain mode."""
    if _resolve_plain(console, plain):
        if not quiet_plain:
            _print_plain(console, f"... {message}")
        yield
        return
    with console.status(Text(message, style=f"bold {CYAN_ACCENT}"), spinner="dots", spinner_style=PINK_PRIMARY):
        yield


def create_progress(console: Console, *, plain: bool | None = None) -> Progress:
    """Build a themed Rich Progress bar that disables live control codes in plain mode."""
    return Progress(
        SpinnerColumn(style=PINK_PRIMARY),
        TextColumn("{task.description}", style=f"bold {CYAN_ACCENT}", markup=False),
        BarColumn(
            bar_width=28, style=MUTED_GRAY, complete_style=PINK_PRIMARY,
            finished_style=MINT_SUCCESS, pulse_style=ORCHID_ACCENT,
        ),
        TaskProgressColumn(), TimeElapsedColumn(),
        console=console, transient=True, disable=_resolve_plain(console, plain),
    )


def render_summary_panel(
    console: Console, title: str, items: Sequence[tuple[str, str]],
    *, plain: bool | None = None, border_style: str = PINK_PRIMARY,
) -> None:
    """Render a key-value summary panel in rich mode or clean lines in plain mode."""
    if _resolve_plain(console, plain):
        _print_plain(console, "\n".join([f"=== {title} ===", *(f"{k}: {v}" for k, v in items)]))
        return
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style=f"bold {CYAN_ACCENT}", no_wrap=True)
    grid.add_column()
    for key, value in items:
        grid.add_row(Text(key, style=f"bold {CYAN_ACCENT}"), Text(value))
    console.print(_styled_panel(grid, title=title, border_style=border_style))


def render_message_panel(
    console: Console, title: str, body: str, *, level: MessageLevel = "info", plain: bool | None = None,
) -> None:
    """Render a status notice panel in rich mode or prefixed plain text in plain mode."""
    label, color = _LEVEL_STYLES[level]
    if _resolve_plain(console, plain):
        _print_plain(console, f"[{label}] {title}: {body}")
        return
    console.print(_styled_panel(Text(body), title=title, border_style=color))


def build_doctor_table(checks: Sequence[DoctorCheck]) -> Table:
    """Build an aligned Rich Table for `job-crawler doctor` diagnostics."""
    table = _styled_table("Environment & Configuration Diagnostics")
    table.add_column("Check", style="bold", ratio=1)
    table.add_column("Status", no_wrap=True)
    table.add_column("Details", ratio=2, overflow="fold")
    for check in checks:
        badge, style = _DOCTOR_BADGES[check.status]
        table.add_row(Text(check.name), Text(badge, style=style), Text(check.detail))
    return table


def render_doctor_checks(console: Console, checks: Sequence[DoctorCheck], *, plain: bool | None = None) -> None:
    """Render doctor checks as a styled table or clean plain-text lines."""
    if _resolve_plain(console, plain):
        _print_plain(console, "\n".join(["Diagnostics:", *(f"[{c.status.upper()}] {c.name}: {c.detail}" for c in checks)]))
        return
    console.print(build_doctor_table(checks))


def build_source_health_table(attempts: Sequence[SourceAttempt]) -> Table:
    """Build an aligned Rich Table summarizing discovery source attempts."""
    table = _styled_table("Source Health")
    table.add_column("Source", style=CYAN_ACCENT, no_wrap=True)
    table.add_column("Country", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Fetched", justify="right", no_wrap=True)
    table.add_column("New", justify="right", no_wrap=True)
    table.add_column("Notes", ratio=1)
    for a in attempts:
        label, style = _SOURCE_STATUS_STYLES[a.status]
        table.add_row(
            Text(a.id, style=CYAN_ACCENT), Text(a.country), Text(label, style=style),
            Text(str(a.fetched_count)), Text(str(a.new_count)),
            Text(a.warning or "", style=AMBER_WARNING if a.warning else MUTED_GRAY),
        )
    return table


def render_source_health(console: Console, attempts: Sequence[SourceAttempt], *, plain: bool | None = None) -> None:
    """Render discovery source health in rich or plain mode."""
    use_plain = _resolve_plain(console, plain)
    if not attempts:
        if use_plain:
            _print_plain(console, "Source Health: no sources queried.")
        else:
            render_message_panel(console, "Source Health", "No sources were queried during this run.", level="info", plain=False)
        return
    if use_plain:
        lines = ["Source Health:"] + [
            f"- {a.id} [{a.country}]: {a.status} (fetched={a.fetched_count}, new={a.new_count})"
            + (f" ({a.warning})" if a.warning else "")
            for a in attempts
        ]
        _print_plain(console, "\n".join(lines))
        return
    console.print(build_source_health_table(attempts))


def _resolve_track_label(lane: str, tracks: Mapping[str, TrackConfig] | None) -> str:
    return f"{tracks[lane].icon} {tracks[lane].name}" if tracks and lane in tracks else lane


def build_match_summary_table(jobs: Sequence[SelectedJob], tracks: Mapping[str, TrackConfig] | None = None) -> Table:
    """Build an aligned Rich Table summarizing ranked post-run matches."""
    table = _styled_table(f"Matched Roles ({len(jobs)})")
    table.add_column("#", justify="right", style=MUTED_GRAY, no_wrap=True)
    table.add_column("Score", justify="right", style=f"bold {PINK_PRIMARY}", no_wrap=True)
    table.add_column("Track", style=f"bold {ORCHID_ACCENT}", no_wrap=True)
    table.add_column("Company", style="bold")
    table.add_column("Role", ratio=1)
    table.add_column("Country", no_wrap=True)
    table.add_column("Level", style=MUTED_GRAY, no_wrap=True)
    for idx, job in enumerate(jobs, start=1):
        table.add_row(
            Text(str(idx)), Text(str(job.score), style=f"bold {PINK_PRIMARY}"),
            Text(_resolve_track_label(job.lane, tracks), style=f"bold {ORCHID_ACCENT}"),
            Text(job.company or "Unknown"), Text(job.title), Text(job.country), Text(job.seniority),
        )
    return table


def render_match_summary(
    console: Console, artifact: DigestArtifact,
    *, profile: CandidateProfile | None = None, plain: bool | None = None,
) -> None:
    """Render post-run match summary and any coverage warnings."""
    use_plain = _resolve_plain(console, plain)
    tracks = profile.track_map() if profile is not None else None
    for warning in artifact.coverage_warnings:
        render_message_panel(console, "Coverage Warning", warning, level="warning", plain=use_plain)
    if not artifact.selected_jobs:
        if use_plain:
            _print_plain(console, f"Matched Roles: 0 (generated {artifact.generated_at})")
        else:
            render_message_panel(console, "Matched Roles", f"No new eligible roles selected (generated {artifact.generated_at}).", level="info", plain=False)
        return
    if use_plain:
        lines = [f"Matched Roles ({len(artifact.selected_jobs)}) — generated {artifact.generated_at}:"] + [
            f"{i}. [{j.score}] {j.company or 'Unknown'} — {j.title} ({_resolve_track_label(j.lane, tracks)} | {j.country} | {j.seniority})"
            for i, j in enumerate(artifact.selected_jobs, start=1)
        ]
        _print_plain(console, "\n".join(lines))
        return
    console.print(build_match_summary_table(artifact.selected_jobs, tracks=tracks))


def build_job_card(job: SelectedJob, *, rank: int | None = None, track: TrackConfig | None = None) -> Panel:
    """Build a styled Rich terminal job card for interactive `--terminal` output."""
    track_label = f"{track.icon} {track.name}" if track is not None else job.lane
    title_line = Text.assemble(
        (f"#{rank}  " if rank is not None else "", MUTED_GRAY),
        (job.title, "bold"),
        *(("  @  ", MUTED_GRAY), (job.company, f"bold {CYAN_ACCENT}")) if job.company else (),
    )
    meta_parts: list[tuple[str, str]] = [
        (track_label, f"bold {ORCHID_ACCENT}"), (f"Score {job.score}", f"bold {PINK_PRIMARY}"),
        (job.seniority, "default"), (f"{job.location} ({job.country})" if job.location else job.country, "default"),
    ]
    if job.deadline:
        meta_parts.append((f"Deadline: {job.deadline}", AMBER_WARNING))
    elif job.rolling:
        meta_parts.append(("Rolling applications", MINT_SUCCESS))

    meta_line = Text()
    for idx, (txt, sty) in enumerate(meta_parts):
        if idx:
            meta_line.append("  •  ", style=MUTED_GRAY)
        meta_line.append(txt, style=sty)

    body_parts: list[Text] = [title_line, meta_line]
    if job.why:
        body_parts.append(Text.assemble(("Why: ", f"bold {CYAN_ACCENT}"), (job.why, "")))
    if job.signals:
        body_parts.append(Text.assemble(("Signals: ", f"bold {ORCHID_ACCENT}"), (", ".join(job.signals), "")))

    extra = [
        *(f"Comp: {job.compensation}{f' ({job.compensation_basis})' if job.compensation_basis else ''}" for _ in (1,) if job.compensation),
        *(f"Lang: {job.language_requirement}" for _ in (1,) if job.language_requirement),
        *(f"Auth: {job.work_authorization}" for _ in (1,) if job.work_authorization),
        *(f"Source: {job.source}" for _ in (1,) if job.source),
    ]
    if extra:
        body_parts.append(Text("  |  ".join(extra), style=MUTED_GRAY))
    body_parts.append(Text.assemble(("Apply: ", f"bold {PINK_PRIMARY}"), (job.url, f"underline {CYAN_ACCENT}")))
    return _styled_panel(Group(*body_parts))


def _format_plain_job_card(job: SelectedJob, *, rank: int, track: TrackConfig | None = None) -> str:
    track_label = f"{track.icon} {track.name}" if track is not None else job.lane
    company = f" — {job.company}" if job.company else ""
    loc = f"{job.location} ({job.country})" if job.location else job.country
    lines = [
        f"{rank}. {job.title}{company}",
        f"   Track: {track_label} | Score: {job.score} | Level: {job.seniority} | Location: {loc}",
    ]
    if job.why:
        lines.append(f"   Why: {job.why}")
    if job.signals:
        lines.append(f"   Signals: {', '.join(job.signals)}")
    if job.deadline:
        lines.append(f"   Deadline: {job.deadline}")
    elif job.rolling:
        lines.append("   Deadline: Rolling")
    if job.compensation:
        lines.append(f"   Compensation: {job.compensation}{f' ({job.compensation_basis})' if job.compensation_basis else ''}")
    lines.append(f"   URL: {job.url}")
    return "\n".join(lines)


def render_job_cards(
    console: Console, jobs: Sequence[SelectedJob],
    *, profile: CandidateProfile | None = None, plain: bool | None = None, plain_digest_text: str | None = None,
) -> None:
    """Render terminal job cards richly interactively, or strictly plain Unicode in plain mode."""
    tracks = profile.track_map() if profile is not None else {}
    if _resolve_plain(console, plain):
        if plain_digest_text is not None:
            _print_plain(console, plain_digest_text)
        elif not jobs:
            _print_plain(console, "No matching roles to display.")
        else:
            _print_plain(console, "\n\n".join(_format_plain_job_card(j, rank=i, track=tracks.get(j.lane)) for i, j in enumerate(jobs, start=1)))
        return
    if not jobs:
        render_message_panel(console, "Job Digest", "No matching roles to display.", level="info", plain=False)
        return
    for idx, job in enumerate(jobs, start=1):
        console.print(build_job_card(job, rank=idx, track=tracks.get(job.lane)))


def render_delivery_result(console: Console, result: DeliveryResult, *, plain: bool | None = None) -> None:
    """Render delivery outcome summary with chunk progress and failure details."""
    rec = result.record
    level, border = (
        ("success", MINT_SUCCESS) if result.delivered
        else (("warning", AMBER_WARNING) if rec.status == "partially_sent" else ("error", CORAL_ERROR))
    )
    items = [
        ("Delivery ID", rec.delivery_id), ("Channel", rec.channel), ("Status", rec.status),
        ("Chunks", f"{result.sent_chunks}/{result.total_chunks} sent ({result.failed_chunks} failed)"),
        *((("Error", result.error),) if result.error else ()),
    ]
    if _resolve_plain(console, plain):
        render_summary_panel(console, f"Delivery ({level.upper()})", items, plain=True)
    else:
        render_summary_panel(console, "Delivery Result", items, plain=False, border_style=border)


def _write_verbatim(console: Console, content: str) -> None:
    console.file.write(content if content.endswith("\n") else f"{content}\n")
    console.file.flush()


def render_snippet(
    console: Console, title: str, content: str, *, note: str | None = None, plain: bool | None = None,
) -> None:
    """Render a copy-pasteable schedule snippet cleanly in both rich and plain modes."""
    if _resolve_plain(console, plain):
        _write_verbatim(console, content)
        return
    console.print(Rule(Text(title, style=f"bold {PINK_PRIMARY}"), style=PINK_PRIMARY))
    if note:
        console.print(Text(note, style=MUTED_GRAY))
    _write_verbatim(console, content)
    console.print(Rule(style=MUTED_GRAY))


__all__ = [
    "DoctorCheck", "DoctorStatus", "MessageLevel", "build_doctor_table", "build_job_card",
    "build_match_summary_table", "build_source_health_table", "create_progress",
    "render_delivery_result", "render_doctor_checks", "render_job_cards", "render_match_summary",
    "render_message_panel", "render_snippet", "render_source_health", "render_summary_panel",
    "status_spinner",
]
