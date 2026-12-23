"""Reusable Rich and plain-text terminal components & startup banner for PashasJobAgent."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from job_crawler import __version__
from job_crawler.cli.theme import (
    AMBER_WARNING,
    BRAND_NAME,
    CORAL_ERROR,
    CYAN_ACCENT,
    MINT_SUCCESS,
    MUTED_GRAY,
    ORCHID_ACCENT,
    PINK_PRIMARY,
    is_plain_console,
)
from job_crawler.config.settings import DEFAULT_OPENAI_MODEL
from job_crawler.models import (
    CandidateProfile,
    DeliveryResult,
    DigestArtifact,
    SelectedJob,
    SourceAttempt,
    SourceStatus,
    TrackConfig,
)

DoctorStatus = Literal["ok", "warn", "error", "skip"]
MessageLevel = Literal["info", "success", "warning", "error"]
DEFAULT_SUBTITLE = "Early-career job discovery & verified digest agent"


@dataclass(frozen=True)
class BannerMetadata:
    version: str = __version__
    config_path: str | Path = "~/.config/job-crawler"
    llm_model: str = DEFAULT_OPENAI_MODEL
    delivery_mode: str = "terminal"
    subtitle: str = DEFAULT_SUBTITLE


@dataclass(frozen=True)
class DoctorCheck:
    name: str
    status: DoctorStatus
    detail: str


_DOCTOR_BADGES: Mapping[DoctorStatus, tuple[str, str]] = {
    "ok": ("✓ OK", f"bold {MINT_SUCCESS}"),
    "warn": ("! WARN", f"bold {AMBER_WARNING}"),
    "error": ("✗ ERROR", f"bold {CORAL_ERROR}"),
    "skip": ("– SKIP", MUTED_GRAY),
}
_SOURCE_STYLES: Mapping[SourceStatus, str] = {
    "ok": f"bold {MINT_SUCCESS}",
    "nothing_new": CYAN_ACCENT,
    "blocked": f"bold {AMBER_WARNING}",
    "stale": f"bold {AMBER_WARNING}",
    "error": f"bold {CORAL_ERROR}",
    "skipped": MUTED_GRAY,
}
_LEVEL_STYLES: Mapping[MessageLevel, tuple[str, str]] = {
    "info": ("INFO", PINK_PRIMARY),
    "success": ("OK", MINT_SUCCESS),
    "warning": ("WARN", AMBER_WARNING),
    "error": ("ERROR", CORAL_ERROR),
}
_APP_STYLES: Mapping[str, str] = {
    "submitted": f"bold {MINT_SUCCESS}",
    "approved": f"bold {MINT_SUCCESS}",
    "offer": f"bold {MINT_SUCCESS}",
    "interviewing": f"bold {CYAN_ACCENT}",
    "packet_ready": CYAN_ACCENT,
    "needs_manual_submit": f"bold {AMBER_WARNING}",
    "rejected": CORAL_ERROR,
    "withdrawn": MUTED_GRAY,
    "queued": MUTED_GRAY,
}


def _plain(con: Console, plain: bool | None) -> bool:
    return is_plain_console(con) if plain is None else bool(plain)


def _out_plain(con: Console, text: str) -> None:
    con.print(text, markup=False, highlight=False, emoji=False)


def _table(
    title: str, cols: Sequence[tuple[str, dict[str, Any]]], rows: Sequence[Sequence[Text]] = ()
) -> Table:
    t = Table(
        title=Text(title, style=f"bold {PINK_PRIMARY}"),
        box=box.ROUNDED,
        border_style=PINK_PRIMARY,
        header_style=f"bold {CYAN_ACCENT}",
        expand=True,
    )
    for hdr, kw in cols:
        t.add_column(hdr, **kw)
    for r in rows:
        t.add_row(*r)
    return t


def _panel(body: Any, *, title: str | None = None, border: str = PINK_PRIMARY) -> Panel:
    return Panel(
        body,
        title=Text(title, style=f"bold {border}") if title is not None else None,
        title_align="left",
        box=box.ROUNDED,
        border_style=border,
        padding=(0, 1),
    )


def build_banner(metadata: BannerMetadata | None = None) -> Panel:
    m = metadata or BannerMetadata()
    try:
        home = str(Path.home())
    except RuntimeError:
        home = ""
    raw_p = str(m.config_path).strip()
    cfg_disp = (
        ("~" + raw_p[len(home) :])
        if (raw_p and home and (raw_p == home or raw_p.startswith(home + "/")))
        else (raw_p or "unconfigured")
    )
    hdr = Table.grid(expand=True, padding=(0, 1))
    hdr.add_column(width=4, no_wrap=True)
    hdr.add_column(ratio=1)
    hdr.add_column(justify="right", no_wrap=True)
    hdr.add_row(
        Text.assemble(
            ("▌", f"bold {PINK_PRIMARY}"),
            ("◆", f"bold {ORCHID_ACCENT}"),
            ("▌", f"bold {PINK_PRIMARY}"),
        ),
        Text.assemble((BRAND_NAME, f"bold {PINK_PRIMARY}"), ("\n", ""), (m.subtitle, MUTED_GRAY)),
        Text.assemble(("v", MUTED_GRAY), (m.version, f"bold {CYAN_ACCENT}")),
    )
    bar = Text()
    for i, (k, v) in enumerate(
        (
            ("config", cfg_disp),
            ("model", m.llm_model or DEFAULT_OPENAI_MODEL),
            ("delivery", m.delivery_mode or "terminal"),
        )
    ):
        if i:
            bar.append("  •  ", style=MUTED_GRAY)
        bar.append(f"{k} ", style=f"bold {CYAN_ACCENT}")
        bar.append(v, style="default")
    return Panel(
        Group(hdr, Rule(style=MUTED_GRAY), bar),
        box=box.ROUNDED,
        border_style=PINK_PRIMARY,
        padding=(0, 2),
        title=f"[bold {PINK_PRIMARY}]◆ {BRAND_NAME}[/bold {PINK_PRIMARY}]",
        title_align="left",
    )


def render_banner(
    con: Console, metadata: BannerMetadata | None = None, *, plain: bool | None = None
) -> bool:
    if _plain(con, plain):
        return False
    con.print(build_banner(metadata))
    return True


@contextmanager
def status_spinner(
    con: Console, message: str, *, plain: bool | None = None, quiet_plain: bool = False
) -> Iterator[None]:
    if _plain(con, plain):
        if not quiet_plain:
            _out_plain(con, f"... {message}")
        yield
        return
    with con.status(
        Text(message, style=f"bold {CYAN_ACCENT}"), spinner="dots", spinner_style=PINK_PRIMARY
    ):
        yield


def create_progress(con: Console, *, plain: bool | None = None) -> Progress:
    return Progress(
        SpinnerColumn(style=PINK_PRIMARY),
        TextColumn("{task.description}", style=f"bold {CYAN_ACCENT}", markup=False),
        BarColumn(
            bar_width=28,
            style=MUTED_GRAY,
            complete_style=PINK_PRIMARY,
            finished_style=MINT_SUCCESS,
            pulse_style=ORCHID_ACCENT,
        ),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=con,
        transient=True,
        disable=_plain(con, plain),
    )


def render_summary_panel(
    con: Console,
    title: str,
    items: Sequence[tuple[str, str]],
    *,
    plain: bool | None = None,
    border_style: str = PINK_PRIMARY,
) -> None:
    if _plain(con, plain):
        _out_plain(con, "\n".join([f"=== {title} ===", *(f"{k}: {v}" for k, v in items)]))
        return
    g = Table.grid(padding=(0, 2))
    g.add_column(style=f"bold {CYAN_ACCENT}", no_wrap=True)
    g.add_column()
    for k, v in items:
        g.add_row(Text(k, style=f"bold {CYAN_ACCENT}"), Text(v))
    con.print(_panel(g, title=title, border=border_style))


def render_message_panel(
    con: Console, title: str, body: str, *, level: MessageLevel = "info", plain: bool | None = None
) -> None:
    lbl, col = _LEVEL_STYLES[level]
    if _plain(con, plain):
        _out_plain(con, f"[{lbl}] {title}: {body}")
    else:
        con.print(_panel(Text(body), title=title, border=col))


def build_doctor_table(checks: Sequence[DoctorCheck]) -> Table:
    return _table(
        "Environment & Configuration Diagnostics",
        (
            ("Check", {"style": "bold", "ratio": 1}),
            ("Status", {"no_wrap": True}),
            ("Details", {"ratio": 2, "overflow": "fold"}),
        ),
        [(Text(c.name), Text(*_DOCTOR_BADGES[c.status]), Text(c.detail)) for c in checks],
    )


def render_doctor_checks(
    con: Console, checks: Sequence[DoctorCheck], *, plain: bool | None = None
) -> None:
    if _plain(con, plain):
        _out_plain(
            con,
            "\n".join(
                ["Diagnostics:", *(f"[{c.status.upper()}] {c.name}: {c.detail}" for c in checks)]
            ),
        )
    else:
        con.print(build_doctor_table(checks))


def build_source_health_table(attempts: Sequence[SourceAttempt]) -> Table:
    return _table(
        "Source Health",
        (
            ("Source", {"style": CYAN_ACCENT, "no_wrap": True}),
            ("Country", {"no_wrap": True}),
            ("Status", {"no_wrap": True}),
            ("Fetched", {"justify": "right", "no_wrap": True}),
            ("New", {"justify": "right", "no_wrap": True}),
            ("Notes", {"ratio": 1}),
        ),
        [
            (
                Text(a.id, style=CYAN_ACCENT),
                Text(a.country),
                Text(a.status, style=_SOURCE_STYLES[a.status]),
                Text(str(a.fetched_count)),
                Text(str(a.new_count)),
                Text(a.warning or "", style=AMBER_WARNING if a.warning else MUTED_GRAY),
            )
            for a in attempts
        ],
    )


def render_source_health(
    con: Console, attempts: Sequence[SourceAttempt], *, plain: bool | None = None
) -> None:
    use_plain = _plain(con, plain)
    if not attempts:
        if use_plain:
            _out_plain(con, "Source Health: no sources queried.")
        else:
            render_message_panel(
                con, "Source Health", "No sources were queried during this run.", plain=False
            )
    elif use_plain:
        _out_plain(
            con,
            "\n".join(
                [
                    "Source Health:",
                    *(
                        f"- {a.id} [{a.country}]: {a.status} (fetched={a.fetched_count}, new={a.new_count}){f' ({a.warning})' if a.warning else ''}"
                        for a in attempts
                    ),
                ]
            ),
        )
    else:
        con.print(build_source_health_table(attempts))


def _track_lbl(lane: str, tracks: Mapping[str, TrackConfig] | None) -> str:
    return f"{tracks[lane].icon} {tracks[lane].name}" if tracks and lane in tracks else lane


def build_match_summary_table(
    jobs: Sequence[SelectedJob], tracks: Mapping[str, TrackConfig] | None = None
) -> Table:
    return _table(
        f"Matched Roles ({len(jobs)})",
        (
            ("#", {"justify": "right", "style": MUTED_GRAY, "no_wrap": True}),
            ("Score", {"justify": "right", "style": f"bold {PINK_PRIMARY}", "no_wrap": True}),
            ("Track", {"style": f"bold {ORCHID_ACCENT}", "no_wrap": True}),
            ("Company", {"style": "bold"}),
            ("Role", {"ratio": 1}),
            ("Country", {"no_wrap": True}),
            ("Level", {"style": MUTED_GRAY, "no_wrap": True}),
        ),
        [
            (
                Text(str(i)),
                Text(str(j.score), style=f"bold {PINK_PRIMARY}"),
                Text(_track_lbl(j.lane, tracks), style=f"bold {ORCHID_ACCENT}"),
                Text(j.company or "Unknown"),
                Text(j.title),
                Text(j.country),
                Text(j.seniority),
            )
            for i, j in enumerate(jobs, start=1)
        ],
    )


def render_match_summary(
    con: Console,
    artifact: DigestArtifact,
    *,
    profile: CandidateProfile | None = None,
    plain: bool | None = None,
) -> None:
    use_plain, tracks = _plain(con, plain), (profile.track_map() if profile is not None else None)
    for w in artifact.coverage_warnings:
        render_message_panel(con, "Coverage Warning", w, level="warning", plain=use_plain)
    if not artifact.selected_jobs:
        if use_plain:
            _out_plain(con, f"Matched Roles: 0 (generated {artifact.generated_at})")
        else:
            render_message_panel(
                con,
                "Matched Roles",
                f"No new eligible roles selected (generated {artifact.generated_at}).",
                plain=False,
            )
    elif use_plain:
        _out_plain(
            con,
            "\n".join(
                [
                    f"Matched Roles ({len(artifact.selected_jobs)}) — generated {artifact.generated_at}:",
                    *(
                        f"{i}. [{j.score}] {j.company or 'Unknown'} — {j.title} ({_track_lbl(j.lane, tracks)} | {j.country} | {j.seniority})"
                        for i, j in enumerate(artifact.selected_jobs, start=1)
                    ),
                ]
            ),
        )
    else:
        con.print(build_match_summary_table(artifact.selected_jobs, tracks=tracks))


def build_job_card(
    job: SelectedJob, *, rank: int | None = None, track: TrackConfig | None = None
) -> Panel:
    meta = [
        (f"{track.icon} {track.name}" if track else job.lane, f"bold {ORCHID_ACCENT}"),
        (f"Score {job.score}", f"bold {PINK_PRIMARY}"),
        (job.seniority, "default"),
        (f"{job.location} ({job.country})" if job.location else job.country, "default"),
        *(
            [(f"Deadline: {job.deadline}", AMBER_WARNING)]
            if job.deadline
            else ([("Rolling applications", MINT_SUCCESS)] if job.rolling else [])
        ),
    ]
    meta_ln = Text()
    for i, (t, s) in enumerate(meta):
        if i:
            meta_ln.append("  •  ", style=MUTED_GRAY)
        meta_ln.append(t, style=s)
    comp = (
        f"{job.compensation}{f' ({job.compensation_basis})' if job.compensation_basis else ''}"
        if job.compensation
        else ""
    )
    parts = [
        Text.assemble(
            (f"#{rank}  " if rank is not None else "", MUTED_GRAY),
            (job.title, "bold"),
            *(("  @  ", MUTED_GRAY), (job.company, f"bold {CYAN_ACCENT}")) if job.company else (),
        ),
        meta_ln,
        *(
            Text.assemble((f"{k}: ", sty), (v, ""))
            for k, sty, v in (
                ("Why", f"bold {CYAN_ACCENT}", job.why),
                ("Signals", f"bold {ORCHID_ACCENT}", ", ".join(job.signals)),
            )
            if v
        ),
    ]
    if extra := [
        f"{k}: {v}"
        for k, v in (
            ("Comp", comp),
            ("Lang", job.language_requirement),
            ("Auth", job.work_authorization),
            ("Source", job.source),
        )
        if v
    ]:
        parts.append(Text("  |  ".join(extra), style=MUTED_GRAY))
    parts.append(
        Text.assemble(("Apply: ", f"bold {PINK_PRIMARY}"), (job.url, f"underline {CYAN_ACCENT}"))
    )
    return _panel(Group(*parts))


def render_job_cards(
    con: Console,
    jobs: Sequence[SelectedJob],
    *,
    profile: CandidateProfile | None = None,
    plain: bool | None = None,
    plain_digest_text: str | None = None,
) -> None:
    tracks = profile.track_map() if profile is not None else {}
    if _plain(con, plain):
        if plain_digest_text is not None:
            _out_plain(con, plain_digest_text)
        elif not jobs:
            _out_plain(con, "No matching roles to display.")
        else:
            cards = []
            for i, j in enumerate(jobs, start=1):
                loc, dl = (
                    (f"{j.location} ({j.country})" if j.location else j.country),
                    (j.deadline or ("Rolling" if j.rolling else None)),
                )
                comp = (
                    f"{j.compensation}{f' ({j.compensation_basis})' if j.compensation_basis else ''}"
                    if j.compensation
                    else None
                )
                cards.append(
                    "\n".join(
                        [
                            f"{i}. {j.title}{f' — {j.company}' if j.company else ''}",
                            f"   Track: {_track_lbl(j.lane, tracks)} | Score: {j.score} | Level: {j.seniority} | Location: {loc}",
                            *(
                                f"   {k}: {v}"
                                for k, v in (
                                    ("Why", j.why),
                                    ("Signals", ", ".join(j.signals)),
                                    ("Deadline", dl),
                                    ("Compensation", comp),
                                )
                                if v
                            ),
                            f"   URL: {j.url}",
                        ]
                    )
                )
            _out_plain(con, "\n\n".join(cards))
    elif not jobs:
        render_message_panel(con, "Job Digest", "No matching roles to display.", plain=False)
    else:
        for i, j in enumerate(jobs, start=1):
            con.print(build_job_card(j, rank=i, track=tracks.get(j.lane)))


def render_delivery_result(
    con: Console, result: DeliveryResult, *, plain: bool | None = None
) -> None:
    rec = result.record
    lvl, border = (
        ("success", MINT_SUCCESS)
        if result.delivered
        else (
            ("warning", AMBER_WARNING) if rec.status == "partially_sent" else ("error", CORAL_ERROR)
        )
    )
    items = [
        ("Delivery ID", rec.delivery_id),
        ("Channel", rec.channel),
        ("Status", rec.status),
        (
            "Chunks",
            f"{result.sent_chunks}/{result.total_chunks} sent ({result.failed_chunks} failed)",
        ),
    ]
    if result.error:
        items.append(("Error", result.error))
    use_plain = _plain(con, plain)
    render_summary_panel(
        con,
        f"Delivery ({lvl.upper()})" if use_plain else "Delivery Result",
        items,
        plain=use_plain,
        border_style=border,
    )


def render_applications_table(
    con: Console, records: Sequence[Any], *, title: str, plain: bool | None = None
) -> None:
    use_plain, pct = _plain(con, plain), (lambda v: f"{v:.1f}%" if v is not None else "n/a")
    if not records:
        render_message_panel(con, title, "No tracked applications found.", plain=use_plain)
    elif use_plain:
        _out_plain(
            con,
            "\n".join(
                [
                    f"=== {title} ===",
                    *(
                        f"{r.job_id} | {r.status} | {r.company or '-'} | {r.title} | score={r.match_score if r.match_score is not None else 'n/a'} | ats={f'{pct(r.ats_score_before)}->{pct(r.ats_score_after)}' if r.ats_score_after is not None else 'n/a'} | critic={f'{r.critic_score:.1f}/10' if r.critic_score is not None else 'n/a'}"
                        for r in records
                    ),
                ]
            ),
        )
    else:
        cols = (
            ("Job ID", {"style": "bold", "no_wrap": True}),
            ("Status", {"no_wrap": True}),
            ("Company", {"ratio": 1}),
            ("Title", {"ratio": 2}),
            ("Score", {"justify": "right", "no_wrap": True}),
            ("ATS", {"justify": "right", "no_wrap": True}),
            ("Critic", {"justify": "right", "no_wrap": True}),
        )
        con.print(
            _table(
                title,
                cols,
                [
                    (
                        Text(r.job_id),
                        Text(r.status, style=_APP_STYLES.get(r.status, "")),
                        Text(r.company or "-"),
                        Text(r.title),
                        Text(str(r.match_score) if r.match_score is not None else "-"),
                        Text(
                            f"{pct(r.ats_score_before)} -> {pct(r.ats_score_after)}"
                            if r.ats_score_after is not None
                            else "-"
                        ),
                        Text(f"{r.critic_score:.1f}/10" if r.critic_score is not None else "-"),
                    )
                    for r in records
                ],
            )
        )


def render_snippet(
    con: Console, title: str, content: str, *, note: str | None = None, plain: bool | None = None
) -> None:
    if not _plain(con, plain):
        con.print(Rule(Text(title, style=f"bold {PINK_PRIMARY}"), style=PINK_PRIMARY))
        if note:
            con.print(Text(note, style=MUTED_GRAY))
    con.file.write(content if content.endswith("\n") else f"{content}\n")
    con.file.flush()
    if not _plain(con, plain):
        con.print(Rule(style=MUTED_GRAY))


__all__ = [
    "BannerMetadata",
    "DEFAULT_SUBTITLE",
    "DoctorCheck",
    "DoctorStatus",
    "MessageLevel",
    "build_banner",
    "build_doctor_table",
    "build_job_card",
    "build_match_summary_table",
    "build_source_health_table",
    "create_progress",
    "render_applications_table",
    "render_banner",
    "render_delivery_result",
    "render_doctor_checks",
    "render_job_cards",
    "render_match_summary",
    "render_message_panel",
    "render_snippet",
    "render_source_health",
    "render_summary_panel",
    "status_spinner",
]
