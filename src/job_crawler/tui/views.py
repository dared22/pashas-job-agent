"""Pure Rich-markup formatters, error helpers, and layout builders for PashasJobAgent TUI."""

from __future__ import annotations

import re
from typing import Any, Literal

from rich.markup import escape as _esc
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    Collapsible,
    DataTable,
    Input,
    ListView,
    RichLog,
    Select,
    Static,
    Switch,
)

from job_crawler.cli.app import _redact_secrets
from job_crawler.config import SecretsConfig
from job_crawler.delivery import redact_bot_paths
from job_crawler.documents.renderer import DocumentRenderError
from job_crawler.llm import LLMAuthenticationError
from job_crawler.models import APPLICATION_STATUSES, ApplicationRecord, DeliveryRecord
from job_crawler.tailor.pipeline import TailorVerificationError
from job_crawler.tui.backend import ApplyQueueItem, JobEntry, PacketView
from job_crawler.tui.modals import _field_row
from job_crawler.tui.theme import (
    AMBER_WARNING,
    CORAL_ERROR,
    CYAN_ACCENT,
    FG_DIM,
    FG_MUTED,
    FG_PRIMARY,
    FG_SECONDARY,
    MINT_SUCCESS,
    ORCHID_ACCENT,
    PINK_PRIMARY,
    render_brand_logo,
)

ViewId = Literal[
    "home", "discover", "sources", "profile", "deliveries", "doctor", "schedule", "apply", "tracker"
]
ApplyTabId = Literal["ats", "critic", "diff", "letter", "qa"]

VIEW_ORDER: tuple[ViewId, ...] = (
    "home",
    "discover",
    "sources",
    "profile",
    "deliveries",
    "doctor",
    "schedule",
    "apply",
    "tracker",
)
VIEW_LABELS: dict[ViewId, str] = {
    "home": "Home",
    "discover": "Jobs",
    "sources": "Boards",
    "profile": "Profile",
    "deliveries": "Alerts",
    "doctor": "Settings",
    "schedule": "Auto",
    "apply": "Apply",
    "tracker": "Track",
}
COMPACT_LABELS: dict[ViewId, str] = {
    "home": "Home",
    "discover": "Jobs",
    "sources": "Brd",
    "profile": "Prof",
    "deliveries": "Alrt",
    "doctor": "Cfg",
    "schedule": "Auto",
    "apply": "Aply",
    "tracker": "Trk",
}
APPLY_TABS: tuple[tuple[ApplyTabId, str, str], ...] = (
    ("ats", "ATS", "btn-tab-ats"),
    ("critic", "Critic", "btn-tab-critic"),
    ("diff", "CV Diff", "btn-tab-diff"),
    ("letter", "Cover Letter", "btn-tab-letter"),
    ("qa", "Q&A", "btn-tab-qa"),
)
STATUS_COLORS: dict[str, str] = {
    "cached": FG_MUTED,
    "queued": FG_SECONDARY,
    "packet_ready": CYAN_ACCENT,
    "approved": PINK_PRIMARY,
    "submitted": MINT_SUCCESS,
    "needs_manual_submit": AMBER_WARNING,
    "interviewing": ORCHID_ACCENT,
    "offer": MINT_SUCCESS,
    "rejected": CORAL_ERROR,
    "withdrawn": FG_DIM,
}
ENV_FIELDS: tuple[tuple[str, str, str, bool], ...] = (
    ("AI model", "env-openai-model", "gpt-4o-mini or deepseek/deepseek-v4.1-flash", False),
    ("Critic model", "env-critic-model", "Optional e.g. anthropic/claude-sonnet-5.5", False),
    ("Custom API URL", "env-openai-base", "Leave blank for OpenAI / auto OpenRouter", False),
    ("OpenAI key", "env-openai-key", "Leave blank to keep existing key", True),
    ("OpenRouter key", "env-openrouter-key", "sk-or-v1-... (DeepSeek, Qwen, Claude, GPT)", True),
    ("Telegram token", "env-tg-token", "From @BotFather (leave blank to keep)", True),
    ("Telegram chat ID", "env-tg-chat", "Numeric chat or channel ID", False),
    ("Brave key (opt.)", "env-brave-key", "Optional Brave Search API key", True),
)
PROF_SWITCHES: tuple[tuple[str, str, bool], ...] = (
    ("Allow PhD required", "prof-allow-phd", False),
    ("Allow clearance", "prof-allow-clearance", False),
    ("Exclude senior", "prof-exclude-senior", True),
    ("Jev triage (OR)", "prof-jev-enabled", False),
    ("Broad recall", "prof-jev-broad", False),
)
_SECRET_TOKEN_RE = re.compile(
    r"\b(?:sk-or-v1-|sk-[A-Za-z0-9_-]{8,}|BSA[A-Za-z0-9_-]{8,})[A-Za-z0-9_-]*"
)


def _kv(rows: tuple[tuple[str, str], ...]) -> list[str]:
    return [f"[{FG_MUTED}]{k:<11}[/] {v}" for k, v in rows]


def fmt_ats_pair(before: float | None, after: float | None) -> str:
    if before is not None and after is not None:
        return f"{before:.0f}->{after:.0f}%"
    return f"{after:.0f}%" if after is not None else "-"


def fmt_critic(score: float | None) -> str:
    return f"{score:.1f}/10" if score is not None else "-"


def format_packet_error(
    exc: BaseException | None, secrets: SecretsConfig | None = None
) -> tuple[str, str]:
    raw = (str(exc).strip() if exc is not None else "") or (
        type(exc).__name__ if exc is not None else "Unknown error"
    )
    safe = redact_bot_paths(_redact_secrets(raw, secrets) if secrets is not None else raw)
    safe = _SECRET_TOKEN_RE.sub("[REDACTED]", safe)
    low = safe.lower()
    hint = ""
    if isinstance(exc, LLMAuthenticationError) or any(k in low for k in ("401", "403", "api key")):
        hint = "Check your OpenRouter / OpenAI API key in Settings (press 6)."
    elif any(
        k in low
        for k in ("http 400", "model_not_found", "was not found", "rejected the request for model")
    ):
        hint = "Check your Generator Model and Critic Model IDs in Settings (press 6) for typos or unsupported models."
    elif "dossier" in low and "not found" in low:
        hint = "Run `job-crawler dossier init` to create your master dossier."
    elif isinstance(exc, TailorVerificationError) or "deterministic verification" in low:
        hint = "The fact-locked verifier rejected unverified claims or formatting. Retry or review the flagged bullet/metric in dossier.yaml."
    elif isinstance(exc, DocumentRenderError) or "typst" in low or "max_pages" in low:
        hint = "PDF rendering failed (often due to page-limit overflow). Try shortening verbose bullets in dossier.yaml."
    elif any(k in low for k in ("timeout", "timed out", "rate", "429")):
        hint = "The LLM provider timed out or rate-limited the request. Retry in a moment or switch to a faster model in Settings (press 6)."
    toast = f"Packet generation failed: {safe if len(safe) <= 160 else safe[:157] + '…'}"
    return toast, (f"{safe}\n\nNext step: {hint}" if hint else safe)


def format_job_detail(job: JobEntry | None, *, digest_mode: bool, last_digest: str) -> str:
    if digest_mode:
        return (
            f"[bold {PINK_PRIMARY}]Latest Rendered Digest[/]\n\n{last_digest.strip()}"
            if last_digest.strip()
            else f"[{FG_MUTED}]No saved digest yet. Run a crawl first.[/]"
        )
    if job is None:
        return f"[{FG_MUTED}]No jobs loaded yet.\n\nPress [bold {PINK_PRIMARY}]Run Crawl[/] or [bold {FG_PRIMARY}]Dry Run[/] to discover fresh roles.[/]"
    rows = _kv(
        (
            ("Score", f"[bold {PINK_PRIMARY}]{job.score}[/]" if job.score is not None else "-"),
            ("Status", f"[{MINT_SUCCESS}]{job.status}[/]"),
            ("Track", f"[{ORCHID_ACCENT}]{job.lane or '-'}[/]"),
            ("Seniority", f"[{FG_PRIMARY}]{job.seniority or '-'}[/]"),
            ("Source", f"[{CYAN_ACCENT}]{job.source or '-'}[/]"),
            ("Deadline", f"[{FG_PRIMARY}]{job.deadline or 'Rolling / unspecified'}[/]"),
            ("Signals", f"[{FG_SECONDARY}]{', '.join(job.signals) if job.signals else '-'}[/]"),
        )
    )
    return "\n".join(
        [
            f"[bold {FG_PRIMARY}]{job.title}[/]",
            f"[{FG_SECONDARY}]{job.company or 'Unknown company'}[/]  [{FG_DIM}]·[/]  [{CYAN_ACCENT}]{job.location or job.country or 'Unknown location'}[/]",
            "",
            *rows,
            "",
            f"[bold {PINK_PRIMARY}]Why it matched[/]",
            f"[{FG_SECONDARY}]{job.why or 'No rationale recorded.'}[/]",
            "",
            f"[bold {FG_PRIMARY}]Listing URL[/]",
            f"[underline {CYAN_ACCENT}]{job.url}[/]",
            "",
            f"[{FG_DIM}]Press 'o' or click Open URL to open in browser.[/]",
        ]
    )


def format_delivery_detail(rec: DeliveryRecord) -> str:
    st_col = (
        MINT_SUCCESS
        if rec.status == "delivered"
        else (CORAL_ERROR if rec.status == "failed" else AMBER_WARNING)
    )
    lines = [
        f"[bold {FG_PRIMARY}]Delivery {rec.delivery_id}[/]",
        "",
        *_kv(
            (
                ("Channel", f"[{CYAN_ACCENT}]{rec.channel}[/]"),
                ("Status", f"[bold {st_col}]{rec.status}[/]"),
                ("Created", f"[{FG_PRIMARY}]{rec.created_at.replace('T', ' ')[:19]}[/]"),
                ("Jobs", f"[{FG_PRIMARY}]{len(rec.selected_urls)}[/]"),
            )
        ),
        "",
        f"[bold {PINK_PRIMARY}]Chunks ({len(rec.chunks)})[/]",
        *(
            f"  [{FG_DIM}]#{c.index}[/]  [{MINT_SUCCESS if c.status == 'sent' else AMBER_WARNING}]{c.status}[/]  [{FG_MUTED}]{len(c.text)} chars[/]{f'  [{CORAL_ERROR}]{c.last_error}[/]' if c.last_error else ''}"
            for c in rec.chunks
        ),
    ]
    if rec.chunks:
        lines.extend(
            [
                "",
                f"[bold {CYAN_ACCENT}]Message Preview[/]",
                "\n---\n".join(c.text for c in rec.chunks),
            ]
        )
    return "\n".join(lines)


def format_apply_inspector(
    item: ApplyQueueItem | None, packet: PacketView | None, tab: ApplyTabId, last_err: str | None
) -> str:
    if item is None:
        return f"[{FG_MUTED}]No cached job postings or packets found yet.\n\nRun a discovery crawl first to populate cached postings in [bold {FG_PRIMARY}]state/postings/[/].[/]"
    hdr = f"[bold {FG_PRIMARY}]{_esc(item.title)}[/]\n[{FG_SECONDARY}]{_esc(item.company or 'Unknown company')}[/]  [{FG_DIM}]·[/]  [{CYAN_ACCENT}]{_esc(item.location or item.country)}[/]  [{FG_DIM}]·[/]  [{STATUS_COLORS.get(item.status, FG_MUTED)}]{_esc(item.status.replace('_', ' '))}[/]\n"
    err_banner = (
        f"\n[bold {CORAL_ERROR}]✗ Last packet generation failed[/]\n[{CORAL_ERROR}]{re.sub(r'(\\*)\[', r'\1\1\\[', last_err)}[/]\n"
        if last_err
        else ""
    )
    if packet is None or not packet.exists:
        return (
            hdr
            + err_banner
            + f"\n[{AMBER_WARNING}]No tailored packet generated yet for this posting.[/]\n\n[{FG_SECONDARY}]Press [bold {PINK_PRIMARY}]g[/] or click [bold {PINK_PRIMARY}]Generate (g)[/] to run the fact-locked Tailor + Critic pipeline.[/]"
            + (
                f"\n\n[{FG_DIM}]URL: {_esc(item.apply_url or item.url)}[/]"
                if (item.apply_url or item.url)
                else ""
            )
        )
    formatters = {
        "ats": _fmt_ats_tab,
        "critic": _fmt_critic_tab,
        "diff": _fmt_diff_tab,
        "letter": _fmt_letter_tab,
        "qa": _fmt_qa_tab,
    }
    return hdr + err_banner + "\n" + formatters[tab](packet)


def _fmt_ats_tab(pkt: PacketView) -> str:
    if not (rep := pkt.ats_report):
        return f"[{FG_MUTED}]No ATS report available in this packet.[/]"
    b, a = rep.get("ats_before") or {}, rep.get("ats_after") or {}
    parse, ver = rep.get("ats_parse") or {}, rep.get("verification") or {}
    pct2 = lambda x, y: (
        f"{x:.1f}% -> {y:.1f}%"
        if isinstance(x, (int, float)) and isinstance(y, (int, float))
        else "-"
    )
    lines = [
        f"[bold {PINK_PRIMARY}]ATS Keyword Coverage[/]",
        *_kv(
            (
                (
                    "Weighted",
                    f"[bold {MINT_SUCCESS}]{pct2(b.get('weighted_score'), a.get('weighted_score'))}[/]",
                ),
                (
                    "Must-have",
                    f"[{CYAN_ACCENT}]{pct2(b.get('must_have_coverage'), a.get('must_have_coverage'))}[/]",
                ),
                ("Best round", f"[{FG_PRIMARY}]#{rep.get('best_round', 1)}[/]"),
            )
        ),
    ]
    if matched := (a.get("covered_must_have") or a.get("matched_must_have") or []):
        lines.append(
            f"[{FG_MUTED}]Matched    [/] [{MINT_SUCCESS}]{_esc(', '.join(str(x) for x in matched))}[/]"
        )
    if missing := (a.get("missing_must_have") or []):
        lines.append(
            f"[{FG_MUTED}]Gaps       [/] [{AMBER_WARNING}]{_esc(', '.join(str(x) for x in missing))}[/]"
        )
    pf = lambda ok: f"[{MINT_SUCCESS}]PASS[/]" if ok else f"[{CORAL_ERROR}]FAIL[/]"
    lines.extend(
        [
            "",
            f"[bold {PINK_PRIMARY}]PDF Parseability & Fact Verification[/]",
            *_kv(
                (
                    ("ATS Parse", pf(bool(parse.get("passed")))),
                    ("Pages", f"[{FG_PRIMARY}]{parse.get('page_count', '-')}[/]"),
                    ("Verifier", pf(bool(ver.get("passed")))),
                )
            ),
        ]
    )
    lines.extend(f"  [{AMBER_WARNING}]• {_esc(str(i))}[/]" for i in (parse.get("issues") or ()))
    lines.extend(
        f"  [{CORAL_ERROR if str(i.get('severity')) == 'error' else AMBER_WARNING}]• \\[{_esc(str(i.get('category') or ''))}] {_esc(str(i.get('detail') or ''))}[/]"
        for i in (ver.get("issues") or ())
        if isinstance(i, dict)
    )
    if pkt.cv_pdf_path:
        lines.extend(["", f"[{FG_DIM}]CV PDF: {_esc(str(pkt.cv_pdf_path))}[/]"])
    return "\n".join(lines)


def _fmt_critic_tab(pkt: PacketView) -> str:
    if not (rep := pkt.critic_report):
        return f"[{FG_MUTED}]No Critic report available in this packet.[/]"
    if not isinstance(crit := rep.get("critique"), dict):
        return f"[{FG_MUTED}]Adversarial Critic was skipped or did not run for this packet.[/]"
    verdict = str(crit.get("verdict") or "revise")
    ov = (
        f"{crit['overall_score']:.1f}/10"
        if isinstance(crit.get("overall_score"), (int, float))
        else "-"
    )
    lines = [
        f"[bold {PINK_PRIMARY}]Adversarial Critic Verdict[/]",
        *_kv(
            (
                (
                    "Verdict",
                    f"[bold {MINT_SUCCESS if verdict == 'pass' else AMBER_WARNING}]{verdict.upper()}[/]  ([{FG_PRIMARY}]{ov}[/])",
                ),
                *(
                    (lbl, f"[{FG_PRIMARY}]{crit.get(k, '-')}/10[/]")
                    for lbl, k in (
                        ("Human", "human_authenticity"),
                        ("Voice", "voice_match"),
                        ("Keywords", "keyword_naturalness"),
                        ("Plausible", "claim_plausibility"),
                        ("Specific", "specificity"),
                    )
                ),
            )
        ),
    ]
    if summary := str(crit.get("summary") or "").strip():
        lines.extend(["", f"[bold {CYAN_ACCENT}]Summary[/]", f"[{FG_SECONDARY}]{_esc(summary)}[/]"])
    if spans := [sp for sp in (crit.get("flagged_spans") or ()) if isinstance(sp, dict)]:
        lines.extend(["", f"[bold {AMBER_WARNING}]Flagged Spans ({len(spans)})[/]"])
        lines.extend(
            f'  [{CORAL_ERROR}]• \\[{_esc(str(sp.get("document") or "cv"))}/{_esc(str(sp.get("tell_category") or "tell"))}][/] "{_esc(str(sp.get("quoted_text") or ""))}"\n    [{FG_MUTED}]Fix: {_esc(str(sp.get("fix_instruction") or ""))}[/]'
            for sp in spans
        )
    if rounds := [r for r in (rep.get("rounds") or ()) if isinstance(r, dict)]:
        lines.extend(["", f"[bold {PINK_PRIMARY}]GAN Rounds ({len(rounds)})[/]"])
        for r in rounds:
            rc = r.get("critique") if isinstance(r.get("critique"), dict) else None
            c_str = (
                f"{rc.get('overall_score', '-')}/10 ({rc.get('verdict', '-')})" if rc else "skipped"
            )
            kw = (
                f"{r['keyword_weighted_score']:.1f}%"
                if isinstance(r.get("keyword_weighted_score"), (int, float))
                else "-"
            )
            lines.append(
                f"  [{CYAN_ACCENT}]Round #{r.get('round_number', '?')}[/]  ATS={kw}  Critic={_esc(c_str)}"
            )
    return "\n".join(lines)


def _fmt_diff_tab(pkt: PacketView) -> str:
    if not pkt.cv_diff.strip():
        return f"[{FG_MUTED}]No CV diff recorded for this packet.[/]"
    lines = [f"[bold {PINK_PRIMARY}]Tailored CV Diff vs Master Dossier[/]", ""]
    for raw in pkt.cv_diff.splitlines():
        sty = (
            f"bold {PINK_PRIMARY}"
            if raw.startswith(("+++", "---"))
            else (
                CYAN_ACCENT
                if raw.startswith("@@")
                else (
                    MINT_SUCCESS
                    if raw.startswith("+")
                    else (CORAL_ERROR if raw.startswith("-") else FG_SECONDARY)
                )
            )
        )
        lines.append(f"[{sty}]{_esc(raw)}[/]")
    return "\n".join(lines)


def _fmt_letter_tab(pkt: PacketView) -> str:
    lines = [f"[bold {PINK_PRIMARY}]Cover Letter[/]", ""]
    if pkt.cover_letter_text:
        lines.append(f"[{FG_SECONDARY}]{_esc(pkt.cover_letter_text)}[/]")
    elif pkt.cover_letter_pdf_path is not None:
        lines.append(
            f"[{AMBER_WARNING}]Cover letter PDF exists, but plain text preview could not be extracted.[/]"
        )
    else:
        lines.append(f"[{FG_MUTED}]No cover letter found in this packet.[/]")
    if pkt.cover_letter_pdf_path is not None:
        lines.extend(["", f"[{FG_DIM}]PDF: {_esc(str(pkt.cover_letter_pdf_path))}[/]"])
    return "\n".join(lines)


def _fmt_qa_tab(pkt: PacketView) -> str:
    if not pkt.qa_answers:
        return f"[{FG_MUTED}]No screening Q&A answers in this packet.[/]"
    lines = [f"[bold {PINK_PRIMARY}]Screening Q&A ({len(pkt.qa_answers)})[/]", ""]
    for i, qa in enumerate(pkt.qa_answers, start=1):
        src = str(qa.get("source") or "generated")
        needs = bool(qa.get("needs_user_input")) or src == "needs_user_input"
        col = AMBER_WARNING if needs else (MINT_SUCCESS if src == "qa_bank" else CYAN_ACCENT)
        lines.append(
            f"[bold {FG_PRIMARY}]{i}. {_esc(str(qa.get('question') or ''))}[/]  [{col}]\\[{_esc(src)}][/]"
        )
        lines.append(
            f"   [{AMBER_WARNING if needs else FG_SECONDARY}]{_esc(str(qa.get('answer') or '')) or '(Needs your manual answer)'}[/]\n"
        )
    return "\n".join(lines)


def format_tracker_detail(rec: ApplicationRecord | None) -> str:
    if rec is None:
        return f"[{FG_MUTED}]No matching tracked applications.\n\nGenerate or approve a packet in [bold {PINK_PRIMARY}]Apply Studio (8)[/] to start tracking.[/]"
    lines = [
        f"[bold {FG_PRIMARY}]{_esc(rec.title)}[/]",
        f"[{FG_SECONDARY}]{_esc(rec.company or 'Unknown company')}[/]  [{FG_DIM}]·[/]  [{CYAN_ACCENT}]{_esc(rec.country)}[/]  [{FG_DIM}]·[/]  [{FG_MUTED}]{_esc(rec.ats_platform)}[/]",
        "",
        *_kv(
            (
                (
                    "Status",
                    f"[bold {STATUS_COLORS.get(rec.status, FG_MUTED)}]{_esc(rec.status.replace('_', ' '))}[/]",
                ),
                (
                    "Match",
                    f"[bold {PINK_PRIMARY}]{rec.match_score}[/]"
                    if rec.match_score is not None
                    else "-",
                ),
                (
                    "ATS Score",
                    f"[{MINT_SUCCESS}]{fmt_ats_pair(rec.ats_score_before, rec.ats_score_after)}[/]",
                ),
                ("Critic", f"[{PINK_PRIMARY}]{fmt_critic(rec.critic_score)}[/]"),
                ("Updated", f"[{FG_PRIMARY}]{_esc(rec.updated_at.replace('T', ' ')[:19])}[/]"),
                (
                    "Submitted",
                    f"[{MINT_SUCCESS}]{_esc(rec.submitted_at.replace('T', ' ')[:19])}[/]"
                    if rec.submitted_at
                    else f"[{FG_DIM}]Not yet[/]",
                ),
            )
        ),
        "",
        f"[bold {FG_PRIMARY}]URL[/]",
        f"[underline {CYAN_ACCENT}]{_esc(rec.url)}[/]",
    ]
    if rec.ghost_warnings:
        lines.extend(
            [
                "",
                f"[bold {AMBER_WARNING}]Ghost Job Warnings ({len(rec.ghost_warnings)})[/]",
                *(f"  [{AMBER_WARNING}]! {_esc(w)}[/]" for w in rec.ghost_warnings),
            ]
        )
    if rec.notes:
        lines.extend(
            [
                "",
                f"[bold {PINK_PRIMARY}]Notes ({len(rec.notes)})[/]",
                *(f"  [{FG_SECONDARY}]• {_esc(n)}[/]" for n in rec.notes),
            ]
        )
    if rec.history:
        lines.extend(
            [
                "",
                f"[bold {CYAN_ACCENT}]Status History[/]",
                *(
                    f"  [{FG_DIM}]{_esc(tr.at.replace('T', ' ')[:16])}[/]  [{FG_SECONDARY}]{_esc(f'{tr.from_status} -> ' if tr.from_status else '')}{_esc(tr.to_status)}[/]{f'  [{FG_MUTED}]({_esc(tr.note)})[/]' if tr.note else ''}"
                    for tr in reversed(rec.history[-8:])
                ),
            ]
        )
    lines.extend(["", f"[{FG_DIM}]Press 'u' to update status or 'n' to add a note.[/]"])
    return "\n".join(lines)


def _view_header(title: str, *buttons: Any) -> Horizontal:
    return Horizontal(
        Static(title, classes="view-title"),
        Horizontal(*buttons, classes="toolbar"),
        classes="view-header",
    )


def _switch_row(label: str, sid: str, val: bool = False) -> Horizontal:
    return Horizontal(
        Static(label, classes="switch-label-fixed"), Switch(value=val, id=sid), classes="switch-row"
    )


def _toggle_hdr(title: str, sid: str, val: bool = True) -> Horizontal:
    return Horizontal(
        Static(title, classes="section-heading"),
        Static("On", classes="switch-label"),
        Switch(value=val, id=sid),
        classes="card-header",
    )


def compose_all_views(subtitle: str, meta_bar: str, quick_stats: str) -> list[Any]:
    """Build all 9 top-level views for the ContentSwitcher."""
    prof_rows = (
        ("Your name", "prof-name", "Optional", False),
        ("Short bio", "prof-summary", "One sentence about your background", False),
        ("Target countries", "prof-primary-countries", "NO, NL, CH, IE", False),
        ("Backup countries", "prof-secondary-countries", "UK, DE, SE", False),
        ("Preferred cities", "prof-cities", "oslo, amsterdam, zurich, dublin", False),
        ("Experience level", "prof-seniority", "internship, graduate, junior", True),
    )
    status_opts = [
        ("All statuses", "all"),
        *((st.replace("_", " ").title(), st) for st in APPLICATION_STATUSES),
    ]
    return [
        Vertical(
            Vertical(
                Static(render_brand_logo(100), id="home-logo"),
                Static(subtitle, id="home-subtitle"),
                Vertical(
                    Horizontal(
                        Static("›", id="home-search-prompt"),
                        Input(
                            placeholder="Drop a CV path (.pdf, .md, .txt), search jobs, or type a command…",
                            id="home-search-input",
                        ),
                        Button("Browse CV…", id="btn-home-browse-cv", classes="inline-pill-btn"),
                        id="home-search-row",
                    ),
                    Static(meta_bar, id="home-meta-bar"),
                    id="home-command-card",
                ),
                Vertical(
                    Static("", id="home-setup-title"),
                    Horizontal(
                        Button("1. Connect AI", id="btn-step-model", classes="setup-step-btn"),
                        Button("2. Import CV", id="btn-step-cv", classes="setup-step-btn"),
                        Button(
                            "3. Telegram (Optional)",
                            id="btn-step-telegram",
                            classes="setup-step-btn",
                        ),
                        id="home-setup-steps",
                    ),
                    id="home-setup-card",
                ),
                Horizontal(
                    Button(
                        "▶ Find Jobs",
                        id="btn-home-run",
                        variant="primary",
                        classes="quick-action-btn",
                    ),
                    Button("Preview", id="btn-home-dry", classes="quick-action-btn"),
                    Button("Import CV", id="btn-home-cv", classes="quick-action-btn"),
                    Button("AI Model", id="btn-home-model", classes="quick-action-btn"),
                    Button("Telegram", id="btn-home-telegram", classes="quick-action-btn"),
                    id="home-quick-actions",
                ),
                Vertical(ListView(id="home-results-list"), id="home-results-panel"),
                Static(quick_stats, id="home-quick-stats"),
                id="home-hero",
            ),
            id="view-home",
        ),
        Vertical(
            _view_header(
                "Jobs",
                Button("Preview", id="btn-run-dry"),
                Button("Send Alerts", id="btn-run-deliver"),
                Button("Digest", id="btn-toggle-digest"),
                Button("Open in Browser", id="btn-open-url"),
                Button("▶ Find Jobs", id="btn-run-full", variant="primary"),
            ),
            Static(
                "Search enabled job boards, score listings with AI, and inspect why each role matched your CV.",
                classes="view-subtitle",
            ),
            Horizontal(
                Input(
                    placeholder="Filter jobs by title, company, city, board, or track…",
                    id="discover-filter",
                    classes="field-input",
                ),
                Static("AI limit", classes="field-sub-label"),
                Input(
                    value="", placeholder="auto", id="discover-max-ext", classes="field-input-xs"
                ),
                Static("Screen only", classes="field-sub-label"),
                Switch(value=False, id="discover-terminal-only"),
                classes="field-row",
            ),
            Horizontal(
                Vertical(DataTable(id="discover-table", cursor_type="row"), classes="split-left"),
                VerticalScroll(
                    Static(
                        f"[{FG_MUTED}]Select a job on the left, or click [bold {PINK_PRIMARY}]▶ Find Jobs[/] above to discover fresh roles.[/]",
                        id="discover-detail",
                    ),
                    classes="split-right detail-scroll",
                ),
                classes="split-horizontal",
            ),
            RichLog(id="discover-log", classes="log-box", markup=True, wrap=True),
            id="view-discover",
            classes="view-container",
        ),
        VerticalScroll(
            _view_header(
                "Job Boards  [dim](sources.yaml)[/]",
                Button("Reload", id="btn-sources-reload"),
                Button("Save Changes", id="btn-sources-save", variant="primary"),
            ),
            Static(
                "Turn job boards on or off. FINN.no and Bindeleddet work out of the box with no API keys.",
                classes="view-subtitle",
            ),
            Horizontal(
                Vertical(
                    Vertical(
                        _toggle_hdr("FINN.no  [dim]Norway's main job board[/]", "src-finn-enabled"),
                        _field_row(
                            "Country",
                            Input(value="NO", id="src-finn-country", classes="field-input-xs"),
                            Static("Max queries", classes="field-sub-label"),
                            Input(value="6", id="src-finn-max-queries", classes="field-input-xs"),
                            Static("Pages", classes="field-sub-label"),
                            Input(value="1", id="src-finn-max-pages", classes="field-input-xs"),
                        ),
                        _field_row(
                            "Search terms",
                            Input(
                                placeholder="Leave blank to auto-fill from your CV profile tracks",
                                id="src-finn-queries",
                                classes="field-input",
                            ),
                            tight=True,
                        ),
                        classes="accent-card",
                    ),
                    classes="grid-col-wide",
                ),
                Vertical(
                    Vertical(
                        _toggle_hdr(
                            "Bindeleddet.no  [dim]NTNU & student tech[/]", "src-bind-enabled"
                        ),
                        Static(
                            f"[{FG_MUTED}]Automatically checks Norwegian tech & student job listings. No configuration needed.[/]",
                            classes="section-caption",
                        ),
                        classes="card",
                    ),
                    classes="grid-col-narrow",
                ),
                classes="grid-row",
            ),
            Horizontal(
                *(
                    Vertical(
                        Vertical(
                            Horizontal(
                                Static(t, classes="section-heading"),
                                Horizontal(
                                    Switch(value=True, id=f"src-{p}-enabled"),
                                    Button("+ Add", id=f"btn-{p}-add"),
                                    Button("Remove", id=f"btn-{p}-remove"),
                                    classes="toolbar",
                                ),
                                classes="card-header",
                            ),
                            DataTable(
                                id=f"src-{p}-table", cursor_type="row", classes="embedded-table"
                            ),
                            classes="card",
                        ),
                        classes=col,
                    )
                    for col, t, p in (
                        ("grid-col-left", "Greenhouse  [dim]Company career pages[/]", "gh"),
                        ("grid-col-right", "Lever  [dim]Company career pages[/]", "lever"),
                    )
                ),
                classes="grid-row",
            ),
            Collapsible(
                Vertical(
                    _toggle_hdr(
                        "Brave Web Search  [dim]Optional web discovery (requires Brave key)[/]",
                        "src-brave-enabled",
                    ),
                    Horizontal(
                        Static("Max queries", classes="field-label-sm"),
                        Input(value="12", id="src-brave-max-queries", classes="field-input-xs"),
                        Static("Per query", classes="field-sub-label"),
                        Input(value="10", id="src-brave-max-results", classes="field-input-xs"),
                        classes="field-row",
                    ),
                    _toggle_hdr(
                        "LinkedIn Staging  [dim]Optional local JSON file[/]",
                        "src-li-enabled",
                        False,
                    ),
                    _field_row(
                        "File path",
                        Input(
                            value="state/linkedin_candidates.json",
                            id="src-li-path",
                            classes="field-input",
                        ),
                        Static("Max age (h)", classes="field-sub-label"),
                        Input(value="24", id="src-li-max-age", classes="field-input-xs"),
                        tight=True,
                    ),
                    classes="card",
                ),
                title="Advanced Sources (Brave Web Search & LinkedIn Staging)",
                collapsed=True,
                id="src-advanced-collapsible",
            ),
            id="view-sources",
            classes="view-container",
        ),
        VerticalScroll(
            _view_header(
                "Profile & Role Tracks  [dim](profile.yaml)[/]",
                Button("Import CV", id="btn-cv-onboarding", variant="primary"),
                Button("Set Up Telegram", id="btn-setup-telegram-prof"),
                Button("Reload", id="btn-profile-reload"),
                Button("Save Changes", id="btn-profile-save"),
            ),
            Static(
                "Tell the agent where you want to work and what roles fit you — or click Import CV to fill everything automatically.",
                classes="view-subtitle",
            ),
            Horizontal(
                Vertical(
                    Vertical(
                        Static("About You & Target Markets", classes="section-heading"),
                        *(
                            _field_row(
                                l, Input(placeholder=ph, id=wid, classes="field-input"), tight=t
                            )
                            for l, wid, ph, t in prof_rows
                        ),
                        classes="accent-card",
                    ),
                    classes="grid-col-wide",
                ),
                Vertical(
                    Vertical(
                        Static("Where to Send Job Alerts", classes="section-heading"),
                        _field_row(
                            "Alert channel",
                            Select(
                                [("Telegram", "telegram"), ("Terminal", "terminal")],
                                value="telegram",
                                allow_blank=False,
                                id="prof-delivery",
                            ),
                            label_cls="field-label-sm",
                        ),
                        Static(
                            f"[{FG_MUTED}]Tip: Choose Telegram to get daily job digests on your phone, or Terminal to view them right here.[/]",
                            classes="section-caption",
                        ),
                        classes="card",
                    ),
                    classes="grid-col-narrow",
                ),
                classes="grid-row",
            ),
            Vertical(
                Horizontal(
                    Static("Your Role Tracks", classes="section-heading"),
                    Horizontal(
                        Button("+ Add Track", id="btn-track-add"),
                        Button("Edit Selected", id="btn-track-edit"),
                        Button("Delete", id="btn-track-delete"),
                        classes="toolbar",
                    ),
                    classes="card-header",
                ),
                DataTable(id="prof-tracks-table", cursor_type="row"),
                classes="card",
            ),
            Collapsible(
                Vertical(
                    Static("Limits & Hard Filters", classes="section-heading"),
                    _field_row(
                        "Max jobs/run",
                        Input(value="12", id="prof-max-results", classes="field-input-xs"),
                        Static("Per company", classes="field-sub-label"),
                        Input(value="2", id="prof-max-company", classes="field-input-xs"),
                        label_cls="field-label-sm",
                    ),
                    _field_row(
                        "Max years exp",
                        Input(value="3", id="prof-max-years", classes="field-input-xs"),
                        Static("Max age (days)", classes="field-sub-label"),
                        Input(value="45", id="prof-max-stale", classes="field-input-xs"),
                        label_cls="field-label-sm",
                    ),
                    *(_switch_row(l, sid, v) for l, sid, v in PROF_SWITCHES),
                    classes="card",
                ),
                title="Advanced Filters, Limits & Experimental (Optional)",
                collapsed=True,
                id="prof-advanced-collapsible",
            ),
            id="view-profile",
            classes="view-container",
        ),
        Vertical(
            _view_header(
                "Alerts & Digest History",
                Button("Set Up Telegram", id="btn-setup-telegram-deliv"),
                Button("Refresh", id="btn-deliv-refresh"),
                Button("Send Latest", id="btn-deliv-latest"),
                Button("Retry Unsent", id="btn-deliv-retry", variant="primary"),
            ),
            Static(
                "Review past job digests sent to Telegram or Terminal, and retry any alerts that didn't go through.",
                classes="view-subtitle",
            ),
            Horizontal(
                Vertical(DataTable(id="deliveries-table", cursor_type="row"), classes="split-left"),
                VerticalScroll(
                    Static("", id="deliveries-detail"), classes="split-right detail-scroll"
                ),
                classes="split-horizontal",
            ),
            id="view-deliveries",
            classes="view-container",
        ),
        Vertical(
            _view_header(
                "Settings & Health Check  [dim](.env)[/]",
                Button("Choose AI Model", id="btn-switch-model"),
                Button("Set Up Telegram", id="btn-setup-telegram-doc"),
                Button("Local Check", id="btn-doc-local"),
                Button("Test Connections", id="btn-doc-network", variant="primary"),
            ),
            Static(
                "Verify your setup, switch AI models, and safely store API keys (saved locally with 0600 permissions).",
                classes="view-subtitle",
            ),
            Horizontal(
                Vertical(
                    DataTable(id="doctor-table", cursor_type="row"), classes="split-even-left"
                ),
                VerticalScroll(
                    Static("AI Model & API Keys", classes="section-heading"),
                    Static("", id="env-path-label", classes="section-caption"),
                    *(
                        _field_row(
                            l,
                            Input(placeholder=ph, password=pw, id=wid, classes="field-input"),
                            tight=True,
                            label_cls="field-label-sm",
                        )
                        for l, wid, ph, pw in ENV_FIELDS
                    ),
                    Horizontal(
                        Button("Save Keys (.env)", id="btn-env-save", variant="primary"),
                        classes="modal-actions",
                    ),
                    classes="split-even-right env-scroll",
                ),
                classes="split-horizontal",
            ),
            id="view-doctor",
            classes="view-container",
        ),
        Vertical(
            _view_header(
                "Auto-Run Schedule",
                Horizontal(
                    Button("Cron", id="btn-sched-cron", variant="primary", classes="seg-btn"),
                    Button("macOS launchd", id="btn-sched-launchd", classes="seg-btn"),
                    classes="seg-group",
                ),
                Button("Copy Snippet", id="btn-sched-copy", variant="primary"),
            ),
            Static(
                "Run PashasJobAgent automatically in the background. Pick a preset below or enter a custom cron schedule.",
                classes="view-subtitle",
            ),
            Horizontal(
                Static("Quick presets", classes="field-label-sm"),
                Button("Daily 8:00 AM", id="btn-sched-daily", classes="inline-btn"),
                Button("Weekdays 8:00 AM", id="btn-sched-weekdays", classes="inline-btn"),
                Button("Mondays 8:00 AM", id="btn-sched-weekly", classes="inline-btn"),
                classes="field-row-tight",
            ),
            _field_row(
                "Schedule (cron)",
                Input(
                    value="0 8 * * 1",
                    placeholder="minute hour day month weekday (e.g. 0 8 * * 1)",
                    id="sched-cron-input",
                    classes="field-input",
                ),
                Button("Update", id="btn-sched-generate", classes="inline-btn"),
            ),
            VerticalScroll(Static("", id="sched-output"), classes="code-scroll"),
            id="view-schedule",
            classes="view-container",
        ),
        Vertical(
            _view_header(
                "Apply Studio",
                Button("Generate (g)", id="btn-apply-generate", variant="primary"),
                Button("Preview PDFs (p)", id="btn-apply-preview"),
                Button("Approve & Handoff (a)", id="btn-apply-approve"),
                Button("Skip (x)", id="btn-apply-skip"),
                Button("Refresh", id="btn-apply-refresh"),
            ),
            Static("", id="apply-subtitle", classes="view-subtitle"),
            Horizontal(
                Vertical(DataTable(id="apply-table", cursor_type="row"), classes="split-left"),
                Vertical(
                    Horizontal(
                        *(
                            Button(
                                lbl,
                                id=bid,
                                variant="primary" if tid == "ats" else "default",
                                classes="seg-btn",
                            )
                            for tid, lbl, bid in APPLY_TABS
                        ),
                        classes="apply-tabs",
                    ),
                    VerticalScroll(
                        Static(
                            f"[{FG_MUTED}]Select a posting on the left, then press [bold {PINK_PRIMARY}]g[/] to generate a tailored packet.[/]",
                            id="apply-inspector",
                        ),
                        classes="detail-scroll",
                    ),
                    classes="split-right",
                ),
                classes="split-horizontal",
            ),
            id="view-apply",
            classes="view-container",
        ),
        Vertical(
            _view_header(
                "Application Tracker",
                Button("Update Status (u)", id="btn-tracker-status", variant="primary"),
                Button("Add Note (n)", id="btn-tracker-note"),
                Button("Open in Apply", id="btn-tracker-open-apply"),
                Button("Refresh", id="btn-tracker-refresh"),
            ),
            Static("", id="tracker-summary", classes="tracker-summary-bar"),
            Horizontal(
                Input(
                    placeholder="Filter by company, role, country, status, or note…",
                    id="tracker-filter",
                    classes="field-input",
                ),
                Static("Status", classes="field-sub-label"),
                Select(status_opts, value="all", allow_blank=False, id="tracker-status-filter"),
                classes="field-row",
            ),
            Horizontal(
                Vertical(DataTable(id="tracker-table", cursor_type="row"), classes="split-left"),
                VerticalScroll(
                    Static(
                        f"[{FG_MUTED}]No tracked applications yet. Generate or approve a packet in Apply Studio.[/]",
                        id="tracker-detail",
                    ),
                    classes="split-right detail-scroll",
                ),
                classes="split-horizontal",
            ),
            id="view-tracker",
            classes="view-container",
        ),
    ]
