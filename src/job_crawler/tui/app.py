"""Full-screen OpenCode-inspired Textual application for PashasJobAgent."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from rich.markup import escape as _esc
from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.command import Hit, Hits, Provider
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button, Collapsible, ContentSwitcher, DataTable, Input, ListItem, ListView, RichLog, Select, Static, Switch,
)
from textual.worker import Worker, WorkerState

from job_crawler import __version__
from job_crawler.cli.app import CLIServices, DeliverOptions, RunOptions, RunResult, ScheduleFormat
from job_crawler.cli.components import DoctorCheck
from job_crawler.config.paths import AppPaths
from job_crawler.config.secrets import SecretsConfig
from job_crawler.delivery.telegram import _redact_bot_paths_str
from job_crawler.documents.renderer import DocumentRenderError
from job_crawler.llm.openai_client import LLMAuthenticationError
from job_crawler.models.application import APPLICATION_STATUSES, ApplicationRecord, ApplicationStatus
from job_crawler.tailor.pipeline import TailorVerificationError
from job_crawler.models.delivery import DeliveryChannelType, DeliveryRecord, DeliveryResult
from job_crawler.models.profile import CandidateProfile, DeliveryConfig, TrackConfig, normalize_country_code
from job_crawler.models.source import (
    ATSBoardsConfig, BindeleddetSourceConfig, BoardTarget, BraveSearchConfig,
    FinnSourceConfig, LinkedInStagingConfig, SourcesConfig,
)
from job_crawler.models.tailor import ApplicationPacketResult
from job_crawler.tui.backend import (
    ApplyQueueItem, JobEntry, PacketView, SetupStatus, TUIBackend, TUIStateSnapshot, compute_setup_status,
    copy_text_to_system_clipboard, detect_pasted_api_key, inspect_path_input, open_url_in_browser,
    selected_job_to_entry, split_csv as _split_csv,
)
from job_crawler.tui.modals import (
    BoardModal, CVFileBrowserModal, CVOnboardingModal, HelpModal, ModelPickerModal, NoteModal,
    StatusUpdateModal, TelegramSetupModal, TrackModal, _field_row,
)
from job_crawler.tui.theme import (
    AMBER_WARNING, APP_CSS, CORAL_ERROR, CYAN_ACCENT, FG_DIM, FG_MUTED, FG_PRIMARY,
    FG_SECONDARY, MINT_SUCCESS, ORCHID_ACCENT, PASHAS_THEME, PINK_PRIMARY, render_brand_logo,
)

ViewId = Literal["home", "discover", "sources", "profile", "deliveries", "doctor", "schedule", "apply", "tracker"]
ApplyTabId = Literal["ats", "critic", "diff", "letter", "qa"]
VIEW_ORDER: tuple[ViewId, ...] = ("home", "discover", "sources", "profile", "deliveries", "doctor", "schedule", "apply", "tracker")
VIEW_LABELS: dict[ViewId, str] = {
    "home": "Home", "discover": "Jobs", "sources": "Boards", "profile": "Profile",
    "deliveries": "Alerts", "doctor": "Settings", "schedule": "Auto", "apply": "Apply", "tracker": "Track",
}
_COMPACT_LABELS: dict[ViewId, str] = {
    "home": "Home", "discover": "Jobs", "sources": "Brd", "profile": "Prof",
    "deliveries": "Alrt", "doctor": "Cfg", "schedule": "Auto", "apply": "Aply", "tracker": "Trk",
}
_APPLY_TABS: tuple[tuple[ApplyTabId, str, str], ...] = (
    ("ats", "ATS", "btn-tab-ats"),
    ("critic", "Critic", "btn-tab-critic"),
    ("diff", "CV Diff", "btn-tab-diff"),
    ("letter", "Cover Letter", "btn-tab-letter"),
    ("qa", "Q&A", "btn-tab-qa"),
)
_STATUS_COLORS: dict[str, str] = {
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


_SECRET_TOKEN_RE = re.compile(r"\b(?:sk-or-v1-|sk-[A-Za-z0-9_-]{8,}|BSA[A-Za-z0-9_-]{8,})[A-Za-z0-9_-]*")


def _redact_error_text(text: str, secrets: SecretsConfig | None = None) -> str:
    """Redact API keys, bot tokens, and secret values from error text before displaying in UI."""
    cleaned = _redact_bot_paths_str(text or "")
    if secrets is not None:
        for secret_val in (
            secrets.get_openai_api_key(),
            secrets.get_openrouter_api_key(),
            secrets.get_critic_api_key(),
            secrets.get_brave_api_key(),
            secrets.get_telegram_bot_token(),
        ):
            if secret_val:
                cleaned = cleaned.replace(secret_val, "[REDACTED]")
    return _SECRET_TOKEN_RE.sub("[REDACTED]", cleaned)


def _format_packet_error(exc: BaseException | None, secrets: SecretsConfig | None = None) -> tuple[str, str]:
    """Return (short_toast_message, detailed_inspector_message) for a packet generation error."""
    raw = str(exc).strip() if exc is not None else "Unknown error"
    safe = _redact_error_text(raw or type(exc).__name__, secrets)
    low = safe.lower()

    hint = ""
    if isinstance(exc, LLMAuthenticationError) or "401" in low or "403" in low or "api key" in low:
        hint = "Check your OpenRouter / OpenAI API key in Settings (press 6)."
    elif "http 400" in low or "model_not_found" in low or "was not found" in low or "rejected the request for model" in low:
        hint = "Check your Generator Model and Critic Model IDs in Settings (press 6) for typos or unsupported models."
    elif "master dossier not found" in low or "dossier" in low and "not found" in low:
        hint = "Run `job-crawler dossier init` to create your master dossier."
    elif isinstance(exc, TailorVerificationError) or "deterministic verification" in low:
        hint = "The fact-locked verifier rejected unverified claims or formatting. Retry or review the flagged bullet/metric in dossier.yaml."
    elif isinstance(exc, DocumentRenderError) or "typst" in low or "max_pages" in low:
        hint = "PDF rendering failed (often due to page-limit overflow). Try shortening verbose bullets in dossier.yaml."
    elif "timeout" in low or "timed out" in low or "rate" in low or "429" in low:
        hint = "The LLM provider timed out or rate-limited the request. Retry in a moment or switch to a faster model in Settings (press 6)."

    toast_base = safe if len(safe) <= 160 else f"{safe[:157]}…"
    toast_msg = f"Packet generation failed: {toast_base}"
    detail_msg = f"{safe}\n\nNext step: {hint}" if hint else safe
    return toast_msg, detail_msg


@dataclass(frozen=True)
class _HomeSuggestion:
    kind: Literal["action", "job", "cv_file", "directory", "api_key", "notice"]
    key: str
    label: str
    detail: str
    keywords: str
    job: JobEntry | None = None
    path: Path | None = None
    secret_value: str | None = None


_BASE_HOME_ACTIONS: tuple[_HomeSuggestion, ...] = (
    _HomeSuggestion("action", "run", "Find jobs now", "Search boards, score with AI & send alerts", "run crawl start discover fetch find jobs search"),
    _HomeSuggestion("action", "dry", "Preview jobs (dry run)", "Score listings without saving or sending", "dry preview test simulate crawl jobs"),
    _HomeSuggestion("action", "cv", "Import CV (setup)", "Build profile, tracks & boards from your CV", "cv onboard init wizard resume pdf md txt setup import"),
    _HomeSuggestion("action", "model", "Choose AI model & key", "Pick DeepSeek, Qwen, Claude, GPT & API key", "model switch llm ai key openrouter deepseek qwen kimi glm minimax china gpt claude gemini"),
    _HomeSuggestion("action", "telegram", "Set up Telegram alerts", "Guided @BotFather setup, Chat ID & test ping", "telegram bot botfather chat id notify alerts setup phone"),
    _HomeSuggestion("action", "sources", "Manage job boards", "FINN.no, Bindeleddet, Greenhouse & Lever", "sources boards finn bindeleddet greenhouse lever brave linkedin"),
    _HomeSuggestion("action", "profile", "Edit profile & tracks", "Countries, experience level & role tracks", "profile tracks countries seniority gates keywords markets"),
    _HomeSuggestion("action", "deliveries", "Alerts & digest history", "View sent digests and retry unsent alerts", "deliveries alerts telegram digest retry history outbox"),
    _HomeSuggestion("action", "doctor", "Settings & health check", "Test connections and manage API keys (.env)", "doctor settings health network env keys config token openai telegram"),
    _HomeSuggestion("action", "schedule", "Auto-run schedule", "Run automatically with macOS launchd or cron", "schedule auto cron launchd automation timer background"),
    _HomeSuggestion("action", "apply", "Open Apply Studio", "Review tailored CV packets, ATS & Critic scores", "apply studio packet tailor cv cover letter ats critic diff review"),
    _HomeSuggestion("action", "tracker", "Open Application Tracker", "Track pipeline stages, notes & ghost warnings", "tracker track pipeline applications status submitted interviewing offer"),
)
_ACTION_BY_KEY: dict[str, _HomeSuggestion] = {item.key: item for item in _BASE_HOME_ACTIONS}

_ENV_FIELDS: tuple[tuple[str, str, str, bool], ...] = (
    ("AI model", "env-openai-model", "gpt-4o-mini or deepseek/deepseek-v4.1-flash", False),
    ("Critic model", "env-critic-model", "Optional e.g. anthropic/claude-sonnet-5.5", False),
    ("Custom API URL", "env-openai-base", "Leave blank for OpenAI / auto OpenRouter", False),
    ("OpenAI key", "env-openai-key", "Leave blank to keep existing key", True),
    ("OpenRouter key", "env-openrouter-key", "sk-or-v1-... (DeepSeek, Qwen, Claude, GPT)", True),
    ("Telegram token", "env-tg-token", "From @BotFather (leave blank to keep)", True),
    ("Telegram chat ID", "env-tg-chat", "Numeric chat or channel ID", False),
    ("Brave key (opt.)", "env-brave-key", "Optional Brave Search API key", True),
)

_PROF_SWITCHES: tuple[tuple[str, str, bool], ...] = (
    ("Allow PhD required", "prof-allow-phd", False),
    ("Allow clearance", "prof-allow-clearance", False),
    ("Exclude senior", "prof-exclude-senior", True),
    ("Jev triage (OR)", "prof-jev-enabled", False),
    ("Broad recall", "prof-jev-broad", False),
)


def _switch_row(label: str, switch_id: str, value: bool = False) -> Horizontal:
    return Horizontal(Static(label, classes="switch-label-fixed"), Switch(value=value, id=switch_id), classes="switch-row")


def _view_header(title: str, *buttons: Any) -> Horizontal:
    return Horizontal(Static(title, classes="view-title"), Horizontal(*buttons, classes="toolbar"), classes="view-header")


def _kv_lines(rows: tuple[tuple[str, str], ...]) -> list[str]:
    return [f"[{FG_MUTED}]{k:<11}[/] {v}" for k, v in rows]


_VIEW_PALETTE_HELP: tuple[tuple[ViewId, str, str], ...] = (
    ("home", "Go to Home", "Setup checklist, CV drop box & quick search"),
    ("discover", "Go to Jobs", "Find matching roles, inspect AI scores & open listings"),
    ("sources", "Go to Job Boards", "Turn FINN.no, Bindeleddet, Greenhouse & Lever on or off"),
    ("profile", "Go to Profile & Tracks", "Edit countries, role tracks, or import your CV"),
    ("deliveries", "Go to Alerts & History", "View sent job digests and retry unsent Telegram alerts"),
    ("doctor", "Go to Settings & Health", "Run health checks, pick AI model & edit API keys"),
    ("schedule", "Go to Auto-Run Schedule", "Set up automatic background runs (macOS launchd / cron)"),
    ("apply", "Open Apply Studio", "Review tailored CVs, ATS & Critic scores, diffs, and approve packets"),
    ("tracker", "Open Application Tracker", "Track application pipeline stages, ghost warnings, and notes"),
)


class PashasCommandProvider(Provider):
    """Fuzzy Ctrl+P command palette actions for PashasJobAgent."""

    def _actions(self) -> list[tuple[str, str, Callable[[], Any]]]:
        app = cast("PashasJobAgentApp", self.app)
        return [
            ("Run Discovery Crawl", "Discover & verify fresh jobs across enabled sources", app.action_start_run),
            ("Run Dry-Run Preview", "Discover & score jobs without modifying ledger or sending", app.action_start_dry_run),
            *((title, desc, lambda v=vid: app.switch_view(v)) for vid, title, desc in _VIEW_PALETTE_HELP),
            ("Open CV Onboarding Wizard", "Analyze a PDF/MD/TXT CV to generate tracks & sources", app.action_open_cv_onboarding),
            ("Switch LLM Model (Chinese / OpenRouter / OpenAI)", "Pick DeepSeek, Qwen, Kimi, GLM, MiniMax, GPT & set OpenRouter key", app.action_open_model_picker),
            ("Configure Telegram Bot (Setup & Test)", "Guided @BotFather setup, auto-detect Chat ID & send test message", app.action_open_telegram_setup),
            ("Run Doctor Network Checks", "Test live connectivity to LLM, Telegram, Bindeleddet, FINN.no", app.action_doctor_network),
            ("Retry Failed/Pending Deliveries", "Replay unsent digest chunks to Telegram", app.action_retry_deliveries),
            ("Send Latest Digest", "Deliver the most recent saved digest", app.action_send_latest_digest),
            ("Show Keyboard Shortcuts", "Open help & navigation reference (?)", app.action_show_help),
            ("Quit PashasJobAgent", "Exit the TUI cleanly", app.exit),
        ]

    async def discover(self) -> Hits:
        for title, help_text, cb in self._actions():
            yield Hit(1.0, title, cb, help=help_text)

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for title, help_text, cb in self._actions():
            if (score := matcher.match(f"{title} {help_text}")) > 0:
                yield Hit(score, matcher.highlight(title), cb, help=help_text)


class PashasJobAgentApp(App[None]):
    """Comprehensive, keyboard- and mouse-navigable TUI for PashasJobAgent."""

    TITLE = "PashasJobAgent"
    SUB_TITLE = f"v{__version__}"
    CSS = APP_CSS
    COMMANDS = App.COMMANDS | {PashasCommandProvider}

    BINDINGS = [
        Binding("ctrl+p", "command_palette", "Commands", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("question_mark", "show_help", "Help", show=False),
        Binding("slash", "focus_home_search", "Search", show=False),
        *(Binding(str(i), f"nav_view('{v}')", VIEW_LABELS[v], show=False) for i, v in enumerate(VIEW_ORDER, start=1)),
        Binding("r", "hotkey('run')", "Run", show=False),
        Binding("m", "hotkey('model')", "Model", show=False),
        Binding("t", "hotkey('telegram')", "Telegram", show=False),
        Binding("d", "hotkey('doctor')", "Doctor", show=False),
        Binding("o", "open_selected_job", "Open URL", show=False),
        Binding("g", "apply_generate", "Generate Packet", show=False),
        Binding("p", "apply_preview", "Preview PDFs", show=False),
        Binding("a", "apply_approve", "Approve & Handoff", show=False),
        Binding("x", "apply_skip", "Skip", show=False),
        Binding("u", "tracker_update_status", "Update Status", show=False),
        Binding("n", "tracker_add_note", "Add Note", show=False),
        Binding("escape", "handle_escape", "Back", show=False),
    ]

    def __init__(
        self, *, backend: TUIBackend | None = None, paths: AppPaths | None = None,
        services: CLIServices | None = None, env: Mapping[str, str] | None = None, home: Path | None = None,
    ) -> None:
        super().__init__()
        self.backend = backend or TUIBackend(paths=paths, services=services, env=env, home=home)
        self.current_view: ViewId = "home"
        self.snapshot: TUIStateSnapshot = self.backend.load_snapshot()
        self._last_run_jobs: list[JobEntry] = []
        self._displayed_jobs: list[JobEntry] = []
        self._selected_job: JobEntry | None = None
        self._home_suggestions: list[_HomeSuggestion] = []
        self._editable_tracks: list[TrackConfig] = []
        self._editable_gh_boards: list[BoardTarget] = []
        self._editable_lever_boards: list[BoardTarget] = []
        self._schedule_format: ScheduleFormat = "cron"
        self._doctor_checks: list[DoctorCheck] = []
        self._is_running_crawl = self._digest_view_mode = False
        self._is_generating_packet = False
        self._generating_apply_id: str | None = None
        self._apply_last_errors: dict[str, str] = {}
        self._apply_items: list[ApplyQueueItem] = []
        self._selected_apply_id: str | None = None
        self._apply_tab: ApplyTabId = "ats"
        self._tracker_records: list[ApplicationRecord] = []
        self._selected_tracker_id: str | None = None

    def _in(self, wid: str) -> str:
        return self.query_one(wid, Input).value.strip()

    def _sw(self, wid: str) -> bool:
        return self.query_one(wid, Switch).value

    def compose(self) -> ComposeResult:
        with Horizontal(id="top-nav"):
            yield Static(f"[bold {FG_PRIMARY}]Pashas[/][bold {PINK_PRIMARY}]JobAgent[/]", id="nav-brand")
            with Horizontal(id="nav-tabs"):
                for idx, vid in enumerate(VIEW_ORDER, start=1):
                    yield Button(f"{idx} {VIEW_LABELS[vid]}", id=f"nav-{vid}", classes="nav-btn -active" if vid == "home" else "nav-btn")
            yield Static(self._idle_status_text(), id="status-pill-box")

        with ContentSwitcher(initial="view-home", id="main-switcher"):
            yield from self._compose_home_view()
            yield from self._compose_discover_view()
            yield from self._compose_sources_view()
            yield from self._compose_profile_view()
            yield from self._compose_deliveries_view()
            yield from self._compose_doctor_view()
            yield from self._compose_schedule_view()
            yield from self._compose_apply_view()
            yield from self._compose_tracker_view()

        hints = "  ".join(f"[bold {FG_PRIMARY}]{k}[/] [{FG_MUTED}]{d}[/]" for k, d in (
            ("Enter", "select"), ("Esc", "home"), ("Tab", "next"), ("1-9", "pages"),
            ("Ctrl+P", "menu"), ("?", "help"), ("Ctrl+Q", "quit"),
        ))
        yield Static(f"[bold {PINK_PRIMARY}]PashasJobAgent[/] [{FG_DIM}]v{__version__}[/]  [{FG_DIM}]|[/]  {hints}", id="bottom-bar")

    def _compose_home_view(self) -> ComposeResult:
        yield Vertical(
            Vertical(
                Static(render_brand_logo(100), id="home-logo"),
                Static(self._render_home_subtitle(), id="home-subtitle"),
                Vertical(
                    Horizontal(
                        Static("›", id="home-search-prompt"),
                        Input(
                            placeholder='Drop a CV path (.pdf, .md, .txt), search jobs, or type a command…',
                            id="home-search-input",
                        ),
                        Button("Browse CV…", id="btn-home-browse-cv", classes="inline-pill-btn"),
                        id="home-search-row",
                    ),
                    Static(self._render_home_meta_bar(), id="home-meta-bar"),
                    id="home-command-card",
                ),
                Vertical(
                    Static("", id="home-setup-title"),
                    Horizontal(
                        Button("1. Connect AI", id="btn-step-model", classes="setup-step-btn"),
                        Button("2. Import CV", id="btn-step-cv", classes="setup-step-btn"),
                        Button("3. Telegram (Optional)", id="btn-step-telegram", classes="setup-step-btn"),
                        id="home-setup-steps",
                    ),
                    id="home-setup-card",
                ),
                Horizontal(
                    Button("▶ Find Jobs", id="btn-home-run", variant="primary", classes="quick-action-btn"),
                    Button("Preview", id="btn-home-dry", classes="quick-action-btn"),
                    Button("Import CV", id="btn-home-cv", classes="quick-action-btn"),
                    Button("AI Model", id="btn-home-model", classes="quick-action-btn"),
                    Button("Telegram", id="btn-home-telegram", classes="quick-action-btn"),
                    id="home-quick-actions",
                ),
                Vertical(ListView(id="home-results-list"), id="home-results-panel"),
                Static(self._render_home_quick_stats(), id="home-quick-stats"),
                id="home-hero",
            ),
            id="view-home",
        )

    def _compose_discover_view(self) -> ComposeResult:
        yield Vertical(
            _view_header(
                "Jobs", Button("Preview", id="btn-run-dry"), Button("Send Alerts", id="btn-run-deliver"),
                Button("Digest", id="btn-toggle-digest"), Button("Open in Browser", id="btn-open-url"), Button("▶ Find Jobs", id="btn-run-full", variant="primary"),
            ),
            Static("Search enabled job boards, score listings with AI, and inspect why each role matched your CV.", classes="view-subtitle"),
            Horizontal(
                Input(placeholder="Filter jobs by title, company, city, board, or track…", id="discover-filter", classes="field-input"),
                Static("AI limit", classes="field-sub-label"), Input(value="", placeholder="auto", id="discover-max-ext", classes="field-input-xs"),
                Static("Screen only", classes="field-sub-label"), Switch(value=False, id="discover-terminal-only"),
                classes="field-row",
            ),
            Horizontal(
                Vertical(DataTable(id="discover-table", cursor_type="row"), classes="split-left"),
                VerticalScroll(Static(f"[{FG_MUTED}]Select a job on the left, or click [bold {PINK_PRIMARY}]▶ Find Jobs[/] above to discover fresh roles.[/]", id="discover-detail"), classes="split-right detail-scroll"),
                classes="split-horizontal",
            ),
            RichLog(id="discover-log", classes="log-box", markup=True, wrap=True),
            id="view-discover", classes="view-container",
        )

    def _compose_sources_view(self) -> ComposeResult:
        def _toggle_hdr(title: str, sid: str, val: bool = True) -> Horizontal:
            return Horizontal(Static(title, classes="section-heading"), Static("On", classes="switch-label"), Switch(value=val, id=sid), classes="card-header")

        yield VerticalScroll(
            _view_header("Job Boards  [dim](sources.yaml)[/]", Button("Reload", id="btn-sources-reload"), Button("Save Changes", id="btn-sources-save", variant="primary")),
            Static("Turn job boards on or off. FINN.no and Bindeleddet work out of the box with no API keys.", classes="view-subtitle"),
            Horizontal(
                Vertical(Vertical(
                    _toggle_hdr("FINN.no  [dim]Norway's main job board[/]", "src-finn-enabled"),
                    _field_row("Country", Input(value="NO", id="src-finn-country", classes="field-input-xs"), Static("Max queries", classes="field-sub-label"), Input(value="6", id="src-finn-max-queries", classes="field-input-xs"), Static("Pages", classes="field-sub-label"), Input(value="1", id="src-finn-max-pages", classes="field-input-xs")),
                    _field_row("Search terms", Input(placeholder="Leave blank to auto-fill from your CV profile tracks", id="src-finn-queries", classes="field-input"), tight=True),
                    classes="accent-card",
                ), classes="grid-col-wide"),
                Vertical(Vertical(
                    _toggle_hdr("Bindeleddet.no  [dim]NTNU & student tech[/]", "src-bind-enabled"),
                    Static(f"[{FG_MUTED}]Automatically checks Norwegian tech & student job listings. No configuration needed.[/]", classes="section-caption"),
                    classes="card",
                ), classes="grid-col-narrow"),
                classes="grid-row",
            ),
            Horizontal(
                *(Vertical(Vertical(
                    Horizontal(Static(title, classes="section-heading"), Horizontal(Switch(value=True, id=f"src-{p}-enabled"), Button("+ Add", id=f"btn-{p}-add"), Button("Remove", id=f"btn-{p}-remove"), classes="toolbar"), classes="card-header"),
                    DataTable(id=f"src-{p}-table", cursor_type="row", classes="embedded-table"),
                    classes="card",
                ), classes=col) for col, title, p in (("grid-col-left", "Greenhouse  [dim]Company career pages[/]", "gh"), ("grid-col-right", "Lever  [dim]Company career pages[/]", "lever"))),
                classes="grid-row",
            ),
            Collapsible(
                Vertical(
                    _toggle_hdr("Brave Web Search  [dim]Optional web discovery (requires Brave key)[/]", "src-brave-enabled"),
                    Horizontal(Static("Max queries", classes="field-label-sm"), Input(value="12", id="src-brave-max-queries", classes="field-input-xs"), Static("Per query", classes="field-sub-label"), Input(value="10", id="src-brave-max-results", classes="field-input-xs"), classes="field-row"),
                    _toggle_hdr("LinkedIn Staging  [dim]Optional local JSON file[/]", "src-li-enabled", False),
                    _field_row("File path", Input(value="state/linkedin_candidates.json", id="src-li-path", classes="field-input"), Static("Max age (h)", classes="field-sub-label"), Input(value="24", id="src-li-max-age", classes="field-input-xs"), tight=True),
                    classes="card",
                ),
                title="Advanced Sources (Brave Web Search & LinkedIn Staging)",
                collapsed=True,
                id="src-advanced-collapsible",
            ),
            id="view-sources", classes="view-container",
        )

    def _compose_profile_view(self) -> ComposeResult:
        prof_rows = (
            ("Your name", "prof-name", "Optional", False),
            ("Short bio", "prof-summary", "One sentence about your background", False),
            ("Target countries", "prof-primary-countries", "NO, NL, CH, IE", False),
            ("Backup countries", "prof-secondary-countries", "UK, DE, SE", False),
            ("Preferred cities", "prof-cities", "oslo, amsterdam, zurich, dublin", False),
            ("Experience level", "prof-seniority", "internship, graduate, junior", True),
        )
        yield VerticalScroll(
            _view_header("Profile & Role Tracks  [dim](profile.yaml)[/]", Button("Import CV", id="btn-cv-onboarding", variant="primary"), Button("Set Up Telegram", id="btn-setup-telegram-prof"), Button("Reload", id="btn-profile-reload"), Button("Save Changes", id="btn-profile-save")),
            Static("Tell the agent where you want to work and what roles fit you — or click Import CV to fill everything automatically.", classes="view-subtitle"),
            Horizontal(
                Vertical(Vertical(Static("About You & Target Markets", classes="section-heading"), *(_field_row(l, Input(placeholder=ph, id=wid, classes="field-input"), tight=t) for l, wid, ph, t in prof_rows), classes="accent-card"), classes="grid-col-wide"),
                Vertical(Vertical(
                    Static("Where to Send Job Alerts", classes="section-heading"),
                    _field_row("Alert channel", Select([("Telegram", "telegram"), ("Terminal", "terminal")], value="telegram", allow_blank=False, id="prof-delivery"), label_cls="field-label-sm"),
                    Static(f"[{FG_MUTED}]Tip: Choose Telegram to get daily job digests on your phone, or Terminal to view them right here.[/]", classes="section-caption"),
                    classes="card",
                ), classes="grid-col-narrow"),
                classes="grid-row",
            ),
            Vertical(
                Horizontal(Static("Your Role Tracks", classes="section-heading"), Horizontal(Button("+ Add Track", id="btn-track-add"), Button("Edit Selected", id="btn-track-edit"), Button("Delete", id="btn-track-delete"), classes="toolbar"), classes="card-header"),
                DataTable(id="prof-tracks-table", cursor_type="row"),
                classes="card",
            ),
            Collapsible(
                Vertical(
                    Static("Limits & Hard Filters", classes="section-heading"),
                    _field_row("Max jobs/run", Input(value="12", id="prof-max-results", classes="field-input-xs"), Static("Per company", classes="field-sub-label"), Input(value="2", id="prof-max-company", classes="field-input-xs"), label_cls="field-label-sm"),
                    _field_row("Max years exp", Input(value="3", id="prof-max-years", classes="field-input-xs"), Static("Max age (days)", classes="field-sub-label"), Input(value="45", id="prof-max-stale", classes="field-input-xs"), label_cls="field-label-sm"),
                    *(_switch_row(lbl, sid, val) for lbl, sid, val in _PROF_SWITCHES),
                    classes="card",
                ),
                title="Advanced Filters, Limits & Experimental (Optional)",
                collapsed=True,
                id="prof-advanced-collapsible",
            ),
            id="view-profile", classes="view-container",
        )

    def _compose_deliveries_view(self) -> ComposeResult:
        yield Vertical(
            _view_header("Alerts & Digest History", Button("Set Up Telegram", id="btn-setup-telegram-deliv"), Button("Refresh", id="btn-deliv-refresh"), Button("Send Latest", id="btn-deliv-latest"), Button("Retry Unsent", id="btn-deliv-retry", variant="primary")),
            Static("Review past job digests sent to Telegram or Terminal, and retry any alerts that didn't go through.", classes="view-subtitle"),
            Horizontal(Vertical(DataTable(id="deliveries-table", cursor_type="row"), classes="split-left"), VerticalScroll(Static("", id="deliveries-detail"), classes="split-right detail-scroll"), classes="split-horizontal"),
            id="view-deliveries", classes="view-container",
        )

    def _compose_doctor_view(self) -> ComposeResult:
        yield Vertical(
            _view_header("Settings & Health Check  [dim](.env)[/]", Button("Choose AI Model", id="btn-switch-model"), Button("Set Up Telegram", id="btn-setup-telegram-doc"), Button("Local Check", id="btn-doc-local"), Button("Test Connections", id="btn-doc-network", variant="primary")),
            Static("Verify your setup, switch AI models, and safely store API keys (saved locally with 0600 permissions).", classes="view-subtitle"),
            Horizontal(
                Vertical(DataTable(id="doctor-table", cursor_type="row"), classes="split-even-left"),
                VerticalScroll(
                    Static("AI Model & API Keys", classes="section-heading"), Static("", id="env-path-label", classes="section-caption"),
                    *(_field_row(lbl, Input(placeholder=ph, password=is_pw, id=wid, classes="field-input"), tight=True, label_cls="field-label-sm") for lbl, wid, ph, is_pw in _ENV_FIELDS),
                    Horizontal(Button("Save Keys (.env)", id="btn-env-save", variant="primary"), classes="modal-actions"),
                    classes="split-even-right env-scroll",
                ),
                classes="split-horizontal",
            ),
            id="view-doctor", classes="view-container",
        )

    def _compose_schedule_view(self) -> ComposeResult:
        yield Vertical(
            _view_header(
                "Auto-Run Schedule",
                Horizontal(Button("Cron", id="btn-sched-cron", variant="primary", classes="seg-btn"), Button("macOS launchd", id="btn-sched-launchd", classes="seg-btn"), classes="seg-group"),
                Button("Copy Snippet", id="btn-sched-copy", variant="primary"),
            ),
            Static("Run PashasJobAgent automatically in the background. Pick a preset below or enter a custom cron schedule.", classes="view-subtitle"),
            Horizontal(
                Static("Quick presets", classes="field-label-sm"),
                Button("Daily 8:00 AM", id="btn-sched-daily", classes="inline-btn"),
                Button("Weekdays 8:00 AM", id="btn-sched-weekdays", classes="inline-btn"),
                Button("Mondays 8:00 AM", id="btn-sched-weekly", classes="inline-btn"),
                classes="field-row-tight",
            ),
            _field_row("Schedule (cron)", Input(value="0 8 * * 1", placeholder="minute hour day month weekday (e.g. 0 8 * * 1)", id="sched-cron-input", classes="field-input"), Button("Update", id="btn-sched-generate", classes="inline-btn")),
            VerticalScroll(Static("", id="sched-output"), classes="code-scroll"),
            id="view-schedule", classes="view-container",
        )

    def _compose_apply_view(self) -> ComposeResult:
        yield Vertical(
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
                                label,
                                id=bid,
                                variant="primary" if tab_id == "ats" else "default",
                                classes="seg-btn",
                            )
                            for tab_id, label, bid in _APPLY_TABS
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
            id="view-apply", classes="view-container",
        )

    def _compose_tracker_view(self) -> ComposeResult:
        status_opts = [("All statuses", "all"), *((st.replace("_", " ").title(), st) for st in APPLICATION_STATUSES)]
        yield Vertical(
            _view_header(
                "Application Tracker",
                Button("Update Status (u)", id="btn-tracker-status", variant="primary"),
                Button("Add Note (n)", id="btn-tracker-note"),
                Button("Open in Apply", id="btn-tracker-open-apply"),
                Button("Refresh", id="btn-tracker-refresh"),
            ),
            Static("", id="tracker-summary", classes="tracker-summary-bar"),
            Horizontal(
                Input(placeholder="Filter by company, role, country, status, or note…", id="tracker-filter", classes="field-input"),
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
            id="view-tracker", classes="view-container",
        )

    # -- Lifecycle & State Refresh --

    def on_mount(self) -> None:
        self.register_theme(PASHAS_THEME)
        self.theme = PASHAS_THEME.name
        for tid, cols in (
            ("#discover-table", ("Score", "Title", "Company", "Loc", "Source", "Status")),
            ("#src-gh-table", ("Slug", "Company", "Country", "Enabled")),
            ("#src-lever-table", ("Slug", "Company", "Country", "Enabled")),
            ("#prof-tracks-table", ("ID", "Track", "Pts", "Title Keywords", "Queries", "Priority")),
            ("#deliveries-table", ("Delivery ID", "Channel", "Status", "Chunks", "Created")),
            ("#doctor-table", ("Check", "Status", "Details")),
            ("#apply-table", ("Company", "Role", "Match", "ATS", "Critic", "Status")),
            ("#tracker-table", ("Company", "Role", "Status", "Match", "ATS", "Critic", "Updated")),
        ):
            self.query_one(tid, DataTable).add_columns(*cols)
        self._refresh_all_views()
        self._update_responsive_layout(self.size.width)
        self.query_one("#home-search-input", Input).focus()

    def on_resize(self, event: events.Resize) -> None:
        self._update_responsive_layout(event.size.width)

    def _update_responsive_layout(self, width: int) -> None:
        try:
            self.query_one("#home-logo", Static).update(render_brand_logo(width))
            self.query_one("#nav-brand", Static).update(
                f"[bold {PINK_PRIMARY}]PJA[/]" if width < 118 else f"[bold {FG_PRIMARY}]Pashas[/][bold {PINK_PRIMARY}]JobAgent[/]"
            )
            labels = _COMPACT_LABELS if width < 104 else VIEW_LABELS
            for idx, vid in enumerate(VIEW_ORDER, start=1):
                self.query_one(f"#nav-{vid}", Button).label = f"{idx} {labels[vid]}"
        except Exception:
            pass

    def _setup_status(self) -> SetupStatus:
        return compute_setup_status(self.snapshot)

    def _idle_status_text(self) -> str:
        st = self._setup_status()
        if not st.ready_to_search:
            return f"Setup {st.completed_required}/{st.total_required}"
        return f"Ready · {len(self.snapshot.enabled_source_names)} boards"

    def set_status_pill(self, text: str, *, level: Literal["default", "running", "ok", "warn", "error"] = "default") -> None:
        pill = self.query_one("#status-pill-box", Static)
        pill.remove_class("running", "ok", "warn", "error")
        if level != "default":
            pill.add_class(level)
        pill.update(text)

    def _render_home_subtitle(self) -> str:
        st = self._setup_status()
        if not st.has_llm and not st.has_profile:
            return "Welcome! Set up in 2 easy steps: connect an AI key and drop your CV path below."
        if not st.has_llm:
            return "Almost ready — connect an AI key (Step 1) so we can read your CV and score jobs."
        if not st.has_profile:
            return "One step left — drop your CV (.pdf, .md, .txt) into the box below or click Browse CV."
        return "Drop a CV path to update your profile, search jobs, or click Find Jobs."

    def _render_home_meta_bar(self) -> str:
        snap = self.snapshot
        model, provider = snap.secrets.openai_model or "gpt-4o-mini", snap.secrets.effective_llm_provider()
        key_warn = "" if snap.secrets.has_llm else f"  [{CORAL_ERROR}]AI key needed[/]"
        channel = snap.profile.delivery.default_channel.title() if snap.profile else "Terminal"
        src_count = len(snap.enabled_source_names)
        srcs = f"{src_count} job boards" if src_count else "No job boards yet"
        return f"[{CYAN_ACCENT}]{model}[/] [{FG_DIM}]via[/] [{FG_SECONDARY}]{provider}[/]  [{FG_DIM}]·[/]  [{AMBER_WARNING}]{channel}[/]  [{FG_DIM}]·[/]  [{MINT_SUCCESS}]{srcs}[/]{key_warn}"

    def _render_home_quick_stats(self) -> str:
        snap = self.snapshot
        tracks = len(snap.profile.tracks) if snap.profile else 0
        countries = ", ".join(snap.profile.geography.primary_countries) if snap.profile else "Not set yet"
        pending = sum(1 for d in snap.deliveries if d.status != "delivered")
        p_str = f"  [{FG_DIM}]·[/]  [{AMBER_WARNING}]{pending} unsent alert[/]" if pending else ""
        return (
            f"[{FG_MUTED}]Role tracks[/] [bold {FG_PRIMARY}]{tracks}[/]  [{FG_DIM}]·[/]  "
            f"[{FG_MUTED}]Markets[/] [{CYAN_ACCENT}]{countries}[/]  [{FG_DIM}]·[/]  "
            f"[{FG_MUTED}]Saved jobs[/] [bold {FG_PRIMARY}]{len(self._all_known_jobs())}[/]{p_str}"
        )

    def _refresh_home_setup_ui(self) -> None:
        st = self._setup_status()
        self.query_one("#home-subtitle", Static).update(self._render_home_subtitle())
        inp = self.query_one("#home-search-input", Input)
        inp.placeholder = (
            "Drop your CV here (.pdf, .md, .txt) or paste its path…"
            if not st.has_profile
            else 'Drop a CV path, search jobs, or type "run", "finn", "model"…'
        )
        setup_card = self.query_one("#home-setup-card", Vertical)
        quick_actions = self.query_one("#home-quick-actions", Horizontal)
        typing = bool(inp.value.strip())
        if typing:
            setup_card.display = False
            quick_actions.display = False
            return
        if st.ready_to_search:
            setup_card.display = False
            quick_actions.display = True
            return
        setup_card.display = True
        quick_actions.display = False
        self.query_one("#home-setup-title", Static).update(
            f"[bold {FG_PRIMARY}]Getting Started[/]  [{FG_MUTED}]{st.completed_required} of {st.total_required} required steps done — click the highlighted step[/]"
        )
        btn_model = self.query_one("#btn-step-model", Button)
        btn_cv = self.query_one("#btn-step-cv", Button)
        btn_tg = self.query_one("#btn-step-telegram", Button)
        btn_model.label = "✓ 1. AI Ready" if st.has_llm else "1. Connect AI →"
        btn_cv.label = "✓ 2. CV Imported" if st.has_profile else "2. Import CV →"
        btn_tg.label = "✓ 3. Telegram On" if st.has_telegram else "3. Telegram (Opt.)"
        btn_model.variant = "primary" if st.next_step == "model" else "default"
        btn_cv.variant = "primary" if st.next_step == "cv" else "default"
        btn_tg.variant = "default"
        btn_model.set_class(st.has_llm, "-step-done")
        btn_cv.set_class(st.has_profile, "-step-done")
        btn_tg.set_class(st.has_telegram, "-step-done")

    def _all_known_jobs(self) -> list[JobEntry]:
        seen: set[str] = set()
        merged: list[JobEntry] = []
        for job in (*self._last_run_jobs, *self.snapshot.ledger_jobs):
            if job.url not in seen:
                seen.add(job.url)
                merged.append(job)
        return merged

    def _refresh_all_views(self) -> None:
        self.snapshot = self.backend.load_snapshot()
        if not self._is_running_crawl:
            st = self._setup_status()
            self.set_status_pill(self._idle_status_text(), level="default" if st.ready_to_search else "warn")
        self._refresh_home_setup_ui()
        self.query_one("#home-meta-bar", Static).update(self._render_home_meta_bar())
        self.query_one("#home-quick-stats", Static).update(self._render_home_quick_stats())
        self._rebuild_home_suggestions(self.query_one("#home-search-input", Input).value)
        self._populate_discover_table()
        self._populate_sources_form()
        self._populate_profile_form()
        self._populate_deliveries_view()
        self._populate_env_form()
        self._run_local_doctor_sync()
        self._refresh_schedule_preview()
        self._populate_apply_view()
        self._populate_tracker_view()

    # -- Navigation & Key Handling --

    def switch_view(self, view_id: ViewId) -> None:
        self.current_view = view_id
        self.query_one("#main-switcher", ContentSwitcher).current = f"view-{view_id}"
        for vid in VIEW_ORDER:
            self.query_one(f"#nav-{vid}", Button).set_class(vid == view_id, "-active")
        if view_id == "home":
            self.query_one("#home-search-input", Input).focus()
        elif view_id == "discover":
            self.query_one("#discover-table", DataTable).focus()
        elif view_id == "deliveries":
            self._populate_deliveries_view()
        elif view_id == "doctor":
            self._run_local_doctor_sync()
        elif view_id == "apply":
            self._populate_apply_view()
            self.query_one("#apply-table", DataTable).focus()
        elif view_id == "tracker":
            self._populate_tracker_view()
            self.query_one("#tracker-table", DataTable).focus()

    def _is_typing_in_input(self) -> bool:
        return isinstance(self.focused, Input)

    def on_key(self, event: events.Key) -> None:
        focused_id = getattr(self.focused, "id", None)
        if event.key == "tab":
            if (focused_id == "home-search-input" and not self.query_one("#home-search-input", Input).value.strip()) or not self._is_typing_in_input():
                event.prevent_default()
                event.stop()
                self._cycle_view(1)
        elif event.key == "down" and focused_id == "home-search-input":
            results = self.query_one("#home-results-list", ListView)
            if results.children:
                event.prevent_default()
                event.stop()
                results.focus()
                results.index = 0

    def _cycle_view(self, delta: int) -> None:
        self.switch_view(VIEW_ORDER[(VIEW_ORDER.index(self.current_view) + delta) % len(VIEW_ORDER)])

    def action_nav_view(self, view_id: str) -> None:
        if not self._is_typing_in_input() and view_id in VIEW_ORDER:
            self.switch_view(cast(ViewId, view_id))

    def action_focus_home_search(self) -> None:
        if not self._is_typing_in_input():
            self.switch_view("home")
            self.query_one("#home-search-input", Input).focus()

    def action_hotkey(self, kind: str) -> None:
        if self._is_typing_in_input():
            return
        actions: dict[str, Callable[[], None]] = {
            "run": self.action_start_run, "model": self.action_open_model_picker,
            "telegram": self.action_open_telegram_setup, "doctor": lambda: self.switch_view("doctor"),
        }
        if fn := actions.get(kind):
            fn()

    def action_show_help(self) -> None:
        if not self._is_typing_in_input():
            self.push_screen(HelpModal())

    def action_handle_escape(self) -> None:
        if self.current_view == "home":
            inp = self.query_one("#home-search-input", Input)
            if inp.value:
                inp.value = ""
            inp.focus()
        else:
            self.switch_view("home")

    def action_open_selected_job(self) -> None:
        if not self._is_typing_in_input() and self.current_view == "discover" and self._selected_job is not None:
            self._open_job_url(self._selected_job.url)

    def action_apply_generate(self) -> None:
        if not self._is_typing_in_input() and self.current_view == "apply":
            self._start_packet_generation()

    def action_apply_preview(self) -> None:
        if not self._is_typing_in_input() and self.current_view == "apply":
            self._preview_selected_packet_pdfs()

    def action_apply_approve(self) -> None:
        if not self._is_typing_in_input() and self.current_view == "apply":
            self._approve_selected_packet()

    def action_apply_skip(self) -> None:
        if not self._is_typing_in_input() and self.current_view == "apply":
            self._skip_selected_apply_item()

    def action_tracker_update_status(self) -> None:
        if not self._is_typing_in_input() and self.current_view == "tracker":
            self._open_tracker_status_modal()

    def action_tracker_add_note(self) -> None:
        if not self._is_typing_in_input() and self.current_view == "tracker":
            self._open_tracker_note_modal()

    # -- Home Universal Spotlight & CV Drop Bar --

    def _default_home_suggestions(self) -> list[_HomeSuggestion]:
        st = self._setup_status()
        if not st.has_llm:
            order = ("model", "cv", "telegram", "sources")
        elif not st.has_profile:
            order = ("cv", "run", "telegram", "sources")
        else:
            order = ("run", "apply", "tracker", "cv", "model", "sources")
        return [_ACTION_BY_KEY[k] for k in order]

    def _rebuild_home_suggestions(self, query: str) -> None:
        stripped = query.strip()
        suggestions: list[_HomeSuggestion] = []

        if not stripped:
            suggestions = self._default_home_suggestions()
        elif (detected_key := detect_pasted_api_key(stripped)) is not None:
            provider, masked = detected_key
            suggestions = [_HomeSuggestion(
                "api_key", provider, f"Save OpenRouter key ({masked})",
                "Press Enter to open AI Model picker with this key pre-filled",
                "", secret_value=stripped,
            )]
        elif (path_info := inspect_path_input(stripped, home=self.backend.home)) is not None:
            if path_info.kind == "cv_file":
                suggestions = [_HomeSuggestion(
                    "cv_file", str(path_info.path), f"Import CV: {path_info.path.name}",
                    "Press Enter to preview & build your profile",
                    "", path=path_info.path,
                )]
            elif path_info.kind in {"directory", "partial"}:
                if path_info.candidates:
                    for cand in path_info.candidates:
                        if cand.is_dir():
                            suggestions.append(_HomeSuggestion(
                                "directory", str(cand), f"{cand.name}/",
                                f"Open folder ({cand.parent.name or '/'})", "", path=cand,
                            ))
                        else:
                            suggestions.append(_HomeSuggestion(
                                "cv_file", str(cand), f"Import CV: {cand.name}",
                                f"Use this CV from {cand.parent.name or '/'}", "", path=cand,
                            ))
                else:
                    suggestions = [_HomeSuggestion(
                        "notice", "empty-dir", f"Folder: {path_info.path.name or str(path_info.path)}",
                        "No .pdf, .md, or .txt CV files found here — try Browse CV…",
                        "", path=path_info.path,
                    )]
            elif path_info.kind == "unsupported_file":
                suggestions = [_HomeSuggestion(
                    "notice", "unsupported", f"Unsupported file ({path_info.path.suffix})",
                    "Please export your CV as .pdf, .md, or .txt first",
                    "", path=path_info.path,
                )]
            else:
                suggestions = [_HomeSuggestion(
                    "notice", "not-found", f"File not found: {path_info.path.name or stripped}",
                    "Check the path, drag your CV from Finder, or click Browse CV…",
                    "", path=path_info.path,
                )]
        else:
            cleaned = stripped.lower()
            tokens = cleaned.split()
            scored = []
            for idx, item in enumerate(_BASE_HOME_ACTIONS):
                hay = f"{item.key} {item.label} {item.detail} {item.keywords}".lower()
                if not all(t in hay for t in tokens):
                    continue
                rank = (
                    4 if item.key.lower() == cleaned
                    else (3 if all(t in item.keywords.lower().split() for t in tokens)
                          else (2 if all(t in item.label.lower() for t in tokens) else 1))
                )
                scored.append((rank, -idx, item))
            suggestions = [item for _, _, item in sorted(scored, reverse=True)]
            for job in self._all_known_jobs():
                hay = f"{job.title} {job.company} {job.location} {job.country} {job.source} {job.lane} {' '.join(job.signals)}".lower()
                if all(t in hay for t in tokens):
                    sc = f"[{job.score}] " if job.score is not None else ""
                    suggestions.append(_HomeSuggestion("job", job.url, f"{sc}{job.title[:26]}", f"{job.company or 'Unknown'} · {job.location or job.country} · {job.source}", "", job))
                if len(suggestions) >= 10:
                    break

        self._home_suggestions = suggestions
        lv = self.query_one("#home-results-list", ListView)
        lv.clear()
        if not suggestions:
            lv.append(ListItem(Static(f"[{FG_MUTED}]No matching commands or jobs for {query!r}. Press Enter to filter Jobs, or drop a CV file path.[/]")))
            return
        styles: dict[str, tuple[str, str]] = {
            "cv_file": (MINT_SUCCESS, "★"),
            "directory": (CYAN_ACCENT, "▸"),
            "api_key": (AMBER_WARNING, "★"),
            "notice": (AMBER_WARNING, "!"),
            "action": (PINK_PRIMARY, "▸"),
            "job": (CYAN_ACCENT, "·"),
        }
        for item in suggestions:
            acc, pre = styles.get(item.kind, (PINK_PRIMARY, "▸"))
            lv.append(ListItem(Static(f"[{acc}]{pre}[/] [bold {FG_PRIMARY}]{item.label[:28]:<28}[/]  [{FG_MUTED}]{item.detail[:54]}[/]")))

    @on(Input.Changed, "#home-search-input")
    def _on_home_search_changed(self, event: Input.Changed) -> None:
        self._refresh_home_setup_ui()
        self._rebuild_home_suggestions(event.value)

    @on(Input.Submitted, "#home-search-input")
    def _on_home_search_submitted(self, event: Input.Submitted) -> None:
        if self._home_suggestions:
            self._execute_home_suggestion(self._home_suggestions[0])
        elif event.value.strip():
            self.switch_view("discover")
            self.query_one("#discover-filter", Input).value = event.value.strip()

    @on(ListView.Selected, "#home-results-list")
    def _on_home_list_selected(self, event: ListView.Selected) -> None:
        idx = event.list_view.index
        if idx is not None and 0 <= idx < len(self._home_suggestions):
            self._execute_home_suggestion(self._home_suggestions[idx])

    def _execute_home_suggestion(self, item: _HomeSuggestion) -> None:
        inp = self.query_one("#home-search-input", Input)
        if item.kind == "directory" and item.path is not None:
            inp.value = f"{item.path}/"
            inp.cursor_position = len(inp.value)
            inp.focus()
            return
        if item.kind == "notice":
            self.notify(item.detail, severity="warning")
            return
        inp.value = ""
        if item.kind == "cv_file" and item.path is not None:
            self.action_open_cv_onboarding(initial_cv_path=item.path)
            return
        if item.kind == "api_key" and item.secret_value:
            self.action_open_model_picker(initial_openrouter_key=item.secret_value)
            return
        if item.kind == "job" and item.job is not None:
            self.switch_view("discover")
            self._selected_job, self._digest_view_mode = item.job, False
            self._render_discover_detail()
            return
        actions: dict[str, Callable[[], None]] = {
            "run": self.action_start_run, "dry": self.action_start_dry_run,
            "cv": self.action_open_cv_onboarding, "model": self.action_open_model_picker,
            "telegram": self.action_open_telegram_setup,
        }
        if item.key in actions:
            actions[item.key]()
        elif item.key in VIEW_ORDER:
            self.switch_view(cast(ViewId, item.key))

    def _open_home_cv_browser(self) -> None:
        def _on_picked(chosen: Path | None) -> None:
            if chosen is not None:
                self.action_open_cv_onboarding(initial_cv_path=chosen)
        self.push_screen(CVFileBrowserModal(home=self.backend.home), _on_picked)

    def _apply_schedule_preset(self, cron_expr: str) -> None:
        self.query_one("#sched-cron-input", Input).value = cron_expr
        self._refresh_schedule_preview()

    # -- Button Dispatch --

    def _set_schedule_format(self, fmt: ScheduleFormat) -> None:
        self._schedule_format = fmt
        self.query_one("#btn-sched-cron", Button).variant = "primary" if fmt == "cron" else "default"
        self.query_one("#btn-sched-launchd", Button).variant = "primary" if fmt == "launchd" else "default"
        self._refresh_schedule_preview()

    def _fail_status(self, pill: str, msg: str) -> None:
        self.set_status_pill(pill, level="error")
        self.notify(msg, severity="error", timeout=10)

    def _ok_refresh(self, pill: str, msg: str) -> None:
        self._refresh_all_views()
        self.set_status_pill(pill, level="ok")
        self.notify(msg)

    @on(Button.Pressed)
    def _on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid.startswith("nav-") and bid[4:] in VIEW_ORDER:
            self.switch_view(cast(ViewId, bid[4:]))
            return
        dispatch: dict[str, Callable[[], None]] = {
            "btn-home-browse-cv": self._open_home_cv_browser,
            "btn-step-model": self.action_open_model_picker,
            "btn-step-cv": self.action_open_cv_onboarding,
            "btn-step-telegram": self.action_open_telegram_setup,
            "btn-home-run": self.action_start_run,
            "btn-home-dry": self.action_start_dry_run,
            "btn-home-cv": self.action_open_cv_onboarding,
            "btn-home-model": self.action_open_model_picker,
            "btn-home-telegram": self.action_open_telegram_setup,
            "btn-run-full": self.action_start_run,
            "btn-run-dry": self.action_start_dry_run,
            "btn-run-deliver": self.action_send_latest_digest,
            "btn-toggle-digest": lambda: (setattr(self, "_digest_view_mode", not self._digest_view_mode), self._render_discover_detail()),
            "btn-open-url": lambda: self._open_job_url(self._selected_job.url) if self._selected_job else self.notify("Select a job first.", severity="warning"),
            "btn-sources-reload": lambda: (self._refresh_all_views(), self.notify("Reloaded sources.yaml")),
            "btn-sources-save": self._save_sources_from_form,
            "btn-gh-add": lambda: self._open_board_modal("greenhouse"),
            "btn-gh-remove": lambda: self._remove_selected_board("greenhouse"),
            "btn-lever-add": lambda: self._open_board_modal("lever"),
            "btn-lever-remove": lambda: self._remove_selected_board("lever"),
            "btn-cv-onboarding": self.action_open_cv_onboarding,
            "btn-profile-reload": lambda: (self._refresh_all_views(), self.notify("Reloaded profile.yaml")),
            "btn-profile-save": self._save_profile_from_form,
            "btn-track-add": lambda: self._open_track_modal(None),
            "btn-track-edit": self._edit_selected_track,
            "btn-track-delete": self._delete_selected_track,
            "btn-deliv-retry": self.action_retry_deliveries,
            "btn-deliv-latest": self.action_send_latest_digest,
            "btn-deliv-refresh": lambda: (self._refresh_all_views(), self.notify("Refreshed alerts")),
            "btn-doc-local": lambda: (self._run_local_doctor_sync(), self.notify("Local health checks completed")),
            "btn-switch-model": self.action_open_model_picker,
            "btn-setup-telegram-prof": self.action_open_telegram_setup,
            "btn-setup-telegram-deliv": self.action_open_telegram_setup,
            "btn-setup-telegram-doc": self.action_open_telegram_setup,
            "btn-doc-network": self.action_doctor_network,
            "btn-env-save": self._save_env_from_form,
            "btn-sched-cron": lambda: self._set_schedule_format("cron"),
            "btn-sched-launchd": lambda: self._set_schedule_format("launchd"),
            "btn-sched-daily": lambda: self._apply_schedule_preset("0 8 * * *"),
            "btn-sched-weekdays": lambda: self._apply_schedule_preset("0 8 * * 1-5"),
            "btn-sched-weekly": lambda: self._apply_schedule_preset("0 8 * * 1"),
            "btn-sched-generate": self._refresh_schedule_preview,
            "btn-sched-copy": self._copy_schedule_snippet,
            "btn-apply-generate": self._start_packet_generation,
            "btn-apply-preview": self._preview_selected_packet_pdfs,
            "btn-apply-approve": self._approve_selected_packet,
            "btn-apply-skip": self._skip_selected_apply_item,
            "btn-apply-refresh": lambda: (self._refresh_all_views(), self.notify("Refreshed Apply Studio")),
            "btn-tab-ats": lambda: self._set_apply_tab("ats"),
            "btn-tab-critic": lambda: self._set_apply_tab("critic"),
            "btn-tab-diff": lambda: self._set_apply_tab("diff"),
            "btn-tab-letter": lambda: self._set_apply_tab("letter"),
            "btn-tab-qa": lambda: self._set_apply_tab("qa"),
            "btn-tracker-status": self._open_tracker_status_modal,
            "btn-tracker-note": self._open_tracker_note_modal,
            "btn-tracker-open-apply": self._open_selected_tracker_in_apply,
            "btn-tracker-refresh": lambda: (self._refresh_all_views(), self.notify("Refreshed Tracker")),
        }
        if fn := dispatch.get(bid):
            fn()

    # -- Discover & Crawl --

    def _populate_discover_table(self) -> None:
        tokens = self.query_one("#discover-filter", Input).value.strip().lower().split()
        table = self.query_one("#discover-table", DataTable)
        table.clear()
        filtered = [
            j for j in self._all_known_jobs()
            if not tokens or all(t in f"{j.title} {j.company} {j.location} {j.country} {j.source} {j.lane} {j.status} {' '.join(j.signals)}".lower() for t in tokens)
        ]
        self._displayed_jobs = filtered
        for idx, j in enumerate(filtered):
            score_cell = (
                Text(f"{j.score:>3}", style=f"bold {PINK_PRIMARY if j.score >= 85 else (MINT_SUCCESS if j.score >= 70 else FG_SECONDARY)}")
                if j.score is not None
                else Text("  -", style=FG_DIM)
            )
            st_col = MINT_SUCCESS if j.status in {"matched", "reported"} else (CYAN_ACCENT if j.status == "dry-run" else FG_MUTED)
            table.add_row(score_cell, j.title[:26], (j.company or "-")[:12], (j.country or j.location or "-")[:4], (j.source or "-")[:11], Text(j.status[:9], style=st_col), key=str(idx))
        if filtered and (self._selected_job is None or self._selected_job not in filtered):
            self._selected_job = filtered[0]
        self._render_discover_detail()

    @on(Input.Changed, "#discover-filter")
    def _on_discover_filter_changed(self, _event: Input.Changed) -> None:
        self._populate_discover_table()

    @on(DataTable.RowHighlighted, "#discover-table")
    def _on_discover_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.cursor_row is not None and 0 <= event.cursor_row < len(self._displayed_jobs):
            self._selected_job = self._displayed_jobs[event.cursor_row]
            self._render_discover_detail()

    def _render_discover_detail(self) -> None:
        detail = self.query_one("#discover-detail", Static)
        if self._digest_view_mode:
            digest = self.snapshot.last_digest.strip()
            detail.update(f"[bold {PINK_PRIMARY}]Latest Rendered Digest[/]\n\n{digest}" if digest else f"[{FG_MUTED}]No saved digest yet. Run a crawl first.[/]")
            return
        job = self._selected_job
        if job is None:
            detail.update(f"[{FG_MUTED}]No jobs loaded yet.\n\nPress [bold {PINK_PRIMARY}]Run Crawl[/] or [bold {FG_PRIMARY}]Dry Run[/] to discover fresh roles.[/]")
            return
        score_str = f"[bold {PINK_PRIMARY}]{job.score}[/]" if job.score is not None else "-"
        rows = _kv_lines((
            ("Score", score_str), ("Status", f"[{MINT_SUCCESS}]{job.status}[/]"), ("Track", f"[{ORCHID_ACCENT}]{job.lane or '-'}[/]"),
            ("Seniority", f"[{FG_PRIMARY}]{job.seniority or '-'}[/]"), ("Source", f"[{CYAN_ACCENT}]{job.source or '-'}[/]"),
            ("Deadline", f"[{FG_PRIMARY}]{job.deadline or 'Rolling / unspecified'}[/]"),
            ("Signals", f"[{FG_SECONDARY}]{', '.join(job.signals) if job.signals else '-'}[/]"),
        ))
        detail.update("\n".join([
            f"[bold {FG_PRIMARY}]{job.title}[/]",
            f"[{FG_SECONDARY}]{job.company or 'Unknown company'}[/]  [{FG_DIM}]·[/]  [{CYAN_ACCENT}]{job.location or job.country or 'Unknown location'}[/]", "",
            *rows, "", f"[bold {PINK_PRIMARY}]Why it matched[/]", f"[{FG_SECONDARY}]{job.why or 'No rationale recorded.'}[/]", "",
            f"[bold {FG_PRIMARY}]Listing URL[/]", f"[underline {CYAN_ACCENT}]{job.url}[/]", "",
            f"[{FG_DIM}]Press 'o' or click Open URL to open in browser.[/]",
        ]))

    def _open_job_url(self, url: str) -> None:
        self.notify(f"Opened {url}") if open_url_in_browser(url) else self.notify("Could not open URL in browser.", severity="warning")

    def action_start_run(self) -> None:
        self._launch_crawl(dry_run=False)

    def action_start_dry_run(self) -> None:
        self._launch_crawl(dry_run=True)

    def _launch_crawl(self, *, dry_run: bool) -> None:
        if self._is_running_crawl:
            self.notify("A discovery crawl is already running.", severity="warning")
            return
        self.switch_view("discover")
        max_ext: int | None = None
        if raw_max := self.query_one("#discover-max-ext", Input).value.strip():
            try:
                max_ext = int(raw_max)
                if max_ext < 0:
                    raise ValueError
            except ValueError:
                self.notify("Max LLM extractions must be a non-negative integer.", severity="error")
                return
        opts = RunOptions(dry_run=dry_run, no_deliver=dry_run, terminal=self.query_one("#discover-terminal-only", Switch).value, max_extractions=max_ext)
        self._is_running_crawl = True
        mode = "Dry run" if dry_run else "Discovery crawl"
        self.set_status_pill(f"{mode} running…", level="running")
        self.query_one("#discover-log", RichLog).write(f"[bold {PINK_PRIMARY}]▶ Starting {mode}…[/]")
        self.run_worker(lambda: self.backend.run_crawl(opts), thread=True, exclusive=True, exit_on_error=False, name="crawl-run")

    # -- Sources Manager --

    def _populate_sources_form(self) -> None:
        cfg = self.backend.ensure_editable_sources(self.snapshot)
        for wid, val in (
            ("#src-finn-country", cfg.finn.country), ("#src-finn-queries", ", ".join(cfg.finn.queries)),
            ("#src-finn-max-queries", str(cfg.finn.max_queries_per_run)), ("#src-finn-max-pages", str(cfg.finn.max_pages_per_query)),
            ("#src-brave-max-queries", str(cfg.brave_search.max_queries_per_run)), ("#src-brave-max-results", str(cfg.brave_search.max_results_per_query)),
            ("#src-li-path", cfg.linkedin_staging.path), ("#src-li-max-age", str(cfg.linkedin_staging.max_age_hours)),
        ):
            self.query_one(wid, Input).value = val
        for wid, flag in (
            ("#src-finn-enabled", cfg.finn.enabled), ("#src-bind-enabled", cfg.bindeleddet.enabled),
            ("#src-gh-enabled", cfg.greenhouse.enabled), ("#src-lever-enabled", cfg.lever.enabled),
            ("#src-brave-enabled", cfg.brave_search.enabled), ("#src-li-enabled", cfg.linkedin_staging.enabled),
        ):
            self.query_one(wid, Switch).value = flag
        self._editable_gh_boards = list(cfg.greenhouse.boards)
        self._editable_lever_boards = list(cfg.lever.boards)
        self._render_boards_table("greenhouse")
        self._render_boards_table("lever")

    def _boards_slot(self, provider: Literal["greenhouse", "lever"]) -> tuple[str, list[BoardTarget]]:
        return ("#src-gh-table", self._editable_gh_boards) if provider == "greenhouse" else ("#src-lever-table", self._editable_lever_boards)

    def _render_boards_table(self, provider: Literal["greenhouse", "lever"]) -> None:
        tid, boards = self._boards_slot(provider)
        table = self.query_one(tid, DataTable)
        table.clear()
        for idx, b in enumerate(boards):
            table.add_row(b.slug[:18], (b.company or "-")[:18], (b.default_country or "auto")[:6], Text("On", style=MINT_SUCCESS) if b.enabled else Text("Off", style=FG_DIM), key=str(idx))

    def _open_board_modal(self, provider: Literal["greenhouse", "lever"]) -> None:
        def _on_close(board: BoardTarget | None) -> None:
            if board is not None:
                self._boards_slot(provider)[1].append(board)
                self._render_boards_table(provider)
                self.notify(f"Added {provider} board '{board.slug}' (click Save sources.yaml to persist).")
        self.push_screen(BoardModal(provider), _on_close)

    def _remove_selected_board(self, provider: Literal["greenhouse", "lever"]) -> None:
        tid, boards = self._boards_slot(provider)
        row = self.query_one(tid, DataTable).cursor_row
        if row is not None and 0 <= row < len(boards):
            removed = boards.pop(row)
            self._render_boards_table(provider)
            self.notify(f"Removed '{removed.slug}' (click Save sources.yaml to persist).")
        else:
            self.notify("Select a board row first.", severity="warning")

    def _save_sources_from_form(self) -> None:
        try:
            saved = self.backend.save_sources_config(SourcesConfig(
                version=1,
                bindeleddet=BindeleddetSourceConfig(enabled=self._sw("#src-bind-enabled"), country="NO"),
                finn=FinnSourceConfig(
                    enabled=self._sw("#src-finn-enabled"), country=self._in("#src-finn-country") or "NO",
                    queries=_split_csv(self.query_one("#src-finn-queries", Input).value),
                    max_queries_per_run=int(self._in("#src-finn-max-queries") or "6"),
                    max_pages_per_query=int(self._in("#src-finn-max-pages") or "1"),
                ),
                greenhouse=ATSBoardsConfig(enabled=self._sw("#src-gh-enabled"), boards=tuple(self._editable_gh_boards)),
                lever=ATSBoardsConfig(enabled=self._sw("#src-lever-enabled"), boards=tuple(self._editable_lever_boards)),
                brave_search=BraveSearchConfig(
                    enabled=self._sw("#src-brave-enabled"),
                    max_queries_per_run=int(self._in("#src-brave-max-queries") or "12"),
                    max_results_per_query=int(self._in("#src-brave-max-results") or "10"),
                ),
                linkedin_staging=LinkedInStagingConfig(
                    enabled=self._sw("#src-li-enabled"), path=self._in("#src-li-path") or "state/linkedin_candidates.json",
                    max_age_hours=int(self._in("#src-li-max-age") or "24"),
                ),
            ))
        except Exception as exc:
            self._fail_status("Sources save failed", f"Invalid sources config: {exc}")
            return
        self._ok_refresh("Saved sources.yaml", f"Saved {saved}")

    # -- Profile & Tracks --

    def _populate_profile_form(self) -> None:
        prof = self.backend.ensure_editable_profile(self.snapshot)
        for wid, val in (
            ("#prof-name", prof.candidate.name or ""), ("#prof-summary", prof.candidate.summary),
            ("#prof-primary-countries", ", ".join(prof.geography.primary_countries)),
            ("#prof-secondary-countries", ", ".join(prof.geography.secondary_countries)),
            ("#prof-cities", ", ".join(prof.geography.preferred_cities)),
            ("#prof-seniority", ", ".join(prof.seniority_targets)),
            ("#prof-max-results", str(prof.limits.max_results)), ("#prof-max-company", str(prof.limits.max_per_employer)),
            ("#prof-max-years", str(prof.hard_gates.max_years_required)), ("#prof-max-stale", str(prof.hard_gates.max_stale_days)),
        ):
            self.query_one(wid, Input).value = val
        self.query_one("#prof-delivery", Select).value = prof.delivery.default_channel
        for wid, flag in (
            ("#prof-allow-phd", prof.hard_gates.allow_phd_required),
            ("#prof-allow-clearance", prof.hard_gates.allow_security_clearance),
            ("#prof-exclude-senior", prof.hard_gates.exclude_senior_titles),
            ("#prof-jev-enabled", prof.jev.enabled), ("#prof-jev-broad", prof.jev.broad_recall),
        ):
            self.query_one(wid, Switch).value = flag
        self._editable_tracks = list(prof.tracks)
        self._render_tracks_table()

    def _render_tracks_table(self) -> None:
        table = self.query_one("#prof-tracks-table", DataTable)
        table.clear()
        for idx, t in enumerate(self._editable_tracks):
            table.add_row(
                t.id[:18], t.name[:22], Text(str(t.base_points), style=f"bold {PINK_PRIMARY}"),
                ", ".join(t.title_keywords[:3])[:30], ", ".join(t.search_queries[:2])[:26],
                Text("Yes", style=AMBER_WARNING) if t.require_priority_employer else Text("No", style=FG_MUTED),
                key=str(idx),
            )

    def _open_track_modal(self, existing_index: int | None) -> None:
        existing = self._editable_tracks[existing_index] if existing_index is not None else None
        def _on_close(track: TrackConfig | None) -> None:
            if track is not None:
                if existing_index is not None:
                    self._editable_tracks[existing_index] = track
                else:
                    self._editable_tracks.append(track)
                self._render_tracks_table()
                self.notify(f"Updated track '{track.name}' (click Save profile.yaml to persist).")
        self.push_screen(TrackModal(existing), _on_close)

    def _edit_selected_track(self) -> None:
        row = self.query_one("#prof-tracks-table", DataTable).cursor_row
        if row is not None and 0 <= row < len(self._editable_tracks):
            self._open_track_modal(row)
        else:
            self.notify("Select a track row first.", severity="warning")

    def _delete_selected_track(self) -> None:
        row = self.query_one("#prof-tracks-table", DataTable).cursor_row
        if row is None or not (0 <= row < len(self._editable_tracks)):
            self.notify("Select a track row first.", severity="warning")
        elif len(self._editable_tracks) <= 1:
            self.notify("Profile must keep at least 1 track.", severity="warning")
        else:
            removed = self._editable_tracks.pop(row)
            self._render_tracks_table()
            self.notify(f"Deleted track '{removed.name}' (click Save profile.yaml to persist).")

    def _save_profile_from_form(self) -> None:
        base = self.backend.ensure_editable_profile(self.snapshot)
        try:
            dval = self.query_one("#prof-delivery", Select).value
            channel = cast(DeliveryChannelType, dval if dval in {"telegram", "terminal"} else "telegram")
            updated = base.model_copy(update={
                "candidate": base.candidate.model_copy(update={"name": self._in("#prof-name") or None, "summary": self._in("#prof-summary")}),
                "tracks": tuple(self._editable_tracks),
                "geography": base.geography.model_copy(update={
                    "primary_countries": tuple(normalize_country_code(c, strict=True) for c in _split_csv(self._in("#prof-primary-countries"))),
                    "secondary_countries": tuple(normalize_country_code(c, strict=True) for c in _split_csv(self._in("#prof-secondary-countries"))),
                    "preferred_cities": _split_csv(self._in("#prof-cities")),
                }),
                "seniority_targets": _split_csv(self._in("#prof-seniority")),
                "hard_gates": base.hard_gates.model_copy(update={
                    "allow_phd_required": self._sw("#prof-allow-phd"), "allow_security_clearance": self._sw("#prof-allow-clearance"),
                    "exclude_senior_titles": self._sw("#prof-exclude-senior"),
                    "max_years_required": int(self._in("#prof-max-years") or "3"), "max_stale_days": int(self._in("#prof-max-stale") or "45"),
                }),
                "limits": base.limits.model_copy(update={"max_results": int(self._in("#prof-max-results") or "20"), "max_per_employer": int(self._in("#prof-max-company") or "4")}),
                "delivery": DeliveryConfig(default_channel=channel),
                "jev": base.jev.model_copy(update={"enabled": self._sw("#prof-jev-enabled"), "broad_recall": self._sw("#prof-jev-broad")}),
            })
            saved = self.backend.save_profile_config(CandidateProfile.model_validate(updated.model_dump()))
        except Exception as exc:
            self._fail_status("Profile save failed", f"Invalid profile: {exc}")
            return
        self._ok_refresh("Saved profile.yaml", f"Saved {saved}")

    def action_open_cv_onboarding(self, *, initial_cv_path: Path | str | None = None) -> None:
        self.push_screen(
            CVOnboardingModal(self.backend, initial_cv_path=initial_cv_path),
            lambda saved: self._ok_refresh("CV imported", "Built your profile & job boards from your CV!") if saved else None,
        )

    # -- Deliveries & History --

    def _populate_deliveries_view(self) -> None:
        table = self.query_one("#deliveries-table", DataTable)
        table.clear()
        for idx, rec in enumerate(self.snapshot.deliveries):
            sent = sum(1 for c in rec.chunks if c.status == "sent")
            st_col = MINT_SUCCESS if rec.status == "delivered" else (CORAL_ERROR if rec.status == "failed" else AMBER_WARNING)
            table.add_row(rec.delivery_id[:18], rec.channel, Text(rec.status, style=f"bold {st_col}"), f"{sent}/{len(rec.chunks)}", rec.created_at.replace("T", " ")[:19], key=str(idx))
        if self.snapshot.deliveries:
            self._render_delivery_detail(self.snapshot.deliveries[0])
        else:
            digest = self.snapshot.last_digest.strip()
            self.query_one("#deliveries-detail", Static).update(
                f"[{FG_MUTED}]No delivery records yet.[/]\n\n[bold {PINK_PRIMARY}]Last Digest Preview[/]\n\n{digest}"
                if digest else f"[{FG_MUTED}]No deliveries or saved digests yet.[/]"
            )

    @on(DataTable.RowHighlighted, "#deliveries-table")
    def _on_delivery_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.cursor_row is not None and 0 <= event.cursor_row < len(self.snapshot.deliveries):
            self._render_delivery_detail(self.snapshot.deliveries[event.cursor_row])

    def _render_delivery_detail(self, rec: DeliveryRecord) -> None:
        st_col = MINT_SUCCESS if rec.status == "delivered" else (CORAL_ERROR if rec.status == "failed" else AMBER_WARNING)
        lines = [
            f"[bold {FG_PRIMARY}]Delivery {rec.delivery_id}[/]", "",
            *_kv_lines((
                ("Channel", f"[{CYAN_ACCENT}]{rec.channel}[/]"), ("Status", f"[bold {st_col}]{rec.status}[/]"),
                ("Created", f"[{FG_PRIMARY}]{rec.created_at.replace('T', ' ')[:19]}[/]"), ("Jobs", f"[{FG_PRIMARY}]{len(rec.selected_urls)}[/]"),
            )), "", f"[bold {PINK_PRIMARY}]Chunks ({len(rec.chunks)})[/]",
            *(f"  [{FG_DIM}]#{c.index}[/]  [{MINT_SUCCESS if c.status == 'sent' else AMBER_WARNING}]{c.status}[/]  [{FG_MUTED}]{len(c.text)} chars[/]{f'  [{CORAL_ERROR}]{c.last_error}[/]' if c.last_error else ''}" for c in rec.chunks),
        ]
        if rec.chunks:
            lines.extend(["", f"[bold {CYAN_ACCENT}]Message Preview[/]", "\n---\n".join(c.text for c in rec.chunks)])
        self.query_one("#deliveries-detail", Static).update("\n".join(lines))

    def _start_delivery_worker(self, label: str, options: DeliverOptions) -> None:
        self.set_status_pill(label, level="running")
        self.run_worker(lambda: self.backend.run_deliver(options), thread=True, exclusive=True, exit_on_error=False, name="deliver-op")

    def action_retry_deliveries(self) -> None:
        self._start_delivery_worker("Retrying deliveries…", DeliverOptions(retry=True))

    def action_send_latest_digest(self) -> None:
        self._start_delivery_worker("Sending latest digest…", DeliverOptions(latest=True))

    # -- Doctor & .env Settings --

    def _populate_env_form(self) -> None:
        sec = self.snapshot.secrets
        self.query_one("#env-path-label", Static).update(f"[{FG_MUTED}]File: {self.snapshot.paths.config_env_path}[/]")
        for wid, val in (
            ("#env-openai-model", sec.openai_model or ""),
            ("#env-critic-model", sec.critic_model or ""),
            ("#env-openai-base", sec.openai_base_url or ""),
            ("#env-tg-chat", sec.telegram_chat_id or ""),
        ):
            self.query_one(wid, Input).value = val
        for wid, is_set, fallback in (
            ("#env-openai-key", sec.has_openai, "sk-..."),
            ("#env-openrouter-key", sec.has_openrouter, "sk-or-v1-..."),
            ("#env-tg-token", bool(sec.telegram_bot_token), "123456:ABC..."),
            ("#env-brave-key", sec.has_brave, "Optional BSA..."),
        ):
            inp = self.query_one(wid, Input)
            inp.value = ""
            inp.placeholder = "Configured (leave blank to keep)" if is_set else fallback

    def _render_doctor_table(self, checks: list[DoctorCheck]) -> None:
        self._doctor_checks = checks
        table = self.query_one("#doctor-table", DataTable)
        table.clear()
        colors = {"ok": MINT_SUCCESS, "warn": AMBER_WARNING, "error": CORAL_ERROR}
        for chk in checks:
            detail = chk.detail if len(chk.detail) <= 27 else chk.detail[:24] + "..."
            table.add_row(chk.name[:20], Text(chk.status.upper(), style=f"bold {colors.get(chk.status, FG_MUTED)}"), detail)

    def _run_local_doctor_sync(self) -> None:
        self._render_doctor_table(self.backend.run_doctor(check_network=False))

    def action_doctor_network(self) -> None:
        self.switch_view("doctor")
        self.set_status_pill("Probing endpoints…", level="running")
        self.run_worker(lambda: self.backend.run_doctor(check_network=True), thread=True, exclusive=True, exit_on_error=False, name="doctor-network")

    def _save_env_from_form(self) -> None:
        updates: dict[str, str | None] = {
            "OPENAI_MODEL": self._in("#env-openai-model"),
            "CRITIC_MODEL": self._in("#env-critic-model"),
            "OPENAI_BASE_URL": self._in("#env-openai-base"),
            "TELEGRAM_CHAT_ID": self._in("#env-tg-chat"),
        }
        for env_key, wid in (("OPENAI_API_KEY", "#env-openai-key"), ("OPENROUTER_API_KEY", "#env-openrouter-key"), ("TELEGRAM_BOT_TOKEN", "#env-tg-token"), ("BRAVE_API_KEY", "#env-brave-key")):
            if val := self._in(wid):
                updates[env_key] = val
        try:
            saved = self.backend.save_env_values(updates)
        except Exception as exc:
            self.notify(f"Could not save .env: {exc}", severity="error")
            return
        self._ok_refresh("Saved .env", f"Updated {saved} (0o600)")

    def action_open_model_picker(self, *, initial_openrouter_key: str | None = None) -> None:
        def _on_selected(model_id: str | None) -> None:
            if model_id:
                self._refresh_all_views()
                self.set_status_pill(f"AI: {model_id}", level="ok")
                self.notify(f"Switched to {model_id} ({self.snapshot.secrets.effective_llm_provider()})")
        self.push_screen(ModelPickerModal(self.backend, initial_openrouter_key=initial_openrouter_key), _on_selected)

    def action_open_telegram_setup(self) -> None:
        self.push_screen(TelegramSetupModal(self.backend), lambda saved: self._ok_refresh("Telegram configured", "Telegram bot settings saved!") if saved else None)

    # -- Schedule Generator --

    def _refresh_schedule_preview(self) -> None:
        cron_expr = self.query_one("#sched-cron-input", Input).value.strip() or "0 8 * * 1"
        out = self.query_one("#sched-output", Static)
        try:
            snippet = self.backend.generate_schedule(self._schedule_format, cron_expr)
            out.update(f"[bold {PINK_PRIMARY}]Schedule ({self._schedule_format})[/]\n\n{snippet}")
        except Exception as exc:
            out.update(f"[{CORAL_ERROR}]Invalid cron expression: {exc}[/]")

    def _copy_schedule_snippet(self) -> None:
        cron_expr = self.query_one("#sched-cron-input", Input).value.strip() or "0 8 * * 1"
        try:
            snippet = self.backend.generate_schedule(self._schedule_format, cron_expr)
        except Exception as exc:
            self.notify(f"Invalid cron expression: {exc}", severity="error")
            return
        copied = copy_text_to_system_clipboard(snippet)
        self.copy_to_clipboard(snippet)
        self.notify("Copied schedule snippet to clipboard!" if copied else "Sent snippet to terminal clipboard.")

    # -- Apply Review Studio --

    @staticmethod
    def _fmt_ats_pair(before: float | None, after: float | None) -> str:
        if before is not None and after is not None:
            return f"{before:.0f}->{after:.0f}%"
        if after is not None:
            return f"{after:.0f}%"
        return "-"

    @staticmethod
    def _fmt_critic(score: float | None) -> str:
        return f"{score:.1f}/10" if score is not None else "-"

    def _selected_apply_item(self) -> ApplyQueueItem | None:
        if not self._apply_items:
            return None
        if self._selected_apply_id:
            for item in self._apply_items:
                if item.job_id == self._selected_apply_id:
                    return item
        return self._apply_items[0]

    def _populate_apply_view(self) -> None:
        sec = self.snapshot.secrets
        dossier_badge = (
            f"[{MINT_SUCCESS}]dossier.yaml ready[/]"
            if self.snapshot.has_dossier
            else f"[{AMBER_WARNING}]dossier.yaml missing (run `job-crawler dossier init`)[/]"
        )
        critic_model = sec.effective_critic_model()
        critic_note = f"{critic_model} (dedicated)" if sec.has_dedicated_critic else f"{critic_model} (same as generator)"
        self.query_one("#apply-subtitle", Static).update(
            f"{dossier_badge}  [{FG_DIM}]·[/]  [{FG_MUTED}]Generator:[/] [{CYAN_ACCENT}]{_esc(sec.openai_model)}[/]  "
            f"[{FG_DIM}]·[/]  [{FG_MUTED}]Critic:[/] [{PINK_PRIMARY}]{_esc(critic_note)}[/]"
        )

        self._apply_items = self.backend.list_apply_queue(self.snapshot)
        table = self.query_one("#apply-table", DataTable)
        table.clear()
        for idx, item in enumerate(self._apply_items):
            match_cell = (
                Text(f"{item.match_score:>3}", style=f"bold {PINK_PRIMARY if item.match_score >= 85 else (MINT_SUCCESS if item.match_score >= 70 else FG_SECONDARY)}")
                if item.match_score is not None
                else Text("  -", style=FG_DIM)
            )
            ats_txt = self._fmt_ats_pair(item.ats_score_before, item.ats_score_after)
            critic_txt = self._fmt_critic(item.critic_score)
            st_col = _STATUS_COLORS.get(item.status, FG_MUTED)
            table.add_row(
                (item.company or "-")[:14],
                item.title[:22],
                match_cell,
                Text(ats_txt, style=MINT_SUCCESS if item.ats_score_after is not None else FG_DIM),
                Text(critic_txt, style=PINK_PRIMARY if (item.critic_score or 0) >= 8.0 else (AMBER_WARNING if item.critic_score is not None else FG_DIM)),
                Text(item.status.replace("_", " ")[:12], style=st_col),
                key=str(idx),
            )

        if self._apply_items:
            if not self._selected_apply_id or all(i.job_id != self._selected_apply_id for i in self._apply_items):
                self._selected_apply_id = self._apply_items[0].job_id
            sel_idx = next((idx for idx, it in enumerate(self._apply_items) if it.job_id == self._selected_apply_id), 0)
            table.move_cursor(row=sel_idx)
        else:
            self._selected_apply_id = None
        self._render_apply_inspector()

    @on(DataTable.RowHighlighted, "#apply-table")
    def _on_apply_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.cursor_row is not None and 0 <= event.cursor_row < len(self._apply_items):
            self._selected_apply_id = self._apply_items[event.cursor_row].job_id
            self._render_apply_inspector()

    def _set_apply_tab(self, tab_id: ApplyTabId) -> None:
        self._apply_tab = tab_id
        for tid, _, bid in _APPLY_TABS:
            self.query_one(f"#{bid}", Button).variant = "primary" if tid == tab_id else "default"
        self._render_apply_inspector()

    def _render_apply_inspector(self) -> None:
        inspector = self.query_one("#apply-inspector", Static)
        item = self._selected_apply_item()
        if item is None:
            inspector.update(
                f"[{FG_MUTED}]No cached job postings or packets found yet.\n\n"
                f"Run a discovery crawl first to populate cached postings in [bold {FG_PRIMARY}]state/postings/[/].[/]"
            )
            return

        packet = self.backend.load_packet_view(item.job_id)
        header = (
            f"[bold {FG_PRIMARY}]{_esc(item.title)}[/]\n"
            f"[{FG_SECONDARY}]{_esc(item.company or 'Unknown company')}[/]  [{FG_DIM}]·[/]  "
            f"[{CYAN_ACCENT}]{_esc(item.location or item.country)}[/]  [{FG_DIM}]·[/]  "
            f"[{_STATUS_COLORS.get(item.status, FG_MUTED)}]{_esc(item.status.replace('_', ' '))}[/]\n"
        )
        last_err = self._apply_last_errors.get(item.job_id)
        safe_err = re.sub(r"(\\*)\[", r"\1\1\\[", last_err) if last_err else ""
        err_banner = (
            f"\n[bold {CORAL_ERROR}]✗ Last packet generation failed[/]\n"
            f"[{CORAL_ERROR}]{safe_err}[/]\n"
            if last_err
            else ""
        )
        if not packet.exists:
            inspector.update(
                header
                + err_banner
                + f"\n[{AMBER_WARNING}]No tailored packet generated yet for this posting.[/]\n\n"
                + f"[{FG_SECONDARY}]Press [bold {PINK_PRIMARY}]g[/] or click [bold {PINK_PRIMARY}]Generate (g)[/] to run the fact-locked Tailor + Critic pipeline.[/]\n"
                + (f"\n[{FG_DIM}]URL: {_esc(item.apply_url or item.url)}[/]" if (item.apply_url or item.url) else "")
            )
            return

        if self._apply_tab == "ats":
            body = self._format_ats_tab(packet)
        elif self._apply_tab == "critic":
            body = self._format_critic_tab(packet)
        elif self._apply_tab == "diff":
            body = self._format_diff_tab(packet)
        elif self._apply_tab == "letter":
            body = self._format_letter_tab(packet)
        else:
            body = self._format_qa_tab(packet)
        inspector.update(header + err_banner + "\n" + body)

    def _format_ats_tab(self, packet: PacketView) -> str:
        rep = packet.ats_report
        if not rep:
            return f"[{FG_MUTED}]No ATS report available in this packet.[/]"
        before = rep.get("ats_before") if isinstance(rep.get("ats_before"), dict) else {}
        after = rep.get("ats_after") if isinstance(rep.get("ats_after"), dict) else {}
        parse = rep.get("ats_parse") if isinstance(rep.get("ats_parse"), dict) else {}
        ver = rep.get("verification") if isinstance(rep.get("verification"), dict) else {}

        b_score = before.get("weighted_score")
        a_score = after.get("weighted_score")
        b_must = before.get("must_have_coverage")
        a_must = after.get("must_have_coverage")
        lines = [
            f"[bold {PINK_PRIMARY}]ATS Keyword Coverage[/]",
            *_kv_lines((
                ("Weighted", f"[bold {MINT_SUCCESS}]{b_score:.1f}% -> {a_score:.1f}%[/]" if isinstance(b_score, (int, float)) and isinstance(a_score, (int, float)) else "-"),
                ("Must-have", f"[{CYAN_ACCENT}]{b_must:.1f}% -> {a_must:.1f}%[/]" if isinstance(b_must, (int, float)) and isinstance(a_must, (int, float)) else "-"),
                ("Best round", f"[{FG_PRIMARY}]#{rep.get('best_round', 1)}[/]"),
            )),
        ]
        matched = after.get("covered_must_have") or after.get("matched_must_have") or []
        missing = after.get("missing_must_have") or []
        if matched:
            lines.append(f"[{FG_MUTED}]Matched    [/] [{MINT_SUCCESS}]{_esc(', '.join(str(x) for x in matched))}[/]")
        if missing:
            lines.append(f"[{FG_MUTED}]Gaps       [/] [{AMBER_WARNING}]{_esc(', '.join(str(x) for x in missing))}[/]")

        parse_ok = bool(parse.get("passed"))
        ver_ok = bool(ver.get("passed"))
        lines.extend([
            "",
            f"[bold {PINK_PRIMARY}]PDF Parseability & Fact Verification[/]",
            *_kv_lines((
                ("ATS Parse", f"[{MINT_SUCCESS}]PASS[/]" if parse_ok else f"[{CORAL_ERROR}]FAIL[/]"),
                ("Pages", f"[{FG_PRIMARY}]{parse.get('page_count', '-')}[/]"),
                ("Verifier", f"[{MINT_SUCCESS}]PASS[/]" if ver_ok else f"[{CORAL_ERROR}]FAIL[/]"),
            )),
        ])
        for issue in (parse.get("issues") or ()):
            lines.append(f"  [{AMBER_WARNING}]• {_esc(str(issue))}[/]")
        for issue in (ver.get("issues") or ()):
            if isinstance(issue, dict):
                sev = str(issue.get("severity") or "warning")
                col = CORAL_ERROR if sev == "error" else AMBER_WARNING
                lines.append(f"  [{col}]• \\[{_esc(str(issue.get('category') or ''))}] {_esc(str(issue.get('detail') or ''))}[/]")
        if packet.cv_pdf_path:
            lines.extend(["", f"[{FG_DIM}]CV PDF: {_esc(str(packet.cv_pdf_path))}[/]"])
        return "\n".join(lines)

    def _format_critic_tab(self, packet: PacketView) -> str:
        rep = packet.critic_report
        if not rep:
            return f"[{FG_MUTED}]No Critic report available in this packet.[/]"
        crit = rep.get("critique") if isinstance(rep.get("critique"), dict) else None
        if not crit:
            return f"[{FG_MUTED}]Adversarial Critic was skipped or did not run for this packet.[/]"
        verdict = str(crit.get("verdict") or "revise")
        v_col = MINT_SUCCESS if verdict == "pass" else AMBER_WARNING
        overall = crit.get("overall_score")
        overall_str = f"{overall:.1f}/10" if isinstance(overall, (int, float)) else "-"
        lines = [
            f"[bold {PINK_PRIMARY}]Adversarial Critic Verdict[/]",
            *_kv_lines((
                ("Verdict", f"[bold {v_col}]{verdict.upper()}[/]  ([{FG_PRIMARY}]{overall_str}[/])"),
                ("Human", f"[{FG_PRIMARY}]{crit.get('human_authenticity', '-')}/10[/]"),
                ("Voice", f"[{FG_PRIMARY}]{crit.get('voice_match', '-')}/10[/]"),
                ("Keywords", f"[{FG_PRIMARY}]{crit.get('keyword_naturalness', '-')}/10[/]"),
                ("Plausible", f"[{FG_PRIMARY}]{crit.get('claim_plausibility', '-')}/10[/]"),
                ("Specific", f"[{FG_PRIMARY}]{crit.get('specificity', '-')}/10[/]"),
            )),
        ]
        if summary := str(crit.get("summary") or "").strip():
            lines.extend(["", f"[bold {CYAN_ACCENT}]Summary[/]", f"[{FG_SECONDARY}]{_esc(summary)}[/]"])
        spans = crit.get("flagged_spans") or []
        if spans:
            lines.extend(["", f"[bold {AMBER_WARNING}]Flagged Spans ({len(spans)})[/]"])
            for sp in spans:
                if isinstance(sp, dict):
                    doc = _esc(str(sp.get("document") or "cv"))
                    cat = _esc(str(sp.get("tell_category") or "tell"))
                    quote = _esc(str(sp.get("quoted_text") or ""))
                    fix = _esc(str(sp.get("fix_instruction") or ""))
                    lines.append(f"  [{CORAL_ERROR}]• \\[{doc}/{cat}][/] \"{quote}\"\n    [{FG_MUTED}]Fix: {fix}[/]")
        rounds = rep.get("rounds") or []
        if rounds:
            lines.extend(["", f"[bold {PINK_PRIMARY}]GAN Rounds ({len(rounds)})[/]"])
            for r in rounds:
                if isinstance(r, dict):
                    rc = r.get("critique") if isinstance(r.get("critique"), dict) else None
                    c_str = f"{rc.get('overall_score', '-')}/10 ({rc.get('verdict', '-')})" if rc else "skipped"
                    kw = r.get("keyword_weighted_score")
                    kw_str = f"{kw:.1f}%" if isinstance(kw, (int, float)) else "-"
                    lines.append(f"  [{CYAN_ACCENT}]Round #{r.get('round_number', '?')}[/]  ATS={kw_str}  Critic={_esc(c_str)}")
        return "\n".join(lines)

    def _format_diff_tab(self, packet: PacketView) -> str:
        if not packet.cv_diff.strip():
            return f"[{FG_MUTED}]No CV diff recorded for this packet.[/]"
        lines = [f"[bold {PINK_PRIMARY}]Tailored CV Diff vs Master Dossier[/]", ""]
        for raw_line in packet.cv_diff.splitlines():
            escaped = _esc(raw_line)
            if raw_line.startswith(("+++", "---")):
                lines.append(f"[bold {PINK_PRIMARY}]{escaped}[/]")
            elif raw_line.startswith("@@"):
                lines.append(f"[{CYAN_ACCENT}]{escaped}[/]")
            elif raw_line.startswith("+"):
                lines.append(f"[{MINT_SUCCESS}]{escaped}[/]")
            elif raw_line.startswith("-"):
                lines.append(f"[{CORAL_ERROR}]{escaped}[/]")
            else:
                lines.append(f"[{FG_SECONDARY}]{escaped}[/]")
        return "\n".join(lines)

    def _format_letter_tab(self, packet: PacketView) -> str:
        lines = [f"[bold {PINK_PRIMARY}]Cover Letter[/]", ""]
        if packet.cover_letter_text:
            lines.append(f"[{FG_SECONDARY}]{_esc(packet.cover_letter_text)}[/]")
        elif packet.cover_letter_pdf_path is not None:
            lines.append(f"[{AMBER_WARNING}]Cover letter PDF exists, but plain text preview could not be extracted.[/]")
        else:
            lines.append(f"[{FG_MUTED}]No cover letter found in this packet.[/]")
        if packet.cover_letter_pdf_path is not None:
            lines.extend(["", f"[{FG_DIM}]PDF: {_esc(str(packet.cover_letter_pdf_path))}[/]"])
        return "\n".join(lines)

    def _format_qa_tab(self, packet: PacketView) -> str:
        if not packet.qa_answers:
            return f"[{FG_MUTED}]No screening Q&A answers in this packet.[/]"
        lines = [f"[bold {PINK_PRIMARY}]Screening Q&A ({len(packet.qa_answers)})[/]", ""]
        for idx, qa in enumerate(packet.qa_answers, start=1):
            q = _esc(str(qa.get("question") or ""))
            a = _esc(str(qa.get("answer") or ""))
            src = str(qa.get("source") or "generated")
            needs = bool(qa.get("needs_user_input")) or src == "needs_user_input"
            badge_col = AMBER_WARNING if needs else (MINT_SUCCESS if src == "qa_bank" else CYAN_ACCENT)
            lines.append(f"[bold {FG_PRIMARY}]{idx}. {q}[/]  [{badge_col}]\\[{_esc(src)}][/]")
            lines.append(f"   [{AMBER_WARNING if needs else FG_SECONDARY}]{a or '(Needs your manual answer)'}[/]\n")
        return "\n".join(lines)

    def _start_packet_generation(self) -> None:
        if self._is_generating_packet:
            self.notify("Packet generation is already running.", severity="warning")
            return
        item = self._selected_apply_item()
        if item is None:
            self.notify("Select a job posting first.", severity="warning")
            return
        self._is_generating_packet = True
        self._generating_apply_id = item.job_id
        self._apply_last_errors.pop(item.job_id, None)
        self.query_one("#btn-apply-generate", Button).disabled = True
        self._render_apply_inspector()
        self.set_status_pill(f"Tailoring {item.company or item.job_id[:8]}…", level="running")
        self.notify(f"Generating tailored packet for {item.title}…")
        target_id = item.job_id
        self.run_worker(
            lambda: self.backend.generate_packet(target_id, enable_critic=True),
            thread=True,
            exclusive=True,
            exit_on_error=False,
            name="apply-generate",
        )

    def _preview_selected_packet_pdfs(self) -> None:
        item = self._selected_apply_item()
        if item is None:
            self.notify("Select a job posting first.", severity="warning")
            return
        packet = self.backend.load_packet_view(item.job_id)
        opened: list[str] = []
        for label, pdf_path in (("CV", packet.cv_pdf_path), ("Cover Letter", packet.cover_letter_pdf_path)):
            if pdf_path is not None and self.backend.open_path_in_os(pdf_path):
                opened.append(label)
        if opened:
            self.notify(f"Opened {' & '.join(opened)} PDF in OS viewer.")
        else:
            self.notify("No PDFs found to preview. Generate a packet first (press 'g').", severity="warning")

    def _approve_selected_packet(self) -> None:
        item = self._selected_apply_item()
        if item is None:
            self.notify("Select a job posting first.", severity="warning")
            return
        res = self.backend.assisted_handoff(item.job_id)
        if res.qa_text:
            self.copy_to_clipboard(res.qa_text)
        parts: list[str] = ["Approved"]
        if res.url_opened:
            parts.append("opened apply URL")
        if res.folder_opened:
            parts.append("revealed packet folder")
        if res.qa_copied or res.qa_text:
            parts.append("copied Q&A")
        self._ok_refresh("Approved & handed off", " · ".join(parts))

    def _skip_selected_apply_item(self) -> None:
        item = self._selected_apply_item()
        if item is None:
            self.notify("Select a job posting first.", severity="warning")
            return
        try:
            self.backend.update_application_status(item.job_id, "withdrawn", note="Skipped in Apply Studio")
        except Exception as exc:
            self._fail_status("Skip failed", f"Could not skip application: {exc}")
            return
        self._ok_refresh("Marked withdrawn", f"Skipped {item.title}")

    # -- Application Tracker Board --

    def _selected_tracker_record(self) -> ApplicationRecord | None:
        if not self._tracker_records:
            return None
        if self._selected_tracker_id:
            for rec in self._tracker_records:
                if rec.job_id == self._selected_tracker_id:
                    return rec
        return self._tracker_records[0]

    def _populate_tracker_view(self) -> None:
        counts = self.backend.application_summary_counts()
        summary_stages = (
            ("Packet Ready", "packet_ready", CYAN_ACCENT),
            ("Approved", "approved", PINK_PRIMARY),
            ("Submitted", "submitted", MINT_SUCCESS),
            ("Interviewing", "interviewing", ORCHID_ACCENT),
            ("Offer", "offer", MINT_SUCCESS),
            ("Rejected", "rejected", CORAL_ERROR),
        )
        pills = [
            f"[{FG_MUTED}]{label}[/] [bold {col}]{counts.get(key, 0)}[/]"
            for label, key, col in summary_stages
        ]
        total = len(self.snapshot.applications)
        self.query_one("#tracker-summary", Static).update(
            f"[bold {FG_PRIMARY}]Total {total}[/]  [{FG_DIM}]|[/]  " + f"  [{FG_DIM}]·[/]  ".join(pills)
        )

        query_tokens = self.query_one("#tracker-filter", Input).value.strip().lower().split()
        status_sel = self.query_one("#tracker-status-filter", Select).value
        status_filter = str(status_sel) if status_sel in APPLICATION_STATUSES else "all"

        filtered = [
            rec
            for rec in self.snapshot.applications
            if (status_filter == "all" or rec.status == status_filter)
            and (
                not query_tokens
                or all(
                    t in f"{rec.company} {rec.title} {rec.country} {rec.status} {rec.ats_platform} {' '.join(rec.notes)}".lower()
                    for t in query_tokens
                )
            )
        ]
        self._tracker_records = filtered
        table = self.query_one("#tracker-table", DataTable)
        table.clear()
        for idx, rec in enumerate(filtered):
            st_col = _STATUS_COLORS.get(rec.status, FG_MUTED)
            table.add_row(
                (rec.company or "-")[:14],
                rec.title[:22],
                Text(rec.status.replace("_", " ")[:14], style=f"bold {st_col}"),
                str(rec.match_score) if rec.match_score is not None else "-",
                self._fmt_ats_pair(rec.ats_score_before, rec.ats_score_after),
                self._fmt_critic(rec.critic_score),
                rec.updated_at.replace("T", " ")[:10],
                key=str(idx),
            )
        if filtered:
            if not self._selected_tracker_id or all(r.job_id != self._selected_tracker_id for r in filtered):
                self._selected_tracker_id = filtered[0].job_id
            sel_idx = next((idx for idx, r in enumerate(filtered) if r.job_id == self._selected_tracker_id), 0)
            table.move_cursor(row=sel_idx)
        else:
            self._selected_tracker_id = None
        self._render_tracker_detail()

    @on(Input.Changed, "#tracker-filter")
    def _on_tracker_filter_changed(self, _event: Input.Changed) -> None:
        self._populate_tracker_view()

    @on(Select.Changed, "#tracker-status-filter")
    def _on_tracker_status_filter_changed(self, _event: Select.Changed) -> None:
        self._populate_tracker_view()

    @on(DataTable.RowHighlighted, "#tracker-table")
    def _on_tracker_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.cursor_row is not None and 0 <= event.cursor_row < len(self._tracker_records):
            self._selected_tracker_id = self._tracker_records[event.cursor_row].job_id
            self._render_tracker_detail()

    def _render_tracker_detail(self) -> None:
        detail = self.query_one("#tracker-detail", Static)
        rec = self._selected_tracker_record()
        if rec is None:
            detail.update(
                f"[{FG_MUTED}]No matching tracked applications.\n\n"
                f"Generate or approve a packet in [bold {PINK_PRIMARY}]Apply Studio (8)[/] to start tracking.[/]"
            )
            return
        st_col = _STATUS_COLORS.get(rec.status, FG_MUTED)
        lines = [
            f"[bold {FG_PRIMARY}]{_esc(rec.title)}[/]",
            f"[{FG_SECONDARY}]{_esc(rec.company or 'Unknown company')}[/]  [{FG_DIM}]·[/]  "
            f"[{CYAN_ACCENT}]{_esc(rec.country)}[/]  [{FG_DIM}]·[/]  [{FG_MUTED}]{_esc(rec.ats_platform)}[/]",
            "",
            *_kv_lines((
                ("Status", f"[bold {st_col}]{_esc(rec.status.replace('_', ' '))}[/]"),
                ("Match", f"[bold {PINK_PRIMARY}]{rec.match_score}[/]" if rec.match_score is not None else "-"),
                ("ATS Score", f"[{MINT_SUCCESS}]{self._fmt_ats_pair(rec.ats_score_before, rec.ats_score_after)}[/]"),
                ("Critic", f"[{PINK_PRIMARY}]{self._fmt_critic(rec.critic_score)}[/]"),
                ("Updated", f"[{FG_PRIMARY}]{_esc(rec.updated_at.replace('T', ' ')[:19])}[/]"),
                ("Submitted", f"[{MINT_SUCCESS}]{_esc(rec.submitted_at.replace('T', ' ')[:19])}[/]" if rec.submitted_at else f"[{FG_DIM}]Not yet[/]"),
            )),
            "",
            f"[bold {FG_PRIMARY}]URL[/]",
            f"[underline {CYAN_ACCENT}]{_esc(rec.url)}[/]",
        ]
        if rec.ghost_warnings:
            lines.extend(["", f"[bold {AMBER_WARNING}]Ghost Job Warnings ({len(rec.ghost_warnings)})[/]"])
            for w in rec.ghost_warnings:
                lines.append(f"  [{AMBER_WARNING}]! {_esc(w)}[/]")
        if rec.notes:
            lines.extend(["", f"[bold {PINK_PRIMARY}]Notes ({len(rec.notes)})[/]"])
            for note in rec.notes:
                lines.append(f"  [{FG_SECONDARY}]• {_esc(note)}[/]")
        if rec.history:
            lines.extend(["", f"[bold {CYAN_ACCENT}]Status History[/]"])
            for tr in reversed(rec.history[-8:]):
                frm = f"{tr.from_status} -> " if tr.from_status else ""
                note_sfx = f"  [{FG_MUTED}]({_esc(tr.note)})[/]" if tr.note else ""
                lines.append(
                    f"  [{FG_DIM}]{_esc(tr.at.replace('T', ' ')[:16])}[/]  "
                    f"[{FG_SECONDARY}]{_esc(frm)}{_esc(tr.to_status)}[/]{note_sfx}"
                )
        lines.extend(["", f"[{FG_DIM}]Press 'u' to update status or 'n' to add a note.[/]"])
        detail.update("\n".join(lines))

    def _open_tracker_status_modal(self) -> None:
        rec = self._selected_tracker_record()
        if rec is None:
            self.notify("Select a tracked application first.", severity="warning")
            return

        def _on_close(result: tuple[ApplicationStatus, str] | None) -> None:
            if result is None:
                return
            new_status, note = result
            try:
                self.backend.update_application_status(rec.job_id, new_status, note=note)
            except Exception as exc:
                self._fail_status("Status update failed", f"Could not update status: {exc}")
                return
            self._ok_refresh(f"Status: {new_status}", f"Updated {rec.title} -> {new_status.replace('_', ' ')}")

        self.push_screen(StatusUpdateModal(rec), _on_close)

    def _open_tracker_note_modal(self) -> None:
        rec = self._selected_tracker_record()
        if rec is None:
            self.notify("Select a tracked application first.", severity="warning")
            return

        def _on_close(note: str | None) -> None:
            if not note:
                return
            try:
                self.backend.add_application_note(rec.job_id, note)
            except Exception as exc:
                self._fail_status("Note failed", f"Could not add note: {exc}")
                return
            self._ok_refresh("Note added", f"Added note to {rec.title}")

        self.push_screen(NoteModal(rec), _on_close)

    def _open_selected_tracker_in_apply(self) -> None:
        rec = self._selected_tracker_record()
        if rec is None:
            self.notify("Select a tracked application first.", severity="warning")
            return
        self._selected_apply_id = rec.job_id
        self.switch_view("apply")

    # -- Background Worker Callbacks --

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        handlers = {
            "crawl-run": self._handle_crawl_worker,
            "doctor-network": self._handle_doctor_worker,
            "deliver-op": self._handle_deliver_worker,
            "apply-generate": self._handle_apply_generate_worker,
        }
        if fn := handlers.get(event.worker.name or ""):
            fn(event.worker)

    def _handle_crawl_worker(self, worker: Worker[Any]) -> None:
        log = self.query_one("#discover-log", RichLog)
        if worker.state == WorkerState.SUCCESS:
            self._is_running_crawl = False
            res = cast(RunResult, worker.result)
            self._last_run_jobs = [selected_job_to_entry(j, status="dry-run" if res.dry_run else "matched") for j in res.artifact.selected_jobs]
            for a in res.artifact.sources:
                col = CORAL_ERROR if a.status in {"error", "blocked"} else (MINT_SUCCESS if a.status == "ok" else AMBER_WARNING)
                log.write(f"  [{CYAN_ACCENT}]{a.id}[/] [{a.country}]: [{col}]{a.status}[/] · fetched={a.fetched_count} new={a.new_count}{f' ({a.warning})' if a.warning else ''}")
            n = len(res.artifact.selected_jobs)
            log.write(f"[bold {MINT_SUCCESS}]✓ Completed: {n} matched jobs.[/]")
            if res.delivery_result is not None:
                d_col = MINT_SUCCESS if res.delivery_result.delivered else CORAL_ERROR
                log.write(f"  Delivery ({res.delivery_result.record.channel}): [{d_col}]{res.delivery_result.record.status}[/]")
            self._ok_refresh(f"Done · {n} matches", f"Crawl complete: {n} matched jobs.")
        elif worker.state == WorkerState.ERROR:
            self._is_running_crawl = False
            log.write(f"[bold {CORAL_ERROR}]✗ Crawl failed: {worker.error}[/]")
            self._fail_status("Crawl failed", f"Crawl failed: {worker.error}")

    def _handle_doctor_worker(self, worker: Worker[Any]) -> None:
        if worker.state == WorkerState.SUCCESS:
            checks = cast(list[DoctorCheck], worker.result)
            self._render_doctor_table(checks)
            errors = sum(1 for c in checks if c.status == "error")
            self.set_status_pill(f"Doctor: {errors} errors" if errors else "Doctor: all checks ok", level="error" if errors else "ok")
            self.notify("Network doctor checks finished.")
        elif worker.state == WorkerState.ERROR:
            self._fail_status("Doctor error", f"Doctor failed: {worker.error}")

    def _handle_deliver_worker(self, worker: Worker[Any]) -> None:
        if worker.state == WorkerState.SUCCESS:
            raw = worker.result
            results: list[DeliveryResult] = [] if raw is None else ([raw] if isinstance(raw, DeliveryResult) else list(raw))
            self._refresh_all_views()
            if not results:
                self.set_status_pill("Nothing to deliver", level="ok")
                self.notify("No pending deliveries found.")
            elif all(r.delivered for r in results):
                self.set_status_pill(f"Delivered ({len(results)})", level="ok")
                self.notify(f"Delivered {len(results)} digest(s) successfully.")
            else:
                self.set_status_pill("Delivery partial", level="warn")
                self.notify("Some delivery chunks failed. Check the Deliveries view.", severity="warning")
        elif worker.state == WorkerState.ERROR:
            self._fail_status("Delivery failed", f"Delivery error: {worker.error}")

    def _handle_apply_generate_worker(self, worker: Worker[Any]) -> None:
        if worker.state not in (WorkerState.SUCCESS, WorkerState.ERROR, WorkerState.CANCELLED):
            return
        failed_id = self._generating_apply_id or self._selected_apply_id
        self._is_generating_packet = False
        self._generating_apply_id = None
        self.query_one("#btn-apply-generate", Button).disabled = False
        if worker.state == WorkerState.SUCCESS:
            res = cast(ApplicationPacketResult, worker.result)
            self._apply_last_errors.pop(res.job_id, None)
            self._selected_apply_id = res.job_id
            self._ok_refresh(
                f"Packet ready · ATS {res.ats_after.weighted_score:.0f}%",
                f"Generated packet for {res.job_id} (round {res.best_round})",
            )
        elif worker.state == WorkerState.ERROR:
            toast_msg, detail_msg = _format_packet_error(worker.error, self.snapshot.secrets)
            if failed_id:
                self._apply_last_errors[failed_id] = detail_msg
            self._render_apply_inspector()
            self._fail_status("Packet failed", toast_msg)
        elif worker.state == WorkerState.CANCELLED:
            self.set_status_pill("Cancelled", level="warn")


def launch_tui(
    *, paths: AppPaths | None = None, services: CLIServices | None = None,
    env: Mapping[str, str] | None = None, home: Path | None = None,
) -> None:
    """Launch the interactive PashasJobAgent Textual application."""
    PashasJobAgentApp(paths=paths, services=services, env=env, home=home).run()
