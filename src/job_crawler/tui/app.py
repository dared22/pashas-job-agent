"""Full-screen OpenCode-inspired Textual application for PashasJobAgent."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.command import Hit, Hits, Provider
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button, ContentSwitcher, DataTable, Input, ListItem, ListView, RichLog, Select, Static, Switch,
)
from textual.worker import Worker, WorkerState

from job_crawler import __version__
from job_crawler.cli.app import CLIServices, DeliverOptions, RunOptions, RunResult, ScheduleFormat
from job_crawler.cli.components import DoctorCheck
from job_crawler.config.paths import AppPaths
from job_crawler.models.delivery import DeliveryChannelType, DeliveryRecord, DeliveryResult
from job_crawler.models.profile import (
    CandidateInfo, CandidateProfile, DeliveryConfig, GeographyConfig, HardGatesConfig,
    LimitsConfig, TrackConfig, normalize_country_code,
)
from job_crawler.models.source import (
    ATSBoardsConfig, BindeleddetSourceConfig, BoardTarget, BraveSearchConfig,
    FinnSourceConfig, LinkedInStagingConfig, SourcesConfig,
)
from job_crawler.tui.backend import (
    JobEntry, TUIBackend, TUIStateSnapshot, copy_text_to_system_clipboard,
    open_url_in_browser, selected_job_to_entry, split_csv as _split_csv,
)
from job_crawler.tui.modals import (
    BoardModal, CVOnboardingModal, HelpModal, ModelPickerModal, TelegramSetupModal, TrackModal, _field_row,
)
from job_crawler.tui.theme import (
    AMBER_WARNING, APP_CSS, CORAL_ERROR, CYAN_ACCENT, FG_DIM, FG_MUTED, FG_PRIMARY,
    FG_SECONDARY, MINT_SUCCESS, ORCHID_ACCENT, PASHAS_THEME, PINK_PRIMARY, render_brand_logo,
)

ViewId = Literal["home", "discover", "sources", "profile", "deliveries", "doctor", "schedule"]
VIEW_ORDER: tuple[ViewId, ...] = ("home", "discover", "sources", "profile", "deliveries", "doctor", "schedule")
VIEW_LABELS: dict[ViewId, str] = {
    "home": "Home", "discover": "Discover", "sources": "Sources", "profile": "Profile",
    "deliveries": "Deliveries", "doctor": "Doctor", "schedule": "Schedule",
}
_COMPACT_LABELS: dict[ViewId, str] = {
    "home": "Home", "discover": "Disc", "sources": "Src", "profile": "Prof",
    "deliveries": "Deliv", "doctor": "Doc", "schedule": "Sched",
}


@dataclass(frozen=True)
class _HomeSuggestion:
    kind: Literal["action", "job"]
    key: str
    label: str
    detail: str
    keywords: str
    job: JobEntry | None = None


_BASE_HOME_ACTIONS: tuple[_HomeSuggestion, ...] = (
    _HomeSuggestion("action", "run", "Run discovery crawl", "Fetch sources, score roles, and send digest", "run crawl start discover fetch jobs"),
    _HomeSuggestion("action", "dry", "Run dry-run preview", "Score listings without saving or sending", "dry preview test simulate crawl"),
    _HomeSuggestion("action", "model", "Switch LLM model", "Pick DeepSeek, Qwen, Kimi, GLM, or OpenAI", "model switch llm openrouter deepseek qwen kimi glm minimax china gpt claude gemini"),
    _HomeSuggestion("action", "telegram", "Configure Telegram bot", "Guided @BotFather setup, detect Chat ID & test ping", "telegram bot botfather chat id notify alerts setup"),
    _HomeSuggestion("action", "sources", "Sources manager", "Configure FINN.no, Bindeleddet, ATS & Brave", "sources finn bindeleddet greenhouse lever brave linkedin boards"),
    _HomeSuggestion("action", "profile", "Profile & role tracks", "Edit countries, seniority, gates & tracks", "profile tracks countries seniority gates keywords"),
    _HomeSuggestion("action", "cv", "CV onboarding wizard", "Generate tracks and sources from your CV", "cv onboard init wizard resume pdf"),
    _HomeSuggestion("action", "deliveries", "Deliveries & history", "Inspect digests and retry Telegram chunks", "deliveries telegram digest retry history outbox"),
    _HomeSuggestion("action", "doctor", "Doctor & API keys", "Run health checks and manage .env keys", "doctor health network env keys settings token openai telegram"),
    _HomeSuggestion("action", "schedule", "Schedule automation", "Generate cron or macOS launchd snippets", "schedule cron launchd automation timer"),
)

_ENV_FIELDS: tuple[tuple[str, str, str, bool], ...] = (
    ("Model", "env-openai-model", "gpt-4o-mini", False),
    ("Base URL", "env-openai-base", "Optional OpenAI-compatible URL", False),
    ("OpenAI key", "env-openai-key", "Leave blank to keep existing key", True),
    ("OpenRouter key", "env-openrouter-key", "sk-or-v1-... (DeepSeek, Qwen, Kimi)", True),
    ("Telegram token", "env-tg-token", "Leave blank to keep existing token", True),
    ("Telegram chat", "env-tg-chat", "Numeric chat or channel ID", False),
    ("Brave API key", "env-brave-key", "Optional Brave Search API key", True),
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


class PashasCommandProvider(Provider):
    """Fuzzy Ctrl+P command palette actions for PashasJobAgent."""

    def _actions(self) -> list[tuple[str, str, Callable[[], Any]]]:
        app = cast("PashasJobAgentApp", self.app)
        return [
            ("Run Discovery Crawl", "Discover & verify fresh jobs across enabled sources", app.action_start_run),
            ("Run Dry-Run Preview", "Discover & score jobs without modifying ledger or sending", app.action_start_dry_run),
            ("Go to Home", "OpenCode-style hero hub & quick search bar", lambda: app.switch_view("home")),
            ("Go to Discover & Results", "Browse matched jobs, scores, and live crawl logs", lambda: app.switch_view("discover")),
            ("Go to Sources Manager", "Configure FINN.no, Bindeleddet, Greenhouse, Lever, Brave", lambda: app.switch_view("sources")),
            ("Go to Profile & Tracks", "Edit target countries, tracks, hard gates, and CV onboarding", lambda: app.switch_view("profile")),
            ("Go to Deliveries & History", "Inspect digest history and retry pending Telegram sends", lambda: app.switch_view("deliveries")),
            ("Go to Doctor & Settings", "Run health checks and edit API keys (.env)", lambda: app.switch_view("doctor")),
            ("Go to Schedule Generator", "Generate cron or macOS launchd automation snippets", lambda: app.switch_view("schedule")),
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

        hints = "   ".join(f"[bold {FG_PRIMARY}]{k}[/] [{FG_MUTED}]{d}[/]" for k, d in (
            ("1-7", "views"), ("tab", "next"), ("ctrl+p", "commands"), ("m", "model"),
            ("t", "telegram"), ("r", "run"), ("?", "help"), ("ctrl+q", "quit"),
        ))
        yield Static(f"[bold {PINK_PRIMARY}]PashasJobAgent[/] [{FG_DIM}]v{__version__}[/]  [{FG_DIM}]|[/]  {hints}", id="bottom-bar")

    def _compose_home_view(self) -> ComposeResult:
        with Vertical(id="view-home"):
            with Vertical(id="home-hero"):
                yield Static(render_brand_logo(100), id="home-logo")
                yield Static("Automated job discovery, LLM scoring, and digest delivery", id="home-subtitle")
                with Vertical(id="home-command-card"):
                    with Horizontal(id="home-search-row"):
                        yield Static("›", id="home-search-prompt")
                        yield Input(placeholder='Search jobs or run a command (e.g. "run", "finn", "deepseek", "doctor")', id="home-search-input")
                    yield Static(self._render_home_meta_bar(), id="home-meta-bar")
                with Vertical(id="home-results-panel"):
                    yield ListView(id="home-results-list")
                yield Static(self._render_home_quick_stats(), id="home-quick-stats")

    def _compose_discover_view(self) -> ComposeResult:
        with Vertical(id="view-discover", classes="view-container"):
            yield _view_header(
                "Discover",
                Button("Dry Run", id="btn-run-dry"), Button("Deliver", id="btn-run-deliver"),
                Button("Digest", id="btn-toggle-digest"), Button("Open URL", id="btn-open-url"),
                Button("Run Crawl", id="btn-run-full", variant="primary"),
            )
            with Horizontal(classes="field-row"):
                yield Input(placeholder="Filter jobs by title, company, location, source, or track...", id="discover-filter", classes="field-input")
                yield Static("Max LLM", classes="field-sub-label")
                yield Input(value="", placeholder="auto", id="discover-max-ext", classes="field-input-xs")
                yield Static("Terminal only", classes="field-sub-label")
                yield Switch(value=False, id="discover-terminal-only")
            with Horizontal(classes="split-horizontal"):
                with Vertical(classes="split-left"):
                    yield DataTable(id="discover-table", cursor_type="row")
                with VerticalScroll(classes="split-right detail-scroll"):
                    yield Static(f"[{FG_MUTED}]Select a job row or press [bold {PINK_PRIMARY}]Run Crawl[/] to discover fresh roles.[/]", id="discover-detail")
            yield RichLog(id="discover-log", classes="log-box", markup=True, wrap=True)

    def _compose_sources_view(self) -> ComposeResult:
        with VerticalScroll(id="view-sources", classes="view-container"):
            yield _view_header("Sources Manager  [dim](sources.yaml)[/]", Button("Reload", id="btn-sources-reload"), Button("Save sources.yaml", id="btn-sources-save", variant="primary"))
            with Horizontal(classes="grid-row"):
                with Vertical(classes="grid-col-wide"):
                    with Vertical(classes="accent-card"):
                        with Horizontal(classes="card-header"):
                            yield Static("FINN.no  [dim]Norway public job search[/]", classes="section-heading")
                            yield Static("Enabled", classes="switch-label")
                            yield Switch(value=True, id="src-finn-enabled")
                        yield _field_row(
                            "Country (ISO-2)",
                            Input(value="NO", id="src-finn-country", classes="field-input-xs"),
                            Static("Max queries", classes="field-sub-label"), Input(value="6", id="src-finn-max-queries", classes="field-input-xs"),
                            Static("Pages", classes="field-sub-label"), Input(value="1", id="src-finn-max-pages", classes="field-input-xs"),
                        )
                        yield _field_row("Search queries", Input(placeholder="Comma-separated (blank auto-derives from profile tracks)", id="src-finn-queries", classes="field-input"), tight=True)
                with Vertical(classes="grid-col-narrow"):
                    with Vertical(classes="card"):
                        for title, sid in (("Bindeleddet.no  [dim]NTNU[/]", "src-bind-enabled"), ("Brave Search  [dim]Web[/]", "src-brave-enabled")):
                            with Horizontal(classes="card-header"):
                                yield Static(title, classes="section-heading")
                                yield Static("Enabled", classes="switch-label")
                                yield Switch(value=True, id=sid)
                        with Horizontal(classes="field-row-tight"):
                            yield Static("Queries", classes="switch-label")
                            yield Input(value="12", id="src-brave-max-queries", classes="field-input-xs")
                            yield Static("Per query", classes="field-sub-label")
                            yield Input(value="10", id="src-brave-max-results", classes="field-input-xs")
            with Horizontal(classes="grid-row"):
                for col_cls, title, prefix in (("grid-col-left", "Greenhouse ATS", "gh"), ("grid-col-right", "Lever ATS", "lever")):
                    with Vertical(classes=col_cls):
                        with Vertical(classes="card"):
                            with Horizontal(classes="card-header"):
                                yield Static(title, classes="section-heading")
                                with Horizontal(classes="toolbar"):
                                    yield Switch(value=True, id=f"src-{prefix}-enabled")
                                    yield Button("+ Add", id=f"btn-{prefix}-add")
                                    yield Button("Remove", id=f"btn-{prefix}-remove")
                            yield DataTable(id=f"src-{prefix}-table", cursor_type="row", classes="embedded-table")
            with Vertical(classes="card"):
                with Horizontal(classes="card-header"):
                    yield Static("LinkedIn Staging  [dim]Local JSON candidates file[/]", classes="section-heading")
                    yield Static("Enabled", classes="switch-label")
                    yield Switch(value=False, id="src-li-enabled")
                yield _field_row(
                    "Staging path",
                    Input(value="state/linkedin_candidates.json", id="src-li-path", classes="field-input"),
                    Static("Max age (h)", classes="field-sub-label"), Input(value="24", id="src-li-max-age", classes="field-input-xs"),
                    tight=True,
                )

    def _compose_profile_view(self) -> ComposeResult:
        with VerticalScroll(id="view-profile", classes="view-container"):
            yield _view_header(
                "Profile & Role Tracks  [dim](profile.yaml)[/]",
                Button("CV Onboarding", id="btn-cv-onboarding"), Button("Telegram Setup", id="btn-setup-telegram-prof"),
                Button("Reload", id="btn-profile-reload"), Button("Save profile.yaml", id="btn-profile-save", variant="primary"),
            )
            with Horizontal(classes="grid-row"):
                with Vertical(classes="grid-col-wide"):
                    with Vertical(classes="accent-card"):
                        yield Static("Candidate & Target Markets", classes="section-heading")
                        for lbl, wid, ph, tight in (
                            ("Name", "prof-name", "Optional", False),
                            ("Summary", "prof-summary", "", False),
                            ("Primary countries", "prof-primary-countries", "NO, NL, CH, IE", False),
                            ("Secondary countries", "prof-secondary-countries", "UK, DE, SE", False),
                            ("Preferred cities", "prof-cities", "oslo, amsterdam, zurich, dublin", False),
                            ("Seniority targets", "prof-seniority", "internship, graduate, junior", True),
                        ):
                            yield _field_row(lbl, Input(placeholder=ph, id=wid, classes="field-input"), tight=tight)
                with Vertical(classes="grid-col-narrow"):
                    with Vertical(classes="card"):
                        yield Static("Delivery, Limits & Hard Gates", classes="section-heading")
                        yield _field_row("Delivery", Select([("Telegram", "telegram"), ("Terminal", "terminal")], value="telegram", allow_blank=False, id="prof-delivery"), label_cls="field-label-sm")
                        yield _field_row("Max results", Input(value="12", id="prof-max-results", classes="field-input-xs"), Static("Per co.", classes="field-sub-label"), Input(value="2", id="prof-max-company", classes="field-input-xs"), label_cls="field-label-sm")
                        yield _field_row("Max years", Input(value="3", id="prof-max-years", classes="field-input-xs"), Static("Stale d.", classes="field-sub-label"), Input(value="45", id="prof-max-stale", classes="field-input-xs"), label_cls="field-label-sm")
                        for lbl, sid, val in _PROF_SWITCHES:
                            yield _switch_row(lbl, sid, val)
            with Vertical(classes="card"):
                with Horizontal(classes="card-header"):
                    yield Static("Role Tracks", classes="section-heading")
                    with Horizontal(classes="toolbar"):
                        yield Button("+ Add Track", id="btn-track-add")
                        yield Button("Edit Selected", id="btn-track-edit")
                        yield Button("Delete", id="btn-track-delete")
                yield DataTable(id="prof-tracks-table", cursor_type="row")

    def _compose_deliveries_view(self) -> ComposeResult:
        with Vertical(id="view-deliveries", classes="view-container"):
            yield _view_header(
                "Deliveries & Digest History",
                Button("Telegram Setup", id="btn-setup-telegram-deliv"), Button("Refresh", id="btn-deliv-refresh"),
                Button("Send Latest", id="btn-deliv-latest"), Button("Retry Pending", id="btn-deliv-retry", variant="primary"),
            )
            with Horizontal(classes="split-horizontal"):
                with Vertical(classes="split-left"):
                    yield DataTable(id="deliveries-table", cursor_type="row")
                with VerticalScroll(classes="split-right detail-scroll"):
                    yield Static("", id="deliveries-detail")

    def _compose_doctor_view(self) -> ComposeResult:
        with Vertical(id="view-doctor", classes="view-container"):
            yield _view_header(
                "Doctor & API Settings  [dim](.env)[/]",
                Button("Switch Model", id="btn-switch-model"), Button("Telegram Setup", id="btn-setup-telegram-doc"),
                Button("Local Checks", id="btn-doc-local"), Button("Check Network", id="btn-doc-network", variant="primary"),
            )
            with Horizontal(classes="split-horizontal"):
                with Vertical(classes="split-even-left"):
                    yield DataTable(id="doctor-table", cursor_type="row")
                with VerticalScroll(classes="split-even-right env-scroll"):
                    yield Static("Credentials & Runtime Settings", classes="section-heading")
                    yield Static("", id="env-path-label", classes="section-caption")
                    for lbl, wid, ph, is_pw in _ENV_FIELDS:
                        yield _field_row(lbl, Input(placeholder=ph, password=is_pw, id=wid, classes="field-input"), tight=True, label_cls="field-label-sm")
                    with Horizontal(classes="modal-actions"):
                        yield Button("Save to .env (0600)", id="btn-env-save", variant="primary")

    def _compose_schedule_view(self) -> ComposeResult:
        with Vertical(id="view-schedule", classes="view-container"):
            yield _view_header(
                "Schedule Automation",
                Horizontal(
                    Button("Cron", id="btn-sched-cron", variant="primary", classes="seg-btn"),
                    Button("macOS launchd", id="btn-sched-launchd", classes="seg-btn"),
                    classes="seg-group",
                ),
                Button("Copy Snippet", id="btn-sched-copy", variant="primary"),
            )
            yield _field_row(
                "Cron expression",
                Input(value="0 8 * * 1", placeholder="minute hour day month weekday (e.g. 0 8 * * 1)", id="sched-cron-input", classes="field-input"),
                Button("Generate", id="btn-sched-generate", classes="inline-btn"),
            )
            with VerticalScroll(classes="code-scroll"):
                yield Static("", id="sched-output")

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
                f"[bold {PINK_PRIMARY}]PJA[/]" if width < 114 else f"[bold {FG_PRIMARY}]Pashas[/][bold {PINK_PRIMARY}]JobAgent[/]"
            )
            labels = _COMPACT_LABELS if width < 108 else VIEW_LABELS
            for idx, vid in enumerate(VIEW_ORDER, start=1):
                self.query_one(f"#nav-{vid}", Button).label = f"{idx} {labels[vid]}"
        except Exception:
            pass

    def _idle_status_text(self) -> str:
        if self.snapshot.profile is None:
            return f"Setup needed · v{__version__}"
        return f"Ready · {len(self.snapshot.enabled_source_names)} sources"

    def set_status_pill(self, text: str, *, level: Literal["default", "running", "ok", "warn", "error"] = "default") -> None:
        pill = self.query_one("#status-pill-box", Static)
        pill.remove_class("running", "ok", "warn", "error")
        if level != "default":
            pill.add_class(level)
        pill.update(text)

    def _render_home_meta_bar(self) -> str:
        snap = self.snapshot
        model, provider = snap.secrets.openai_model or "gpt-4o-mini", snap.secrets.effective_llm_provider()
        key_warn = "" if snap.secrets.has_llm else f"  [{CORAL_ERROR}]No {provider} key[/]"
        channel = snap.profile.delivery.default_channel.title() if snap.profile else "Terminal"
        src_count = len(snap.enabled_source_names)
        srcs = f"{src_count} active sources" if src_count else "No sources"
        return f"[{CYAN_ACCENT}]{model}[/] [{FG_DIM}]via[/] [{FG_SECONDARY}]{provider}[/]  [{FG_DIM}]·[/]  [{AMBER_WARNING}]{channel}[/]  [{FG_DIM}]·[/]  [{MINT_SUCCESS}]{srcs}[/]{key_warn}"

    def _render_home_quick_stats(self) -> str:
        snap = self.snapshot
        tracks = len(snap.profile.tracks) if snap.profile else 0
        countries = ", ".join(snap.profile.geography.primary_countries) if snap.profile else "Not configured"
        pending = sum(1 for d in snap.deliveries if d.status != "delivered")
        p_str = f"  [{FG_DIM}]·[/]  [{AMBER_WARNING}]{pending} pending delivery[/]" if pending else ""
        return (
            f"[{FG_MUTED}]Tracks[/] [bold {FG_PRIMARY}]{tracks}[/]  [{FG_DIM}]·[/]  "
            f"[{FG_MUTED}]Markets[/] [{CYAN_ACCENT}]{countries}[/]  [{FG_DIM}]·[/]  "
            f"[{FG_MUTED}]Tracked jobs[/] [bold {FG_PRIMARY}]{len(self._all_known_jobs())}[/]{p_str}"
        )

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
            self.set_status_pill(self._idle_status_text())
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

    # -- Home Quick Command & Job Search Bar --

    def _rebuild_home_suggestions(self, query: str) -> None:
        cleaned = query.strip().lower()
        if not cleaned:
            suggestions: list[_HomeSuggestion] = list(_BASE_HOME_ACTIONS[:6])
        else:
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
            lv.append(ListItem(Static(f"[{FG_MUTED}]No matching commands or tracked jobs for {query!r}. Press Enter to filter Discover.[/]")))
            return
        for item in suggestions:
            acc, pre = (PINK_PRIMARY, "▸") if item.kind == "action" else (CYAN_ACCENT, "·")
            lv.append(ListItem(Static(f"[{acc}]{pre}[/] [bold {FG_PRIMARY}]{item.label[:24]:<24}[/]  [{FG_MUTED}]{item.detail[:52]}[/]")))

    @on(Input.Changed, "#home-search-input")
    def _on_home_search_changed(self, event: Input.Changed) -> None:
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
        self.query_one("#home-search-input", Input).value = ""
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

    # -- Button Dispatch --

    def _set_schedule_format(self, fmt: ScheduleFormat) -> None:
        self._schedule_format = fmt
        self.query_one("#btn-sched-cron", Button).variant = "primary" if fmt == "cron" else "default"
        self.query_one("#btn-sched-launchd", Button).variant = "primary" if fmt == "launchd" else "default"
        self._refresh_schedule_preview()

    def _reload_with_notice(self, msg: str) -> None:
        self._refresh_all_views()
        self.notify(msg)

    @on(Button.Pressed)
    def _on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid.startswith("nav-") and bid[4:] in VIEW_ORDER:
            self.switch_view(cast(ViewId, bid[4:]))
            return
        dispatch: dict[str, Callable[[], None]] = {
            "btn-run-full": self.action_start_run,
            "btn-run-dry": self.action_start_dry_run,
            "btn-run-deliver": self.action_send_latest_digest,
            "btn-toggle-digest": lambda: (setattr(self, "_digest_view_mode", not self._digest_view_mode), self._render_discover_detail()),
            "btn-open-url": lambda: self._open_job_url(self._selected_job.url) if self._selected_job else self.notify("Select a job first.", severity="warning"),
            "btn-sources-reload": lambda: self._reload_with_notice("Reloaded sources.yaml"),
            "btn-sources-save": self._save_sources_from_form,
            "btn-gh-add": lambda: self._open_board_modal("greenhouse"),
            "btn-gh-remove": lambda: self._remove_selected_board("greenhouse"),
            "btn-lever-add": lambda: self._open_board_modal("lever"),
            "btn-lever-remove": lambda: self._remove_selected_board("lever"),
            "btn-cv-onboarding": self.action_open_cv_onboarding,
            "btn-profile-reload": lambda: self._reload_with_notice("Reloaded profile.yaml"),
            "btn-profile-save": self._save_profile_from_form,
            "btn-track-add": lambda: self._open_track_modal(None),
            "btn-track-edit": self._edit_selected_track,
            "btn-track-delete": self._delete_selected_track,
            "btn-deliv-retry": self.action_retry_deliveries,
            "btn-deliv-latest": self.action_send_latest_digest,
            "btn-deliv-refresh": lambda: self._reload_with_notice("Refreshed deliveries"),
            "btn-doc-local": lambda: (self._run_local_doctor_sync(), self.notify("Local health checks completed")),
            "btn-switch-model": self.action_open_model_picker,
            "btn-setup-telegram-prof": self.action_open_telegram_setup,
            "btn-setup-telegram-deliv": self.action_open_telegram_setup,
            "btn-setup-telegram-doc": self.action_open_telegram_setup,
            "btn-doc-network": self.action_doctor_network,
            "btn-env-save": self._save_env_from_form,
            "btn-sched-cron": lambda: self._set_schedule_format("cron"),
            "btn-sched-launchd": lambda: self._set_schedule_format("launchd"),
            "btn-sched-generate": self._refresh_schedule_preview,
            "btn-sched-copy": self._copy_schedule_snippet,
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
        detail.update(
            f"[bold {FG_PRIMARY}]{job.title}[/]\n"
            f"[{FG_SECONDARY}]{job.company or 'Unknown company'}[/]  [{FG_DIM}]·[/]  [{CYAN_ACCENT}]{job.location or job.country or 'Unknown location'}[/]\n\n"
            f"[{FG_MUTED}]{'Score':<11}[/] {score_str}\n"
            f"[{FG_MUTED}]{'Status':<11}[/] [{MINT_SUCCESS}]{job.status}[/]\n"
            f"[{FG_MUTED}]{'Track':<11}[/] [{ORCHID_ACCENT}]{job.lane or '-'}[/]\n"
            f"[{FG_MUTED}]{'Seniority':<11}[/] [{FG_PRIMARY}]{job.seniority or '-'}[/]\n"
            f"[{FG_MUTED}]{'Source':<11}[/] [{CYAN_ACCENT}]{job.source or '-'}[/]\n"
            f"[{FG_MUTED}]{'Deadline':<11}[/] [{FG_PRIMARY}]{job.deadline or 'Rolling / unspecified'}[/]\n"
            f"[{FG_MUTED}]{'Signals':<11}[/] [{FG_SECONDARY}]{', '.join(job.signals) if job.signals else '-'}[/]\n\n"
            f"[bold {PINK_PRIMARY}]Why it matched[/]\n[{FG_SECONDARY}]{job.why or 'No rationale recorded.'}[/]\n\n"
            f"[bold {FG_PRIMARY}]Listing URL[/]\n[underline {CYAN_ACCENT}]{job.url}[/]\n\n"
            f"[{FG_DIM}]Press 'o' or click Open URL to open in browser.[/]"
        )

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
            self.notify(f"Invalid sources config: {exc}", severity="error")
            self.set_status_pill("Sources save failed", level="error")
            return
        self._refresh_all_views()
        self.set_status_pill("Saved sources.yaml", level="ok")
        self.notify(f"Saved {saved}")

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
            updated = CandidateProfile(
                version=base.version,
                candidate=CandidateInfo(
                    name=self._in("#prof-name") or None, summary=self._in("#prof-summary"),
                    graduation_year=base.candidate.graduation_year, languages=base.candidate.languages,
                    work_authorization=base.candidate.work_authorization, relocation=base.candidate.relocation,
                ),
                tracks=tuple(self._editable_tracks), skill_signals=base.skill_signals, cross_bonuses=base.cross_bonuses,
                geography=GeographyConfig(
                    primary_countries=tuple(normalize_country_code(c, strict=True) for c in _split_csv(self._in("#prof-primary-countries"))),
                    secondary_countries=tuple(normalize_country_code(c, strict=True) for c in _split_csv(self._in("#prof-secondary-countries"))),
                    preferred_cities=_split_csv(self._in("#prof-cities")), remote_ok=base.geography.remote_ok,
                ),
                seniority_targets=_split_csv(self._in("#prof-seniority")),
                hard_gates=HardGatesConfig(
                    allow_phd_required=self._sw("#prof-allow-phd"), allow_security_clearance=self._sw("#prof-allow-clearance"),
                    exclude_senior_titles=self._sw("#prof-exclude-senior"),
                    exclude_pure_frontend=base.hard_gates.exclude_pure_frontend,
                    exclude_nontechnical_pm=base.hard_gates.exclude_nontechnical_pm,
                    max_years_required=int(self._in("#prof-max-years") or "3"),
                    max_stale_days=int(self._in("#prof-max-stale") or "45"),
                ),
                priority_employers=base.priority_employers,
                limits=LimitsConfig(
                    max_results=int(self._in("#prof-max-results") or "20"), max_per_country=base.limits.max_per_country,
                    max_per_employer=int(self._in("#prof-max-company") or "4"), minimum_score=base.limits.minimum_score,
                    max_digest_chars=base.limits.max_digest_chars, max_llm_extractions=base.limits.max_llm_extractions,
                ),
                coverage=base.coverage, delivery=DeliveryConfig(default_channel=channel),
                jev=base.jev.model_copy(update={"enabled": self._sw("#prof-jev-enabled"), "broad_recall": self._sw("#prof-jev-broad")}),
            )
            saved = self.backend.save_profile_config(updated)
        except Exception as exc:
            self.notify(f"Invalid profile: {exc}", severity="error")
            self.set_status_pill("Profile save failed", level="error")
            return
        self._refresh_all_views()
        self.set_status_pill("Saved profile.yaml", level="ok")
        self.notify(f"Saved {saved}")

    def action_open_cv_onboarding(self) -> None:
        def _on_done(saved: bool | None) -> None:
            if saved:
                self._refresh_all_views()
                self.set_status_pill("CV onboarding complete", level="ok")
                self.notify("Saved generated profile.yaml & sources.yaml!")
        self.push_screen(CVOnboardingModal(self.backend), _on_done)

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
            f"[{FG_MUTED}]{'Channel':<11}[/] [{CYAN_ACCENT}]{rec.channel}[/]",
            f"[{FG_MUTED}]{'Status':<11}[/] [bold {st_col}]{rec.status}[/]",
            f"[{FG_MUTED}]{'Created':<11}[/] [{FG_PRIMARY}]{rec.created_at.replace('T', ' ')[:19]}[/]",
            f"[{FG_MUTED}]{'Jobs':<11}[/] [{FG_PRIMARY}]{len(rec.selected_urls)}[/]", "",
            f"[bold {PINK_PRIMARY}]Chunks ({len(rec.chunks)})[/]",
        ]
        for ch in rec.chunks:
            col = MINT_SUCCESS if ch.status == "sent" else AMBER_WARNING
            err = f"  [{CORAL_ERROR}]{ch.last_error}[/]" if ch.last_error else ""
            lines.append(f"  [{FG_DIM}]#{ch.index}[/]  [{col}]{ch.status}[/]  [{FG_MUTED}]{len(ch.text)} chars[/]{err}")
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
        for wid, val in (("#env-openai-model", sec.openai_model or ""), ("#env-openai-base", sec.openai_base_url or ""), ("#env-tg-chat", sec.telegram_chat_id or "")):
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
            "OPENAI_MODEL": self.query_one("#env-openai-model", Input).value.strip(),
            "OPENAI_BASE_URL": self.query_one("#env-openai-base", Input).value.strip(),
            "TELEGRAM_CHAT_ID": self.query_one("#env-tg-chat", Input).value.strip(),
        }
        for env_key, wid in (
            ("OPENAI_API_KEY", "#env-openai-key"), ("OPENROUTER_API_KEY", "#env-openrouter-key"),
            ("TELEGRAM_BOT_TOKEN", "#env-tg-token"), ("BRAVE_API_KEY", "#env-brave-key"),
        ):
            if val := self.query_one(wid, Input).value.strip():
                updates[env_key] = val
        try:
            saved = self.backend.save_env_values(updates)
        except Exception as exc:
            self.notify(f"Could not save .env: {exc}", severity="error")
            return
        self._refresh_all_views()
        self.set_status_pill("Saved .env", level="ok")
        self.notify(f"Updated {saved} (0o600)")

    def action_open_model_picker(self) -> None:
        def _on_selected(model_id: str | None) -> None:
            if model_id:
                self._refresh_all_views()
                self.set_status_pill(f"Model: {model_id}", level="ok")
                self.notify(f"Switched to {model_id} ({self.snapshot.secrets.effective_llm_provider()})")
        self.push_screen(ModelPickerModal(self.backend), _on_selected)

    def action_open_telegram_setup(self) -> None:
        def _on_saved(saved: bool | None) -> None:
            if saved:
                self._refresh_all_views()
                self.set_status_pill("Telegram configured", level="ok")
                self.notify("Telegram bot settings saved!")
        self.push_screen(TelegramSetupModal(self.backend), _on_saved)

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

    # -- Background Worker Callbacks --

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        handlers = {"crawl-run": self._handle_crawl_worker, "doctor-network": self._handle_doctor_worker, "deliver-op": self._handle_deliver_worker}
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
            self._refresh_all_views()
            self.set_status_pill(f"Done · {n} matches", level="ok")
            self.notify(f"Crawl complete: {n} matched jobs.")
        elif worker.state == WorkerState.ERROR:
            self._is_running_crawl = False
            log.write(f"[bold {CORAL_ERROR}]✗ Crawl failed: {worker.error}[/]")
            self.set_status_pill("Crawl failed", level="error")
            self.notify(f"Crawl failed: {worker.error}", severity="error")

    def _handle_doctor_worker(self, worker: Worker[Any]) -> None:
        if worker.state == WorkerState.SUCCESS:
            checks = cast(list[DoctorCheck], worker.result)
            self._render_doctor_table(checks)
            errors = sum(1 for c in checks if c.status == "error")
            self.set_status_pill(f"Doctor: {errors} errors" if errors else "Doctor: all checks ok", level="error" if errors else "ok")
            self.notify("Network doctor checks finished.")
        elif worker.state == WorkerState.ERROR:
            self.set_status_pill("Doctor error", level="error")
            self.notify(f"Doctor failed: {worker.error}", severity="error")

    def _handle_deliver_worker(self, worker: Worker[Any]) -> None:
        if worker.state == WorkerState.SUCCESS:
            results = cast(list[DeliveryResult], worker.result)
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
            self.set_status_pill("Delivery failed", level="error")
            self.notify(f"Delivery error: {worker.error}", severity="error")


def launch_tui(
    *, paths: AppPaths | None = None, services: CLIServices | None = None,
    env: Mapping[str, str] | None = None, home: Path | None = None,
) -> None:
    """Launch the interactive PashasJobAgent Textual application."""
    PashasJobAgentApp(paths=paths, services=services, env=env, home=home).run()
