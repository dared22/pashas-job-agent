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
    Button,
    ContentSwitcher,
    DataTable,
    Input,
    ListItem,
    ListView,
    RichLog,
    Select,
    Static,
    Switch,
)
from textual.worker import Worker, WorkerState

from job_crawler import __version__
from job_crawler.cli.app import (
    CLIServices,
    DeliverOptions,
    RunOptions,
    RunResult,
    ScheduleFormat,
)
from job_crawler.cli.components import DoctorCheck
from job_crawler.config.paths import AppPaths
from job_crawler.models.delivery import DeliveryChannelType, DeliveryRecord, DeliveryResult
from job_crawler.models.profile import (
    CandidateInfo,
    CandidateProfile,
    DeliveryConfig,
    GeographyConfig,
    HardGatesConfig,
    LimitsConfig,
    TrackConfig,
    normalize_country_code,
)
from job_crawler.models.source import (
    ATSBoardsConfig,
    BindeleddetSourceConfig,
    BoardTarget,
    BraveSearchConfig,
    FinnSourceConfig,
    LinkedInStagingConfig,
    SourcesConfig,
)
from job_crawler.tui.backend import (
    JobEntry,
    TUIBackend,
    TUIStateSnapshot,
    copy_text_to_system_clipboard,
    open_url_in_browser,
    selected_job_to_entry,
)
from job_crawler.tui.modals import (
    BoardModal,
    CVOnboardingModal,
    HelpModal,
    ModelPickerModal,
    TelegramSetupModal,
    TrackModal,
)
from job_crawler.tui.theme import (
    AMBER_WARNING,
    APP_CSS,
    CORAL_ERROR,
    CYAN_ACCENT,
    FG_DIM,
    FG_MUTED,
    FG_PRIMARY,
    FG_SECONDARY,
    MINT_SUCCESS,
    ORCHID_ACCENT,
    PASHAS_THEME,
    PINK_PRIMARY,
    render_brand_logo,
)

ViewId = Literal["home", "discover", "sources", "profile", "deliveries", "doctor", "schedule"]

VIEW_ORDER: tuple[ViewId, ...] = (
    "home",
    "discover",
    "sources",
    "profile",
    "deliveries",
    "doctor",
    "schedule",
)

VIEW_LABELS: dict[ViewId, str] = {
    "home": "Home",
    "discover": "Discover",
    "sources": "Sources",
    "profile": "Profile",
    "deliveries": "Deliveries",
    "doctor": "Doctor",
    "schedule": "Schedule",
}


@dataclass(frozen=True)
class _HomeSuggestion:
    kind: Literal["action", "job"]
    key: str
    label: str
    detail: str
    keywords: str
    job: JobEntry | None = None


def _split_csv(text: str) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for part in text.split(","):
        cleaned = part.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            out.append(cleaned)
    return tuple(out)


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
        for title, help_text, callback in self._actions():
            yield Hit(1.0, title, callback, help=help_text)

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for title, help_text, callback in self._actions():
            score = matcher.match(f"{title} {help_text}")
            if score > 0:
                yield Hit(score, matcher.highlight(title), callback, help=help_text)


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
        Binding("1", "nav_1", "Home", show=False),
        Binding("2", "nav_2", "Discover", show=False),
        Binding("3", "nav_3", "Sources", show=False),
        Binding("4", "nav_4", "Profile", show=False),
        Binding("5", "nav_5", "Deliveries", show=False),
        Binding("6", "nav_6", "Doctor", show=False),
        Binding("7", "nav_7", "Schedule", show=False),
        Binding("r", "hotkey_run", "Run", show=False),
        Binding("m", "hotkey_model", "Model", show=False),
        Binding("t", "hotkey_telegram", "Telegram", show=False),
        Binding("d", "hotkey_doctor", "Doctor", show=False),
        Binding("o", "open_selected_job", "Open URL", show=False),
        Binding("escape", "handle_escape", "Back", show=False),
    ]

    def __init__(
        self,
        *,
        backend: TUIBackend | None = None,
        paths: AppPaths | None = None,
        services: CLIServices | None = None,
        env: Mapping[str, str] | None = None,
        home: Path | None = None,
    ) -> None:
        super().__init__()
        self.backend = backend or TUIBackend(
            paths=paths,
            services=services,
            env=env,
            home=home,
        )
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
        self._is_running_crawl: bool = False
        self._digest_view_mode: bool = False

    def compose(self) -> ComposeResult:
        # Unified single-row top navigation bar with brand wordmark, view tabs, and live status
        with Horizontal(id="top-nav"):
            yield Static(
                f"[bold {FG_PRIMARY}]Pashas[/][bold {PINK_PRIMARY}]JobAgent[/]",
                id="nav-brand",
            )
            with Horizontal(id="nav-tabs"):
                for idx, view_id in enumerate(VIEW_ORDER, start=1):
                    classes = "nav-btn -active" if view_id == "home" else "nav-btn"
                    yield Button(
                        f"{idx} {VIEW_LABELS[view_id]}",
                        id=f"nav-{view_id}",
                        classes=classes,
                    )
            yield Static(self._idle_status_text(), id="status-pill-box")

        # Main zero-flicker view switcher
        with ContentSwitcher(initial="view-home", id="main-switcher"):
            yield from self._compose_home_view()
            yield from self._compose_discover_view()
            yield from self._compose_sources_view()
            yield from self._compose_profile_view()
            yield from self._compose_deliveries_view()
            yield from self._compose_doctor_view()
            yield from self._compose_schedule_view()

        yield Static(
            f"[bold {PINK_PRIMARY}]PashasJobAgent[/] [{FG_DIM}]v{__version__}[/]  [{FG_DIM}]|[/]  "
            f"[bold {FG_PRIMARY}]1-7[/] [{FG_MUTED}]views[/]   "
            f"[bold {FG_PRIMARY}]tab[/] [{FG_MUTED}]next[/]   "
            f"[bold {FG_PRIMARY}]ctrl+p[/] [{FG_MUTED}]commands[/]   "
            f"[bold {FG_PRIMARY}]m[/] [{FG_MUTED}]model[/]   "
            f"[bold {FG_PRIMARY}]t[/] [{FG_MUTED}]telegram[/]   "
            f"[bold {FG_PRIMARY}]r[/] [{FG_MUTED}]run[/]   "
            f"[bold {FG_PRIMARY}]?[/] [{FG_MUTED}]help[/]   "
            f"[bold {FG_PRIMARY}]ctrl+q[/] [{FG_MUTED}]quit[/]",
            id="bottom-bar",
        )

    def _compose_home_view(self) -> ComposeResult:
        with Vertical(id="view-home"):
            with Vertical(id="home-hero"):
                yield Static(render_brand_logo(100), id="home-logo")
                yield Static(
                    "Automated job discovery, LLM scoring, and digest delivery",
                    id="home-subtitle",
                )
                with Vertical(id="home-command-card"):
                    with Horizontal(id="home-search-row"):
                        yield Static("›", id="home-search-prompt")
                        yield Input(
                            placeholder='Search jobs or run a command (e.g. "run", "finn", "deepseek", "doctor")',
                            id="home-search-input",
                        )
                    yield Static(self._render_home_meta_bar(), id="home-meta-bar")
                with Vertical(id="home-results-panel"):
                    yield ListView(id="home-results-list")
                yield Static(self._render_home_quick_stats(), id="home-quick-stats")

    def _compose_discover_view(self) -> ComposeResult:
        with Vertical(id="view-discover", classes="view-container"):
            with Horizontal(classes="view-header"):
                yield Static("Discover", classes="view-title")
                with Horizontal(classes="toolbar"):
                    yield Button("Dry Run", id="btn-run-dry")
                    yield Button("Deliver", id="btn-run-deliver")
                    yield Button("Digest", id="btn-toggle-digest")
                    yield Button("Open URL", id="btn-open-url")
                    yield Button("Run Crawl", id="btn-run-full", variant="primary")

            with Horizontal(classes="field-row"):
                yield Input(
                    placeholder="Filter jobs by title, company, location, source, or track...",
                    id="discover-filter",
                    classes="field-input",
                )
                yield Static("Max LLM", classes="field-sub-label")
                yield Input(
                    value="",
                    placeholder="auto",
                    id="discover-max-ext",
                    classes="field-input-xs",
                )
                yield Static("Terminal only", classes="field-sub-label")
                yield Switch(value=False, id="discover-terminal-only")

            with Horizontal(classes="split-horizontal"):
                with Vertical(classes="split-left"):
                    yield DataTable(id="discover-table", cursor_type="row")
                with VerticalScroll(classes="split-right detail-scroll"):
                    yield Static(
                        f"[{FG_MUTED}]Select a job row or press [bold {PINK_PRIMARY}]Run Crawl[/] "
                        "to discover fresh roles.[/]",
                        id="discover-detail",
                    )

            yield RichLog(id="discover-log", classes="log-box", markup=True, wrap=True)

    def _compose_sources_view(self) -> ComposeResult:
        with VerticalScroll(id="view-sources", classes="view-container"):
            with Horizontal(classes="view-header"):
                yield Static("Sources Manager  [dim](sources.yaml)[/]", classes="view-title")
                with Horizontal(classes="toolbar"):
                    yield Button("Reload", id="btn-sources-reload")
                    yield Button("Save sources.yaml", id="btn-sources-save", variant="primary")

            # Row 1: Primary Nordic boards + Web Search
            with Horizontal(classes="grid-row"):
                with Vertical(classes="grid-col-wide"):
                    with Vertical(classes="accent-card"):
                        with Horizontal(classes="card-header"):
                            yield Static("FINN.no  [dim]Norway public job search[/]", classes="section-heading")
                            yield Static("Enabled", classes="switch-label")
                            yield Switch(value=True, id="src-finn-enabled")
                        with Horizontal(classes="field-row"):
                            yield Static("Country (ISO-2)", classes="field-label")
                            yield Input(value="NO", id="src-finn-country", classes="field-input-xs")
                            yield Static("Max queries", classes="field-sub-label")
                            yield Input(value="6", id="src-finn-max-queries", classes="field-input-xs")
                            yield Static("Pages", classes="field-sub-label")
                            yield Input(value="1", id="src-finn-max-pages", classes="field-input-xs")
                        with Horizontal(classes="field-row-tight"):
                            yield Static("Search queries", classes="field-label")
                            yield Input(
                                placeholder="Comma-separated (blank auto-derives from profile tracks)",
                                id="src-finn-queries",
                                classes="field-input",
                            )

                with Vertical(classes="grid-col-narrow"):
                    with Vertical(classes="card"):
                        with Horizontal(classes="card-header"):
                            yield Static("Bindeleddet.no  [dim]NTNU[/]", classes="section-heading")
                            yield Static("Enabled", classes="switch-label")
                            yield Switch(value=True, id="src-bind-enabled")
                        with Horizontal(classes="card-header"):
                            yield Static("Brave Search  [dim]Web[/]", classes="section-heading")
                            yield Static("Enabled", classes="switch-label")
                            yield Switch(value=True, id="src-brave-enabled")
                        with Horizontal(classes="field-row-tight"):
                            yield Static("Queries", classes="switch-label")
                            yield Input(value="12", id="src-brave-max-queries", classes="field-input-xs")
                            yield Static("Per query", classes="field-sub-label")
                            yield Input(value="10", id="src-brave-max-results", classes="field-input-xs")

            # Row 2: Greenhouse & Lever ATS boards side by side
            with Horizontal(classes="grid-row"):
                with Vertical(classes="grid-col-left"):
                    with Vertical(classes="card"):
                        with Horizontal(classes="card-header"):
                            yield Static("Greenhouse ATS", classes="section-heading")
                            with Horizontal(classes="toolbar"):
                                yield Switch(value=True, id="src-gh-enabled")
                                yield Button("+ Add", id="btn-gh-add")
                                yield Button("Remove", id="btn-gh-remove")
                        yield DataTable(id="src-gh-table", cursor_type="row", classes="embedded-table")

                with Vertical(classes="grid-col-right"):
                    with Vertical(classes="card"):
                        with Horizontal(classes="card-header"):
                            yield Static("Lever ATS", classes="section-heading")
                            with Horizontal(classes="toolbar"):
                                yield Switch(value=True, id="src-lever-enabled")
                                yield Button("+ Add", id="btn-lever-add")
                                yield Button("Remove", id="btn-lever-remove")
                        yield DataTable(id="src-lever-table", cursor_type="row", classes="embedded-table")

            # Row 3: LinkedIn staging compact strip
            with Vertical(classes="card"):
                with Horizontal(classes="card-header"):
                    yield Static("LinkedIn Staging  [dim]Local JSON candidates file[/]", classes="section-heading")
                    yield Static("Enabled", classes="switch-label")
                    yield Switch(value=False, id="src-li-enabled")
                with Horizontal(classes="field-row-tight"):
                    yield Static("Staging path", classes="field-label")
                    yield Input(
                        value="state/linkedin_candidates.json",
                        id="src-li-path",
                        classes="field-input",
                    )
                    yield Static("Max age (h)", classes="field-sub-label")
                    yield Input(value="24", id="src-li-max-age", classes="field-input-xs")

    def _compose_profile_view(self) -> ComposeResult:
        with VerticalScroll(id="view-profile", classes="view-container"):
            with Horizontal(classes="view-header"):
                yield Static("Profile & Role Tracks  [dim](profile.yaml)[/]", classes="view-title")
                with Horizontal(classes="toolbar"):
                    yield Button("CV Onboarding", id="btn-cv-onboarding")
                    yield Button("Telegram Setup", id="btn-setup-telegram-prof")
                    yield Button("Reload", id="btn-profile-reload")
                    yield Button("Save profile.yaml", id="btn-profile-save", variant="primary")

            with Horizontal(classes="grid-row"):
                with Vertical(classes="grid-col-wide"):
                    with Vertical(classes="accent-card"):
                        yield Static("Candidate & Target Markets", classes="section-heading")
                        with Horizontal(classes="field-row"):
                            yield Static("Name", classes="field-label")
                            yield Input(placeholder="Optional", id="prof-name", classes="field-input")
                        with Horizontal(classes="field-row"):
                            yield Static("Summary", classes="field-label")
                            yield Input(id="prof-summary", classes="field-input")
                        with Horizontal(classes="field-row"):
                            yield Static("Primary countries", classes="field-label")
                            yield Input(
                                placeholder="NO, NL, CH, IE",
                                id="prof-primary-countries",
                                classes="field-input",
                            )
                        with Horizontal(classes="field-row"):
                            yield Static("Secondary countries", classes="field-label")
                            yield Input(
                                placeholder="UK, DE, SE",
                                id="prof-secondary-countries",
                                classes="field-input",
                            )
                        with Horizontal(classes="field-row"):
                            yield Static("Preferred cities", classes="field-label")
                            yield Input(
                                placeholder="oslo, amsterdam, zurich, dublin",
                                id="prof-cities",
                                classes="field-input",
                            )
                        with Horizontal(classes="field-row-tight"):
                            yield Static("Seniority targets", classes="field-label")
                            yield Input(
                                placeholder="internship, graduate, junior",
                                id="prof-seniority",
                                classes="field-input",
                            )

                with Vertical(classes="grid-col-narrow"):
                    with Vertical(classes="card"):
                        yield Static("Delivery, Limits & Hard Gates", classes="section-heading")
                        with Horizontal(classes="field-row"):
                            yield Static("Delivery", classes="field-label-sm")
                            yield Select(
                                [("Telegram", "telegram"), ("Terminal", "terminal")],
                                value="telegram",
                                allow_blank=False,
                                id="prof-delivery",
                            )
                        with Horizontal(classes="field-row"):
                            yield Static("Max results", classes="field-label-sm")
                            yield Input(value="12", id="prof-max-results", classes="field-input-xs")
                            yield Static("Per co.", classes="field-sub-label")
                            yield Input(value="2", id="prof-max-company", classes="field-input-xs")
                        with Horizontal(classes="field-row"):
                            yield Static("Max years", classes="field-label-sm")
                            yield Input(value="3", id="prof-max-years", classes="field-input-xs")
                            yield Static("Stale d.", classes="field-sub-label")
                            yield Input(value="45", id="prof-max-stale", classes="field-input-xs")
                        with Horizontal(classes="switch-row"):
                            yield Static("Allow PhD required", classes="switch-label-fixed")
                            yield Switch(value=False, id="prof-allow-phd")
                        with Horizontal(classes="switch-row"):
                            yield Static("Allow clearance", classes="switch-label-fixed")
                            yield Switch(value=False, id="prof-allow-clearance")
                        with Horizontal(classes="switch-row"):
                            yield Static("Exclude senior", classes="switch-label-fixed")
                            yield Switch(value=True, id="prof-exclude-senior")
                        with Horizontal(classes="switch-row"):
                            yield Static("Jev triage (OR)", classes="switch-label-fixed")
                            yield Switch(value=False, id="prof-jev-enabled")
                        with Horizontal(classes="switch-row"):
                            yield Static("Broad recall", classes="switch-label-fixed")
                            yield Switch(value=False, id="prof-jev-broad")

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
            with Horizontal(classes="view-header"):
                yield Static("Deliveries & Digest History", classes="view-title")
                with Horizontal(classes="toolbar"):
                    yield Button("Telegram Setup", id="btn-setup-telegram-deliv")
                    yield Button("Refresh", id="btn-deliv-refresh")
                    yield Button("Send Latest", id="btn-deliv-latest")
                    yield Button("Retry Pending", id="btn-deliv-retry", variant="primary")

            with Horizontal(classes="split-horizontal"):
                with Vertical(classes="split-left"):
                    yield DataTable(id="deliveries-table", cursor_type="row")
                with VerticalScroll(classes="split-right detail-scroll"):
                    yield Static("", id="deliveries-detail")

    def _compose_doctor_view(self) -> ComposeResult:
        with Vertical(id="view-doctor", classes="view-container"):
            with Horizontal(classes="view-header"):
                yield Static("Doctor & API Settings  [dim](.env)[/]", classes="view-title")
                with Horizontal(classes="toolbar"):
                    yield Button("Switch Model", id="btn-switch-model")
                    yield Button("Telegram Setup", id="btn-setup-telegram-doc")
                    yield Button("Local Checks", id="btn-doc-local")
                    yield Button("Check Network", id="btn-doc-network", variant="primary")

            with Horizontal(classes="split-horizontal"):
                with Vertical(classes="split-even-left"):
                    yield DataTable(id="doctor-table", cursor_type="row")
                with VerticalScroll(classes="split-even-right env-scroll"):
                    yield Static("Credentials & Runtime Settings", classes="section-heading")
                    yield Static("", id="env-path-label", classes="section-caption")
                    with Horizontal(classes="field-row-tight"):
                        yield Static("Model", classes="field-label-sm")
                        yield Input(
                            placeholder="gpt-4o-mini",
                            id="env-openai-model",
                            classes="field-input",
                        )
                    with Horizontal(classes="field-row-tight"):
                        yield Static("Base URL", classes="field-label-sm")
                        yield Input(
                            placeholder="Optional OpenAI-compatible URL",
                            id="env-openai-base",
                            classes="field-input",
                        )
                    with Horizontal(classes="field-row-tight"):
                        yield Static("OpenAI key", classes="field-label-sm")
                        yield Input(
                            placeholder="Leave blank to keep existing key",
                            password=True,
                            id="env-openai-key",
                            classes="field-input",
                        )
                    with Horizontal(classes="field-row-tight"):
                        yield Static("OpenRouter key", classes="field-label-sm")
                        yield Input(
                            placeholder="sk-or-v1-... (DeepSeek, Qwen, Kimi)",
                            password=True,
                            id="env-openrouter-key",
                            classes="field-input",
                        )
                    with Horizontal(classes="field-row-tight"):
                        yield Static("Telegram token", classes="field-label-sm")
                        yield Input(
                            placeholder="Leave blank to keep existing token",
                            password=True,
                            id="env-tg-token",
                            classes="field-input",
                        )
                    with Horizontal(classes="field-row-tight"):
                        yield Static("Telegram chat", classes="field-label-sm")
                        yield Input(
                            placeholder="Numeric chat or channel ID",
                            id="env-tg-chat",
                            classes="field-input",
                        )
                    with Horizontal(classes="field-row-tight"):
                        yield Static("Brave API key", classes="field-label-sm")
                        yield Input(
                            placeholder="Optional Brave Search API key",
                            password=True,
                            id="env-brave-key",
                            classes="field-input",
                        )
                    with Horizontal(classes="modal-actions"):
                        yield Button("Save to .env (0600)", id="btn-env-save", variant="primary")

    def _compose_schedule_view(self) -> ComposeResult:
        with Vertical(id="view-schedule", classes="view-container"):
            with Horizontal(classes="view-header"):
                yield Static("Schedule Automation", classes="view-title")
                with Horizontal(classes="toolbar"):
                    with Horizontal(classes="seg-group"):
                        yield Button("Cron", id="btn-sched-cron", variant="primary", classes="seg-btn")
                        yield Button("macOS launchd", id="btn-sched-launchd", classes="seg-btn")
                    yield Button("Copy Snippet", id="btn-sched-copy", variant="primary")

            with Horizontal(classes="field-row"):
                yield Static("Cron expression", classes="field-label")
                yield Input(
                    value="0 8 * * 1",
                    placeholder="minute hour day month weekday (e.g. 0 8 * * 1)",
                    id="sched-cron-input",
                    classes="field-input",
                )
                yield Button("Generate", id="btn-sched-generate", classes="inline-btn")

            with VerticalScroll(classes="code-scroll"):
                yield Static("", id="sched-output")

    # ------------------------------------------------------------------
    # Lifecycle & State Refresh
    # ------------------------------------------------------------------

    def on_mount(self) -> None:
        self.register_theme(PASHAS_THEME)
        self.theme = PASHAS_THEME.name

        # Initialize table columns once
        discover_tbl = self.query_one("#discover-table", DataTable)
        discover_tbl.add_columns("Score", "Title", "Company", "Loc", "Source", "Status")

        gh_tbl = self.query_one("#src-gh-table", DataTable)
        gh_tbl.add_columns("Slug", "Company", "Country", "Enabled")

        lever_tbl = self.query_one("#src-lever-table", DataTable)
        lever_tbl.add_columns("Slug", "Company", "Country", "Enabled")

        tracks_tbl = self.query_one("#prof-tracks-table", DataTable)
        tracks_tbl.add_columns("ID", "Track", "Pts", "Title Keywords", "Queries", "Priority")

        deliv_tbl = self.query_one("#deliveries-table", DataTable)
        deliv_tbl.add_columns("Delivery ID", "Channel", "Status", "Chunks", "Created")

        doc_tbl = self.query_one("#doctor-table", DataTable)
        doc_tbl.add_columns("Check", "Status", "Details")

        self._refresh_all_views()
        self._update_responsive_layout(self.size.width)
        self.query_one("#home-search-input", Input).focus()

    def on_resize(self, event: events.Resize) -> None:
        self._update_responsive_layout(event.size.width)

    def _update_responsive_layout(self, width: int) -> None:
        compact_labels: dict[ViewId, str] = {
            "home": "Home",
            "discover": "Disc",
            "sources": "Src",
            "profile": "Prof",
            "deliveries": "Deliv",
            "doctor": "Doc",
            "schedule": "Sched",
        }
        try:
            self.query_one("#home-logo", Static).update(render_brand_logo(width))
            brand = self.query_one("#nav-brand", Static)
            if width < 114:
                brand.update(f"[bold {PINK_PRIMARY}]PJA[/]")
            else:
                brand.update(f"[bold {FG_PRIMARY}]Pashas[/][bold {PINK_PRIMARY}]JobAgent[/]")
            use_compact = width < 108
            for idx, view_id in enumerate(VIEW_ORDER, start=1):
                btn = self.query_one(f"#nav-{view_id}", Button)
                label = compact_labels[view_id] if use_compact else VIEW_LABELS[view_id]
                btn.label = f"{idx} {label}"
        except Exception:
            pass

    def _idle_status_text(self) -> str:
        snap = self.snapshot
        if snap.profile is None:
            return f"Setup needed · v{__version__}"
        src_count = len(snap.enabled_source_names)
        return f"Ready · {src_count} sources"

    def set_status_pill(
        self,
        text: str,
        *,
        level: Literal["default", "running", "ok", "warn", "error"] = "default",
    ) -> None:
        pill = self.query_one("#status-pill-box", Static)
        pill.remove_class("running", "ok", "warn", "error")
        if level != "default":
            pill.add_class(level)
        pill.update(text)

    def _render_home_meta_bar(self) -> str:
        snap = self.snapshot
        model = snap.secrets.openai_model or "gpt-4o-mini"
        provider = snap.secrets.effective_llm_provider()
        key_warn = "" if snap.secrets.has_llm else f"  [{CORAL_ERROR}]No {provider} key[/]"
        channel = (
            snap.profile.delivery.default_channel.title()
            if snap.profile is not None
            else "Terminal"
        )
        src_count = len(snap.enabled_source_names)
        sources_summary = f"{src_count} active sources" if src_count else "No sources"
        return (
            f"[{CYAN_ACCENT}]{model}[/] [{FG_DIM}]via[/] [{FG_SECONDARY}]{provider}[/]  "
            f"[{FG_DIM}]·[/]  [{AMBER_WARNING}]{channel}[/]  "
            f"[{FG_DIM}]·[/]  [{MINT_SUCCESS}]{sources_summary}[/]{key_warn}"
        )

    def _render_home_quick_stats(self) -> str:
        snap = self.snapshot
        all_jobs = self._all_known_jobs()
        tracks_count = len(snap.profile.tracks) if snap.profile else 0
        countries = (
            ", ".join(snap.profile.geography.primary_countries)
            if snap.profile
            else "Not configured"
        )
        pending = sum(1 for d in snap.deliveries if d.status != "delivered")
        pending_str = (
            f"  [{FG_DIM}]·[/]  [{AMBER_WARNING}]{pending} pending delivery[/]" if pending else ""
        )
        return (
            f"[{FG_MUTED}]Tracks[/] [bold {FG_PRIMARY}]{tracks_count}[/]  [{FG_DIM}]·[/]  "
            f"[{FG_MUTED}]Markets[/] [{CYAN_ACCENT}]{countries}[/]  [{FG_DIM}]·[/]  "
            f"[{FG_MUTED}]Tracked jobs[/] [bold {FG_PRIMARY}]{len(all_jobs)}[/]"
            f"{pending_str}"
        )

    def _all_known_jobs(self) -> list[JobEntry]:
        merged: list[JobEntry] = []
        seen: set[str] = set()
        for job in self._last_run_jobs:
            if job.url not in seen:
                seen.add(job.url)
                merged.append(job)
        for job in self.snapshot.ledger_jobs:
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

    # ------------------------------------------------------------------
    # Navigation & Key Handling
    # ------------------------------------------------------------------

    def switch_view(self, view_id: ViewId) -> None:
        self.current_view = view_id
        self.query_one("#main-switcher", ContentSwitcher).current = f"view-{view_id}"
        for vid in VIEW_ORDER:
            btn = self.query_one(f"#nav-{vid}", Button)
            btn.set_class(vid == view_id, "-active")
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
        # OpenCode-style `tab` view switcher when not editing a non-empty input
        if event.key == "tab":
            if self.focused is not None and getattr(self.focused, "id", None) == "home-search-input":
                if not self.query_one("#home-search-input", Input).value.strip():
                    event.prevent_default()
                    event.stop()
                    self._cycle_view(1)
                    return
            elif not self._is_typing_in_input():
                event.prevent_default()
                event.stop()
                self._cycle_view(1)
                return
        elif event.key == "down" and getattr(self.focused, "id", None) == "home-search-input":
            results = self.query_one("#home-results-list", ListView)
            if len(results.children) > 0:
                event.prevent_default()
                event.stop()
                results.focus()
                results.index = 0

    def _cycle_view(self, delta: int) -> None:
        idx = VIEW_ORDER.index(self.current_view)
        next_view = VIEW_ORDER[(idx + delta) % len(VIEW_ORDER)]
        self.switch_view(next_view)

    def action_nav_1(self) -> None:
        if not self._is_typing_in_input():
            self.switch_view("home")

    def action_nav_2(self) -> None:
        if not self._is_typing_in_input():
            self.switch_view("discover")

    def action_nav_3(self) -> None:
        if not self._is_typing_in_input():
            self.switch_view("sources")

    def action_nav_4(self) -> None:
        if not self._is_typing_in_input():
            self.switch_view("profile")

    def action_nav_5(self) -> None:
        if not self._is_typing_in_input():
            self.switch_view("deliveries")

    def action_nav_6(self) -> None:
        if not self._is_typing_in_input():
            self.switch_view("doctor")

    def action_nav_7(self) -> None:
        if not self._is_typing_in_input():
            self.switch_view("schedule")

    def action_focus_home_search(self) -> None:
        if not self._is_typing_in_input():
            self.switch_view("home")
            self.query_one("#home-search-input", Input).focus()

    def action_hotkey_run(self) -> None:
        if not self._is_typing_in_input():
            self.action_start_run()

    def action_hotkey_model(self) -> None:
        if not self._is_typing_in_input():
            self.action_open_model_picker()

    def action_hotkey_telegram(self) -> None:
        if not self._is_typing_in_input():
            self.action_open_telegram_setup()

    def action_hotkey_doctor(self) -> None:
        if not self._is_typing_in_input():
            self.switch_view("doctor")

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
        if self._is_typing_in_input():
            return
        if self.current_view == "discover" and self._selected_job is not None:
            self._open_job_url(self._selected_job.url)

    # ------------------------------------------------------------------
    # Home Quick Command & Job Search Bar
    # ------------------------------------------------------------------

    def _base_home_actions(self) -> list[_HomeSuggestion]:
        return [
            _HomeSuggestion(
                "action",
                "run",
                "Run discovery crawl",
                "Fetch sources, score roles, and send digest",
                "run crawl start discover fetch jobs",
            ),
            _HomeSuggestion(
                "action",
                "dry",
                "Run dry-run preview",
                "Score listings without saving or sending",
                "dry preview test simulate crawl",
            ),
            _HomeSuggestion(
                "action",
                "model",
                "Switch LLM model",
                "Pick DeepSeek, Qwen, Kimi, GLM, or OpenAI",
                "model switch llm openrouter deepseek qwen kimi glm minimax china gpt claude gemini",
            ),
            _HomeSuggestion(
                "action",
                "telegram",
                "Configure Telegram bot",
                "Guided @BotFather setup, detect Chat ID & test ping",
                "telegram bot botfather chat id notify alerts setup",
            ),
            _HomeSuggestion(
                "action",
                "sources",
                "Sources manager",
                "Configure FINN.no, Bindeleddet, ATS & Brave",
                "sources finn bindeleddet greenhouse lever brave linkedin boards",
            ),
            _HomeSuggestion(
                "action",
                "profile",
                "Profile & role tracks",
                "Edit countries, seniority, gates & tracks",
                "profile tracks countries seniority gates keywords",
            ),
            _HomeSuggestion(
                "action",
                "cv",
                "CV onboarding wizard",
                "Generate tracks and sources from your CV",
                "cv onboard init wizard resume pdf",
            ),
            _HomeSuggestion(
                "action",
                "deliveries",
                "Deliveries & history",
                "Inspect digests and retry Telegram chunks",
                "deliveries telegram digest retry history outbox",
            ),
            _HomeSuggestion(
                "action",
                "doctor",
                "Doctor & API keys",
                "Run health checks and manage .env keys",
                "doctor health network env keys settings token openai telegram",
            ),
            _HomeSuggestion(
                "action",
                "schedule",
                "Schedule automation",
                "Generate cron or macOS launchd snippets",
                "schedule cron launchd automation timer",
            ),
        ]

    def _rebuild_home_suggestions(self, query: str) -> None:
        cleaned = query.strip().lower()
        actions = self._base_home_actions()
        suggestions: list[_HomeSuggestion] = []

        if not cleaned:
            suggestions = actions[:6]
        else:
            tokens = cleaned.split()
            scored_actions: list[tuple[int, int, _HomeSuggestion]] = []
            for idx, item in enumerate(actions):
                haystack = f"{item.key} {item.label} {item.detail} {item.keywords}".lower()
                if not all(tok in haystack for tok in tokens):
                    continue
                if item.key.lower() == cleaned:
                    rank = 4
                elif all(tok in item.keywords.lower().split() for tok in tokens):
                    rank = 3
                elif all(tok in item.label.lower() for tok in tokens):
                    rank = 2
                else:
                    rank = 1
                scored_actions.append((rank, -idx, item))
            scored_actions.sort(reverse=True)
            suggestions.extend(item for _, _, item in scored_actions)

            for job in self._all_known_jobs():
                haystack = (
                    f"{job.title} {job.company} {job.location} {job.country} "
                    f"{job.source} {job.lane} {' '.join(job.signals)}"
                ).lower()
                if all(tok in haystack for tok in cleaned.split()):
                    score_str = f"[{job.score}] " if job.score is not None else ""
                    suggestions.append(
                        _HomeSuggestion(
                            kind="job",
                            key=job.url,
                            label=f"{score_str}{job.title[:26]}",
                            detail=f"{job.company or 'Unknown'} · {job.location or job.country} · {job.source}",
                            keywords="",
                            job=job,
                        )
                    )
                if len(suggestions) >= 10:
                    break

        self._home_suggestions = suggestions
        list_view = self.query_one("#home-results-list", ListView)
        list_view.clear()
        if not suggestions:
            list_view.append(
                ListItem(
                    Static(
                        f"[{FG_MUTED}]No matching commands or tracked jobs for {query!r}. "
                        "Press Enter to filter Discover.[/]"
                    )
                )
            )
            return

        for item in suggestions:
            accent = PINK_PRIMARY if item.kind == "action" else CYAN_ACCENT
            prefix = "▸" if item.kind == "action" else "·"
            padded_label = f"{item.label[:24]:<24}"
            detail_trimmed = item.detail[:52]
            list_view.append(
                ListItem(
                    Static(
                        f"[{accent}]{prefix}[/] [bold {FG_PRIMARY}]{padded_label}[/]  [{FG_MUTED}]{detail_trimmed}[/]"
                    )
                )
            )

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
            self._selected_job = item.job
            self._digest_view_mode = False
            self._render_discover_detail()
            return

        key = item.key
        if key == "run":
            self.action_start_run()
        elif key == "dry":
            self.action_start_dry_run()
        elif key == "cv":
            self.action_open_cv_onboarding()
        elif key == "model":
            self.action_open_model_picker()
        elif key == "telegram":
            self.action_open_telegram_setup()
        elif key in VIEW_ORDER:
            self.switch_view(cast(ViewId, key))

    # ------------------------------------------------------------------
    # Top Nav & General Button Dispatch
    # ------------------------------------------------------------------

    @on(Button.Pressed)
    def _on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid.startswith("nav-"):
            target = bid[4:]
            if target in VIEW_ORDER:
                self.switch_view(cast(ViewId, target))
            return

        if bid == "btn-run-full":
            self.action_start_run()
        elif bid == "btn-run-dry":
            self.action_start_dry_run()
        elif bid == "btn-run-deliver":
            self.action_send_latest_digest()
        elif bid == "btn-toggle-digest":
            self._digest_view_mode = not self._digest_view_mode
            self._render_discover_detail()
        elif bid == "btn-open-url":
            if self._selected_job is not None:
                self._open_job_url(self._selected_job.url)
            else:
                self.notify("Select a job first.", severity="warning")
        elif bid == "btn-sources-reload":
            self._refresh_all_views()
            self.notify("Reloaded sources.yaml")
        elif bid == "btn-sources-save":
            self._save_sources_from_form()
        elif bid == "btn-gh-add":
            self._open_board_modal("greenhouse")
        elif bid == "btn-gh-remove":
            self._remove_selected_board("greenhouse")
        elif bid == "btn-lever-add":
            self._open_board_modal("lever")
        elif bid == "btn-lever-remove":
            self._remove_selected_board("lever")
        elif bid == "btn-cv-onboarding":
            self.action_open_cv_onboarding()
        elif bid == "btn-profile-reload":
            self._refresh_all_views()
            self.notify("Reloaded profile.yaml")
        elif bid == "btn-profile-save":
            self._save_profile_from_form()
        elif bid == "btn-track-add":
            self._open_track_modal(None)
        elif bid == "btn-track-edit":
            self._edit_selected_track()
        elif bid == "btn-track-delete":
            self._delete_selected_track()
        elif bid == "btn-deliv-retry":
            self.action_retry_deliveries()
        elif bid == "btn-deliv-latest":
            self.action_send_latest_digest()
        elif bid == "btn-deliv-refresh":
            self._refresh_all_views()
            self.notify("Refreshed deliveries")
        elif bid == "btn-doc-local":
            self._run_local_doctor_sync()
            self.notify("Local health checks completed")
        elif bid == "btn-switch-model":
            self.action_open_model_picker()
        elif bid in {"btn-setup-telegram-prof", "btn-setup-telegram-deliv", "btn-setup-telegram-doc"}:
            self.action_open_telegram_setup()
        elif bid == "btn-doc-network":
            self.action_doctor_network()
        elif bid == "btn-env-save":
            self._save_env_from_form()
        elif bid == "btn-sched-cron":
            self._schedule_format = "cron"
            self.query_one("#btn-sched-cron", Button).variant = "primary"
            self.query_one("#btn-sched-launchd", Button).variant = "default"
            self._refresh_schedule_preview()
        elif bid == "btn-sched-launchd":
            self._schedule_format = "launchd"
            self.query_one("#btn-sched-launchd", Button).variant = "primary"
            self.query_one("#btn-sched-cron", Button).variant = "default"
            self._refresh_schedule_preview()
        elif bid == "btn-sched-generate":
            self._refresh_schedule_preview()
        elif bid == "btn-sched-copy":
            self._copy_schedule_snippet()

    # ------------------------------------------------------------------
    # Discover & Crawl Execution
    # ------------------------------------------------------------------

    def _populate_discover_table(self) -> None:
        query = self.query_one("#discover-filter", Input).value.strip().lower()
        table = self.query_one("#discover-table", DataTable)
        table.clear()

        jobs = self._all_known_jobs()
        filtered: list[JobEntry] = []
        for job in jobs:
            if query:
                hay = (
                    f"{job.title} {job.company} {job.location} {job.country} "
                    f"{job.source} {job.lane} {job.status} {' '.join(job.signals)}"
                ).lower()
                if not all(tok in hay for tok in query.split()):
                    continue
            filtered.append(job)

        self._displayed_jobs = filtered
        for idx, job in enumerate(filtered):
            if job.score is not None:
                sc_color = PINK_PRIMARY if job.score >= 85 else (MINT_SUCCESS if job.score >= 70 else FG_SECONDARY)
                score_cell: Any = Text(f"{job.score:>3}", style=f"bold {sc_color}")
            else:
                score_cell = Text("  -", style=FG_DIM)
            loc_txt = (job.country or job.location or "-")[:4]
            st_color = MINT_SUCCESS if job.status in {"matched", "reported"} else (
                CYAN_ACCENT if job.status == "dry-run" else FG_MUTED
            )
            table.add_row(
                score_cell,
                job.title[:26],
                (job.company or "-")[:12],
                loc_txt,
                (job.source or "-")[:11],
                Text(job.status[:9], style=st_color),
                key=str(idx),
            )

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
            if digest:
                detail.update(f"[bold {PINK_PRIMARY}]Latest Rendered Digest[/]\n\n{digest}")
            else:
                detail.update(f"[{FG_MUTED}]No saved digest yet. Run a crawl first.[/]")
            return

        job = self._selected_job
        if job is None:
            detail.update(
                f"[{FG_MUTED}]No jobs loaded yet.\n\n"
                f"Press [bold {PINK_PRIMARY}]Run Crawl[/] or [bold {FG_PRIMARY}]Dry Run[/] to discover fresh roles.[/]"
            )
            return

        score_str = f"[bold {PINK_PRIMARY}]{job.score}[/]" if job.score is not None else "-"
        signals_str = ", ".join(job.signals) if job.signals else "-"
        deadline_str = job.deadline or "Rolling / unspecified"
        why_str = job.why or "No rationale recorded."
        detail.update(
            f"[bold {FG_PRIMARY}]{job.title}[/]\n"
            f"[{FG_SECONDARY}]{job.company or 'Unknown company'}[/]  [{FG_DIM}]·[/]  "
            f"[{CYAN_ACCENT}]{job.location or job.country or 'Unknown location'}[/]\n\n"
            f"[{FG_MUTED}]{'Score':<11}[/] {score_str}\n"
            f"[{FG_MUTED}]{'Status':<11}[/] [{MINT_SUCCESS}]{job.status}[/]\n"
            f"[{FG_MUTED}]{'Track':<11}[/] [{ORCHID_ACCENT}]{job.lane or '-'}[/]\n"
            f"[{FG_MUTED}]{'Seniority':<11}[/] [{FG_PRIMARY}]{job.seniority or '-'}[/]\n"
            f"[{FG_MUTED}]{'Source':<11}[/] [{CYAN_ACCENT}]{job.source or '-'}[/]\n"
            f"[{FG_MUTED}]{'Deadline':<11}[/] [{FG_PRIMARY}]{deadline_str}[/]\n"
            f"[{FG_MUTED}]{'Signals':<11}[/] [{FG_SECONDARY}]{signals_str}[/]\n\n"
            f"[bold {PINK_PRIMARY}]Why it matched[/]\n"
            f"[{FG_SECONDARY}]{why_str}[/]\n\n"
            f"[bold {FG_PRIMARY}]Listing URL[/]\n"
            f"[underline {CYAN_ACCENT}]{job.url}[/]\n\n"
            f"[{FG_DIM}]Press 'o' or click Open URL to open in browser.[/]"
        )

    def _open_job_url(self, url: str) -> None:
        if open_url_in_browser(url):
            self.notify(f"Opened {url}")
        else:
            self.notify("Could not open URL in browser.", severity="warning")

    def action_start_run(self) -> None:
        self._launch_crawl(dry_run=False)

    def action_start_dry_run(self) -> None:
        self._launch_crawl(dry_run=True)

    def _launch_crawl(self, *, dry_run: bool) -> None:
        if self._is_running_crawl:
            self.notify("A discovery crawl is already running.", severity="warning")
            return

        self.switch_view("discover")
        raw_max = self.query_one("#discover-max-ext", Input).value.strip()
        max_ext: int | None = None
        if raw_max:
            try:
                max_ext = int(raw_max)
                if max_ext < 0:
                    raise ValueError("must be >= 0")
            except ValueError:
                self.notify("Max LLM extractions must be a non-negative integer.", severity="error")
                return

        terminal_only = self.query_one("#discover-terminal-only", Switch).value
        options = RunOptions(
            dry_run=dry_run,
            no_deliver=dry_run,
            terminal=terminal_only,
            max_extractions=max_ext,
        )

        self._is_running_crawl = True
        mode_label = "Dry run" if dry_run else "Discovery crawl"
        self.set_status_pill(f"{mode_label} running…", level="running")
        log = self.query_one("#discover-log", RichLog)
        log.write(f"[bold {PINK_PRIMARY}]▶ Starting {mode_label}…[/]")

        self.run_worker(
            lambda: self.backend.run_crawl(options),
            thread=True,
            exclusive=True,
            exit_on_error=False,
            name="crawl-run",
        )

    # ------------------------------------------------------------------
    # Sources Manager
    # ------------------------------------------------------------------

    def _populate_sources_form(self) -> None:
        cfg = self.backend.ensure_editable_sources(self.snapshot)
        self.query_one("#src-finn-enabled", Switch).value = cfg.finn.enabled
        self.query_one("#src-finn-country", Input).value = cfg.finn.country
        self.query_one("#src-finn-queries", Input).value = ", ".join(cfg.finn.queries)
        self.query_one("#src-finn-max-queries", Input).value = str(cfg.finn.max_queries_per_run)
        self.query_one("#src-finn-max-pages", Input).value = str(cfg.finn.max_pages_per_query)

        self.query_one("#src-bind-enabled", Switch).value = cfg.bindeleddet.enabled

        self.query_one("#src-gh-enabled", Switch).value = cfg.greenhouse.enabled
        self._editable_gh_boards = list(cfg.greenhouse.boards)
        self._render_boards_table("greenhouse")

        self.query_one("#src-lever-enabled", Switch).value = cfg.lever.enabled
        self._editable_lever_boards = list(cfg.lever.boards)
        self._render_boards_table("lever")

        self.query_one("#src-brave-enabled", Switch).value = cfg.brave_search.enabled
        self.query_one("#src-brave-max-queries", Input).value = str(cfg.brave_search.max_queries_per_run)
        self.query_one("#src-brave-max-results", Input).value = str(cfg.brave_search.max_results_per_query)

        self.query_one("#src-li-enabled", Switch).value = cfg.linkedin_staging.enabled
        self.query_one("#src-li-path", Input).value = cfg.linkedin_staging.path
        self.query_one("#src-li-max-age", Input).value = str(cfg.linkedin_staging.max_age_hours)

    def _render_boards_table(self, provider: Literal["greenhouse", "lever"]) -> None:
        table_id = "#src-gh-table" if provider == "greenhouse" else "#src-lever-table"
        boards = self._editable_gh_boards if provider == "greenhouse" else self._editable_lever_boards
        table = self.query_one(table_id, DataTable)
        table.clear()
        for idx, b in enumerate(boards):
            status_cell = Text("On", style=MINT_SUCCESS) if b.enabled else Text("Off", style=FG_DIM)
            table.add_row(
                b.slug[:18],
                (b.company or "-")[:18],
                (b.default_country or "auto")[:6],
                status_cell,
                key=str(idx),
            )

    def _open_board_modal(self, provider: Literal["greenhouse", "lever"]) -> None:
        def _on_close(board: BoardTarget | None) -> None:
            if board is None:
                return
            target = self._editable_gh_boards if provider == "greenhouse" else self._editable_lever_boards
            target.append(board)
            self._render_boards_table(provider)
            self.notify(f"Added {provider} board '{board.slug}' (click Save sources.yaml to persist).")

        self.push_screen(BoardModal(provider), _on_close)

    def _remove_selected_board(self, provider: Literal["greenhouse", "lever"]) -> None:
        table_id = "#src-gh-table" if provider == "greenhouse" else "#src-lever-table"
        boards = self._editable_gh_boards if provider == "greenhouse" else self._editable_lever_boards
        table = self.query_one(table_id, DataTable)
        row = table.cursor_row
        if row is not None and 0 <= row < len(boards):
            removed = boards.pop(row)
            self._render_boards_table(provider)
            self.notify(f"Removed '{removed.slug}' (click Save sources.yaml to persist).")
        else:
            self.notify("Select a board row first.", severity="warning")

    def _save_sources_from_form(self) -> None:
        try:
            new_cfg = SourcesConfig(
                version=1,
                bindeleddet=BindeleddetSourceConfig(
                    enabled=self.query_one("#src-bind-enabled", Switch).value,
                    country="NO",
                ),
                finn=FinnSourceConfig(
                    enabled=self.query_one("#src-finn-enabled", Switch).value,
                    country=self.query_one("#src-finn-country", Input).value.strip() or "NO",
                    queries=_split_csv(self.query_one("#src-finn-queries", Input).value),
                    max_queries_per_run=int(
                        self.query_one("#src-finn-max-queries", Input).value.strip() or "6"
                    ),
                    max_pages_per_query=int(
                        self.query_one("#src-finn-max-pages", Input).value.strip() or "1"
                    ),
                ),
                greenhouse=ATSBoardsConfig(
                    enabled=self.query_one("#src-gh-enabled", Switch).value,
                    boards=tuple(self._editable_gh_boards),
                ),
                lever=ATSBoardsConfig(
                    enabled=self.query_one("#src-lever-enabled", Switch).value,
                    boards=tuple(self._editable_lever_boards),
                ),
                brave_search=BraveSearchConfig(
                    enabled=self.query_one("#src-brave-enabled", Switch).value,
                    max_queries_per_run=int(
                        self.query_one("#src-brave-max-queries", Input).value.strip() or "12"
                    ),
                    max_results_per_query=int(
                        self.query_one("#src-brave-max-results", Input).value.strip() or "10"
                    ),
                ),
                linkedin_staging=LinkedInStagingConfig(
                    enabled=self.query_one("#src-li-enabled", Switch).value,
                    path=self.query_one("#src-li-path", Input).value.strip()
                    or "state/linkedin_candidates.json",
                    max_age_hours=int(
                        self.query_one("#src-li-max-age", Input).value.strip() or "24"
                    ),
                ),
            )
            saved_path = self.backend.save_sources_config(new_cfg)
        except Exception as exc:
            self.notify(f"Invalid sources config: {exc}", severity="error")
            self.set_status_pill("Sources save failed", level="error")
            return

        self._refresh_all_views()
        self.set_status_pill("Saved sources.yaml", level="ok")
        self.notify(f"Saved {saved_path}")

    # ------------------------------------------------------------------
    # Profile & Tracks Editor + CV Onboarding
    # ------------------------------------------------------------------

    def _populate_profile_form(self) -> None:
        prof = self.backend.ensure_editable_profile(self.snapshot)
        self.query_one("#prof-name", Input).value = prof.candidate.name or ""
        self.query_one("#prof-summary", Input).value = prof.candidate.summary
        self.query_one("#prof-primary-countries", Input).value = ", ".join(
            prof.geography.primary_countries
        )
        self.query_one("#prof-secondary-countries", Input).value = ", ".join(
            prof.geography.secondary_countries
        )
        self.query_one("#prof-cities", Input).value = ", ".join(prof.geography.preferred_cities)
        self.query_one("#prof-seniority", Input).value = ", ".join(prof.seniority_targets)
        self.query_one("#prof-delivery", Select).value = prof.delivery.default_channel
        self.query_one("#prof-max-results", Input).value = str(prof.limits.max_results)
        self.query_one("#prof-max-company", Input).value = str(prof.limits.max_per_employer)
        self.query_one("#prof-max-years", Input).value = str(prof.hard_gates.max_years_required)
        self.query_one("#prof-max-stale", Input).value = str(prof.hard_gates.max_stale_days)
        self.query_one("#prof-allow-phd", Switch).value = prof.hard_gates.allow_phd_required
        self.query_one("#prof-allow-clearance", Switch).value = (
            prof.hard_gates.allow_security_clearance
        )
        self.query_one("#prof-exclude-senior", Switch).value = prof.hard_gates.exclude_senior_titles
        self.query_one("#prof-jev-enabled", Switch).value = prof.jev.enabled
        self.query_one("#prof-jev-broad", Switch).value = prof.jev.broad_recall

        self._editable_tracks = list(prof.tracks)
        self._render_tracks_table()

    def _render_tracks_table(self) -> None:
        table = self.query_one("#prof-tracks-table", DataTable)
        table.clear()
        for idx, t in enumerate(self._editable_tracks):
            prio = Text("Yes", style=AMBER_WARNING) if t.require_priority_employer else Text("No", style=FG_MUTED)
            table.add_row(
                t.id[:18],
                t.name[:22],
                Text(str(t.base_points), style=f"bold {PINK_PRIMARY}"),
                ", ".join(t.title_keywords[:3])[:30],
                ", ".join(t.search_queries[:2])[:26],
                prio,
                key=str(idx),
            )

    def _open_track_modal(self, existing_index: int | None) -> None:
        existing = self._editable_tracks[existing_index] if existing_index is not None else None

        def _on_close(track: TrackConfig | None) -> None:
            if track is None:
                return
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
        if row is not None and 0 <= row < len(self._editable_tracks):
            if len(self._editable_tracks) <= 1:
                self.notify("Profile must keep at least 1 track.", severity="warning")
                return
            removed = self._editable_tracks.pop(row)
            self._render_tracks_table()
            self.notify(f"Deleted track '{removed.name}' (click Save profile.yaml to persist).")
        else:
            self.notify("Select a track row first.", severity="warning")

    def _save_profile_from_form(self) -> None:
        base = self.backend.ensure_editable_profile(self.snapshot)
        try:
            primary_c = tuple(
                normalize_country_code(c, strict=True)
                for c in _split_csv(self.query_one("#prof-primary-countries", Input).value)
            )
            secondary_c = tuple(
                normalize_country_code(c, strict=True)
                for c in _split_csv(self.query_one("#prof-secondary-countries", Input).value)
            )
            delivery_val = self.query_one("#prof-delivery", Select).value
            channel = cast(
                DeliveryChannelType,
                delivery_val if delivery_val in {"telegram", "terminal"} else "telegram",
            )
            updated = CandidateProfile(
                version=base.version,
                candidate=CandidateInfo(
                    name=self.query_one("#prof-name", Input).value.strip() or None,
                    summary=self.query_one("#prof-summary", Input).value.strip(),
                    graduation_year=base.candidate.graduation_year,
                    languages=base.candidate.languages,
                    work_authorization=base.candidate.work_authorization,
                    relocation=base.candidate.relocation,
                ),
                tracks=tuple(self._editable_tracks),
                skill_signals=base.skill_signals,
                cross_bonuses=base.cross_bonuses,
                geography=GeographyConfig(
                    primary_countries=primary_c,
                    secondary_countries=secondary_c,
                    preferred_cities=_split_csv(self.query_one("#prof-cities", Input).value),
                    remote_ok=base.geography.remote_ok,
                ),
                seniority_targets=_split_csv(self.query_one("#prof-seniority", Input).value),
                hard_gates=HardGatesConfig(
                    allow_phd_required=self.query_one("#prof-allow-phd", Switch).value,
                    allow_security_clearance=self.query_one("#prof-allow-clearance", Switch).value,
                    exclude_senior_titles=self.query_one("#prof-exclude-senior", Switch).value,
                    exclude_pure_frontend=base.hard_gates.exclude_pure_frontend,
                    exclude_nontechnical_pm=base.hard_gates.exclude_nontechnical_pm,
                    max_years_required=int(
                        self.query_one("#prof-max-years", Input).value.strip() or "3"
                    ),
                    max_stale_days=int(
                        self.query_one("#prof-max-stale", Input).value.strip() or "45"
                    ),
                ),
                priority_employers=base.priority_employers,
                limits=LimitsConfig(
                    max_results=int(
                        self.query_one("#prof-max-results", Input).value.strip() or "20"
                    ),
                    max_per_country=base.limits.max_per_country,
                    max_per_employer=int(
                        self.query_one("#prof-max-company", Input).value.strip() or "4"
                    ),
                    minimum_score=base.limits.minimum_score,
                    max_digest_chars=base.limits.max_digest_chars,
                    max_llm_extractions=base.limits.max_llm_extractions,
                ),
                coverage=base.coverage,
                delivery=DeliveryConfig(default_channel=channel),
                jev=base.jev.model_copy(
                    update={
                        "enabled": self.query_one("#prof-jev-enabled", Switch).value,
                        "broad_recall": self.query_one("#prof-jev-broad", Switch).value,
                    }
                ),
            )
            saved_path = self.backend.save_profile_config(updated)
        except Exception as exc:
            self.notify(f"Invalid profile: {exc}", severity="error")
            self.set_status_pill("Profile save failed", level="error")
            return

        self._refresh_all_views()
        self.set_status_pill("Saved profile.yaml", level="ok")
        self.notify(f"Saved {saved_path}")

    def action_open_cv_onboarding(self) -> None:
        def _on_done(saved: bool | None) -> None:
            if saved:
                self._refresh_all_views()
                self.set_status_pill("CV onboarding complete", level="ok")
                self.notify("Saved generated profile.yaml & sources.yaml!")

        self.push_screen(CVOnboardingModal(self.backend), _on_done)

    # ------------------------------------------------------------------
    # Deliveries & History
    # ------------------------------------------------------------------

    def _populate_deliveries_view(self) -> None:
        table = self.query_one("#deliveries-table", DataTable)
        table.clear()
        for idx, rec in enumerate(self.snapshot.deliveries):
            sent = sum(1 for c in rec.chunks if c.status == "sent")
            total = len(rec.chunks)
            st_color = (
                MINT_SUCCESS
                if rec.status == "delivered"
                else (CORAL_ERROR if rec.status == "failed" else AMBER_WARNING)
            )
            created_clean = rec.created_at.replace("T", " ")[:19]
            table.add_row(
                rec.delivery_id[:18],
                rec.channel,
                Text(rec.status, style=f"bold {st_color}"),
                f"{sent}/{total}",
                created_clean,
                key=str(idx),
            )
        if self.snapshot.deliveries:
            self._render_delivery_detail(self.snapshot.deliveries[0])
        else:
            digest = self.snapshot.last_digest.strip()
            detail = self.query_one("#deliveries-detail", Static)
            if digest:
                detail.update(
                    f"[{FG_MUTED}]No delivery records yet.[/]\n\n"
                    f"[bold {PINK_PRIMARY}]Last Digest Preview[/]\n\n{digest}"
                )
            else:
                detail.update(f"[{FG_MUTED}]No deliveries or saved digests yet.[/]")

    @on(DataTable.RowHighlighted, "#deliveries-table")
    def _on_delivery_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.cursor_row is not None and 0 <= event.cursor_row < len(self.snapshot.deliveries):
            self._render_delivery_detail(self.snapshot.deliveries[event.cursor_row])

    def _render_delivery_detail(self, rec: DeliveryRecord) -> None:
        st_color = (
            MINT_SUCCESS
            if rec.status == "delivered"
            else (CORAL_ERROR if rec.status == "failed" else AMBER_WARNING)
        )
        created_clean = rec.created_at.replace("T", " ")[:19]
        lines = [
            f"[bold {FG_PRIMARY}]Delivery {rec.delivery_id}[/]",
            "",
            f"[{FG_MUTED}]{'Channel':<11}[/] [{CYAN_ACCENT}]{rec.channel}[/]",
            f"[{FG_MUTED}]{'Status':<11}[/] [bold {st_color}]{rec.status}[/]",
            f"[{FG_MUTED}]{'Created':<11}[/] [{FG_PRIMARY}]{created_clean}[/]",
            f"[{FG_MUTED}]{'Jobs':<11}[/] [{FG_PRIMARY}]{len(rec.selected_urls)}[/]",
            "",
            f"[bold {PINK_PRIMARY}]Chunks ({len(rec.chunks)})[/]",
        ]
        for chunk in rec.chunks:
            color = MINT_SUCCESS if chunk.status == "sent" else AMBER_WARNING
            err = f"  [{CORAL_ERROR}]{chunk.last_error}[/]" if chunk.last_error else ""
            lines.append(
                f"  [{FG_DIM}]#{chunk.index}[/]  [{color}]{chunk.status}[/]  "
                f"[{FG_MUTED}]{len(chunk.text)} chars[/]{err}"
            )
        if rec.chunks:
            lines.append("")
            lines.append(f"[bold {CYAN_ACCENT}]Message Preview[/]")
            lines.append("\n---\n".join(c.text for c in rec.chunks))
        self.query_one("#deliveries-detail", Static).update("\n".join(lines))

    def action_retry_deliveries(self) -> None:
        self.set_status_pill("Retrying deliveries…", level="running")
        self.run_worker(
            lambda: self.backend.run_deliver(DeliverOptions(retry=True)),
            thread=True,
            exclusive=True,
            exit_on_error=False,
            name="deliver-op",
        )

    def action_send_latest_digest(self) -> None:
        self.set_status_pill("Sending latest digest…", level="running")
        self.run_worker(
            lambda: self.backend.run_deliver(DeliverOptions(latest=True)),
            thread=True,
            exclusive=True,
            exit_on_error=False,
            name="deliver-op",
        )

    # ------------------------------------------------------------------
    # Doctor & .env Settings
    # ------------------------------------------------------------------

    def _populate_env_form(self) -> None:
        sec = self.snapshot.secrets
        self.query_one("#env-path-label", Static).update(
            f"[{FG_MUTED}]File: {self.snapshot.paths.config_env_path}[/]"
        )
        self.query_one("#env-openai-model", Input).value = sec.openai_model or ""
        self.query_one("#env-openai-base", Input).value = sec.openai_base_url or ""
        self.query_one("#env-tg-chat", Input).value = sec.telegram_chat_id or ""
        # Never populate raw secret values into inputs; show configured status in placeholder
        self.query_one("#env-openai-key", Input).value = ""
        self.query_one("#env-openai-key", Input).placeholder = (
            "Configured (leave blank to keep)" if sec.has_openai else "sk-..."
        )
        self.query_one("#env-openrouter-key", Input).value = ""
        self.query_one("#env-openrouter-key", Input).placeholder = (
            "Configured (leave blank to keep)" if sec.has_openrouter else "sk-or-v1-..."
        )
        self.query_one("#env-tg-token", Input).value = ""
        self.query_one("#env-tg-token", Input).placeholder = (
            "Configured (leave blank to keep)" if sec.telegram_bot_token else "123456:ABC..."
        )
        self.query_one("#env-brave-key", Input).value = ""
        self.query_one("#env-brave-key", Input).placeholder = (
            "Configured (leave blank to keep)" if sec.has_brave else "Optional BSA..."
        )

    def _render_doctor_table(self, checks: list[DoctorCheck]) -> None:
        self._doctor_checks = checks
        table = self.query_one("#doctor-table", DataTable)
        table.clear()
        for chk in checks:
            color = {
                "ok": MINT_SUCCESS,
                "warn": AMBER_WARNING,
                "error": CORAL_ERROR,
            }.get(chk.status, FG_MUTED)
            detail_clean = chk.detail if len(chk.detail) <= 27 else chk.detail[:24] + "..."
            table.add_row(
                chk.name[:20],
                Text(chk.status.upper(), style=f"bold {color}"),
                detail_clean,
            )

    def _run_local_doctor_sync(self) -> None:
        checks = self.backend.run_doctor(check_network=False)
        self._render_doctor_table(checks)

    def action_doctor_network(self) -> None:
        self.switch_view("doctor")
        self.set_status_pill("Probing endpoints…", level="running")
        self.run_worker(
            lambda: self.backend.run_doctor(check_network=True),
            thread=True,
            exclusive=True,
            exit_on_error=False,
            name="doctor-network",
        )

    def _save_env_from_form(self) -> None:
        updates: dict[str, str | None] = {
            "OPENAI_MODEL": self.query_one("#env-openai-model", Input).value.strip(),
            "OPENAI_BASE_URL": self.query_one("#env-openai-base", Input).value.strip(),
            "TELEGRAM_CHAT_ID": self.query_one("#env-tg-chat", Input).value.strip(),
        }
        # Secret fields: only overwrite when user explicitly typed a new value
        openai_key = self.query_one("#env-openai-key", Input).value.strip()
        if openai_key:
            updates["OPENAI_API_KEY"] = openai_key
        openrouter_key = self.query_one("#env-openrouter-key", Input).value.strip()
        if openrouter_key:
            updates["OPENROUTER_API_KEY"] = openrouter_key
        tg_token = self.query_one("#env-tg-token", Input).value.strip()
        if tg_token:
            updates["TELEGRAM_BOT_TOKEN"] = tg_token
        brave_key = self.query_one("#env-brave-key", Input).value.strip()
        if brave_key:
            updates["BRAVE_API_KEY"] = brave_key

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
                provider = self.snapshot.secrets.effective_llm_provider()
                self.set_status_pill(f"Model: {model_id}", level="ok")
                self.notify(f"Switched to {model_id} ({provider})")

        self.push_screen(ModelPickerModal(self.backend), _on_selected)

    def action_open_telegram_setup(self) -> None:
        def _on_saved(saved: bool | None) -> None:
            if saved:
                self._refresh_all_views()
                self.set_status_pill("Telegram configured", level="ok")
                self.notify("Telegram bot settings saved!")

        self.push_screen(TelegramSetupModal(self.backend), _on_saved)

    # ------------------------------------------------------------------
    # Schedule Generator
    # ------------------------------------------------------------------

    def _refresh_schedule_preview(self) -> None:
        cron_expr = self.query_one("#sched-cron-input", Input).value.strip() or "0 8 * * 1"
        out = self.query_one("#sched-output", Static)
        try:
            snippet = self.backend.generate_schedule(self._schedule_format, cron_expr)
            out.update(
                f"[bold {PINK_PRIMARY}]Schedule ({self._schedule_format})[/]\n\n{snippet}"
            )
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

    # ------------------------------------------------------------------
    # Background Worker Callbacks
    # ------------------------------------------------------------------

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        worker = event.worker
        if worker.name == "crawl-run":
            self._handle_crawl_worker(worker)
        elif worker.name == "doctor-network":
            self._handle_doctor_worker(worker)
        elif worker.name == "deliver-op":
            self._handle_deliver_worker(worker)

    def _handle_crawl_worker(self, worker: Worker[Any]) -> None:
        log = self.query_one("#discover-log", RichLog)
        if worker.state == WorkerState.SUCCESS:
            self._is_running_crawl = False
            result = cast(RunResult, worker.result)
            status_label = "dry-run" if result.dry_run else "matched"
            self._last_run_jobs = [
                selected_job_to_entry(j, status=status_label)
                for j in result.artifact.selected_jobs
            ]
            for attempt in result.artifact.sources:
                col = MINT_SUCCESS if attempt.status == "ok" else AMBER_WARNING
                if attempt.status in {"error", "blocked"}:
                    col = CORAL_ERROR
                warn = f" ({attempt.warning})" if attempt.warning else ""
                log.write(
                    f"  [{CYAN_ACCENT}]{attempt.id}[/] [{attempt.country}]: "
                    f"[{col}]{attempt.status}[/] · fetched={attempt.fetched_count} new={attempt.new_count}{warn}"
                )
            log.write(
                f"[bold {MINT_SUCCESS}]✓ Completed: {len(result.artifact.selected_jobs)} matched jobs.[/]"
            )
            if result.delivery_result is not None:
                d_col = MINT_SUCCESS if result.delivery_result.delivered else CORAL_ERROR
                log.write(
                    f"  Delivery ({result.delivery_result.record.channel}): "
                    f"[{d_col}]{result.delivery_result.record.status}[/]"
                )
            self._refresh_all_views()
            self.set_status_pill(
                f"Done · {len(result.artifact.selected_jobs)} matches",
                level="ok",
            )
            self.notify(f"Crawl complete: {len(result.artifact.selected_jobs)} matched jobs.")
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
            level: Literal["ok", "warn", "error"] = "error" if errors else "ok"
            self.set_status_pill(
                f"Doctor: {errors} errors" if errors else "Doctor: all checks ok",
                level=level,
            )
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
    *,
    paths: AppPaths | None = None,
    services: CLIServices | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> None:
    """Launch the interactive PashasJobAgent Textual application."""
    tui_app = PashasJobAgentApp(paths=paths, services=services, env=env, home=home)
    tui_app.run()
