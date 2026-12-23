"""Full-screen OpenCode-inspired Textual application for PashasJobAgent."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from rich.markup import escape as _esc
from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.command import Hit, Hits, Provider
from textual.containers import Horizontal, Vertical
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
from job_crawler.cli.app import CLIServices, DeliverOptions, RunOptions, RunResult
from job_crawler.cli.components import DoctorCheck
from job_crawler.config import (
    AppPaths,
    default_sources_config,
    legacy_default_profile,
    save_profile,
    save_sources,
)
from job_crawler.delivery.schedule import ScheduleFormat
from job_crawler.models import (
    APPLICATION_STATUSES,
    ATSBoardsConfig,
    ApplicationPacketResult,
    ApplicationRecord,
    ApplicationStatus,
    BindeleddetSourceConfig,
    BoardTarget,
    BraveSearchConfig,
    CandidateProfile,
    DeliveryChannelType,
    DeliveryConfig,
    DeliveryResult,
    FinnSourceConfig,
    LinkedInStagingConfig,
    SourcesConfig,
    TrackConfig,
    normalize_country_code,
)
from job_crawler.tui import backend as tui_backend
from job_crawler.tui.backend import (
    ApplyQueueItem,
    JobEntry,
    TUIBackend,
    TUIStateSnapshot,
    compute_setup_status,
    detect_pasted_api_key,
    inspect_path_input,
    selected_job_to_entry,
    split_csv as _split_csv,
)
from job_crawler.tui.modals import (
    BoardModal,
    CVFileBrowserModal,
    CVOnboardingModal,
    HelpModal,
    ModelPickerModal,
    NoteModal,
    StatusUpdateModal,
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
from job_crawler.tui.views import (
    APPLY_TABS,
    COMPACT_LABELS,
    STATUS_COLORS,
    VIEW_LABELS,
    VIEW_ORDER,
    ApplyTabId,
    ViewId,
    compose_all_views,
    fmt_ats_pair,
    fmt_critic,
    format_apply_inspector,
    format_delivery_detail,
    format_job_detail,
    format_packet_error,
    format_tracker_detail,
)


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


_BASE_ACTIONS = tuple(
    _HomeSuggestion("action", *r)
    for r in (
        (
            "run",
            "Find jobs now",
            "Search boards, score with AI & send alerts",
            "run crawl start discover fetch find jobs search",
        ),
        (
            "dry",
            "Preview jobs (dry run)",
            "Score listings without saving or sending",
            "dry preview test simulate crawl jobs",
        ),
        (
            "cv",
            "Import CV (setup)",
            "Build profile, tracks & boards from your CV",
            "cv onboard init wizard resume pdf md txt setup import",
        ),
        (
            "model",
            "Choose AI model & key",
            "Pick DeepSeek, Qwen, Claude, GPT & API key",
            "model switch llm ai key openrouter deepseek qwen kimi glm minimax china gpt claude gemini",
        ),
        (
            "telegram",
            "Set up Telegram alerts",
            "Guided @BotFather setup, Chat ID & test ping",
            "telegram bot botfather chat id notify alerts setup phone",
        ),
        (
            "sources",
            "Manage job boards",
            "FINN.no, Bindeleddet, Greenhouse & Lever",
            "sources boards finn bindeleddet greenhouse lever brave linkedin",
        ),
        (
            "profile",
            "Edit profile & tracks",
            "Countries, experience level & role tracks",
            "profile tracks countries seniority gates keywords markets",
        ),
        (
            "deliveries",
            "Alerts & digest history",
            "View sent digests and retry unsent alerts",
            "deliveries alerts telegram digest retry history outbox",
        ),
        (
            "doctor",
            "Settings & health check",
            "Test connections and manage API keys (.env)",
            "doctor settings health network env keys config token openai telegram",
        ),
        (
            "schedule",
            "Auto-run schedule",
            "Run automatically with macOS launchd or cron",
            "schedule auto cron launchd automation timer background",
        ),
        (
            "apply",
            "Open Apply Studio",
            "Review tailored CV packets, ATS & Critic scores",
            "apply studio packet tailor cv cover letter ats critic diff review",
        ),
        (
            "tracker",
            "Open Application Tracker",
            "Track pipeline stages, notes & ghost warnings",
            "tracker track pipeline applications status submitted interviewing offer",
        ),
    )
)
_ACTION_MAP = {a.key: a for a in _BASE_ACTIONS}
_VIEW_PALETTE: tuple[tuple[ViewId, str, str], ...] = (
    ("home", "Go to Home", "Setup checklist, CV drop box & quick search"),
    ("discover", "Go to Jobs", "Find matching roles, inspect AI scores & open listings"),
    ("sources", "Go to Job Boards", "Turn FINN.no, Bindeleddet, Greenhouse & Lever on or off"),
    ("profile", "Go to Profile & Tracks", "Edit countries, role tracks, or import your CV"),
    (
        "deliveries",
        "Go to Alerts & History",
        "View sent job digests and retry unsent Telegram alerts",
    ),
    ("doctor", "Go to Settings & Health", "Run health checks, pick AI model & edit API keys"),
    (
        "schedule",
        "Go to Auto-Run Schedule",
        "Set up automatic background runs (macOS launchd / cron)",
    ),
    (
        "apply",
        "Open Apply Studio",
        "Review tailored CVs, ATS & Critic scores, diffs, and approve packets",
    ),
    (
        "tracker",
        "Open Application Tracker",
        "Track application pipeline stages, ghost warnings, and notes",
    ),
)


class PashasCommandProvider(Provider):
    def _actions(self) -> list[tuple[str, str, Callable[[], Any]]]:
        a = cast("PashasJobAgentApp", self.app)
        return [
            (
                "Run Discovery Crawl",
                "Discover & verify fresh jobs across enabled sources",
                lambda: a._launch_crawl(dry_run=False),
            ),
            (
                "Run Dry-Run Preview",
                "Discover & score jobs without modifying ledger or sending",
                lambda: a._launch_crawl(dry_run=True),
            ),
            *((t, d, lambda v=vid: a.switch_view(v)) for vid, t, d in _VIEW_PALETTE),
            (
                "Open CV Onboarding Wizard",
                "Analyze a PDF/MD/TXT CV to generate tracks & sources",
                a.action_open_cv_onboarding,
            ),
            (
                "Switch LLM Model (Chinese / OpenRouter / OpenAI)",
                "Pick DeepSeek, Qwen, Kimi, GLM, MiniMax, GPT & set OpenRouter key",
                a.action_open_model_picker,
            ),
            (
                "Configure Telegram Bot (Setup & Test)",
                "Guided @BotFather setup, auto-detect Chat ID & send test message",
                a.action_open_telegram_setup,
            ),
            (
                "Run Doctor Network Checks",
                "Test live connectivity to LLM, Telegram, Bindeleddet, FINN.no",
                a.action_doctor_network,
            ),
            (
                "Retry Failed/Pending Deliveries",
                "Replay unsent digest chunks to Telegram",
                lambda: a._start_deliver("Retrying deliveries…", DeliverOptions(retry=True)),
            ),
            (
                "Send Latest Digest",
                "Deliver the most recent saved digest",
                lambda: a._start_deliver("Sending latest digest…", DeliverOptions(latest=True)),
            ),
            ("Show Keyboard Shortcuts", "Open help & navigation reference (?)", a.action_show_help),
            ("Quit PashasJobAgent", "Exit the TUI cleanly", a.exit),
        ]

    async def discover(self) -> Hits:
        for t, h, cb in self._actions():
            yield Hit(1.0, t, cb, help=h)

    async def search(self, query: str) -> Hits:
        m = self.matcher(query)
        for t, h, cb in self._actions():
            if (sc := m.match(f"{t} {h}")) > 0:
                yield Hit(sc, m.highlight(t), cb, help=h)


class PashasJobAgentApp(App[None]):
    """Comprehensive, keyboard- and mouse-navigable TUI for PashasJobAgent."""

    TITLE, SUB_TITLE, CSS, COMMANDS = (
        "PashasJobAgent",
        f"v{__version__}",
        APP_CSS,
        App.COMMANDS | {PashasCommandProvider},
    )
    BINDINGS = [
        Binding("ctrl+p", "command_palette", "Commands", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("question_mark", "show_help", "Help", show=False),
        Binding("slash", "focus_home_search", "Search", show=False),
        *(
            Binding(str(i), f"nav_view('{v}')", VIEW_LABELS[v], show=False)
            for i, v in enumerate(VIEW_ORDER, start=1)
        ),
        *(
            Binding(k, f"hotkey('{act}')", act, show=False)
            for k, act in (
                ("r", "run"),
                ("m", "model"),
                ("t", "telegram"),
                ("d", "doctor"),
                ("o", "open_job"),
                ("g", "apply_gen"),
                ("p", "apply_prev"),
                ("a", "apply_approve"),
                ("x", "apply_skip"),
                ("u", "trk_status"),
                ("n", "trk_note"),
            )
        ),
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
        self._is_running_crawl = self._digest_view_mode = self._is_generating_packet = False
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
            yield Static(
                f"[bold {FG_PRIMARY}]Pashas[/][bold {PINK_PRIMARY}]JobAgent[/]", id="nav-brand"
            )
            with Horizontal(id="nav-tabs"):
                for i, v in enumerate(VIEW_ORDER, start=1):
                    yield Button(
                        f"{i} {VIEW_LABELS[v]}",
                        id=f"nav-{v}",
                        classes="nav-btn -active" if v == "home" else "nav-btn",
                    )
            yield Static(self._idle_status_text(), id="status-pill-box")
        with ContentSwitcher(initial="view-home", id="main-switcher"):
            yield from compose_all_views(
                self._home_subtitle(), self._home_meta(), self._home_stats()
            )
        hints = "  ".join(
            f"[bold {FG_PRIMARY}]{k}[/] [{FG_MUTED}]{d}[/]"
            for k, d in (
                ("Enter", "select"),
                ("Esc", "home"),
                ("Tab", "next"),
                ("1-9", "pages"),
                ("Ctrl+P", "menu"),
                ("?", "help"),
                ("Ctrl+Q", "quit"),
            )
        )
        yield Static(
            f"[bold {PINK_PRIMARY}]PashasJobAgent[/] [{FG_DIM}]v{__version__}[/]  [{FG_DIM}]|[/]  {hints}",
            id="bottom-bar",
        )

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
        self._update_responsive(self.size.width)
        self.query_one("#home-search-input", Input).focus()

    def on_resize(self, e: events.Resize) -> None:
        self._update_responsive(e.size.width)

    def _update_responsive(self, w: int) -> None:
        try:
            self.query_one("#home-logo", Static).update(render_brand_logo(w))
            self.query_one("#nav-brand", Static).update(
                f"[bold {PINK_PRIMARY}]PJA[/]"
                if w < 118
                else f"[bold {FG_PRIMARY}]Pashas[/][bold {PINK_PRIMARY}]JobAgent[/]"
            )
            lbls = COMPACT_LABELS if w < 104 else VIEW_LABELS
            for i, v in enumerate(VIEW_ORDER, start=1):
                self.query_one(f"#nav-{v}", Button).label = f"{i} {lbls[v]}"
        except Exception:
            pass

    def _idle_status_text(self) -> str:
        st = compute_setup_status(self.snapshot)
        return (
            f"Ready · {len(self.snapshot.enabled_source_names)} boards"
            if st.ready_to_search
            else f"Setup {st.completed_required}/{st.total_required}"
        )

    def set_status_pill(
        self, text: str, *, level: Literal["default", "running", "ok", "warn", "error"] = "default"
    ) -> None:
        p = self.query_one("#status-pill-box", Static)
        p.remove_class("running", "ok", "warn", "error")
        if level != "default":
            p.add_class(level)
        p.update(text)

    def _home_subtitle(self) -> str:
        st = compute_setup_status(self.snapshot)
        if not st.has_llm and not st.has_profile:
            return "Welcome! Set up in 2 easy steps: connect an AI key and drop your CV path below."
        if not st.has_llm:
            return (
                "Almost ready — connect an AI key (Step 1) so we can read your CV and score jobs."
            )
        return (
            "One step left — drop your CV (.pdf, .md, .txt) into the box below or click Browse CV."
            if not st.has_profile
            else "Drop a CV path to update your profile, search jobs, or click Find Jobs."
        )

    def _home_meta(self) -> str:
        s = self.snapshot
        srcs = (
            f"{len(s.enabled_source_names)} job boards"
            if s.enabled_source_names
            else "No job boards yet"
        )
        return f"[{CYAN_ACCENT}]{s.secrets.openai_model or 'gpt-4o-mini'}[/] [{FG_DIM}]via[/] [{FG_SECONDARY}]{s.secrets.effective_llm_provider()}[/]  [{FG_DIM}]·[/]  [{AMBER_WARNING}]{s.profile.delivery.default_channel.title() if s.profile else 'Terminal'}[/]  [{FG_DIM}]·[/]  [{MINT_SUCCESS}]{srcs}[/]{'' if s.secrets.has_llm else f'  [{CORAL_ERROR}]AI key needed[/]'}"

    def _home_stats(self) -> str:
        s, pend = self.snapshot, sum(1 for d in self.snapshot.deliveries if d.status != "delivered")
        return f"[{FG_MUTED}]Role tracks[/] [bold {FG_PRIMARY}]{len(s.profile.tracks) if s.profile else 0}[/]  [{FG_DIM}]·[/]  [{FG_MUTED}]Markets[/] [{CYAN_ACCENT}]{', '.join(s.profile.geography.primary_countries) if s.profile else 'Not set yet'}[/]  [{FG_DIM}]·[/]  [{FG_MUTED}]Saved jobs[/] [bold {FG_PRIMARY}]{len(self._all_jobs())}[/]{f'  [{FG_DIM}]·[/]  [{AMBER_WARNING}]{pend} unsent alert[/]' if pend else ''}"

    def _refresh_home_setup(self) -> None:
        st, inp = compute_setup_status(self.snapshot), self.query_one("#home-search-input", Input)
        self.query_one("#home-subtitle", Static).update(self._home_subtitle())
        inp.placeholder = (
            "Drop your CV here (.pdf, .md, .txt) or paste its path…"
            if not st.has_profile
            else 'Drop a CV path, search jobs, or type "run", "finn", "model"…'
        )
        sc, qa = (
            self.query_one("#home-setup-card", Vertical),
            self.query_one("#home-quick-actions", Horizontal),
        )
        if inp.value.strip():
            sc.display = qa.display = False
            return
        sc.display, qa.display = not st.ready_to_search, st.ready_to_search
        if not st.ready_to_search:
            self.query_one("#home-setup-title", Static).update(
                f"[bold {FG_PRIMARY}]Getting Started[/]  [{FG_MUTED}]{st.completed_required} of {st.total_required} required steps done — click the highlighted step[/]"
            )
            for bid, done, ld, lt, nxt in (
                (
                    "#btn-step-model",
                    st.has_llm,
                    "✓ 1. AI Ready",
                    "1. Connect AI →",
                    st.next_step == "model",
                ),
                (
                    "#btn-step-cv",
                    st.has_profile,
                    "✓ 2. CV Imported",
                    "2. Import CV →",
                    st.next_step == "cv",
                ),
                (
                    "#btn-step-telegram",
                    st.has_telegram,
                    "✓ 3. Telegram On",
                    "3. Telegram (Opt.)",
                    False,
                ),
            ):
                b = self.query_one(bid, Button)
                b.label = ld if done else lt
                b.variant = "primary" if nxt else "default"
                b.set_class(done, "-step-done")

    def _all_jobs(self) -> list[JobEntry]:
        merged: dict[str, JobEntry] = {}
        for job in (*self._last_run_jobs, *self.snapshot.ledger_jobs):
            merged.setdefault(job.url, job)
        return list(merged.values())

    def _fill_table(
        self,
        tid: str,
        rows: Sequence[tuple[Any, ...]],
        *,
        sel_id: str | None = None,
        ids: Sequence[str] | None = None,
    ) -> str | None:
        t = self.query_one(tid, DataTable)
        t.clear()
        for i, r in enumerate(rows):
            t.add_row(*r, key=str(i))
        if not ids:
            return None
        chosen = sel_id if (sel_id and sel_id in ids) else ids[0]
        t.move_cursor(row=ids.index(chosen))
        return chosen

    def _refresh_all_views(self) -> None:
        self.snapshot = self.backend.load_snapshot()
        if not self._is_running_crawl:
            self.set_status_pill(
                self._idle_status_text(),
                level="default" if compute_setup_status(self.snapshot).ready_to_search else "warn",
            )
        self._refresh_home_setup()
        self.query_one("#home-meta-bar", Static).update(self._home_meta())
        self.query_one("#home-quick-stats", Static).update(self._home_stats())
        self._rebuild_home_suggestions(self.query_one("#home-search-input", Input).value)
        self._populate_discover()
        self._populate_sources()
        self._populate_profile()
        self._populate_deliveries()
        self._populate_env()
        self._render_doctor_table(self.backend.run_doctor(check_network=False))
        self._refresh_schedule()
        self._populate_apply()
        self._populate_tracker()

    def switch_view(self, view_id: ViewId) -> None:
        self.current_view = view_id
        self.query_one("#main-switcher", ContentSwitcher).current = f"view-{view_id}"
        for v in VIEW_ORDER:
            self.query_one(f"#nav-{v}", Button).set_class(v == view_id, "-active")
        if view_id == "deliveries":
            self._populate_deliveries()
        elif view_id == "doctor":
            self._render_doctor_table(self.backend.run_doctor(check_network=False))
        elif view_id == "apply":
            self._populate_apply()
        elif view_id == "tracker":
            self._populate_tracker()
        if focus_tid := {
            "home": ("#home-search-input", Input),
            "discover": ("#discover-table", DataTable),
            "apply": ("#apply-table", DataTable),
            "tracker": ("#tracker-table", DataTable),
        }.get(view_id):
            self.query_one(*focus_tid).focus()

    def on_key(self, e: events.Key) -> None:
        fid = getattr(self.focused, "id", None)
        if e.key == "tab" and (
            (fid == "home-search-input" and not self._in("#home-search-input"))
            or not isinstance(self.focused, Input)
        ):
            e.prevent_default()
            e.stop()
            self.switch_view(
                VIEW_ORDER[(VIEW_ORDER.index(self.current_view) + 1) % len(VIEW_ORDER)]
            )
        elif (
            e.key == "down"
            and fid == "home-search-input"
            and (lv := self.query_one("#home-results-list", ListView)).children
        ):
            e.prevent_default()
            e.stop()
            lv.focus()
            lv.index = 0

    def action_nav_view(self, v: str) -> None:
        if not isinstance(self.focused, Input) and v in VIEW_ORDER:
            self.switch_view(cast(ViewId, v))

    def action_focus_home_search(self) -> None:
        if not isinstance(self.focused, Input):
            self.switch_view("home")
            self.query_one("#home-search-input", Input).focus()

    def action_show_help(self) -> None:
        if not isinstance(self.focused, Input):
            self.push_screen(HelpModal())

    def action_handle_escape(self) -> None:
        if self.current_view == "home":
            inp = self.query_one("#home-search-input", Input)
            inp.value = ""
            inp.focus()
        else:
            self.switch_view("home")

    def action_hotkey(self, kind: str) -> None:
        if isinstance(self.focused, Input):
            return
        v = self.current_view
        fn = {
            "run": lambda: self._launch_crawl(dry_run=False),
            "model": self.action_open_model_picker,
            "telegram": self.action_open_telegram_setup,
            "doctor": lambda: self.switch_view("doctor"),
            "open_job": lambda: (
                self._open_url(self._selected_job.url)
                if (v == "discover" and self._selected_job)
                else None
            ),
            "apply_gen": lambda: self._start_packet_gen() if v == "apply" else None,
            "apply_prev": lambda: self._preview_pdfs() if v == "apply" else None,
            "apply_approve": lambda: self._approve_packet() if v == "apply" else None,
            "apply_skip": lambda: self._skip_apply() if v == "apply" else None,
            "trk_status": lambda: self._open_tracker_modal("status") if v == "tracker" else None,
            "trk_note": lambda: self._open_tracker_modal("note") if v == "tracker" else None,
        }.get(kind)
        if fn:
            fn()

    def _rebuild_home_suggestions(self, query: str) -> None:
        s, suggs = query.strip(), []
        if not s:
            st = compute_setup_status(self.snapshot)
            order = (
                ("model", "cv", "telegram", "sources")
                if not st.has_llm
                else (
                    ("cv", "run", "telegram", "sources")
                    if not st.has_profile
                    else ("run", "apply", "tracker", "cv", "model", "sources")
                )
            )
            suggs = [_ACTION_MAP[k] for k in order]
        elif (det := detect_pasted_api_key(s)) is not None:
            suggs = [
                _HomeSuggestion(
                    "api_key",
                    det[0],
                    f"Save OpenRouter key ({det[1]})",
                    "Press Enter to open AI Model picker with this key pre-filled",
                    "",
                    secret_value=s,
                )
            ]
        elif (pi := inspect_path_input(s, home=self.backend.home)) is not None:
            if pi.kind == "cv_file":
                suggs = [
                    _HomeSuggestion(
                        "cv_file",
                        str(pi.path),
                        f"Import CV: {pi.path.name}",
                        "Press Enter to preview & build your profile",
                        "",
                        path=pi.path,
                    )
                ]
            elif pi.kind in {"directory", "partial"}:
                suggs = [
                    _HomeSuggestion(
                        "directory",
                        str(c),
                        f"{c.name}/",
                        f"Open folder ({c.parent.name or '/'})",
                        "",
                        path=c,
                    )
                    if c.is_dir()
                    else _HomeSuggestion(
                        "cv_file",
                        str(c),
                        f"Import CV: {c.name}",
                        f"Use this CV from {c.parent.name or '/'}",
                        "",
                        path=c,
                    )
                    for c in pi.candidates
                ] or [
                    _HomeSuggestion(
                        "notice",
                        "empty-dir",
                        f"Folder: {pi.path.name or str(pi.path)}",
                        "No .pdf, .md, or .txt CV files found here — try Browse CV…",
                        "",
                        path=pi.path,
                    )
                ]
            elif pi.kind == "unsupported_file":
                suggs = [
                    _HomeSuggestion(
                        "notice",
                        "unsupported",
                        f"Unsupported file ({pi.path.suffix})",
                        "Please export your CV as .pdf, .md, or .txt first",
                        "",
                        path=pi.path,
                    )
                ]
            else:
                suggs = [
                    _HomeSuggestion(
                        "notice",
                        "not-found",
                        f"File not found: {pi.path.name or s}",
                        "Check the path, drag your CV from Finder, or click Browse CV…",
                        "",
                        path=pi.path,
                    )
                ]
        else:
            cl, toks = s.lower(), s.lower().split()
            scored = [
                (
                    (
                        4
                        if it.key == cl
                        else (
                            3
                            if all(t in it.keywords.split() for t in toks)
                            else (2 if all(t in it.label.lower() for t in toks) else 1)
                        )
                    ),
                    -i,
                    it,
                )
                for i, it in enumerate(_BASE_ACTIONS)
                if all(t in f"{it.key} {it.label} {it.detail} {it.keywords}".lower() for t in toks)
            ]
            suggs = [it for _, _, it in sorted(scored, reverse=True)]
            for j in self._all_jobs():
                if all(
                    t
                    in f"{j.title} {j.company} {j.location} {j.country} {j.source} {j.lane} {' '.join(j.signals)}".lower()
                    for t in toks
                ):
                    suggs.append(
                        _HomeSuggestion(
                            "job",
                            j.url,
                            f"{f'[{j.score}] ' if j.score is not None else ''}{j.title[:26]}",
                            f"{j.company or 'Unknown'} · {j.location or j.country} · {j.source}",
                            "",
                            j,
                        )
                    )
                if len(suggs) >= 10:
                    break
        self._home_suggestions = suggs
        lv = self.query_one("#home-results-list", ListView)
        lv.clear()
        if not suggs:
            lv.append(
                ListItem(
                    Static(
                        f"[{FG_MUTED}]No matching commands or jobs for {query!r}. Press Enter to filter Jobs, or drop a CV file path.[/]"
                    )
                )
            )
            return
        sty = {
            "cv_file": (MINT_SUCCESS, "★"),
            "directory": (CYAN_ACCENT, "▸"),
            "api_key": (AMBER_WARNING, "★"),
            "notice": (AMBER_WARNING, "!"),
            "action": (PINK_PRIMARY, "▸"),
            "job": (CYAN_ACCENT, "·"),
        }
        for it in suggs:
            acc, pre = sty.get(it.kind, (PINK_PRIMARY, "▸"))
            lv.append(
                ListItem(
                    Static(
                        f"[{acc}]{pre}[/] [bold {FG_PRIMARY}]{it.label[:28]:<28}[/]  [{FG_MUTED}]{it.detail[:54]}[/]"
                    )
                )
            )

    def _exec_home(self, item: _HomeSuggestion) -> None:
        inp = self.query_one("#home-search-input", Input)
        if item.kind == "directory" and item.path:
            inp.value = f"{item.path}/"
            inp.cursor_position = len(inp.value)
            inp.focus()
            return
        if item.kind == "notice":
            self.notify(item.detail, severity="warning")
            return
        inp.value = ""
        if item.kind == "cv_file" and item.path:
            self.action_open_cv_onboarding(initial_cv_path=item.path)
        elif item.kind == "api_key" and item.secret_value:
            self.action_open_model_picker(initial_openrouter_key=item.secret_value)
        elif item.kind == "job" and item.job:
            self.switch_view("discover")
            self._selected_job, self._digest_view_mode = item.job, False
            self.query_one("#discover-detail", Static).update(
                format_job_detail(
                    self._selected_job, digest_mode=False, last_digest=self.snapshot.last_digest
                )
            )
        elif item.key in {"run", "dry", "cv", "model", "telegram"}:
            {
                "run": lambda: self._launch_crawl(dry_run=False),
                "dry": lambda: self._launch_crawl(dry_run=True),
                "cv": self.action_open_cv_onboarding,
                "model": self.action_open_model_picker,
                "telegram": self.action_open_telegram_setup,
            }[item.key]()
        elif item.key in VIEW_ORDER:
            self.switch_view(cast(ViewId, item.key))

    @on(Input.Changed)
    def _on_any_input_changed(self, e: Input.Changed) -> None:
        iid = e.input.id
        if iid == "home-search-input":
            self._refresh_home_setup()
            self._rebuild_home_suggestions(e.value)
        elif iid == "discover-filter":
            self._populate_discover()
        elif iid == "tracker-filter":
            self._populate_tracker()

    @on(Input.Submitted, "#home-search-input")
    def _on_home_submit(self, e: Input.Submitted) -> None:
        if self._home_suggestions:
            self._exec_home(self._home_suggestions[0])
        elif e.value.strip():
            self.switch_view("discover")
            self.query_one("#discover-filter", Input).value = e.value.strip()

    @on(ListView.Selected, "#home-results-list")
    def _on_home_pick(self, e: ListView.Selected) -> None:
        if (i := e.list_view.index) is not None and 0 <= i < len(self._home_suggestions):
            self._exec_home(self._home_suggestions[i])

    @on(Select.Changed, "#tracker-status-filter")
    def _on_tracker_status_sel(self, _e: Select.Changed) -> None:
        self._populate_tracker()

    @on(DataTable.RowHighlighted)
    def _on_table_highlight(self, e: DataTable.RowHighlighted) -> None:
        tid, r = e.data_table.id, e.cursor_row
        if r is None:
            return
        if tid == "discover-table" and 0 <= r < len(self._displayed_jobs):
            self._selected_job = self._displayed_jobs[r]
            self.query_one("#discover-detail", Static).update(
                format_job_detail(
                    self._selected_job,
                    digest_mode=self._digest_view_mode,
                    last_digest=self.snapshot.last_digest,
                )
            )
        elif tid == "deliveries-table" and 0 <= r < len(self.snapshot.deliveries):
            self.query_one("#deliveries-detail", Static).update(
                format_delivery_detail(self.snapshot.deliveries[r])
            )
        elif tid == "apply-table" and 0 <= r < len(self._apply_items):
            self._selected_apply_id = self._apply_items[r].job_id
            self._render_apply_inspector()
        elif tid == "tracker-table" and 0 <= r < len(self._tracker_records):
            self._selected_tracker_id = self._tracker_records[r].job_id
            self.query_one("#tracker-detail", Static).update(
                format_tracker_detail(self._tracker_records[r])
            )

    def _fail(self, pill: str, msg: str) -> None:
        self.set_status_pill(pill, level="error")
        self.notify(msg, severity="error", timeout=10)

    def _ok(self, pill: str, msg: str) -> None:
        self._refresh_all_views()
        self.set_status_pill(pill, level="ok")
        self.notify(msg)

    def _reload_with_notice(self, msg: str) -> None:
        self._refresh_all_views()
        self.notify(msg)

    def _toggle_digest(self) -> None:
        self._digest_view_mode = not self._digest_view_mode
        self.query_one("#discover-detail", Static).update(
            format_job_detail(
                self._selected_job,
                digest_mode=self._digest_view_mode,
                last_digest=self.snapshot.last_digest,
            )
        )

    def _open_url(self, url: str) -> None:
        if tui_backend.open_url_in_browser(url):
            self.notify(f"Opened {url}")
        else:
            self.notify("Could not open URL in browser.", severity="warning")

    @on(Button.Pressed)
    def _on_btn(self, e: Button.Pressed) -> None:
        bid = e.button.id or ""
        if bid.startswith("nav-") and bid[4:] in VIEW_ORDER:
            self.switch_view(cast(ViewId, bid[4:]))
            return
        if bid.startswith("btn-tab-"):
            self._apply_tab = cast(ApplyTabId, bid[8:])
            for tid, _, b in APPLY_TABS:
                self.query_one(f"#{b}", Button).variant = (
                    "primary" if tid == self._apply_tab else "default"
                )
            self._render_apply_inspector()
            return
        if bid in ("btn-sched-cron", "btn-sched-launchd"):
            self._schedule_format = "cron" if bid.endswith("cron") else "launchd"
            self.query_one("#btn-sched-cron", Button).variant = (
                "primary" if self._schedule_format == "cron" else "default"
            )
            self.query_one("#btn-sched-launchd", Button).variant = (
                "primary" if self._schedule_format == "launchd" else "default"
            )
            self._refresh_schedule()
            return
        if preset := {
            "btn-sched-daily": "0 8 * * *",
            "btn-sched-weekdays": "0 8 * * 1-5",
            "btn-sched-weekly": "0 8 * * 1",
        }.get(bid):
            self.query_one("#sched-cron-input", Input).value = preset
            self._refresh_schedule()
            return
        if bid == "btn-doc-local":
            self._render_doctor_table(self.backend.run_doctor(check_network=False))
            self.notify("Local health checks completed")
            return
        if fn := {
            "btn-home-browse-cv": lambda: self.push_screen(
                CVFileBrowserModal(home=self.backend.home),
                lambda c: self.action_open_cv_onboarding(initial_cv_path=c) if c else None,
            ),
            "btn-step-model": self.action_open_model_picker,
            "btn-home-model": self.action_open_model_picker,
            "btn-switch-model": self.action_open_model_picker,
            "btn-step-cv": self.action_open_cv_onboarding,
            "btn-home-cv": self.action_open_cv_onboarding,
            "btn-cv-onboarding": self.action_open_cv_onboarding,
            "btn-step-telegram": self.action_open_telegram_setup,
            "btn-home-telegram": self.action_open_telegram_setup,
            "btn-setup-telegram-prof": self.action_open_telegram_setup,
            "btn-setup-telegram-deliv": self.action_open_telegram_setup,
            "btn-setup-telegram-doc": self.action_open_telegram_setup,
            "btn-home-run": lambda: self._launch_crawl(dry_run=False),
            "btn-run-full": lambda: self._launch_crawl(dry_run=False),
            "btn-home-dry": lambda: self._launch_crawl(dry_run=True),
            "btn-run-dry": lambda: self._launch_crawl(dry_run=True),
            "btn-run-deliver": lambda: self._start_deliver(
                "Sending latest digest…", DeliverOptions(latest=True)
            ),
            "btn-deliv-latest": lambda: self._start_deliver(
                "Sending latest digest…", DeliverOptions(latest=True)
            ),
            "btn-deliv-retry": lambda: self._start_deliver(
                "Retrying deliveries…", DeliverOptions(retry=True)
            ),
            "btn-toggle-digest": self._toggle_digest,
            "btn-open-url": lambda: (
                self._open_url(self._selected_job.url)
                if self._selected_job
                else self.notify("Select a job first.", severity="warning")
            ),
            "btn-sources-reload": lambda: self._reload_with_notice("Reloaded sources.yaml"),
            "btn-sources-save": self._save_sources,
            "btn-gh-add": lambda: self._board_op("greenhouse", True),
            "btn-gh-remove": lambda: self._board_op("greenhouse", False),
            "btn-lever-add": lambda: self._board_op("lever", True),
            "btn-lever-remove": lambda: self._board_op("lever", False),
            "btn-profile-reload": lambda: self._reload_with_notice("Reloaded profile.yaml"),
            "btn-profile-save": self._save_profile_from_form,
            "btn-track-add": lambda: self._open_track_modal(None),
            "btn-track-edit": lambda: self._track_sel(edit=True),
            "btn-track-delete": lambda: self._track_sel(edit=False),
            "btn-deliv-refresh": lambda: self._reload_with_notice("Refreshed alerts"),
            "btn-doc-network": self.action_doctor_network,
            "btn-env-save": self._save_env,
            "btn-sched-generate": self._refresh_schedule,
            "btn-sched-copy": self._copy_schedule,
            "btn-apply-generate": self._start_packet_gen,
            "btn-apply-preview": self._preview_pdfs,
            "btn-apply-approve": self._approve_packet,
            "btn-apply-skip": self._skip_apply,
            "btn-apply-refresh": lambda: self._reload_with_notice("Refreshed Apply Studio"),
            "btn-tracker-status": lambda: self._open_tracker_modal("status"),
            "btn-tracker-note": lambda: self._open_tracker_modal("note"),
            "btn-tracker-open-apply": self._open_tracker_in_apply,
            "btn-tracker-refresh": lambda: self._reload_with_notice("Refreshed Tracker"),
        }.get(bid):
            fn()

    # -- View Population & Actions --

    def _populate_discover(self) -> None:
        toks = self._in("#discover-filter").lower().split()
        self._displayed_jobs = [
            j
            for j in self._all_jobs()
            if not toks
            or all(
                k
                in f"{j.title} {j.company} {j.location} {j.country} {j.source} {j.lane} {j.status} {' '.join(j.signals)}".lower()
                for k in toks
            )
        ]
        self._fill_table(
            "#discover-table",
            [
                (
                    Text(
                        f"{j.score:>3}",
                        style=f"bold {PINK_PRIMARY if j.score >= 85 else (MINT_SUCCESS if j.score >= 70 else FG_SECONDARY)}",
                    )
                    if j.score is not None
                    else Text("  -", style=FG_DIM),
                    j.title[:26],
                    (j.company or "-")[:12],
                    (j.country or j.location or "-")[:4],
                    (j.source or "-")[:11],
                    Text(
                        j.status[:9],
                        style=MINT_SUCCESS
                        if j.status in {"matched", "reported"}
                        else (CYAN_ACCENT if j.status == "dry-run" else FG_MUTED),
                    ),
                )
                for j in self._displayed_jobs
            ],
        )
        if self._displayed_jobs and (
            self._selected_job is None or self._selected_job not in self._displayed_jobs
        ):
            self._selected_job = self._displayed_jobs[0]
        self.query_one("#discover-detail", Static).update(
            format_job_detail(
                self._selected_job,
                digest_mode=self._digest_view_mode,
                last_digest=self.snapshot.last_digest,
            )
        )

    def _launch_crawl(self, *, dry_run: bool) -> None:
        if self._is_running_crawl:
            self.notify("A discovery crawl is already running.", severity="warning")
            return
        self.switch_view("discover")
        max_ext = None
        if raw := self._in("#discover-max-ext"):
            try:
                if (max_ext := int(raw)) < 0:
                    raise ValueError
            except ValueError:
                self.notify("Max LLM extractions must be a non-negative integer.", severity="error")
                return
        opts, self._is_running_crawl = (
            RunOptions(
                dry_run=dry_run,
                no_deliver=dry_run,
                terminal=self._sw("#discover-terminal-only"),
                max_extractions=max_ext,
            ),
            True,
        )
        mode = "Dry run" if dry_run else "Discovery crawl"
        self.set_status_pill(f"{mode} running…", level="running")
        self.query_one("#discover-log", RichLog).write(
            f"[bold {PINK_PRIMARY}]▶ Starting {mode}…[/]"
        )
        self.run_worker(
            lambda: self.backend.run_crawl(opts),
            thread=True,
            exclusive=True,
            exit_on_error=False,
            name="crawl-run",
        )

    def _populate_sources(self) -> None:
        c = self.snapshot.sources or default_sources_config()
        for wid, v in (
            ("#src-finn-country", c.finn.country),
            ("#src-finn-queries", ", ".join(c.finn.queries)),
            ("#src-finn-max-queries", str(c.finn.max_queries_per_run)),
            ("#src-finn-max-pages", str(c.finn.max_pages_per_query)),
            ("#src-brave-max-queries", str(c.brave_search.max_queries_per_run)),
            ("#src-brave-max-results", str(c.brave_search.max_results_per_query)),
            ("#src-li-path", c.linkedin_staging.path),
            ("#src-li-max-age", str(c.linkedin_staging.max_age_hours)),
        ):
            self.query_one(wid, Input).value = v
        for wid, f in (
            ("#src-finn-enabled", c.finn.enabled),
            ("#src-bind-enabled", c.bindeleddet.enabled),
            ("#src-gh-enabled", c.greenhouse.enabled),
            ("#src-lever-enabled", c.lever.enabled),
            ("#src-brave-enabled", c.brave_search.enabled),
            ("#src-li-enabled", c.linkedin_staging.enabled),
        ):
            self.query_one(wid, Switch).value = f
        self._editable_gh_boards, self._editable_lever_boards = (
            list(c.greenhouse.boards),
            list(c.lever.boards),
        )
        self._render_boards("greenhouse")
        self._render_boards("lever")

    def _render_boards(self, prov: Literal["greenhouse", "lever"]) -> None:
        tid, bs = (
            ("#src-gh-table", self._editable_gh_boards)
            if prov == "greenhouse"
            else ("#src-lever-table", self._editable_lever_boards)
        )
        self._fill_table(
            tid,
            [
                (
                    b.slug[:18],
                    (b.company or "-")[:18],
                    (b.default_country or "auto")[:6],
                    Text("On", style=MINT_SUCCESS) if b.enabled else Text("Off", style=FG_DIM),
                )
                for b in bs
            ],
        )

    def _board_op(self, prov: Literal["greenhouse", "lever"], add: bool) -> None:
        tid, bs = (
            ("#src-gh-table", self._editable_gh_boards)
            if prov == "greenhouse"
            else ("#src-lever-table", self._editable_lever_boards)
        )
        if add:

            def _added(b: BoardTarget | None) -> None:
                if b is not None:
                    bs.append(b)
                    self._render_boards(prov)
                    self.notify(
                        f"Added {prov} board '{b.slug}' (click Save sources.yaml to persist)."
                    )

            self.push_screen(BoardModal(prov), _added)
        elif (r := self.query_one(tid, DataTable).cursor_row) is not None and 0 <= r < len(bs):
            rem = bs.pop(r)
            self._render_boards(prov)
            self.notify(f"Removed '{rem.slug}' (click Save sources.yaml to persist).")
        else:
            self.notify("Select a board row first.", severity="warning")

    def _save_sources(self) -> None:
        try:
            saved = save_sources(
                SourcesConfig(
                    version=1,
                    bindeleddet=BindeleddetSourceConfig(
                        enabled=self._sw("#src-bind-enabled"), country="NO"
                    ),
                    finn=FinnSourceConfig(
                        enabled=self._sw("#src-finn-enabled"),
                        country=self._in("#src-finn-country") or "NO",
                        queries=_split_csv(self.query_one("#src-finn-queries", Input).value),
                        max_queries_per_run=int(self._in("#src-finn-max-queries") or "6"),
                        max_pages_per_query=int(self._in("#src-finn-max-pages") or "1"),
                    ),
                    greenhouse=ATSBoardsConfig(
                        enabled=self._sw("#src-gh-enabled"), boards=tuple(self._editable_gh_boards)
                    ),
                    lever=ATSBoardsConfig(
                        enabled=self._sw("#src-lever-enabled"),
                        boards=tuple(self._editable_lever_boards),
                    ),
                    brave_search=BraveSearchConfig(
                        enabled=self._sw("#src-brave-enabled"),
                        max_queries_per_run=int(self._in("#src-brave-max-queries") or "12"),
                        max_results_per_query=int(self._in("#src-brave-max-results") or "10"),
                    ),
                    linkedin_staging=LinkedInStagingConfig(
                        enabled=self._sw("#src-li-enabled"),
                        path=self._in("#src-li-path") or "state/linkedin_candidates.json",
                        max_age_hours=int(self._in("#src-li-max-age") or "24"),
                    ),
                ),
                self.backend.paths.sources_path,
            )
        except Exception as exc:
            self._fail("Sources save failed", f"Invalid sources config: {exc}")
            return
        self._ok("Saved sources.yaml", f"Saved {saved}")

    def _populate_profile(self) -> None:
        p = self.snapshot.profile or legacy_default_profile()
        for wid, v in (
            ("#prof-name", p.candidate.name or ""),
            ("#prof-summary", p.candidate.summary),
            ("#prof-primary-countries", ", ".join(p.geography.primary_countries)),
            ("#prof-secondary-countries", ", ".join(p.geography.secondary_countries)),
            ("#prof-cities", ", ".join(p.geography.preferred_cities)),
            ("#prof-seniority", ", ".join(p.seniority_targets)),
            ("#prof-max-results", str(p.limits.max_results)),
            ("#prof-max-company", str(p.limits.max_per_employer)),
            ("#prof-max-years", str(p.hard_gates.max_years_required)),
            ("#prof-max-stale", str(p.hard_gates.max_stale_days)),
        ):
            self.query_one(wid, Input).value = v
        self.query_one("#prof-delivery", Select).value = p.delivery.default_channel
        for wid, f in (
            ("#prof-allow-phd", p.hard_gates.allow_phd_required),
            ("#prof-allow-clearance", p.hard_gates.allow_security_clearance),
            ("#prof-exclude-senior", p.hard_gates.exclude_senior_titles),
            ("#prof-jev-enabled", p.jev.enabled),
            ("#prof-jev-broad", p.jev.broad_recall),
        ):
            self.query_one(wid, Switch).value = f
        self._editable_tracks = list(p.tracks)
        self._render_tracks()

    def _render_tracks(self) -> None:
        self._fill_table(
            "#prof-tracks-table",
            [
                (
                    t.id[:18],
                    t.name[:22],
                    Text(str(t.base_points), style=f"bold {PINK_PRIMARY}"),
                    ", ".join(t.title_keywords[:3])[:30],
                    ", ".join(t.search_queries[:2])[:26],
                    Text("Yes", style=AMBER_WARNING)
                    if t.require_priority_employer
                    else Text("No", style=FG_MUTED),
                )
                for t in self._editable_tracks
            ],
        )

    def _open_track_modal(self, idx: int | None) -> None:
        def _done(tr: TrackConfig | None) -> None:
            if tr is not None:
                if idx is not None:
                    self._editable_tracks[idx] = tr
                else:
                    self._editable_tracks.append(tr)
                self._render_tracks()
                self.notify(f"Updated track '{tr.name}' (click Save profile.yaml to persist).")

        self.push_screen(TrackModal(self._editable_tracks[idx] if idx is not None else None), _done)

    def _track_sel(self, *, edit: bool) -> None:
        r = self.query_one("#prof-tracks-table", DataTable).cursor_row
        if r is None or not (0 <= r < len(self._editable_tracks)):
            self.notify("Select a track row first.", severity="warning")
        elif edit:
            self._open_track_modal(r)
        elif len(self._editable_tracks) <= 1:
            self.notify("Profile must keep at least 1 track.", severity="warning")
        else:
            rem = self._editable_tracks.pop(r)
            self._render_tracks()
            self.notify(f"Deleted track '{rem.name}' (click Save profile.yaml to persist).")

    def _save_profile_from_form(self) -> None:
        b = self.snapshot.profile or legacy_default_profile()
        try:
            dv = self.query_one("#prof-delivery", Select).value
            upd = b.model_copy(
                update={
                    "candidate": b.candidate.model_copy(
                        update={
                            "name": self._in("#prof-name") or None,
                            "summary": self._in("#prof-summary"),
                        }
                    ),
                    "tracks": tuple(self._editable_tracks),
                    "geography": b.geography.model_copy(
                        update={
                            "primary_countries": tuple(
                                normalize_country_code(c, strict=True)
                                for c in _split_csv(self._in("#prof-primary-countries"))
                            ),
                            "secondary_countries": tuple(
                                normalize_country_code(c, strict=True)
                                for c in _split_csv(self._in("#prof-secondary-countries"))
                            ),
                            "preferred_cities": _split_csv(self._in("#prof-cities")),
                        }
                    ),
                    "seniority_targets": _split_csv(self._in("#prof-seniority")),
                    "hard_gates": b.hard_gates.model_copy(
                        update={
                            "allow_phd_required": self._sw("#prof-allow-phd"),
                            "allow_security_clearance": self._sw("#prof-allow-clearance"),
                            "exclude_senior_titles": self._sw("#prof-exclude-senior"),
                            "max_years_required": int(self._in("#prof-max-years") or "3"),
                            "max_stale_days": int(self._in("#prof-max-stale") or "45"),
                        }
                    ),
                    "limits": b.limits.model_copy(
                        update={
                            "max_results": int(self._in("#prof-max-results") or "20"),
                            "max_per_employer": int(self._in("#prof-max-company") or "4"),
                        }
                    ),
                    "delivery": DeliveryConfig(
                        default_channel=cast(
                            DeliveryChannelType,
                            dv if dv in {"telegram", "terminal"} else "telegram",
                        )
                    ),
                    "jev": b.jev.model_copy(
                        update={
                            "enabled": self._sw("#prof-jev-enabled"),
                            "broad_recall": self._sw("#prof-jev-broad"),
                        }
                    ),
                }
            )
            saved = save_profile(
                CandidateProfile.model_validate(upd.model_dump()), self.backend.paths.profile_path
            )
        except Exception as exc:
            self._fail("Profile save failed", f"Invalid profile: {exc}")
            return
        self._ok("Saved profile.yaml", f"Saved {saved}")

    def action_open_cv_onboarding(self, *, initial_cv_path: Path | str | None = None) -> None:
        self.push_screen(
            CVOnboardingModal(self.backend, initial_cv_path=initial_cv_path),
            lambda ok: (
                self._ok("CV imported", "Built your profile & job boards from your CV!")
                if ok
                else None
            ),
        )

    def _populate_deliveries(self) -> None:
        self._fill_table(
            "#deliveries-table",
            [
                (
                    r.delivery_id[:18],
                    r.channel,
                    Text(
                        r.status,
                        style=f"bold {MINT_SUCCESS if r.status == 'delivered' else (CORAL_ERROR if r.status == 'failed' else AMBER_WARNING)}",
                    ),
                    f"{sum(c.status == 'sent' for c in r.chunks)}/{len(r.chunks)}",
                    r.created_at.replace("T", " ")[:19],
                )
                for r in self.snapshot.deliveries
            ],
        )
        d = self.snapshot.last_digest.strip()
        self.query_one("#deliveries-detail", Static).update(
            format_delivery_detail(self.snapshot.deliveries[0])
            if self.snapshot.deliveries
            else (
                f"[{FG_MUTED}]No delivery records yet.[/]\n\n[bold {PINK_PRIMARY}]Last Digest Preview[/]\n\n{d}"
                if d
                else f"[{FG_MUTED}]No deliveries or saved digests yet.[/]"
            )
        )

    def _start_deliver(self, label: str, opts: DeliverOptions) -> None:
        self.set_status_pill(label, level="running")
        self.run_worker(
            lambda: self.backend.run_deliver(opts),
            thread=True,
            exclusive=True,
            exit_on_error=False,
            name="deliver-op",
        )

    def _populate_env(self) -> None:
        sec = self.snapshot.secrets
        self.query_one("#env-path-label", Static).update(
            f"[{FG_MUTED}]File: {self.snapshot.paths.config_env_path}[/]"
        )
        for wid, v in (
            ("#env-openai-model", sec.openai_model or ""),
            ("#env-critic-model", sec.critic_model or ""),
            ("#env-openai-base", sec.openai_base_url or ""),
            ("#env-tg-chat", sec.telegram_chat_id or ""),
        ):
            self.query_one(wid, Input).value = v
        for wid, is_set, fb in (
            ("#env-openai-key", sec.has_openai, "sk-..."),
            ("#env-openrouter-key", sec.has_openrouter, "sk-or-v1-..."),
            ("#env-tg-token", bool(sec.telegram_bot_token), "123456:ABC..."),
            ("#env-brave-key", sec.has_brave, "Optional BSA..."),
        ):
            inp = self.query_one(wid, Input)
            inp.value = ""
            inp.placeholder = "Configured (leave blank to keep)" if is_set else fb

    def _render_doctor_table(self, checks: list[DoctorCheck]) -> None:
        self._doctor_checks = checks
        cols = {"ok": MINT_SUCCESS, "warn": AMBER_WARNING, "error": CORAL_ERROR}
        self._fill_table(
            "#doctor-table",
            [
                (
                    c.name[:20],
                    Text(c.status.upper(), style=f"bold {cols.get(c.status, FG_MUTED)}"),
                    c.detail if len(c.detail) <= 27 else c.detail[:24] + "...",
                )
                for c in checks
            ],
        )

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

    def _save_env(self) -> None:
        upd: dict[str, str | None] = {
            "OPENAI_MODEL": self._in("#env-openai-model"),
            "CRITIC_MODEL": self._in("#env-critic-model"),
            "OPENAI_BASE_URL": self._in("#env-openai-base"),
            "TELEGRAM_CHAT_ID": self._in("#env-tg-chat"),
            **{
                k: v
                for k, w in (
                    ("OPENAI_API_KEY", "#env-openai-key"),
                    ("OPENROUTER_API_KEY", "#env-openrouter-key"),
                    ("TELEGRAM_BOT_TOKEN", "#env-tg-token"),
                    ("BRAVE_API_KEY", "#env-brave-key"),
                )
                if (v := self._in(w))
            },
        }
        try:
            saved = self.backend.save_env_values(upd)
        except Exception as exc:
            self.notify(f"Could not save .env: {exc}", severity="error")
            return
        self._ok("Saved .env", f"Updated {saved} (0o600)")

    def action_open_model_picker(self, *, initial_openrouter_key: str | None = None) -> None:
        def _picked(model_id: str | None) -> None:
            if model_id:
                self._refresh_all_views()
                self.set_status_pill(f"AI: {model_id}", level="ok")
                self.notify(
                    f"Switched to {model_id} ({self.snapshot.secrets.effective_llm_provider()})"
                )

        self.push_screen(
            ModelPickerModal(self.backend, initial_openrouter_key=initial_openrouter_key), _picked
        )

    def action_open_telegram_setup(self) -> None:
        self.push_screen(
            TelegramSetupModal(self.backend),
            lambda ok: (
                self._ok("Telegram configured", "Telegram bot settings saved!") if ok else None
            ),
        )

    def _refresh_schedule(self) -> None:
        out = self.query_one("#sched-output", Static)
        try:
            out.update(
                f"[bold {PINK_PRIMARY}]Schedule ({self._schedule_format})[/]\n\n{self.backend.generate_schedule(self._schedule_format, self._in('#sched-cron-input') or '0 8 * * 1')}"
            )
        except Exception as exc:
            out.update(f"[{CORAL_ERROR}]Invalid cron expression: {exc}[/]")

    def _copy_schedule(self) -> None:
        try:
            snip = self.backend.generate_schedule(
                self._schedule_format, self._in("#sched-cron-input") or "0 8 * * 1"
            )
        except Exception as exc:
            self.notify(f"Invalid cron expression: {exc}", severity="error")
            return
        copied = tui_backend.copy_text_to_system_clipboard(snip)
        self.copy_to_clipboard(snip)
        self.notify(
            "Copied schedule snippet to clipboard!"
            if copied
            else "Sent snippet to terminal clipboard."
        )

    def _sel_apply(self) -> ApplyQueueItem | None:
        return next(
            (i for i in self._apply_items if i.job_id == self._selected_apply_id),
            self._apply_items[0] if self._apply_items else None,
        )

    def _populate_apply(self) -> None:
        sec = self.snapshot.secrets
        badge = (
            f"[{MINT_SUCCESS}]dossier.yaml ready[/]"
            if self.snapshot.has_dossier
            else f"[{AMBER_WARNING}]dossier.yaml missing (run `job-crawler dossier init`)[/]"
        )
        cm = sec.effective_critic_model()
        self.query_one("#apply-subtitle", Static).update(
            f"{badge}  [{FG_DIM}]·[/]  [{FG_MUTED}]Generator:[/] [{CYAN_ACCENT}]{_esc(sec.openai_model)}[/]  [{FG_DIM}]·[/]  [{FG_MUTED}]Critic:[/] [{PINK_PRIMARY}]{_esc(f'{cm} (dedicated)' if sec.has_dedicated_critic else f'{cm} (same as generator)')}[/]"
        )
        self._apply_items = self.backend.list_apply_queue(self.snapshot)
        rows = [
            (
                (it.company or "-")[:14],
                it.title[:22],
                Text(
                    f"{it.match_score:>3}",
                    style=f"bold {PINK_PRIMARY if it.match_score >= 85 else (MINT_SUCCESS if it.match_score >= 70 else FG_SECONDARY)}",
                )
                if it.match_score is not None
                else Text("  -", style=FG_DIM),
                Text(
                    fmt_ats_pair(it.ats_score_before, it.ats_score_after),
                    style=MINT_SUCCESS if it.ats_score_after is not None else FG_DIM,
                ),
                Text(
                    fmt_critic(it.critic_score),
                    style=PINK_PRIMARY
                    if (it.critic_score or 0) >= 8.0
                    else (AMBER_WARNING if it.critic_score is not None else FG_DIM),
                ),
                Text(
                    it.status.replace("_", " ")[:12], style=STATUS_COLORS.get(it.status, FG_MUTED)
                ),
            )
            for it in self._apply_items
        ]
        self._selected_apply_id = self._fill_table(
            "#apply-table",
            rows,
            sel_id=self._selected_apply_id,
            ids=[it.job_id for it in self._apply_items],
        )
        self._render_apply_inspector()

    def _render_apply_inspector(self) -> None:
        it = self._sel_apply()
        self.query_one("#apply-inspector", Static).update(
            format_apply_inspector(
                it,
                self.backend.load_packet_view(it.job_id) if it else None,
                self._apply_tab,
                self._apply_last_errors.get(it.job_id) if it else None,
            )
        )

    def _start_packet_gen(self) -> None:
        if self._is_generating_packet:
            self.notify("Packet generation is already running.", severity="warning")
            return
        if (it := self._sel_apply()) is None:
            self.notify("Select a job posting first.", severity="warning")
            return
        self._is_generating_packet, self._generating_apply_id = True, it.job_id
        self._apply_last_errors.pop(it.job_id, None)
        self.query_one("#btn-apply-generate", Button).disabled = True
        self._render_apply_inspector()
        self.set_status_pill(f"Tailoring {it.company or it.job_id[:8]}…", level="running")
        self.notify(f"Generating tailored packet for {it.title}…")
        tid = it.job_id
        self.run_worker(
            lambda: self.backend.generate_packet(tid, enable_critic=True),
            thread=True,
            exclusive=True,
            exit_on_error=False,
            name="apply-generate",
        )

    def _preview_pdfs(self) -> None:
        if (it := self._sel_apply()) is None:
            self.notify("Select a job posting first.", severity="warning")
            return
        pkt = self.backend.load_packet_view(it.job_id)
        opened = [
            l
            for l, p in (("CV", pkt.cv_pdf_path), ("Cover Letter", pkt.cover_letter_pdf_path))
            if p and tui_backend.open_path_in_os(p)
        ]
        if opened:
            self.notify(f"Opened {' & '.join(opened)} PDF in OS viewer.")
        else:
            self.notify(
                "No PDFs found to preview. Generate a packet first (press 'g').", severity="warning"
            )

    def _approve_packet(self) -> None:
        if (it := self._sel_apply()) is None:
            self.notify("Select a job posting first.", severity="warning")
            return
        res = self.backend.assisted_handoff(it.job_id)
        if res.qa_text:
            self.copy_to_clipboard(res.qa_text)
        self._ok(
            "Approved & handed off",
            " · ".join(
                [
                    "Approved",
                    *(
                        s
                        for ok, s in (
                            (res.url_opened, "opened apply URL"),
                            (res.folder_opened, "revealed packet folder"),
                            (res.qa_copied or bool(res.qa_text), "copied Q&A"),
                        )
                        if ok
                    ),
                ]
            ),
        )

    def _skip_apply(self) -> None:
        if (it := self._sel_apply()) is None:
            self.notify("Select a job posting first.", severity="warning")
            return
        try:
            self.backend.update_application_status(
                it.job_id, "withdrawn", note="Skipped in Apply Studio"
            )
        except Exception as exc:
            self._fail("Skip failed", f"Could not skip application: {exc}")
            return
        self._ok("Marked withdrawn", f"Skipped {it.title}")

    def _sel_tracker(self) -> ApplicationRecord | None:
        return next(
            (r for r in self._tracker_records if r.job_id == self._selected_tracker_id),
            self._tracker_records[0] if self._tracker_records else None,
        )

    def _populate_tracker(self) -> None:
        cnts = self.backend.application_summary_counts()
        pills = [
            f"[{FG_MUTED}]{l}[/] [bold {col}]{cnts.get(k, 0)}[/]"
            for l, k, col in (
                ("Packet Ready", "packet_ready", CYAN_ACCENT),
                ("Approved", "approved", PINK_PRIMARY),
                ("Submitted", "submitted", MINT_SUCCESS),
                ("Interviewing", "interviewing", ORCHID_ACCENT),
                ("Offer", "offer", MINT_SUCCESS),
                ("Rejected", "rejected", CORAL_ERROR),
            )
        ]
        self.query_one("#tracker-summary", Static).update(
            f"[bold {FG_PRIMARY}]Total {len(self.snapshot.applications)}[/]  [{FG_DIM}]|[/]  "
            + f"  [{FG_DIM}]·[/]  ".join(pills)
        )
        toks, sv = (
            self._in("#tracker-filter").lower().split(),
            self.query_one("#tracker-status-filter", Select).value,
        )
        sf = str(sv) if sv in APPLICATION_STATUSES else "all"
        self._tracker_records = [
            r
            for r in self.snapshot.applications
            if (sf == "all" or r.status == sf)
            and (
                not toks
                or all(
                    k
                    in f"{r.company} {r.title} {r.country} {r.status} {r.ats_platform} {' '.join(r.notes)}".lower()
                    for k in toks
                )
            )
        ]
        rows = [
            (
                (r.company or "-")[:14],
                r.title[:22],
                Text(
                    r.status.replace("_", " ")[:14],
                    style=f"bold {STATUS_COLORS.get(r.status, FG_MUTED)}",
                ),
                str(r.match_score) if r.match_score is not None else "-",
                fmt_ats_pair(r.ats_score_before, r.ats_score_after),
                fmt_critic(r.critic_score),
                r.updated_at.replace("T", " ")[:10],
            )
            for r in self._tracker_records
        ]
        self._selected_tracker_id = self._fill_table(
            "#tracker-table",
            rows,
            sel_id=self._selected_tracker_id,
            ids=[r.job_id for r in self._tracker_records],
        )
        self.query_one("#tracker-detail", Static).update(format_tracker_detail(self._sel_tracker()))

    def _open_tracker_modal(self, kind: Literal["status", "note"]) -> None:
        if (rec := self._sel_tracker()) is None:
            self.notify("Select a tracked application first.", severity="warning")
            return
        if kind == "status":

            def _done_s(res: tuple[ApplicationStatus, str] | None) -> None:
                if res is not None:
                    try:
                        self.backend.update_application_status(rec.job_id, res[0], note=res[1])
                        self._ok(
                            f"Status: {res[0]}",
                            f"Updated {rec.title} -> {res[0].replace('_', ' ')}",
                        )
                    except Exception as exc:
                        self._fail("Status update failed", f"Could not update status: {exc}")

            self.push_screen(StatusUpdateModal(rec), _done_s)
        else:

            def _done_n(note: str | None) -> None:
                if note:
                    try:
                        self.backend.add_application_note(rec.job_id, note)
                        self._ok("Note added", f"Added note to {rec.title}")
                    except Exception as exc:
                        self._fail("Note failed", f"Could not add note: {exc}")

            self.push_screen(NoteModal(rec), _done_n)

    def _open_tracker_in_apply(self) -> None:
        if (rec := self._sel_tracker()) is None:
            self.notify("Select a tracked application first.", severity="warning")
            return
        self._selected_apply_id = rec.job_id
        self.switch_view("apply")

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        w = event.worker
        if w.name == "crawl-run" and w.state in (WorkerState.SUCCESS, WorkerState.ERROR):
            self._is_running_crawl, log = False, self.query_one("#discover-log", RichLog)
            if w.state == WorkerState.SUCCESS:
                res = cast(RunResult, w.result)
                self._last_run_jobs = [
                    selected_job_to_entry(j, status="dry-run" if res.dry_run else "matched")
                    for j in res.artifact.selected_jobs
                ]
                for a in res.artifact.sources:
                    log.write(
                        f"  [{CYAN_ACCENT}]{a.id}[/] [{a.country}]: [{CORAL_ERROR if a.status in {'error', 'blocked'} else (MINT_SUCCESS if a.status == 'ok' else AMBER_WARNING)}]{a.status}[/] · fetched={a.fetched_count} new={a.new_count}{f' ({a.warning})' if a.warning else ''}"
                    )
                n = len(res.artifact.selected_jobs)
                log.write(f"[bold {MINT_SUCCESS}]✓ Completed: {n} matched jobs.[/]")
                if res.delivery_result is not None:
                    log.write(
                        f"  Delivery ({res.delivery_result.record.channel}): [{MINT_SUCCESS if res.delivery_result.delivered else CORAL_ERROR}]{res.delivery_result.record.status}[/]"
                    )
                self._ok(f"Done · {n} matches", f"Crawl complete: {n} matched jobs.")
            else:
                log.write(f"[bold {CORAL_ERROR}]✗ Crawl failed: {w.error}[/]")
                self._fail("Crawl failed", f"Crawl failed: {w.error}")
        elif w.name == "doctor-network":
            if w.state == WorkerState.SUCCESS:
                checks = cast(list[DoctorCheck], w.result)
                self._render_doctor_table(checks)
                errs = sum(c.status == "error" for c in checks)
                self.set_status_pill(
                    f"Doctor: {errs} errors" if errs else "Doctor: all checks ok",
                    level="error" if errs else "ok",
                )
                self.notify("Network doctor checks finished.")
            elif w.state == WorkerState.ERROR:
                self._fail("Doctor error", f"Doctor failed: {w.error}")
        elif w.name == "deliver-op":
            if w.state == WorkerState.SUCCESS:
                raw = w.result
                res_l: list[DeliveryResult] = (
                    [] if raw is None else ([raw] if isinstance(raw, DeliveryResult) else list(raw))
                )
                self._refresh_all_views()
                if not res_l:
                    self.set_status_pill("Nothing to deliver", level="ok")
                    self.notify("No pending deliveries found.")
                elif all(r.delivered for r in res_l):
                    self.set_status_pill(f"Delivered ({len(res_l)})", level="ok")
                    self.notify(f"Delivered {len(res_l)} digest(s) successfully.")
                else:
                    self.set_status_pill("Delivery partial", level="warn")
                    self.notify(
                        "Some delivery chunks failed. Check the Deliveries view.",
                        severity="warning",
                    )
            elif w.state == WorkerState.ERROR:
                self._fail("Delivery failed", f"Delivery error: {w.error}")
        elif w.name == "apply-generate" and w.state in (
            WorkerState.SUCCESS,
            WorkerState.ERROR,
            WorkerState.CANCELLED,
        ):
            fid = self._generating_apply_id or self._selected_apply_id
            self._is_generating_packet, self._generating_apply_id = False, None
            self.query_one("#btn-apply-generate", Button).disabled = False
            if w.state == WorkerState.SUCCESS:
                res = cast(ApplicationPacketResult, w.result)
                self._apply_last_errors.pop(res.job_id, None)
                self._selected_apply_id = res.job_id
                self._ok(
                    f"Packet ready · ATS {res.ats_after.weighted_score:.0f}%",
                    f"Generated packet for {res.job_id} (round {res.best_round})",
                )
            elif w.state == WorkerState.ERROR:
                toast, det = format_packet_error(w.error, self.snapshot.secrets)
                if fid:
                    self._apply_last_errors[fid] = det
                self._render_apply_inspector()
                self._fail("Packet failed", toast)
            else:
                self.set_status_pill("Cancelled", level="warn")


def launch_tui(
    *,
    paths: AppPaths | None = None,
    services: CLIServices | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> None:
    PashasJobAgentApp(paths=paths, services=services, env=env, home=home).run()
