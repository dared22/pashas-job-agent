"""Modal dialogs for PashasJobAgent TUI (tracks, ATS boards, CV onboarding, help)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, DirectoryTree, Input, Select, Static, Switch
from textual.worker import Worker, WorkerState

from job_crawler.models.application import APPLICATION_STATUSES, ApplicationRecord, ApplicationStatus
from job_crawler.models.delivery import DeliveryChannelType
from job_crawler.models.profile import TrackConfig, normalize_country_code
from job_crawler.models.source import BoardTarget
from job_crawler.onboarding.cv_extract import SUPPORTED_CV_EXTENSIONS
from job_crawler.tui.backend import (
    MODEL_PRESETS, ModelPreset, TUIBackend, normalize_dropped_path, resolve_user_path, split_csv as _split_csv,
)
from job_crawler.tui.theme import (
    AMBER_WARNING, CORAL_ERROR, CYAN_ACCENT, FG_DIM, FG_MUTED, FG_PRIMARY, FG_SECONDARY, MINT_SUCCESS, PINK_PRIMARY,
)

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9_]+")
_T = TypeVar("_T")


def _field_row(label: str, *widgets: Any, tight: bool = False, label_cls: str = "field-label") -> Horizontal:
    return Horizontal(Static(label, classes=label_cls), *widgets, classes="field-row-tight" if tight else "field-row")


class _CancelModal(ModalScreen[_T]):
    BINDINGS = [("escape", "cancel", "Cancel")]
    _cancel_result: Any = None
    _focus_id: str = ""

    def on_mount(self) -> None:
        if self._focus_id:
            self.query_one(self._focus_id, Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(self._cancel_result)

    def _in(self, wid: str) -> str:
        return self.query_one(wid, Input).value.strip()

    def _match_worker(self, event: object, *names: str) -> Worker[Any] | None:
        w = getattr(event, "worker", None)
        return w if isinstance(w, Worker) and w.name in names else None


class BoardModal(_CancelModal[BoardTarget | None]):
    """Modal dialog to add a Greenhouse or Lever board target."""
    _focus_id = "#board-slug"

    def __init__(self, provider: Literal["greenhouse", "lever"]) -> None:
        super().__init__()
        self.provider = provider

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-dialog-compact"):
            yield Static(f"Add {self.provider.title()} Board", classes="modal-title")
            yield _field_row("Board slug *", Input(placeholder="e.g. optiverus, stripe, apolloresearch", id="board-slug", classes="field-input"))
            yield _field_row("Company name", Input(placeholder="e.g. Optiver (optional)", id="board-company", classes="field-input"))
            yield _field_row("Default country", Input(placeholder="ISO-2 e.g. NO, NL, CH, IE, UK (optional)", id="board-country", classes="field-input"))
            yield Static("", id="board-error", classes="modal-status")
            yield Horizontal(Button("Cancel", id="board-cancel"), Button("Add Board", id="board-save", variant="primary"), classes="modal-actions")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "board-cancel":
            self.dismiss(None)
        elif event.button.id == "board-save":
            self._submit()

    def on_input_submitted(self, _event: Input.Submitted) -> None:
        self._submit()

    def _submit(self) -> None:
        try:
            board = BoardTarget(slug=self._in("#board-slug"), company=self._in("#board-company") or None, default_country=self._in("#board-country") or None, enabled=True)
        except Exception as exc:
            self.query_one("#board-error", Static).update(f"[#FB7185]Invalid board: {exc}[/]")
            return
        self.dismiss(board)


class TrackModal(_CancelModal[TrackConfig | None]):
    """Modal dialog to create or edit a CandidateProfile TrackConfig."""
    _focus_id = "#track-name"

    def __init__(self, track: TrackConfig | None = None) -> None:
        super().__init__()
        self.existing = track

    def compose(self) -> ComposeResult:
        t = self.existing
        with VerticalScroll(classes="modal-dialog"):
            yield Static(f"Edit Track: {t.name}" if t else "New Role Track", classes="modal-title")
            yield _field_row("Track name *", Input(value=t.name if t else "", placeholder="e.g. AI Research", id="track-name", classes="field-input"))
            yield _field_row("Track ID", Input(value=t.id if t else "", placeholder="auto-generated e.g. ai_research", id="track-id", classes="field-input"))
            yield _field_row("Icon", Input(value=t.icon if t else "🎯", placeholder="🎯", id="track-icon", classes="field-input-xs"), Static("Base points", classes="field-sub-label"), Input(value=str(t.base_points if t else 25), placeholder="25", id="track-points", classes="field-input-sm"))
            yield _field_row("Description", Input(value=t.description if t else "", placeholder="Short focus description", id="track-desc", classes="field-input"))
            yield _field_row("Title keywords", Input(value=", ".join(t.title_keywords) if t else "", placeholder="comma-separated e.g. ml engineer, research engineer", id="track-title-kw", classes="field-input"))
            yield _field_row("Body keywords", Input(value=", ".join(t.body_keywords) if t else "", placeholder="comma-separated e.g. pytorch, forecasting, llm", id="track-body-kw", classes="field-input"))
            yield _field_row("Search queries", Input(value=", ".join(t.search_queries) if t else "", placeholder="comma-separated e.g. machine learning intern", id="track-queries", classes="field-input"))
            yield Horizontal(Static("Priority employer", classes="switch-label-fixed"), Switch(value=t.require_priority_employer if t else False, id="track-priority-only"), classes="switch-row")
            yield Static("", id="track-error", classes="modal-status")
            yield Horizontal(Button("Cancel", id="track-cancel"), Button("Save Track", id="track-save", variant="primary"), classes="modal-actions")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "track-cancel":
            self.dismiss(None)
        elif event.button.id == "track-save":
            self._submit()

    def _submit(self) -> None:
        name = self._in("#track-name")
        raw_id = self._in("#track-id") or (_SLUG_CLEAN_RE.sub("_", name.lower()).strip("_") or "track" if name else "")
        try:
            track = TrackConfig(
                id=raw_id, name=name, icon=self._in("#track-icon") or "🎯", description=self._in("#track-desc"),
                base_points=int(self._in("#track-points") or "25"),
                title_keywords=_split_csv(self._in("#track-title-kw")), body_keywords=_split_csv(self._in("#track-body-kw")),
                search_queries=_split_csv(self._in("#track-queries")),
                require_priority_employer=self.query_one("#track-priority-only", Switch).value,
            )
        except Exception as exc:
            self.query_one("#track-error", Static).update(f"[#FB7185]Invalid track: {exc}[/]")
            return
        self.dismiss(track)


class _CVDirectoryTree(DirectoryTree):
    """DirectoryTree filtered to folders and supported CV files (.pdf, .md, .txt)."""

    def filter_paths(self, paths: Iterable[Path]) -> Iterable[Path]:
        out: list[Path] = []
        for p in paths:
            if p.name.startswith("."):
                continue
            try:
                if p.is_dir() or (p.is_file() and p.suffix.lower() in SUPPORTED_CV_EXTENSIONS):
                    out.append(p)
            except OSError:
                continue
        return out


class CVFileBrowserModal(_CancelModal[Path | None]):
    """Visual Finder-style file browser for picking a .pdf, .md, or .txt CV."""
    _cancel_result = None

    def __init__(self, start_dir: Path | None = None, *, home: Path | None = None) -> None:
        super().__init__()
        self._home = home if home is not None else Path.home()
        candidate = start_dir if (start_dir is not None and start_dir.is_dir()) else Path.cwd()
        self._current_dir = candidate

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-dialog"):
            yield Static("Choose Your CV File", classes="modal-title")
            yield Static(
                f"[{FG_MUTED}]Select a [bold {FG_PRIMARY}].pdf[/], [bold {FG_PRIMARY}].md[/], or [bold {FG_PRIMARY}].txt[/] file below. "
                f"Tip: You can also drag a CV from Finder straight into the main Home box.[/]",
                classes="modal-subtitle",
            )
            yield Horizontal(
                Button("Current", id="fb-loc-cwd", classes="seg-btn"),
                Button("Home", id="fb-loc-home", classes="seg-btn"),
                Button("Desktop", id="fb-loc-desktop", classes="seg-btn"),
                Button("Documents", id="fb-loc-docs", classes="seg-btn"),
                Button("Downloads", id="fb-loc-downloads", classes="seg-btn"),
                classes="fb-locations",
            )
            yield Static(f"[{FG_MUTED}]Folder:[/] [{CYAN_ACCENT}]{self._current_dir}[/]", id="fb-path-label", classes="section-caption")
            yield _CVDirectoryTree(str(self._current_dir), id="fb-tree")
            yield Static("", id="fb-status", classes="modal-status")
            yield Horizontal(Button("Cancel", id="fb-cancel"), classes="modal-actions")

    def on_mount(self) -> None:
        self.query_one("#fb-tree", _CVDirectoryTree).focus()

    def _jump_to(self, folder: Path) -> None:
        status = self.query_one("#fb-status", Static)
        try:
            if not folder.exists() or not folder.is_dir():
                status.update(f"[{AMBER_WARNING}]Folder not found: {folder}[/]")
                return
            self._current_dir = folder
            tree = self.query_one("#fb-tree", _CVDirectoryTree)
            tree.path = folder
            self.query_one("#fb-path-label", Static).update(f"[{FG_MUTED}]Folder:[/] [{CYAN_ACCENT}]{folder}[/]")
            status.update("")
            tree.focus()
        except OSError as exc:
            status.update(f"[{CORAL_ERROR}]Cannot open folder: {exc}[/]")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "fb-cancel":
            self.dismiss(None)
            return
        targets: dict[str, Path] = {
            "fb-loc-cwd": Path.cwd(),
            "fb-loc-home": self._home,
            "fb-loc-desktop": self._home / "Desktop",
            "fb-loc-docs": self._home / "Documents",
            "fb-loc-downloads": self._home / "Downloads",
        }
        if target := targets.get(bid):
            self._jump_to(target)

    def on_directory_tree_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        chosen = Path(event.path)
        if chosen.suffix.lower() not in SUPPORTED_CV_EXTENSIONS:
            self.query_one("#fb-status", Static).update(
                f"[{AMBER_WARNING}]Please pick a .pdf, .md, or .txt file (selected {chosen.name}).[/]"
            )
            return
        self.dismiss(chosen)


class CVOnboardingModal(_CancelModal[bool]):
    """Guided CV onboarding modal with drag-and-drop path cleaning, browser, and privacy preview."""
    _cancel_result = False
    _focus_id = "#cv-path"

    def __init__(self, backend: TUIBackend, *, initial_cv_path: Path | str | None = None) -> None:
        super().__init__()
        self.backend = backend
        self._disclosure_confirmed_for: str | None = None
        self._initial_cv_path = normalize_dropped_path(str(initial_cv_path)) if initial_cv_path else ""

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="modal-dialog"):
            yield Static("Import Your CV", classes="modal-title")
            yield Static(
                f"[{FG_MUTED}]Drop or pick your CV ([bold {FG_PRIMARY}].pdf[/], [bold {FG_PRIMARY}].md[/], [bold {FG_PRIMARY}].txt[/]) to build your job tracks & boards automatically.[/]",
                classes="modal-subtitle",
            )
            yield Horizontal(
                Static("", id="cv-key-banner-text", classes="key-banner-text"),
                Button("Set up AI Key →", id="cv-setup-key", variant="primary"),
                id="cv-key-banner",
                classes="key-banner",
            )
            yield _field_row(
                "CV file *",
                Input(
                    value=self._initial_cv_path,
                    placeholder="Drag from Finder, paste path (e.g. ~/Desktop/cv.pdf), or click Browse",
                    id="cv-path",
                    classes="field-input",
                ),
                Button("Browse…", id="cv-browse", classes="inline-btn"),
            )
            yield _field_row("Target countries", Input(value="NO, NL, CH, IE", placeholder="e.g. NO, NL, CH, IE (2-letter codes)", id="cv-countries", classes="field-input"))
            yield _field_row("Experience level", Input(value="internship, graduate, junior", placeholder="internship, graduate, junior", id="cv-seniority", classes="field-input"))
            yield _field_row("Send alerts to", Select([("Telegram", "telegram"), ("Terminal", "terminal")], value="telegram", allow_blank=False, id="cv-delivery"))
            yield Static("", id="cv-disclosure-box")
            yield Static("", id="cv-status", classes="modal-status")
            yield Horizontal(
                Button("Cancel", id="cv-cancel"),
                Button("Preview Disclosure", id="cv-preview"),
                Button("Analyze CV & Save", id="cv-run", variant="primary", disabled=True),
                classes="modal-actions",
            )

    def on_mount(self) -> None:
        self._refresh_key_banner()
        if self._initial_cv_path:
            self._preview_disclosure()
            if not self.query_one("#cv-run", Button).disabled:
                self.query_one("#cv-run", Button).focus()
                return
        self.query_one("#cv-path", Input).focus()

    def _refresh_key_banner(self) -> None:
        sec = self.backend.load_snapshot().secrets
        banner = self.query_one("#cv-key-banner", Horizontal)
        if sec.has_llm:
            banner.display = False
        else:
            banner.display = True
            self.query_one("#cv-key-banner-text", Static).update(
                f"[{AMBER_WARNING}]AI key needed first:[/] [{FG_SECONDARY}]Connect an OpenRouter or OpenAI key so we can read your CV.[/]"
            )

    def _resolved_cv_path(self) -> Path | None:
        cleaned = normalize_dropped_path(self._in("#cv-path"))
        if not cleaned:
            return None
        return resolve_user_path(cleaned, home=self.backend.home)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "cv-path":
            resolved = self._resolved_cv_path()
            if resolved is not None and self._disclosure_confirmed_for == str(resolved):
                return
            self._disclosure_confirmed_for = None
            self.query_one("#cv-run", Button).disabled = True

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "cv-path":
            cv_path = self._resolved_cv_path()
            if cv_path is not None and self._disclosure_confirmed_for == str(cv_path):
                self._start_onboarding()
            else:
                self._preview_disclosure()
        else:
            if not self.query_one("#cv-run", Button).disabled:
                self._start_onboarding()
            else:
                self._preview_disclosure()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "cv-cancel":
            self.dismiss(False)
        elif bid == "cv-browse":
            cur = self._resolved_cv_path()
            start = cur.parent if (cur is not None and cur.parent.is_dir()) else None
            def _on_picked(chosen: Path | None) -> None:
                if chosen is not None:
                    self.query_one("#cv-path", Input).value = str(chosen)
                    self._preview_disclosure()
            self.app.push_screen(CVFileBrowserModal(start_dir=start, home=self.backend.home), _on_picked)
        elif bid == "cv-setup-key":
            def _after_model(_model: str | None) -> None:
                self._refresh_key_banner()
                if self._in("#cv-path"):
                    self._preview_disclosure()
            self.app.push_screen(ModelPickerModal(self.backend), _after_model)
        elif bid == "cv-preview":
            self._preview_disclosure()
        elif bid == "cv-run":
            self._start_onboarding()

    def _preview_disclosure(self) -> None:
        cv_path = self._resolved_cv_path()
        status, box = self.query_one("#cv-status", Static), self.query_one("#cv-disclosure-box", Static)
        if cv_path is None:
            status.update(f"[{CORAL_ERROR}]Enter a path, drag a CV file from Finder, or click Browse…[/]")
            return
        try:
            _, disc = self.backend.prepare_cv_disclosure(cv_path)
        except Exception as exc:
            status.update(f"[{CORAL_ERROR}]Could not read CV: {exc}[/]")
            box.update("")
            self.query_one("#cv-run", Button).disabled = True
            return
        trunc = f" (trimmed from {disc.original_char_count:,} chars)" if disc.truncated else ""
        box.update(
            f"[bold {PINK_PRIMARY}]Privacy Check — Ready to Analyze[/]\n"
            f"  File:     [{FG_PRIMARY}]{disc.cv_filename}[/] ({disc.char_count:,} chars{trunc})\n"
            f"  AI Model: [{CYAN_ACCENT}]{disc.model}[/] [{FG_DIM}]via[/] [{CYAN_ACCENT}]{disc.endpoint}[/]\n"
            f"  Purpose:  [{FG_MUTED}]{disc.data_summary}[/]"
        )
        self._disclosure_confirmed_for = str(cv_path)
        self.query_one("#cv-run", Button).disabled = False
        if not self.backend.load_snapshot().secrets.has_llm:
            status.update(f"[{AMBER_WARNING}]CV looks great! Click 'Set up AI Key →' above before analyzing.[/]")
        else:
            status.update(f"[{MINT_SUCCESS}]Ready! Click 'Analyze CV & Save' to build your profile & job boards.[/]")

    def _start_onboarding(self) -> None:
        cv_path = self._resolved_cv_path()
        status = self.query_one("#cv-status", Static)
        if cv_path is None or self._disclosure_confirmed_for != str(cv_path):
            status.update(f"[{AMBER_WARNING}]Preview your CV first (click Preview Disclosure or press Enter).[/]")
            return
        try:
            countries = tuple(normalize_country_code(c, strict=True) for c in _split_csv(self._in("#cv-countries")))
        except ValueError as exc:
            status.update(f"[{CORAL_ERROR}]Invalid country code: {exc}[/]")
            return
        if not countries:
            status.update(f"[{CORAL_ERROR}]Enter at least one 2-letter country code (e.g. NO, NL).[/]")
            return
        seniority = _split_csv(self._in("#cv-seniority")) or ("internship", "graduate", "junior")
        val = self.query_one("#cv-delivery", Select).value
        delivery = cast(DeliveryChannelType, val if val in {"telegram", "terminal"} else "telegram")
        self.query_one("#cv-run", Button).disabled = self.query_one("#cv-preview", Button).disabled = True
        status.update(f"[bold {PINK_PRIMARY}]Analyzing your CV with AI… this usually takes a few seconds…[/]")
        self.run_worker(lambda: self.backend.run_cv_onboarding(cv_path=cv_path, countries=countries, seniority=seniority, delivery=delivery), thread=True, exclusive=True, exit_on_error=False, name="cv-onboarding")

    def on_worker_state_changed(self, event: object) -> None:
        if (worker := self._match_worker(event, "cv-onboarding")) is None:
            return
        if worker.state == WorkerState.SUCCESS:
            self.dismiss(True)
        elif worker.state == WorkerState.ERROR:
            self.query_one("#cv-status", Static).update(f"[{CORAL_ERROR}]Onboarding failed: {worker.error}[/]")
            self.query_one("#cv-run", Button).disabled = self.query_one("#cv-preview", Button).disabled = False


class ModelPickerModal(_CancelModal[str | None]):
    """Interactive AI model & OpenRouter API key switcher modal."""
    _focus_id = "#model-filter"

    def __init__(self, backend: TUIBackend, *, initial_openrouter_key: str | None = None) -> None:
        super().__init__()
        self.backend = backend
        self._initial_openrouter_key = (initial_openrouter_key or "").strip()
        self._catalog: list[ModelPreset] = list(MODEL_PRESETS)
        self._filtered: list[ModelPreset] = list(MODEL_PRESETS)

    def compose(self) -> ComposeResult:
        sec = self.backend.load_snapshot().secrets
        or_ph = "Configured (leave blank to keep)" if sec.has_openrouter else "Paste OpenRouter key (sk-or-v1-...)"
        or_st = f"[{MINT_SUCCESS}]connected[/]" if sec.has_openrouter else f"[{AMBER_WARNING}]not set[/]"
        oa_st = f"[{MINT_SUCCESS}]connected[/]" if sec.has_openai else f"[{FG_DIM}]not set[/]"
        default_model = sec.openai_model if not self._initial_openrouter_key or "/" in sec.openai_model else MODEL_PRESETS[0].model_id
        default_provider = "openrouter" if (sec.uses_openrouter or self._initial_openrouter_key) else "auto"
        with VerticalScroll(classes="modal-dialog"):
            yield Static("Choose AI Model & Key", classes="modal-title")
            yield Static(
                f"[{FG_MUTED}]Pick any AI model below. Models with '/' use OpenRouter (one key unlocks DeepSeek, Qwen, Claude, GPT & Gemini).[/]\n"
                f"[{FG_MUTED}]Active:[/] [bold {CYAN_ACCENT}]{sec.openai_model}[/] [{FG_DIM}]via[/] [bold {PINK_PRIMARY}]{sec.effective_llm_provider()}[/]  "
                f"[{FG_DIM}]·[/]  [{FG_MUTED}]OpenRouter:[/] {or_st}  [{FG_DIM}]·[/]  [{FG_MUTED}]OpenAI:[/] {oa_st}",
                id="model-current-info",
                classes="modal-subtitle",
            )
            yield _field_row("Search models", Input(placeholder="Type china, deepseek, qwen, claude, gemini, openai...", id="model-filter", classes="field-input"), Button("Live OpenRouter", id="model-fetch-live", classes="inline-btn"), tight=True)
            yield DataTable(id="model-picker-table", cursor_type="row")
            yield _field_row("Model ID *", Input(value=default_model, placeholder="e.g. deepseek/deepseek-v4.1-flash or gpt-4o-mini", id="model-custom-id", classes="field-input"), tight=True)
            yield _field_row("Provider", Select([("Auto (OpenRouter if '/' in ID)", "auto"), ("OpenRouter (openrouter.ai)", "openrouter"), ("OpenAI Direct (api.openai.com)", "openai")], value=default_provider, allow_blank=False, id="model-provider"), tight=True)
            yield _field_row("OpenRouter key", Input(value=self._initial_openrouter_key, placeholder=or_ph, password=True, id="model-openrouter-key", classes="field-input"), tight=True)
            yield Static("", id="model-error", classes="modal-status")
            yield Horizontal(Button("Cancel", id="model-cancel"), Button("Save & Use Model", id="model-save", variant="primary"), classes="modal-actions")

    def on_mount(self) -> None:
        self.query_one("#model-picker-table", DataTable).add_columns("Model ID", "Name", "Provider", "Origin", "Notes")
        self._populate_table("")

    def _populate_table(self, query: str) -> None:
        tokens = query.strip().lower().split()
        self._filtered = [p for p in self._catalog if all(t in f"{p.model_id} {p.name} {p.provider} {p.origin} {p.notes}".lower() for t in tokens)]
        table = self.query_one("#model-picker-table", DataTable)
        table.clear()
        for idx, p in enumerate(self._filtered):
            table.add_row(p.model_id[:25], p.name[:16], p.provider[:10], p.origin[:5], p.notes[:16], key=str(idx))

    def _sync_preset_inputs(self, preset: ModelPreset) -> None:
        self.query_one("#model-custom-id", Input).value = preset.model_id
        self.query_one("#model-provider", Select).value = "openrouter" if preset.provider == "OpenRouter" else "openai"

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "model-filter":
            self._populate_table(event.value)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "model-picker-table" and event.cursor_row is not None and 0 <= event.cursor_row < len(self._filtered):
            self._sync_preset_inputs(self._filtered[event.cursor_row])

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "model-picker-table" and event.cursor_row is not None and 0 <= event.cursor_row < len(self._filtered):
            self._sync_preset_inputs(self._filtered[event.cursor_row])
            self._apply()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "model-cancel":
            self.dismiss(None)
        elif event.button.id == "model-save":
            self._apply()
        elif event.button.id == "model-fetch-live":
            self.query_one("#model-fetch-live", Button).disabled = True
            self.query_one("#model-error", Static).update(f"[{CYAN_ACCENT}]Fetching live models from OpenRouter…[/]")
            self.run_worker(self.backend.fetch_openrouter_models, thread=True, exclusive=True, exit_on_error=False, name="fetch-openrouter-models")

    def on_worker_state_changed(self, event: object) -> None:
        if (worker := self._match_worker(event, "fetch-openrouter-models")) is None:
            return
        self.query_one("#model-fetch-live", Button).disabled = False
        err = self.query_one("#model-error", Static)
        if worker.state == WorkerState.SUCCESS and isinstance(worker.result, list):
            self._catalog = worker.result
            self._populate_table(self.query_one("#model-filter", Input).value)
            err.update(f"[{MINT_SUCCESS}]Loaded {len(self._catalog)} models (including live OpenRouter catalog).[/]")
        elif worker.state == WorkerState.ERROR:
            err.update(f"[#FB7185]Could not fetch live OpenRouter catalog: {worker.error}[/]")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "model-filter":
            if self._filtered:
                self._sync_preset_inputs(self._filtered[0])
            self.query_one("#model-picker-table", DataTable).focus()
            return
        self._apply()

    def _apply(self) -> None:
        model_id, val = self._in("#model-custom-id"), self.query_one("#model-provider", Select).value
        mode = str(val) if val in {"auto", "openrouter", "openai"} else "auto"
        try:
            self.backend.apply_model_selection(model_id, provider_mode=mode, openrouter_api_key=self._in("#model-openrouter-key") or None)
        except Exception as exc:
            self.query_one("#model-error", Static).update(f"[#FB7185]Could not save model settings: {exc}[/]")
            return
        self.dismiss(model_id)


class TelegramSetupModal(_CancelModal[bool]):
    """Guided Telegram Bot setup modal with instructions, Chat ID detection, and test ping."""
    _cancel_result = False
    _focus_id = "#tg-bot-token"

    def __init__(self, backend: TUIBackend) -> None:
        super().__init__()
        self.backend = backend

    def compose(self) -> ComposeResult:
        sec = self.backend.load_snapshot().secrets
        tok_st = f"[{MINT_SUCCESS}]configured[/]" if sec.telegram_bot_token else "[#FBBF24]not set[/]"
        chat_st = f"[{MINT_SUCCESS}]{sec.telegram_chat_id}[/]" if sec.telegram_chat_id else "[#FBBF24]not set[/]"
        tok_ph = "Configured (leave blank to keep)" if sec.telegram_bot_token else "123456789:AAH..."
        with VerticalScroll(classes="modal-dialog"):
            yield Static("Configure Telegram Bot", classes="modal-title")
            yield Static(
                f"[{FG_MUTED}]Status:[/] Token {tok_st}  ·  Chat ID {chat_st}\n\n"
                f"[bold {PINK_PRIMARY}]Quick Setup Guide[/]\n"
                f"  [bold {CYAN_ACCENT}]1.[/] [{FG_SECONDARY}]Open [bold {FG_PRIMARY}]@BotFather[/] in Telegram and send [bold {FG_PRIMARY}]/newbot[/] to create a bot and copy its Bot Token.[/]\n"
                f"  [bold {CYAN_ACCENT}]2.[/] [{FG_SECONDARY}]Open your new bot in Telegram and send [bold {FG_PRIMARY}]/start[/] (or add it to a group/channel and send a message).[/]\n"
                f"  [bold {CYAN_ACCENT}]3.[/] [{FG_SECONDARY}]Paste the token below and click [bold {FG_PRIMARY}]Detect Chat ID[/] to fill your Chat ID automatically.[/]\n"
                f"  [bold {CYAN_ACCENT}]4.[/] [{FG_SECONDARY}]Click [bold {FG_PRIMARY}]Save & Send Test[/] — saved securely to ~/.config/job-crawler/.env (0600).[/]",
                id="tg-guide",
            )
            yield _field_row("Bot Token", Input(placeholder=tok_ph, password=True, id="tg-bot-token", classes="field-input"))
            yield _field_row("Chat ID", Input(value=sec.telegram_chat_id or "", placeholder="Numeric ID e.g. 123456789 (or -100... for group)", id="tg-chat-id", classes="field-input"), Button("Detect Chat ID", id="tg-detect"))
            yield Horizontal(Static("Use Telegram as default", classes="switch-label"), Switch(value=True, id="tg-set-default"), classes="switch-row")
            yield Static("", id="tg-status")
            yield Horizontal(Button("Cancel", id="tg-cancel"), Button("Save Only", id="tg-save"), Button("Save & Send Test", id="tg-save-test", variant="primary"), classes="modal-actions")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "tg-cancel":
            self.dismiss(False)
        elif bid == "tg-detect":
            token = self._in("#tg-bot-token") or None
            self._set_busy(True)
            self.query_one("#tg-status", Static).update(f"[{CYAN_ACCENT}]Checking Telegram Bot API (getMe + getUpdates)…[/]")
            self.run_worker(lambda: self.backend.detect_telegram_chat(token), thread=True, exclusive=True, exit_on_error=False, name="tg-detect")
        elif bid in {"tg-save", "tg-save-test"}:
            self._save_settings(send_test=(bid == "tg-save-test"))

    def _set_busy(self, busy: bool) -> None:
        for btn_id in ("#tg-detect", "#tg-save", "#tg-save-test"):
            self.query_one(btn_id, Button).disabled = busy

    def _save_settings(self, *, send_test: bool) -> None:
        token, chat_id = self._in("#tg-bot-token") or None, self._in("#tg-chat-id")
        status = self.query_one("#tg-status", Static)
        try:
            self.backend.save_telegram_settings(bot_token=token, chat_id=chat_id, set_default_channel=self.query_one("#tg-set-default", Switch).value)
        except Exception as exc:
            status.update(f"[#FB7185]Could not save Telegram settings: {exc}[/]")
            return
        if not send_test:
            self.dismiss(True)
            return
        self._set_busy(True)
        status.update(f"[bold {PINK_PRIMARY}]Saved to .env — sending Telegram test message…[/]")
        self.run_worker(lambda: self.backend.send_telegram_test_message(bot_token=token, chat_id=chat_id or None), thread=True, exclusive=True, exit_on_error=False, name="tg-test")

    def on_worker_state_changed(self, event: object) -> None:
        if (worker := self._match_worker(event, "tg-detect", "tg-test")) is None:
            return
        self._set_busy(False)
        status = self.query_one("#tg-status", Static)
        if worker.name == "tg-detect":
            if worker.state == WorkerState.SUCCESS and isinstance(worker.result, tuple):
                _, det_id, msg = worker.result
                if det_id:
                    self.query_one("#tg-chat-id", Input).value = det_id
                status.update(f"[{MINT_SUCCESS if det_id else '#FBBF24'}]{msg}[/]")
            elif worker.state == WorkerState.ERROR:
                status.update(f"[#FB7185]{worker.error}[/]")
        elif worker.state == WorkerState.SUCCESS:
            self.dismiss(True)
        elif worker.state == WorkerState.ERROR:
            status.update(f"[#FB7185]Saved .env, but test send failed: {worker.error}[/]")


class StatusUpdateModal(_CancelModal[tuple[ApplicationStatus, str] | None]):
    """Modal dialog to update an application's tracker status with an optional note."""
    _focus_id = "#status-note"

    def __init__(self, record: ApplicationRecord) -> None:
        super().__init__()
        self.record = record

    def compose(self) -> ComposeResult:
        opts = [(st.replace("_", " ").title(), st) for st in APPLICATION_STATUSES]
        with Vertical(classes="modal-dialog-compact"):
            yield Static("Update Application Status", classes="modal-title")
            yield Static(
                f"[bold {FG_PRIMARY}]{self.record.title}[/]  [{FG_DIM}]@[/]  [{CYAN_ACCENT}]{self.record.company or 'Unknown'}[/]  "
                f"[{FG_DIM}]· current:[/] [{PINK_PRIMARY}]{self.record.status.replace('_', ' ')}[/]",
                classes="modal-subtitle",
            )
            yield _field_row("New status", Select(opts, value=self.record.status, allow_blank=False, id="status-select"))
            yield _field_row("Note (optional)", Input(placeholder="e.g. Submitted via Greenhouse, recruiter replied…", id="status-note", classes="field-input"))
            yield Static("", id="status-error", classes="modal-status")
            yield Horizontal(Button("Cancel", id="status-cancel"), Button("Save Status", id="status-save", variant="primary"), classes="modal-actions")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "status-cancel":
            self.dismiss(None)
        elif event.button.id == "status-save":
            self._submit()

    def on_input_submitted(self, _event: Input.Submitted) -> None:
        self._submit()

    def _submit(self) -> None:
        val = self.query_one("#status-select", Select).value
        if val not in APPLICATION_STATUSES:
            self.query_one("#status-error", Static).update(f"[{CORAL_ERROR}]Choose a valid status.[/]")
            return
        self.dismiss((cast(ApplicationStatus, val), self._in("#status-note")))


class NoteModal(_CancelModal[str | None]):
    """Modal dialog to append a note to a tracked application."""
    _focus_id = "#note-input"

    def __init__(self, record: ApplicationRecord) -> None:
        super().__init__()
        self.record = record

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-dialog-compact"):
            yield Static("Add Application Note", classes="modal-title")
            yield Static(
                f"[bold {FG_PRIMARY}]{self.record.title}[/]  [{FG_DIM}]@[/]  [{CYAN_ACCENT}]{self.record.company or 'Unknown'}[/]",
                classes="modal-subtitle",
            )
            yield _field_row("Note *", Input(placeholder="e.g. Technical interview scheduled for Tuesday 14:00", id="note-input", classes="field-input"))
            yield Static("", id="note-error", classes="modal-status")
            yield Horizontal(Button("Cancel", id="note-cancel"), Button("Add Note", id="note-save", variant="primary"), classes="modal-actions")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "note-cancel":
            self.dismiss(None)
        elif event.button.id == "note-save":
            self._submit()

    def on_input_submitted(self, _event: Input.Submitted) -> None:
        self._submit()

    def _submit(self) -> None:
        note = self._in("#note-input")
        if not note:
            self.query_one("#note-error", Static).update(f"[{CORAL_ERROR}]Note cannot be empty.[/]")
            return
        self.dismiss(note)


class HelpModal(ModalScreen[None]):
    """Quick keyboard shortcuts & navigation overlay."""
    BINDINGS = [("escape", "close", "Close"), ("q", "close", "Close"), ("?", "close", "Close")]

    def compose(self) -> ComposeResult:
        keys = (
            ("Drop a CV", "Drag any .pdf, .md, or .txt CV from Finder into the Home box & press Enter"),
            ("Click / Tab", "Click any tab or button, or press Tab to move to the next page"),
            ("1-9", "Jump to Home(1), Jobs(2), Boards(3), Profile(4), Alerts(5), Settings(6), Auto(7), Apply(8), Track(9)"),
            ("Esc", "Clear search or return to Home"),
            ("Ctrl+P", "Open Spotlight-style command menu from anywhere"),
            ("/", "Jump back to the Home search & CV box"),
            ("m / t / r", "Quick shortcuts: AI Model (m), Telegram Alerts (t), Find Jobs (r)"),
            ("o", "Open the selected job listing in your browser (Jobs page)"),
            ("g / p / a / x", "Apply Studio: Generate (g), Preview PDFs (p), Approve & Handoff (a), Skip (x)"),
            ("u / n", "Application Tracker: Update Status (u), Add Note (n)"),
            ("? / Ctrl+Q", "Toggle this guide (?) or quit cleanly (Ctrl+Q)"),
        )
        body = (
            f"[bold {PINK_PRIMARY}]Quick Guide — How to Use PashasJobAgent[/]\n"
            f"  [{FG_SECONDARY}]1. Connect an AI key (OpenRouter or OpenAI)  ·  2. Drop or browse your CV  ·  3. Click Find Jobs![/]\n\n"
            f"[bold {PINK_PRIMARY}]Navigation & Shortcuts[/]\n"
            + "\n".join(f"  [bold {CYAN_ACCENT}]{k:<12}[/] [{FG_SECONDARY}]{d}[/]" for k, d in keys)
        )
        with VerticalScroll(classes="modal-dialog-compact"):
            yield Static("Help & Quick Guide", classes="modal-title")
            yield Static(body, id="help-body")
            yield Horizontal(Button("Got it", id="help-close", variant="primary"), classes="modal-actions")

    def action_close(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, _event: Button.Pressed) -> None:
        self.dismiss(None)
