"""Modal dialogs for PashasJobAgent TUI (tracks, ATS boards, CV onboarding, model, Telegram, tracker, help)."""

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

from job_crawler.models import (
    APPLICATION_STATUSES,
    ApplicationRecord,
    ApplicationStatus,
    BoardTarget,
    DeliveryChannelType,
    TrackConfig,
    normalize_country_code,
)
from job_crawler.onboarding import SUPPORTED_CV_EXTENSIONS
from job_crawler.tui.backend import (
    MODEL_PRESETS,
    ModelPreset,
    TUIBackend,
    normalize_dropped_path,
    resolve_user_path,
    split_csv as _split_csv,
)
from job_crawler.tui.theme import (
    AMBER_WARNING,
    CORAL_ERROR,
    CYAN_ACCENT,
    FG_DIM,
    FG_MUTED,
    FG_PRIMARY,
    FG_SECONDARY,
    MINT_SUCCESS,
    PINK_PRIMARY,
)

_SLUG_RE, _T = re.compile(r"[^a-z0-9_]+"), TypeVar("_T")


def _field_row(
    label: str, *widgets: Any, tight: bool = False, label_cls: str = "field-label"
) -> Horizontal:
    return Horizontal(
        Static(label, classes=label_cls),
        *widgets,
        classes="field-row-tight" if tight else "field-row",
    )


class _CancelModal(ModalScreen[_T]):
    BINDINGS = [("escape", "cancel", "Cancel")]
    _cancel_result: Any = None
    _focus_id = ""
    _cancel_btn = ""
    _save_btn = ""

    def on_mount(self) -> None:
        if self._focus_id:
            self.query_one(self._focus_id, Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(self._cancel_result)

    def _in(self, wid: str) -> str:
        return self.query_one(wid, Input).value.strip()

    def _w(self, event: object, *names: str) -> Worker[Any] | None:
        return (
            w
            if isinstance(w := getattr(event, "worker", None), Worker) and w.name in names
            else None
        )

    def _submit(self) -> None:
        pass

    def on_button_pressed(self, e: Button.Pressed) -> None:
        if self._cancel_btn and e.button.id == self._cancel_btn:
            self.dismiss(self._cancel_result)
        elif self._save_btn and e.button.id == self._save_btn:
            self._submit()

    def on_input_submitted(self, _e: Input.Submitted) -> None:
        if self._save_btn:
            self._submit()


class BoardModal(_CancelModal[BoardTarget | None]):
    _focus_id, _cancel_btn, _save_btn = "#board-slug", "board-cancel", "board-save"

    def __init__(self, provider: Literal["greenhouse", "lever"]) -> None:
        super().__init__()
        self.provider = provider

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-dialog-compact"):
            yield Static(f"Add {self.provider.title()} Board", classes="modal-title")
            yield _field_row(
                "Board slug *",
                Input(
                    placeholder="e.g. optiverus, stripe, apolloresearch",
                    id="board-slug",
                    classes="field-input",
                ),
            )
            yield _field_row(
                "Company name",
                Input(
                    placeholder="e.g. Optiver (optional)", id="board-company", classes="field-input"
                ),
            )
            yield _field_row(
                "Default country",
                Input(
                    placeholder="ISO-2 e.g. NO, NL, CH, IE, UK (optional)",
                    id="board-country",
                    classes="field-input",
                ),
            )
            yield Static("", id="board-error", classes="modal-status")
            yield Horizontal(
                Button("Cancel", id="board-cancel"),
                Button("Add Board", id="board-save", variant="primary"),
                classes="modal-actions",
            )

    def _submit(self) -> None:
        try:
            self.dismiss(
                BoardTarget(
                    slug=self._in("#board-slug"),
                    company=self._in("#board-company") or None,
                    default_country=self._in("#board-country") or None,
                    enabled=True,
                )
            )
        except Exception as exc:
            self.query_one("#board-error", Static).update(f"[{CORAL_ERROR}]Invalid board: {exc}[/]")


class TrackModal(_CancelModal[TrackConfig | None]):
    _focus_id, _cancel_btn, _save_btn = "#track-name", "track-cancel", "track-save"

    def __init__(self, track: TrackConfig | None = None) -> None:
        super().__init__()
        self.existing = track

    def compose(self) -> ComposeResult:
        t = self.existing
        with VerticalScroll(classes="modal-dialog"):
            yield Static(f"Edit Track: {t.name}" if t else "New Role Track", classes="modal-title")
            yield _field_row(
                "Track name *",
                Input(
                    value=t.name if t else "",
                    placeholder="e.g. AI Research",
                    id="track-name",
                    classes="field-input",
                ),
            )
            yield _field_row(
                "Track ID",
                Input(
                    value=t.id if t else "",
                    placeholder="auto-generated e.g. ai_research",
                    id="track-id",
                    classes="field-input",
                ),
            )
            yield _field_row(
                "Icon",
                Input(
                    value=t.icon if t else "🎯",
                    placeholder="🎯",
                    id="track-icon",
                    classes="field-input-xs",
                ),
                Static("Base points", classes="field-sub-label"),
                Input(
                    value=str(t.base_points if t else 25),
                    placeholder="25",
                    id="track-points",
                    classes="field-input-sm",
                ),
            )
            yield _field_row(
                "Description",
                Input(
                    value=t.description if t else "",
                    placeholder="Short focus description",
                    id="track-desc",
                    classes="field-input",
                ),
            )
            yield _field_row(
                "Title keywords",
                Input(
                    value=", ".join(t.title_keywords) if t else "",
                    placeholder="comma-separated e.g. ml engineer, research engineer",
                    id="track-title-kw",
                    classes="field-input",
                ),
            )
            yield _field_row(
                "Body keywords",
                Input(
                    value=", ".join(t.body_keywords) if t else "",
                    placeholder="comma-separated e.g. pytorch, forecasting, llm",
                    id="track-body-kw",
                    classes="field-input",
                ),
            )
            yield _field_row(
                "Search queries",
                Input(
                    value=", ".join(t.search_queries) if t else "",
                    placeholder="comma-separated e.g. machine learning intern",
                    id="track-queries",
                    classes="field-input",
                ),
            )
            yield Horizontal(
                Static("Priority employer", classes="switch-label-fixed"),
                Switch(value=t.require_priority_employer if t else False, id="track-priority-only"),
                classes="switch-row",
            )
            yield Static("", id="track-error", classes="modal-status")
            yield Horizontal(
                Button("Cancel", id="track-cancel"),
                Button("Save Track", id="track-save", variant="primary"),
                classes="modal-actions",
            )

    def _submit(self) -> None:
        name = self._in("#track-name")
        rid = self._in("#track-id") or (
            _SLUG_RE.sub("_", name.lower()).strip("_") or "track" if name else ""
        )
        try:
            self.dismiss(
                TrackConfig(
                    id=rid,
                    name=name,
                    icon=self._in("#track-icon") or "🎯",
                    description=self._in("#track-desc"),
                    base_points=int(self._in("#track-points") or "25"),
                    title_keywords=_split_csv(self._in("#track-title-kw")),
                    body_keywords=_split_csv(self._in("#track-body-kw")),
                    search_queries=_split_csv(self._in("#track-queries")),
                    require_priority_employer=self.query_one("#track-priority-only", Switch).value,
                )
            )
        except Exception as exc:
            self.query_one("#track-error", Static).update(f"[{CORAL_ERROR}]Invalid track: {exc}[/]")


class _CVDirectoryTree(DirectoryTree):
    def filter_paths(self, paths: Iterable[Path]) -> Iterable[Path]:
        out = []
        for p in paths:
            if not p.name.startswith("."):
                try:
                    if p.is_dir() or (p.is_file() and p.suffix.lower() in SUPPORTED_CV_EXTENSIONS):
                        out.append(p)
                except OSError:
                    pass
        return out


class CVFileBrowserModal(_CancelModal[Path | None]):
    def __init__(self, start_dir: Path | None = None, *, home: Path | None = None) -> None:
        super().__init__()
        self._home = home if home is not None else Path.home()
        self._current_dir = (
            start_dir if (start_dir is not None and start_dir.is_dir()) else Path.cwd()
        )

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-dialog"):
            yield Static("Choose Your CV File", classes="modal-title")
            yield Static(
                f"[{FG_MUTED}]Select a [bold {FG_PRIMARY}].pdf[/], [bold {FG_PRIMARY}].md[/], or [bold {FG_PRIMARY}].txt[/] file below. Tip: You can also drag a CV from Finder straight into the main Home box.[/]",
                classes="modal-subtitle",
            )
            yield Horizontal(
                *(
                    Button(l, id=f"fb-loc-{k}", classes="seg-btn")
                    for k, l in (
                        ("cwd", "Current"),
                        ("home", "Home"),
                        ("desktop", "Desktop"),
                        ("docs", "Documents"),
                        ("downloads", "Downloads"),
                    )
                ),
                classes="fb-locations",
            )
            yield Static(
                f"[{FG_MUTED}]Folder:[/] [{CYAN_ACCENT}]{self._current_dir}[/]",
                id="fb-path-label",
                classes="section-caption",
            )
            yield _CVDirectoryTree(str(self._current_dir), id="fb-tree")
            yield Static("", id="fb-status", classes="modal-status")
            yield Horizontal(Button("Cancel", id="fb-cancel"), classes="modal-actions")

    def on_mount(self) -> None:
        self.query_one("#fb-tree", _CVDirectoryTree).focus()

    def on_button_pressed(self, e: Button.Pressed) -> None:
        bid = e.button.id or ""
        if bid == "fb-cancel":
            self.dismiss(None)
            return
        targets = {
            "fb-loc-cwd": Path.cwd(),
            "fb-loc-home": self._home,
            "fb-loc-desktop": self._home / "Desktop",
            "fb-loc-docs": self._home / "Documents",
            "fb-loc-downloads": self._home / "Downloads",
        }
        if folder := targets.get(bid):
            st = self.query_one("#fb-status", Static)
            try:
                if not folder.exists() or not folder.is_dir():
                    st.update(f"[{AMBER_WARNING}]Folder not found: {folder}[/]")
                    return
                self._current_dir = folder
                tree = self.query_one("#fb-tree", _CVDirectoryTree)
                tree.path = folder
                self.query_one("#fb-path-label", Static).update(
                    f"[{FG_MUTED}]Folder:[/] [{CYAN_ACCENT}]{folder}[/]"
                )
                st.update("")
                tree.focus()
            except OSError as exc:
                st.update(f"[{CORAL_ERROR}]Cannot open folder: {exc}[/]")

    def on_directory_tree_file_selected(self, e: DirectoryTree.FileSelected) -> None:
        ch = Path(e.path)
        if ch.suffix.lower() in SUPPORTED_CV_EXTENSIONS:
            self.dismiss(ch)
        else:
            self.query_one("#fb-status", Static).update(
                f"[{AMBER_WARNING}]Please pick a .pdf, .md, or .txt file (selected {ch.name}).[/]"
            )


class CVOnboardingModal(_CancelModal[bool]):
    _cancel_result, _focus_id = False, "#cv-path"

    def __init__(self, backend: TUIBackend, *, initial_cv_path: Path | str | None = None) -> None:
        super().__init__()
        self.backend, self._confirmed_for = backend, None
        self._init_path = normalize_dropped_path(str(initial_cv_path)) if initial_cv_path else ""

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
                    value=self._init_path,
                    placeholder="Drag from Finder, paste path (e.g. ~/Desktop/cv.pdf), or click Browse",
                    id="cv-path",
                    classes="field-input",
                ),
                Button("Browse…", id="cv-browse", classes="inline-btn"),
            )
            yield _field_row(
                "Target countries",
                Input(
                    value="NO, NL, CH, IE",
                    placeholder="e.g. NO, NL, CH, IE (2-letter codes)",
                    id="cv-countries",
                    classes="field-input",
                ),
            )
            yield _field_row(
                "Experience level",
                Input(
                    value="internship, graduate, junior",
                    placeholder="internship, graduate, junior",
                    id="cv-seniority",
                    classes="field-input",
                ),
            )
            yield _field_row(
                "Send alerts to",
                Select(
                    [("Telegram", "telegram"), ("Terminal", "terminal")],
                    value="telegram",
                    allow_blank=False,
                    id="cv-delivery",
                ),
            )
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
        if self._init_path:
            self._preview()
            if not self.query_one("#cv-run", Button).disabled:
                self.query_one("#cv-run", Button).focus()
                return
        self.query_one("#cv-path", Input).focus()

    def _refresh_key_banner(self) -> None:
        has_llm = self.backend.load_snapshot().secrets.has_llm
        self.query_one("#cv-key-banner", Horizontal).display = not has_llm
        if not has_llm:
            self.query_one("#cv-key-banner-text", Static).update(
                f"[{AMBER_WARNING}]AI key needed first:[/] [{FG_SECONDARY}]Connect an OpenRouter or OpenAI key so we can read your CV.[/]"
            )

    def _cv_path(self) -> Path | None:
        return (
            resolve_user_path(c, home=self.backend.home)
            if (c := normalize_dropped_path(self._in("#cv-path")))
            else None
        )

    def on_input_changed(self, e: Input.Changed) -> None:
        if e.input.id == "cv-path" and (
            (r := self._cv_path()) is None or self._confirmed_for != str(r)
        ):
            self._confirmed_for = None
            self.query_one("#cv-run", Button).disabled = True

    def on_input_submitted(self, e: Input.Submitted) -> None:
        p = self._cv_path()
        ready = (
            (p is not None and self._confirmed_for == str(p))
            if e.input.id == "cv-path"
            else (not self.query_one("#cv-run", Button).disabled)
        )
        if ready:
            self._start()
        else:
            self._preview()

    def on_button_pressed(self, e: Button.Pressed) -> None:
        bid = e.button.id or ""
        if bid == "cv-cancel":
            self.dismiss(False)
        elif bid == "cv-browse":
            cur = self._cv_path()

            def _picked(ch: Path | None) -> None:
                if ch is not None:
                    self.query_one("#cv-path", Input).value = str(ch)
                    self._preview()

            self.app.push_screen(
                CVFileBrowserModal(
                    start_dir=cur.parent if (cur and cur.parent.is_dir()) else None,
                    home=self.backend.home,
                ),
                _picked,
            )
        elif bid == "cv-setup-key":

            def _key_done(_m: str | None) -> None:
                self._refresh_key_banner()
                if self._in("#cv-path"):
                    self._preview()

            self.app.push_screen(ModelPickerModal(self.backend), _key_done)
        elif bid == "cv-preview":
            self._preview()
        elif bid == "cv-run":
            self._start()

    def _preview(self) -> None:
        p, st, box = (
            self._cv_path(),
            self.query_one("#cv-status", Static),
            self.query_one("#cv-disclosure-box", Static),
        )
        if p is None:
            st.update(
                f"[{CORAL_ERROR}]Enter a path, drag a CV file from Finder, or click Browse…[/]"
            )
            return
        try:
            _, d = self.backend.prepare_cv_disclosure(p)
        except Exception as exc:
            st.update(f"[{CORAL_ERROR}]Could not read CV: {exc}[/]")
            box.update("")
            self.query_one("#cv-run", Button).disabled = True
            return
        trunc = f" (trimmed from {d.original_char_count:,} chars)" if d.truncated else ""
        box.update(
            f"[bold {PINK_PRIMARY}]Privacy Check — Ready to Analyze[/]\n  File:     [{FG_PRIMARY}]{d.cv_filename}[/] ({d.char_count:,} chars{trunc})\n  AI Model: [{CYAN_ACCENT}]{d.model}[/] [{FG_DIM}]via[/] [{CYAN_ACCENT}]{d.endpoint}[/]\n  Purpose:  [{FG_MUTED}]{d.data_summary}[/]"
        )
        self._confirmed_for = str(p)
        self.query_one("#cv-run", Button).disabled = False
        st.update(
            f"[{MINT_SUCCESS}]Ready! Click 'Analyze CV & Save' to build your profile & job boards.[/]"
            if self.backend.load_snapshot().secrets.has_llm
            else f"[{AMBER_WARNING}]CV looks great! Click 'Set up AI Key →' above before analyzing.[/]"
        )

    def _start(self) -> None:
        p, st = self._cv_path(), self.query_one("#cv-status", Static)
        if p is None or self._confirmed_for != str(p):
            st.update(
                f"[{AMBER_WARNING}]Preview your CV first (click Preview Disclosure or press Enter).[/]"
            )
            return
        try:
            countries = tuple(
                normalize_country_code(c, strict=True)
                for c in _split_csv(self._in("#cv-countries"))
            )
        except ValueError as exc:
            st.update(f"[{CORAL_ERROR}]Invalid country code: {exc}[/]")
            return
        if not countries:
            st.update(f"[{CORAL_ERROR}]Enter at least one 2-letter country code (e.g. NO, NL).[/]")
            return
        sen, v = (
            _split_csv(self._in("#cv-seniority")) or ("internship", "graduate", "junior"),
            self.query_one("#cv-delivery", Select).value,
        )
        deliv = cast(DeliveryChannelType, v if v in {"telegram", "terminal"} else "telegram")
        self.query_one("#cv-run", Button).disabled = self.query_one(
            "#cv-preview", Button
        ).disabled = True
        st.update(
            f"[bold {PINK_PRIMARY}]Analyzing your CV with AI… this usually takes a few seconds…[/]"
        )
        self.run_worker(
            lambda: self.backend.run_cv_onboarding(
                cv_path=p, countries=countries, seniority=sen, delivery=deliv
            ),
            thread=True,
            exclusive=True,
            exit_on_error=False,
            name="cv-onboarding",
        )

    def on_worker_state_changed(self, event: object) -> None:
        if (w := self._w(event, "cv-onboarding")) is None:
            return
        if w.state == WorkerState.SUCCESS:
            self.dismiss(True)
        elif w.state == WorkerState.ERROR:
            self.query_one("#cv-status", Static).update(
                f"[{CORAL_ERROR}]Onboarding failed: {w.error}[/]"
            )
            self.query_one("#cv-run", Button).disabled = self.query_one(
                "#cv-preview", Button
            ).disabled = False


class ModelPickerModal(_CancelModal[str | None]):
    _focus_id = "#model-filter"

    def __init__(self, backend: TUIBackend, *, initial_openrouter_key: str | None = None) -> None:
        super().__init__()
        self.backend, self._init_key = backend, (initial_openrouter_key or "").strip()
        self._catalog, self._filtered = list(MODEL_PRESETS), list(MODEL_PRESETS)

    def compose(self) -> ComposeResult:
        sec = self.backend.load_snapshot().secrets
        or_st = (
            f"[{MINT_SUCCESS}]connected[/]"
            if sec.has_openrouter
            else f"[{AMBER_WARNING}]not set[/]"
        )
        oa_st = f"[{MINT_SUCCESS}]connected[/]" if sec.has_openai else f"[{FG_DIM}]not set[/]"
        def_m = (
            sec.openai_model
            if not self._init_key or "/" in sec.openai_model
            else MODEL_PRESETS[0].model_id
        )
        with VerticalScroll(classes="modal-dialog"):
            yield Static("Choose AI Model & Key", classes="modal-title")
            yield Static(
                f"[{FG_MUTED}]Pick any AI model below. Models with '/' use OpenRouter (one key unlocks DeepSeek, Qwen, Claude, GPT & Gemini).[/]\n[{FG_MUTED}]Active:[/] [bold {CYAN_ACCENT}]{sec.openai_model}[/] [{FG_DIM}]via[/] [bold {PINK_PRIMARY}]{sec.effective_llm_provider()}[/]  [{FG_DIM}]·[/]  [{FG_MUTED}]OpenRouter:[/] {or_st}  [{FG_DIM}]·[/]  [{FG_MUTED}]OpenAI:[/] {oa_st}",
                id="model-current-info",
                classes="modal-subtitle",
            )
            yield _field_row(
                "Search models",
                Input(
                    placeholder="Type china, deepseek, qwen, claude, gemini, openai...",
                    id="model-filter",
                    classes="field-input",
                ),
                Button("Live OpenRouter", id="model-fetch-live", classes="inline-btn"),
                tight=True,
            )
            yield DataTable(id="model-picker-table", cursor_type="row")
            yield _field_row(
                "Model ID *",
                Input(
                    value=def_m,
                    placeholder="e.g. deepseek/deepseek-v4.1-flash or gpt-4o-mini",
                    id="model-custom-id",
                    classes="field-input",
                ),
                tight=True,
            )
            yield _field_row(
                "Provider",
                Select(
                    [
                        ("Auto (OpenRouter if '/' in ID)", "auto"),
                        ("OpenRouter (openrouter.ai)", "openrouter"),
                        ("OpenAI Direct (api.openai.com)", "openai"),
                    ],
                    value="openrouter" if (sec.uses_openrouter or self._init_key) else "auto",
                    allow_blank=False,
                    id="model-provider",
                ),
                tight=True,
            )
            yield _field_row(
                "OpenRouter key",
                Input(
                    value=self._init_key,
                    placeholder="Configured (leave blank to keep)"
                    if sec.has_openrouter
                    else "Paste OpenRouter key (sk-or-v1-...)",
                    password=True,
                    id="model-openrouter-key",
                    classes="field-input",
                ),
                tight=True,
            )
            yield Static("", id="model-error", classes="modal-status")
            yield Horizontal(
                Button("Cancel", id="model-cancel"),
                Button("Save & Use Model", id="model-save", variant="primary"),
                classes="modal-actions",
            )

    def on_mount(self) -> None:
        self.query_one("#model-picker-table", DataTable).add_columns(
            "Model ID", "Name", "Provider", "Origin", "Notes"
        )
        self._populate("")

    def _populate(self, q: str) -> None:
        toks = q.strip().lower().split()
        self._filtered = [
            p
            for p in self._catalog
            if all(
                t in f"{p.model_id} {p.name} {p.provider} {p.origin} {p.notes}".lower()
                for t in toks
            )
        ]
        t = self.query_one("#model-picker-table", DataTable)
        t.clear()
        for i, p in enumerate(self._filtered):
            t.add_row(
                p.model_id[:25],
                p.name[:16],
                p.provider[:10],
                p.origin[:5],
                p.notes[:16],
                key=str(i),
            )

    def _sync(self, p: ModelPreset) -> None:
        self.query_one("#model-custom-id", Input).value = p.model_id
        self.query_one("#model-provider", Select).value = (
            "openrouter" if p.provider == "OpenRouter" else "openai"
        )

    def on_input_changed(self, e: Input.Changed) -> None:
        if e.input.id == "model-filter":
            self._populate(e.value)

    def on_data_table_row_highlighted(self, e: DataTable.RowHighlighted) -> None:
        if (
            e.data_table.id == "model-picker-table"
            and e.cursor_row is not None
            and 0 <= e.cursor_row < len(self._filtered)
        ):
            self._sync(self._filtered[e.cursor_row])

    def on_data_table_row_selected(self, e: DataTable.RowSelected) -> None:
        if (
            e.data_table.id == "model-picker-table"
            and e.cursor_row is not None
            and 0 <= e.cursor_row < len(self._filtered)
        ):
            self._sync(self._filtered[e.cursor_row])
            self._submit()

    def on_button_pressed(self, e: Button.Pressed) -> None:
        if e.button.id == "model-cancel":
            self.dismiss(None)
        elif e.button.id == "model-save":
            self._submit()
        elif e.button.id == "model-fetch-live":
            self.query_one("#model-fetch-live", Button).disabled = True
            self.query_one("#model-error", Static).update(
                f"[{CYAN_ACCENT}]Fetching live models from OpenRouter…[/]"
            )
            self.run_worker(
                self.backend.fetch_openrouter_models,
                thread=True,
                exclusive=True,
                exit_on_error=False,
                name="fetch-openrouter-models",
            )

    def on_worker_state_changed(self, event: object) -> None:
        if (w := self._w(event, "fetch-openrouter-models")) is None:
            return
        self.query_one("#model-fetch-live", Button).disabled = False
        err = self.query_one("#model-error", Static)
        if w.state == WorkerState.SUCCESS and isinstance(w.result, list):
            self._catalog = w.result
            self._populate(self.query_one("#model-filter", Input).value)
            err.update(
                f"[{MINT_SUCCESS}]Loaded {len(self._catalog)} models (including live OpenRouter catalog).[/]"
            )
        elif w.state == WorkerState.ERROR:
            err.update(f"[{CORAL_ERROR}]Could not fetch live OpenRouter catalog: {w.error}[/]")

    def on_input_submitted(self, e: Input.Submitted) -> None:
        if e.input.id == "model-filter":
            if self._filtered:
                self._sync(self._filtered[0])
            self.query_one("#model-picker-table", DataTable).focus()
        else:
            self._submit()

    def _submit(self) -> None:
        mid, val = self._in("#model-custom-id"), self.query_one("#model-provider", Select).value
        try:
            self.backend.apply_model_selection(
                mid,
                provider_mode=str(val) if val in {"auto", "openrouter", "openai"} else "auto",
                openrouter_api_key=self._in("#model-openrouter-key") or None,
            )
        except Exception as exc:
            self.query_one("#model-error", Static).update(
                f"[{CORAL_ERROR}]Could not save model settings: {exc}[/]"
            )
            return
        self.dismiss(mid)


class TelegramSetupModal(_CancelModal[bool]):
    _cancel_result, _focus_id = False, "#tg-bot-token"

    def __init__(self, backend: TUIBackend) -> None:
        super().__init__()
        self.backend = backend

    def compose(self) -> ComposeResult:
        sec = self.backend.load_snapshot().secrets
        tok_st = (
            f"[{MINT_SUCCESS}]configured[/]"
            if sec.telegram_bot_token
            else f"[{AMBER_WARNING}]not set[/]"
        )
        chat_st = (
            f"[{MINT_SUCCESS}]{sec.telegram_chat_id}[/]"
            if sec.telegram_chat_id
            else f"[{AMBER_WARNING}]not set[/]"
        )
        with VerticalScroll(classes="modal-dialog"):
            yield Static("Configure Telegram Bot", classes="modal-title")
            yield Static(
                f"[{FG_MUTED}]Status:[/] Token {tok_st}  ·  Chat ID {chat_st}\n\n[bold {PINK_PRIMARY}]Quick Setup Guide[/]\n  [bold {CYAN_ACCENT}]1.[/] [{FG_SECONDARY}]Open [bold {FG_PRIMARY}]@BotFather[/] in Telegram and send [bold {FG_PRIMARY}]/newbot[/] to create a bot and copy its Bot Token.[/]\n  [bold {CYAN_ACCENT}]2.[/] [{FG_SECONDARY}]Open your new bot in Telegram and send [bold {FG_PRIMARY}]/start[/] (or add it to a group/channel and send a message).[/]\n  [bold {CYAN_ACCENT}]3.[/] [{FG_SECONDARY}]Paste the token below and click [bold {FG_PRIMARY}]Detect Chat ID[/] to fill your Chat ID automatically.[/]\n  [bold {CYAN_ACCENT}]4.[/] [{FG_SECONDARY}]Click [bold {FG_PRIMARY}]Save & Send Test[/] — saved securely to ~/.config/job-crawler/.env (0600).[/]",
                id="tg-guide",
            )
            yield _field_row(
                "Bot Token",
                Input(
                    placeholder="Configured (leave blank to keep)"
                    if sec.telegram_bot_token
                    else "123456789:AAH...",
                    password=True,
                    id="tg-bot-token",
                    classes="field-input",
                ),
            )
            yield _field_row(
                "Chat ID",
                Input(
                    value=sec.telegram_chat_id or "",
                    placeholder="Numeric ID e.g. 123456789 (or -100... for group)",
                    id="tg-chat-id",
                    classes="field-input",
                ),
                Button("Detect Chat ID", id="tg-detect"),
            )
            yield Horizontal(
                Static("Use Telegram as default", classes="switch-label"),
                Switch(value=True, id="tg-set-default"),
                classes="switch-row",
            )
            yield Static("", id="tg-status")
            yield Horizontal(
                Button("Cancel", id="tg-cancel"),
                Button("Save Only", id="tg-save"),
                Button("Save & Send Test", id="tg-save-test", variant="primary"),
                classes="modal-actions",
            )

    def _busy(self, busy: bool) -> None:
        for bid in ("#tg-detect", "#tg-save", "#tg-save-test"):
            self.query_one(bid, Button).disabled = busy

    def on_button_pressed(self, e: Button.Pressed) -> None:
        bid = e.button.id or ""
        if bid == "tg-cancel":
            self.dismiss(False)
        elif bid == "tg-detect":
            tok = self._in("#tg-bot-token") or None
            self._busy(True)
            self.query_one("#tg-status", Static).update(
                f"[{CYAN_ACCENT}]Checking Telegram Bot API (getMe + getUpdates)…[/]"
            )
            self.run_worker(
                lambda: self.backend.detect_telegram_chat(tok),
                thread=True,
                exclusive=True,
                exit_on_error=False,
                name="tg-detect",
            )
        elif bid in {"tg-save", "tg-save-test"}:
            tok, cid, st = (
                self._in("#tg-bot-token") or None,
                self._in("#tg-chat-id"),
                self.query_one("#tg-status", Static),
            )
            try:
                self.backend.save_telegram_settings(
                    bot_token=tok,
                    chat_id=cid,
                    set_default_channel=self.query_one("#tg-set-default", Switch).value,
                )
            except Exception as exc:
                st.update(f"[{CORAL_ERROR}]Could not save Telegram settings: {exc}[/]")
                return
            if bid == "tg-save":
                self.dismiss(True)
                return
            self._busy(True)
            st.update(f"[bold {PINK_PRIMARY}]Saved to .env — sending Telegram test message…[/]")
            self.run_worker(
                lambda: self.backend.send_telegram_test_message(bot_token=tok, chat_id=cid or None),
                thread=True,
                exclusive=True,
                exit_on_error=False,
                name="tg-test",
            )

    def on_worker_state_changed(self, event: object) -> None:
        if (w := self._w(event, "tg-detect", "tg-test")) is None:
            return
        self._busy(False)
        st = self.query_one("#tg-status", Static)
        if w.name == "tg-detect":
            if w.state == WorkerState.SUCCESS and isinstance(w.result, tuple):
                _, did, msg = w.result
                if did:
                    self.query_one("#tg-chat-id", Input).value = did
                st.update(f"[{MINT_SUCCESS if did else AMBER_WARNING}]{msg}[/]")
            elif w.state == WorkerState.ERROR:
                st.update(f"[{CORAL_ERROR}]{w.error}[/]")
        elif w.state == WorkerState.SUCCESS:
            self.dismiss(True)
        elif w.state == WorkerState.ERROR:
            st.update(f"[{CORAL_ERROR}]Saved .env, but test send failed: {w.error}[/]")


class StatusUpdateModal(_CancelModal[tuple[ApplicationStatus, str] | None]):
    _focus_id, _cancel_btn, _save_btn = "#status-note", "status-cancel", "status-save"

    def __init__(self, record: ApplicationRecord) -> None:
        super().__init__()
        self.record = record

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-dialog-compact"):
            yield Static("Update Application Status", classes="modal-title")
            yield Static(
                f"[bold {FG_PRIMARY}]{self.record.title}[/]  [{FG_DIM}]@[/]  [{CYAN_ACCENT}]{self.record.company or 'Unknown'}[/]  [{FG_DIM}]· current:[/] [{PINK_PRIMARY}]{self.record.status.replace('_', ' ')}[/]",
                classes="modal-subtitle",
            )
            yield _field_row(
                "New status",
                Select(
                    [(s.replace("_", " ").title(), s) for s in APPLICATION_STATUSES],
                    value=self.record.status,
                    allow_blank=False,
                    id="status-select",
                ),
            )
            yield _field_row(
                "Note (optional)",
                Input(
                    placeholder="e.g. Submitted via Greenhouse, recruiter replied…",
                    id="status-note",
                    classes="field-input",
                ),
            )
            yield Static("", id="status-error", classes="modal-status")
            yield Horizontal(
                Button("Cancel", id="status-cancel"),
                Button("Save Status", id="status-save", variant="primary"),
                classes="modal-actions",
            )

    def _submit(self) -> None:
        v = self.query_one("#status-select", Select).value
        if v in APPLICATION_STATUSES:
            self.dismiss((cast(ApplicationStatus, v), self._in("#status-note")))
        else:
            self.query_one("#status-error", Static).update(
                f"[{CORAL_ERROR}]Choose a valid status.[/]"
            )


class NoteModal(_CancelModal[str | None]):
    _focus_id, _cancel_btn, _save_btn = "#note-input", "note-cancel", "note-save"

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
            yield _field_row(
                "Note *",
                Input(
                    placeholder="e.g. Technical interview scheduled for Tuesday 14:00",
                    id="note-input",
                    classes="field-input",
                ),
            )
            yield Static("", id="note-error", classes="modal-status")
            yield Horizontal(
                Button("Cancel", id="note-cancel"),
                Button("Add Note", id="note-save", variant="primary"),
                classes="modal-actions",
            )

    def _submit(self) -> None:
        if n := self._in("#note-input"):
            self.dismiss(n)
        else:
            self.query_one("#note-error", Static).update(f"[{CORAL_ERROR}]Note cannot be empty.[/]")


class HelpModal(ModalScreen[None]):
    BINDINGS = [("escape", "close", "Close"), ("q", "close", "Close"), ("?", "close", "Close")]

    def compose(self) -> ComposeResult:
        keys = (
            (
                "Drop a CV",
                "Drag any .pdf, .md, or .txt CV from Finder into the Home box & press Enter",
            ),
            ("Click / Tab", "Click any tab or button, or press Tab to move to the next page"),
            (
                "1-9",
                "Jump to Home(1), Jobs(2), Boards(3), Profile(4), Alerts(5), Settings(6), Auto(7), Apply(8), Track(9)",
            ),
            ("Esc", "Clear search or return to Home"),
            ("Ctrl+P", "Open Spotlight-style command menu from anywhere"),
            ("/", "Jump back to the Home search & CV box"),
            ("m / t / r", "Quick shortcuts: AI Model (m), Telegram Alerts (t), Find Jobs (r)"),
            ("o", "Open the selected job listing in your browser (Jobs page)"),
            (
                "g / p / a / x",
                "Apply Studio: Generate (g), Preview PDFs (p), Approve & Handoff (a), Skip (x)",
            ),
            ("u / n", "Application Tracker: Update Status (u), Add Note (n)"),
            ("? / Ctrl+Q", "Toggle this guide (?) or quit cleanly (Ctrl+Q)"),
        )
        body = (
            f"[bold {PINK_PRIMARY}]Quick Guide — How to Use PashasJobAgent[/]\n  [{FG_SECONDARY}]1. Connect an AI key (OpenRouter or OpenAI)  ·  2. Drop or browse your CV  ·  3. Click Find Jobs![/]\n\n[bold {PINK_PRIMARY}]Navigation & Shortcuts[/]\n"
            + "\n".join(f"  [bold {CYAN_ACCENT}]{k:<12}[/] [{FG_SECONDARY}]{d}[/]" for k, d in keys)
        )
        with VerticalScroll(classes="modal-dialog-compact"):
            yield Static("Help & Quick Guide", classes="modal-title")
            yield Static(body, id="help-body")
            yield Horizontal(
                Button("Got it", id="help-close", variant="primary"), classes="modal-actions"
            )

    def action_close(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, _e: Button.Pressed) -> None:
        self.dismiss(None)
