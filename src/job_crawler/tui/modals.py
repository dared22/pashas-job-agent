"""Modal dialogs for PashasJobAgent TUI (tracks, ATS boards, CV onboarding, help)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Input, Select, Static, Switch

from job_crawler.models.delivery import DeliveryChannelType
from job_crawler.models.profile import TrackConfig, normalize_country_code
from job_crawler.models.source import BoardTarget
from job_crawler.tui.backend import MODEL_PRESETS, ModelPreset, TUIBackend, split_csv as _split_csv
from job_crawler.tui.theme import (
    AMBER_WARNING, CYAN_ACCENT, FG_DIM, FG_MUTED, FG_PRIMARY, FG_SECONDARY, MINT_SUCCESS, PINK_PRIMARY,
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


class CVOnboardingModal(_CancelModal[bool]):
    """In-app CV onboarding modal with explicit privacy disclosure before LLM call."""
    _cancel_result = False
    _focus_id = "#cv-path"

    def __init__(self, backend: TUIBackend) -> None:
        super().__init__()
        self.backend, self._disclosure_confirmed_for = backend, None

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="modal-dialog"):
            yield Static("CV Onboarding Wizard", classes="modal-title")
            yield Static(f"[{FG_MUTED}]Extract your CV (.pdf, .md, or .txt), review the privacy disclosure, and generate tailored tracks and sources.yaml (including FINN.no for NO).[/]", classes="modal-subtitle")
            yield _field_row("CV file path *", Input(placeholder="/path/to/your_cv.pdf", id="cv-path", classes="field-input"))
            yield _field_row("Target countries", Input(value="NO, NL, CH, IE", placeholder="ISO-2 comma-separated e.g. NO, NL, CH, IE", id="cv-countries", classes="field-input"))
            yield _field_row("Seniority targets", Input(value="internship, graduate, junior", placeholder="internship, graduate, junior", id="cv-seniority", classes="field-input"))
            yield _field_row("Delivery channel", Select([("Telegram", "telegram"), ("Terminal", "terminal")], value="telegram", allow_blank=False, id="cv-delivery"))
            yield Static("", id="cv-disclosure-box")
            yield Static("", id="cv-status", classes="modal-status")
            yield Horizontal(Button("Cancel", id="cv-cancel"), Button("Preview Disclosure", id="cv-preview"), Button("Analyze CV & Save", id="cv-run", variant="primary", disabled=True), classes="modal-actions")

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "cv-path":
            self._disclosure_confirmed_for = None
            self.query_one("#cv-run", Button).disabled = True

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cv-cancel":
            self.dismiss(False)
        elif event.button.id == "cv-preview":
            self._preview_disclosure()
        elif event.button.id == "cv-run":
            self._start_onboarding()

    def _preview_disclosure(self) -> None:
        raw_path, status, box = self._in("#cv-path"), self.query_one("#cv-status", Static), self.query_one("#cv-disclosure-box", Static)
        if not raw_path:
            status.update("[#FB7185]Please enter a path to your CV file (.pdf, .md, or .txt).[/]")
            return
        cv_path = Path(raw_path).expanduser()
        try:
            _, disc = self.backend.prepare_cv_disclosure(cv_path)
        except Exception as exc:
            status.update(f"[#FB7185]Could not read CV: {exc}[/]")
            box.update("")
            self.query_one("#cv-run", Button).disabled = True
            return
        trunc = f" (truncated from {disc.original_char_count:,} chars)" if disc.truncated else ""
        box.update(
            f"[bold {PINK_PRIMARY}]Privacy Disclosure[/]\n"
            f"  File: [#F4F4F8]{disc.cv_filename}[/] ({disc.char_count:,} chars{trunc})\n"
            f"  Endpoint: [#38BDF8]{disc.endpoint}[/] · Model: [#38BDF8]{disc.model}[/]\n"
            f"  Sent: [#7C7F93]{disc.data_summary}[/]"
        )
        status.update("[#4ADE80]Disclosure ready. Click 'Analyze CV & Save' to proceed.[/]")
        self._disclosure_confirmed_for = str(cv_path)
        self.query_one("#cv-run", Button).disabled = False

    def _start_onboarding(self) -> None:
        cv_path, status = Path(self._in("#cv-path")).expanduser(), self.query_one("#cv-status", Static)
        if self._disclosure_confirmed_for != str(cv_path):
            status.update("[#FBBF24]Preview privacy disclosure first.[/]")
            return
        try:
            countries = tuple(normalize_country_code(c, strict=True) for c in _split_csv(self._in("#cv-countries")))
        except ValueError as exc:
            status.update(f"[#FB7185]Invalid country code: {exc}[/]")
            return
        if not countries:
            status.update("[#FB7185]Enter at least one ISO-2 country code (e.g. NO, NL).[/]")
            return
        seniority = _split_csv(self._in("#cv-seniority")) or ("internship", "graduate", "junior")
        val = self.query_one("#cv-delivery", Select).value
        delivery = cast(DeliveryChannelType, val if val in {"telegram", "terminal"} else "telegram")
        self.query_one("#cv-run", Button).disabled = self.query_one("#cv-preview", Button).disabled = True
        status.update(f"[bold {PINK_PRIMARY}]Analyzing CV with LLM… please wait…[/]")
        self.run_worker(lambda: self.backend.run_cv_onboarding(cv_path=cv_path, countries=countries, seniority=seniority, delivery=delivery), thread=True, exclusive=True, exit_on_error=False, name="cv-onboarding")

    def on_worker_state_changed(self, event: object) -> None:
        from textual.worker import Worker, WorkerState
        worker = getattr(event, "worker", None)
        if not isinstance(worker, Worker) or worker.name != "cv-onboarding":
            return
        if worker.state == WorkerState.SUCCESS:
            self.dismiss(True)
        elif worker.state == WorkerState.ERROR:
            self.query_one("#cv-status", Static).update(f"[#FB7185]Onboarding failed: {worker.error}[/]")
            self.query_one("#cv-run", Button).disabled = self.query_one("#cv-preview", Button).disabled = False


class ModelPickerModal(_CancelModal[str | None]):
    """Interactive LLM model & OpenRouter API key switcher modal."""
    _focus_id = "#model-filter"

    def __init__(self, backend: TUIBackend) -> None:
        super().__init__()
        self.backend = backend
        self._catalog: list[ModelPreset] = list(MODEL_PRESETS)
        self._filtered: list[ModelPreset] = list(MODEL_PRESETS)

    def compose(self) -> ComposeResult:
        sec = self.backend.load_snapshot().secrets
        or_ph = "Configured (leave blank to keep)" if sec.has_openrouter else "sk-or-v1-..."
        or_st = f"[{MINT_SUCCESS}]configured[/]" if sec.has_openrouter else f"[{AMBER_WARNING}]not set[/]"
        with VerticalScroll(classes="modal-dialog"):
            yield Static("Switch LLM Model & Provider", classes="modal-title")
            yield Static(f"[{FG_MUTED}]Active:[/] [bold {CYAN_ACCENT}]{sec.openai_model}[/] [{FG_DIM}]via[/] [bold {PINK_PRIMARY}]{sec.effective_llm_provider()}[/]  [{FG_DIM}]·[/]  [{FG_MUTED}]OpenRouter key:[/] {or_st}", id="model-current-info", classes="modal-subtitle")
            yield _field_row("Filter presets", Input(placeholder="Type china, qwen4, deepseek, kimi, glm, minimax, openai...", id="model-filter", classes="field-input"), Button("Live OpenRouter", id="model-fetch-live", classes="inline-btn"), tight=True)
            yield DataTable(id="model-picker-table", cursor_type="row")
            yield _field_row("Model ID *", Input(value=sec.openai_model, placeholder="e.g. deepseek/deepseek-v4.1-flash or qwen/qwen4-max", id="model-custom-id", classes="field-input"), tight=True)
            yield _field_row("Provider", Select([("Auto (OpenRouter if '/' in ID)", "auto"), ("OpenRouter (openrouter.ai)", "openrouter"), ("OpenAI Direct (api.openai.com)", "openai")], value="openrouter" if sec.uses_openrouter else "auto", allow_blank=False, id="model-provider"), tight=True)
            yield _field_row("OpenRouter key", Input(placeholder=or_ph, password=True, id="model-openrouter-key", classes="field-input"), tight=True)
            yield Static("", id="model-error", classes="modal-status")
            yield Horizontal(Button("Cancel", id="model-cancel"), Button("Apply & Save", id="model-save", variant="primary"), classes="modal-actions")

    def on_mount(self) -> None:
        self.query_one("#model-picker-table", DataTable).add_columns("Model ID", "Name", "Provider", "Origin", "Notes")
        self._populate_table("")
        super().on_mount()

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
        from textual.worker import Worker, WorkerState
        worker = getattr(event, "worker", None)
        if not isinstance(worker, Worker) or worker.name != "fetch-openrouter-models":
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
        from textual.worker import Worker, WorkerState
        worker = getattr(event, "worker", None)
        if not isinstance(worker, Worker) or worker.name not in {"tg-detect", "tg-test"}:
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


class HelpModal(ModalScreen[None]):
    """Quick keyboard shortcuts & navigation overlay."""
    BINDINGS = [("escape", "close", "Close"), ("q", "close", "Close"), ("?", "close", "Close")]

    def compose(self) -> ComposeResult:
        keys = (
            ("Ctrl+P", "Open command palette"), ("Tab", "Cycle between views (when not typing)"),
            ("1-7", "Jump directly to any view (1 Home through 7 Schedule)"), ("/", "Focus Home command and job search bar"),
            ("m", "Switch LLM model and OpenRouter API key"), ("t", "Configure Telegram bot (guided setup, detect Chat ID & test)"),
            ("r", "Start a discovery crawl"), ("d", "Open Doctor & API settings"),
            ("o", "Open selected job URL in browser (Discover view)"), ("?", "Toggle this help overlay"), ("Ctrl+Q", "Quit PashasJobAgent"),
        )
        cmds = ", ".join(f"[bold {FG_PRIMARY}]{c}[/]" for c in ("run", "dry", "model", "sources", "finn", "profile", "cv", "deliveries", "doctor", "schedule"))
        body = (
            f"[bold {PINK_PRIMARY}]Global Keys[/]\n"
            + "\n".join(f"  [bold {CYAN_ACCENT}]{k:<10}[/] [{FG_SECONDARY}]{d}[/]" for k, d in keys)
            + f"\n\n[bold {PINK_PRIMARY}]Home Quick Bar Commands[/]\n  [{FG_SECONDARY}]Type a command ({cmds}) or any job keyword and press [bold {FG_PRIMARY}]Enter[/].[/]"
        )
        with VerticalScroll(classes="modal-dialog-compact"):
            yield Static("Keyboard Shortcuts & Navigation", classes="modal-title")
            yield Static(body, id="help-body")
            yield Horizontal(Button("Close", id="help-close", variant="primary"), classes="modal-actions")

    def action_close(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, _event: Button.Pressed) -> None:
        self.dismiss(None)
