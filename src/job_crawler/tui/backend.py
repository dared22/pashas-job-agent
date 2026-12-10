"""Backend bridge connecting the PashasJobAgent TUI to existing services & config."""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
import tempfile
import webbrowser
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

import httpx

from job_crawler.cli.app import (
    CLIContext, CLIServices, DeliverOptions, InitOptions, RunOptions, RunResult,
    ScheduleFormat, ScheduleOptions, build_default_schedule_snippet, get_default_services,
    run_builtin_doctor_checks,
)
from job_crawler.cli.components import DoctorCheck
from job_crawler.cli.theme import build_console
from job_crawler.config.defaults import default_sources_config, legacy_default_profile
from job_crawler.config.loader import ConfigError, load_profile, load_sources, save_profile, save_sources
from job_crawler.config.paths import AppPaths, resolve_paths
from job_crawler.config.secrets import OPENROUTER_BASE_URL, SecretsConfig, load_secrets
from job_crawler.delivery.store import DeliveryStore
from job_crawler.delivery.telegram import (
    DEFAULT_TELEGRAM_API_BASE_URL, _redact_bot_paths_str, install_httpx_token_redaction,
)
from job_crawler.llm import OpenAICompatClient
from job_crawler.models.delivery import DeliveryChannelType, DeliveryRecord, DeliveryResult
from job_crawler.models.job import SelectedJob
from job_crawler.models.profile import CandidateProfile, DeliveryConfig
from job_crawler.models.source import SourcesConfig
from job_crawler.onboarding.cv_extract import SUPPORTED_CV_EXTENSIONS, extract_cv_text
from job_crawler.onboarding.prompts import MAX_CV_PROMPT_CHARS
from job_crawler.onboarding.wizard import PrivacyDisclosure, run_onboarding_wizard
from job_crawler.pipeline.ledger import load_ledger

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SAFE_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_POSIX_ESCAPE_RE = re.compile(r"\\([ \t'\"()&;<>|*?\[\]{}$`!#])")
_DOC_LIKE_EXTENSIONS = frozenset({".pdf", ".md", ".txt", ".docx", ".doc", ".rtf"})
_OPENROUTER_KEY_RE = re.compile(r"^sk-or-v1-[A-Za-z0-9_-]{16,}$")


@dataclass(frozen=True)
class PathInspection:
    """Result of inspecting user text in the Home universal box as a file/folder path."""
    kind: Literal["cv_file", "directory", "partial", "unsupported_file", "not_found"]
    path: Path
    candidates: tuple[Path, ...] = ()


@dataclass(frozen=True)
class SetupStatus:
    """High-level onboarding progress used to guide first-time and returning users."""
    has_llm: bool
    has_profile: bool
    has_telegram: bool
    has_sources: bool

    @property
    def completed_required(self) -> int:
        return int(self.has_llm) + int(self.has_profile)

    @property
    def total_required(self) -> int:
        return 2

    @property
    def ready_to_search(self) -> bool:
        return self.has_llm and self.has_profile

    @property
    def next_step(self) -> Literal["model", "cv", "run"]:
        if not self.has_llm:
            return "model"
        if not self.has_profile:
            return "cv"
        return "run"


def compute_setup_status(snapshot: TUIStateSnapshot) -> SetupStatus:
    """Compute clear onboarding progress from the current TUI state snapshot."""
    return SetupStatus(
        has_llm=snapshot.secrets.has_llm,
        has_profile=snapshot.profile is not None,
        has_telegram=snapshot.secrets.has_telegram,
        has_sources=bool(snapshot.enabled_source_names),
    )


def normalize_dropped_path(raw: str) -> str:
    """Normalize pasted or Finder-dropped paths (quotes, file:// URIs, backslash escapes)."""
    text = raw.strip()
    if not text:
        return ""
    if text.lower().startswith("file://"):
        parsed = urlsplit(text)
        if parsed.netloc in ("", "localhost"):
            text = unquote(parsed.path)
    elif len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    else:
        text = _POSIX_ESCAPE_RE.sub(r"\1", text).strip()
    return text


def resolve_user_path(raw: str, *, cwd: Path | None = None, home: Path | None = None) -> Path:
    """Resolve a normalized user path string relative to `home` and `cwd`."""
    cleaned = normalize_dropped_path(raw)
    if cleaned == "~":
        return home if home is not None else Path.home()
    if cleaned.startswith("~/"):
        base_home = home if home is not None else Path.home()
        return base_home / cleaned[2:]
    p = Path(cleaned)
    if not p.is_absolute() and cwd is not None:
        return cwd / p
    return p


def _list_cv_dir_entries(directory: Path, *, prefix: str = "", limit: int = 8) -> tuple[Path, ...]:
    """List matching supported CV files and subdirectories safely without crashing on permissions."""
    cv_files: list[Path] = []
    subdirs: list[Path] = []
    prefix_low = prefix.lower()
    show_hidden = prefix.startswith(".")
    try:
        entries = list(directory.iterdir())
    except OSError:
        return ()
    for entry in entries:
        name = entry.name
        if not show_hidden and name.startswith("."):
            continue
        if prefix_low and not name.lower().startswith(prefix_low):
            continue
        try:
            if entry.is_dir():
                subdirs.append(entry)
            elif entry.is_file() and entry.suffix.lower() in SUPPORTED_CV_EXTENSIONS:
                cv_files.append(entry)
        except OSError:
            continue
    cv_files.sort(key=lambda p: p.name.lower())
    subdirs.sort(key=lambda p: p.name.lower())
    return tuple((cv_files + subdirs)[:limit])


def inspect_path_input(raw: str, *, cwd: Path | None = None, home: Path | None = None) -> PathInspection | None:
    """Recognize CV file paths, folders, or partial paths typed/dropped into the main input."""
    stripped = raw.strip()
    if not stripped:
        return None
    cleaned = normalize_dropped_path(stripped)
    if not cleaned:
        return None
    low = cleaned.lower()
    has_path_prefix = (
        stripped.lower().startswith("file://")
        or cleaned.startswith(("/", "~/", "./", "../"))
        or cleaned == "~"
    )
    has_doc_ext = Path(cleaned).suffix.lower() in _DOC_LIKE_EXTENSIONS
    if not has_path_prefix and not has_doc_ext:
        return None

    target = resolve_user_path(cleaned, cwd=cwd, home=home)
    try:
        if target.is_file():
            if target.suffix.lower() in SUPPORTED_CV_EXTENSIONS:
                return PathInspection("cv_file", target)
            return PathInspection("unsupported_file", target)
        if target.is_dir():
            return PathInspection("directory", target, _list_cv_dir_entries(target))
    except OSError:
        return PathInspection("not_found", target)

    if has_path_prefix:
        parent = target.parent
        prefix = target.name if not cleaned.endswith("/") else ""
        try:
            if parent.is_dir():
                matches = _list_cv_dir_entries(parent, prefix=prefix)
                if matches:
                    return PathInspection("partial", target, matches)
        except OSError:
            pass
    return PathInspection("not_found", target)


def detect_pasted_api_key(raw: str) -> tuple[str, str] | None:
    """Detect a pasted OpenRouter API key and return (provider, masked_preview)."""
    cleaned = raw.strip()
    if _OPENROUTER_KEY_RE.fullmatch(cleaned):
        return ("openrouter", f"{cleaned[:10]}…{cleaned[-4:]}")
    return None


@dataclass(frozen=True)
class ModelPreset:
    """Selectable LLM preset shown in the TUI model switcher."""
    model_id: str; name: str; provider: str; origin: str; notes: str


MODEL_PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset("deepseek/deepseek-v4.1-flash", "DeepSeek V4.1 Flash", "OpenRouter", "China", "Latest DeepSeek 4.1 fast & low-cost extraction"),
    ModelPreset("deepseek/deepseek-v4-pro", "DeepSeek V4 Pro", "OpenRouter", "China", "DeepSeek V4 flagship reasoning & analysis"),
    ModelPreset("deepseek/deepseek-v3.2", "DeepSeek V3.2", "OpenRouter", "China", "Budget-friendly structured JSON extraction"),
    ModelPreset("qwen/qwen4-max", "Qwen 4 Max", "OpenRouter", "China", "Alibaba Qwen 4 flagship model"),
    ModelPreset("qwen/qwen4-35b-a3b", "Qwen 4 35B A3B", "OpenRouter", "China", "Fast Qwen 4 MoE for high-volume extraction"),
    ModelPreset("moonshotai/kimi-k3.1-pro", "Kimi K3.1 Pro", "OpenRouter", "China", "Moonshot AI Kimi flagship model"),
    ModelPreset("moonshotai/kimi-k3", "Kimi K3", "OpenRouter", "China", "Fast Moonshot AI model"),
    ModelPreset("z-ai/glm-5.4", "GLM-5.4", "OpenRouter", "China", "Zhipu AI flagship model"),
    ModelPreset("z-ai/glm-5.3-flash", "GLM-5.3 Flash", "OpenRouter", "China", "Fast Zhipu AI extraction model"),
    ModelPreset("minimax/minimax-m4", "MiniMax M4", "OpenRouter", "China", "MiniMax flagship model"),
    ModelPreset("openai/gpt-6.2-sol", "GPT-6.2 Sol", "OpenRouter", "US", "Top OpenAI model via OpenRouter"),
    ModelPreset("anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5", "OpenRouter", "US", "High nuance & CV analysis via OpenRouter"),
    ModelPreset("anthropic/claude-opus-5.5", "Claude Opus 5.5", "OpenRouter", "US", "Anthropic flagship via OpenRouter"),
    ModelPreset("google/gemini-3.8-flash", "Gemini 3.8 Flash", "OpenRouter", "US", "Ultra-fast & affordable via OpenRouter"),
    ModelPreset("gpt-4.1-mini", "GPT-4.1 mini", "OpenAI", "US", "Crisp structured output via OpenAI Direct"),
    ModelPreset("gpt-4o-mini", "GPT-4o mini", "OpenAI", "US", "Fast OpenAI Direct default"),
)
_CHINESE_MODEL_PREFIXES = (
    "deepseek/", "qwen/", "moonshotai/", "z-ai/", "minimax/",
    "baidu/", "bytedance/", "tencent/", "stepfun/", "01-ai/",
)


@dataclass(frozen=True)
class JobEntry:
    """Unified job item displayed in the TUI Discover table and Home search."""
    title: str; company: str; location: str; country: str; url: str; source: str
    lane: str; seniority: str; score: int | None; deadline: str | None
    why: str; signals: tuple[str, ...]; status: str


@dataclass(frozen=True)
class TUIStateSnapshot:
    """Point-in-time snapshot of config, secrets, jobs, deliveries, and digest."""
    paths: AppPaths; secrets: SecretsConfig
    profile: CandidateProfile | None; profile_error: str | None
    sources: SourcesConfig | None; sources_error: str | None
    ledger_jobs: tuple[JobEntry, ...]; deliveries: tuple[DeliveryRecord, ...]
    last_digest: str; enabled_source_names: tuple[str, ...]


def split_csv(text: str) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for part in text.split(","):
        if (cleaned := part.strip()) and (key := cleaned.lower()) not in seen:
            seen.add(key)
            out.append(cleaned)
    return tuple(out)


def summarize_enabled_sources(sources: SourcesConfig | None) -> tuple[str, ...]:
    if sources is None:
        return ()
    return tuple(
        lbl for flag, lbl in (
            (sources.finn.enabled, "FINN.no"), (sources.bindeleddet.enabled, "Bindeleddet"),
            (sources.greenhouse.enabled, f"Greenhouse({sum(1 for b in sources.greenhouse.boards if b.enabled)})"),
            (sources.lever.enabled, f"Lever({sum(1 for b in sources.lever.boards if b.enabled)})"),
            (sources.brave_search.enabled, "Brave"), (sources.linkedin_staging.enabled, "LinkedIn"),
        ) if flag
    )


def selected_job_to_entry(job: SelectedJob, *, status: str = "matched") -> JobEntry:
    return JobEntry(
        job.title, job.company, job.location, job.country, job.url, job.source,
        job.lane, job.seniority, job.score, job.deadline, job.why, tuple(job.signals), status,
    )


def _ledger_record_to_entry(url_key: str, raw: Mapping[str, Any]) -> JobEntry:
    return JobEntry(
        str(raw.get("title") or url_key), str(raw.get("company") or ""), str(raw.get("location") or ""),
        str(raw.get("country") or ""), str(raw.get("url") or url_key), str(raw.get("source") or "ledger"),
        str(raw.get("lane") or ""), str(raw.get("seniority") or ""),
        int(raw["score"]) if isinstance(raw.get("score"), (int, float)) else None,
        str(raw["deadline"]) if raw.get("deadline") else None, str(raw.get("why") or ""),
        tuple(str(s) for s in (raw.get("signals") or ()) if s), str(raw.get("status") or "seen"),
    )


def _redact_tg(msg: str, token: str) -> str:
    return _redact_bot_paths_str(msg).replace(token, "[REDACTED]")


@contextlib.contextmanager
def _managed_http(client: httpx.Client | None) -> Iterator[httpx.Client]:
    http = client or httpx.Client(timeout=12.0, follow_redirects=False)
    try:
        yield http
    finally:
        if client is None:
            http.close()


class TUIBackend:
    """Stateful helper facade used by PashasJobAgentApp to interact with services."""

    def __init__(
        self, *, paths: AppPaths | None = None, services: CLIServices | None = None,
        env: Mapping[str, str] | None = None, home: Path | None = None,
    ) -> None:
        self.env, self.home = env, home
        self.paths = paths or resolve_paths(env=env, home=home)
        self.services = services if services is not None else get_default_services()
        self._session_env_updates: dict[str, str] = {}

    def _effective_env(self) -> Mapping[str, str]:
        base = dict(os.environ if self.env is None else self.env)
        for key, val in self._session_env_updates.items():
            if val:
                base[key] = val
            else:
                base.pop(key, None)
        return base

    def _load_secrets(self) -> SecretsConfig:
        return load_secrets(paths=self.paths, env=self._effective_env(), home=self.home)

    def build_cli_context(self) -> CLIContext:
        eff_env = self._effective_env()
        return CLIContext(
            paths=self.paths, secrets=load_secrets(paths=self.paths, env=eff_env, home=self.home),
            plain=True, no_color=True,
            console=build_console(plain=True, is_tty=False, env=eff_env),
            err_console=build_console(plain=True, is_tty=False, env=eff_env, stderr=True),
            services=self.services, env=eff_env, home=self.home,
        )

    def load_snapshot(self) -> TUIStateSnapshot:
        def _try_cfg(path: Path, fn: Any) -> tuple[Any, str | None]:
            if not path.exists():
                return None, None
            try:
                return fn(path), None
            except ConfigError as exc:
                return None, str(exc)

        secrets = self._load_secrets()
        profile, profile_err = _try_cfg(self.paths.profile_path, load_profile)
        sources, sources_err = _try_cfg(self.paths.sources_path, load_sources)
        ledger_entries: list[JobEntry] = []
        try:
            raw_jobs = load_ledger(self.paths.ledger_path, self.paths.legacy_seen_path).get("jobs", {})
            if isinstance(raw_jobs, dict):
                ledger_entries = [_ledger_record_to_entry(str(k), v) for k, v in raw_jobs.items() if isinstance(v, dict)]
        except Exception:
            pass
        ledger_entries.sort(key=lambda e: (e.score if e.score is not None else -1, e.title.lower()), reverse=True)
        try:
            deliveries = list(reversed(DeliveryStore(self.paths.deliveries_path).load_all()))
        except Exception:
            deliveries = []
        try:
            last_digest = self.paths.last_digest_path.read_text(encoding="utf-8") if self.paths.last_digest_path.exists() else ""
        except OSError:
            last_digest = ""
        return TUIStateSnapshot(
            self.paths, secrets, profile, profile_err, sources, sources_err,
            tuple(ledger_entries), tuple(deliveries), last_digest, summarize_enabled_sources(sources),
        )

    def ensure_editable_profile(self, snapshot: TUIStateSnapshot) -> CandidateProfile:
        return snapshot.profile if snapshot.profile is not None else legacy_default_profile()

    def ensure_editable_sources(self, snapshot: TUIStateSnapshot) -> SourcesConfig:
        return snapshot.sources if snapshot.sources is not None else default_sources_config()

    def save_profile_config(self, profile: CandidateProfile) -> Path:
        return save_profile(profile, self.paths.profile_path)

    def save_sources_config(self, sources: SourcesConfig) -> Path:
        return save_sources(sources, self.paths.sources_path)

    def run_crawl(self, options: RunOptions) -> RunResult:
        if self.services.run_handler is None:
            raise RuntimeError("Discovery run service is not configured.")
        return self.services.run_handler(self.build_cli_context(), options)

    def run_deliver(self, options: DeliverOptions) -> list[DeliveryResult]:
        if self.services.deliver_handler is None:
            raise RuntimeError("Delivery service is not configured.")
        res: Any = self.services.deliver_handler(self.build_cli_context(), options)
        return [] if res is None else ([res] if isinstance(res, DeliveryResult) else list(res))

    def run_doctor(self, *, check_network: bool = False) -> list[DoctorCheck]:
        return run_builtin_doctor_checks(self.build_cli_context(), check_network=check_network)

    def generate_schedule(self, fmt: ScheduleFormat, cron_expr: str) -> str:
        return build_default_schedule_snippet(self.paths, ScheduleOptions(format=fmt, cron_expression=cron_expr))

    def prepare_cv_disclosure(self, cv_path: Path) -> tuple[str, PrivacyDisclosure]:
        secrets, cv_text = self._load_secrets(), extract_cv_text(cv_path)
        orig = len(cv_text)
        return cv_text, PrivacyDisclosure(
            cv_filename=cv_path.name, char_count=min(orig, MAX_CV_PROMPT_CHARS),
            original_char_count=orig, truncated=orig > MAX_CV_PROMPT_CHARS,
            endpoint=secrets.effective_llm_base_url() or "https://api.openai.com/v1", model=secrets.openai_model,
            data_summary="Extracted CV text (skills, education, experience) sent for one-shot career track & keyword extraction.",
        )

    def run_cv_onboarding(
        self, *, cv_path: Path, countries: tuple[str, ...], seniority: tuple[str, ...], delivery: DeliveryChannelType,
    ) -> tuple[CandidateProfile, SourcesConfig]:
        cli_ctx = self.build_cli_context()
        if self.services.init_handler is not None:
            res = self.services.init_handler(cli_ctx, InitOptions(cv_path=cv_path, non_interactive=True, yes=True, accept_disclosure=True, countries=countries, seniority=seniority, delivery=delivery))
            return res.profile, res.sources
        if not cli_ctx.secrets.has_llm:
            raise RuntimeError("An LLM API key (OPENAI_API_KEY or OPENROUTER_API_KEY) is required for CV onboarding. Set it in Doctor & Settings first.")
        llm = OpenAICompatClient.from_secrets(cli_ctx.secrets)
        try:
            wiz = run_onboarding_wizard(
                cv_path, llm_client=llm, paths=self.paths, non_interactive=True, yes=True, accept_disclosure=True,
                primary_countries=countries, seniority_targets=seniority, delivery_channel=delivery, plain=True, console=cli_ctx.console,
            )
            return wiz.profile, wiz.sources
        finally:
            if callable(close := getattr(llm, "close", None)):
                close()

    def apply_model_selection(self, model_id: str, *, provider_mode: str = "auto", openrouter_api_key: str | None = None) -> Path:
        if not (cleaned := model_id.strip()):
            raise ValueError("Model ID cannot be empty.")
        mode = provider_mode.strip().lower()
        use_or = mode == "openrouter" or (mode == "auto" and "/" in cleaned)
        updates: dict[str, str | None] = {"OPENAI_MODEL": cleaned, "OPENAI_BASE_URL": OPENROUTER_BASE_URL if use_or else ""}
        if openrouter_api_key and openrouter_api_key.strip():
            updates["OPENROUTER_API_KEY"] = openrouter_api_key.strip()
        return self.save_env_values(updates)

    def fetch_openrouter_models(self, *, client: httpx.Client | None = None) -> list[ModelPreset]:
        with _managed_http(client) as http:
            resp = http.get(f"{OPENROUTER_BASE_URL}/models", headers={"User-Agent": "job-crawler/1.0"})
            resp.raise_for_status()
            raw_items = resp.json().get("data", [])
        seen = {p.model_id for p in MODEL_PRESETS}
        live: list[ModelPreset] = []
        for item in raw_items:
            if not isinstance(item, dict) or not (mid := str(item.get("id") or "").strip()) or mid in seen or ":batch" in mid or ":tee" in mid:
                continue
            seen.add(mid)
            ctx = item.get("context_length")
            live.append(ModelPreset(
                mid, str(item.get("name") or mid).strip()[:36], "OpenRouter",
                "China" if mid.startswith(_CHINESE_MODEL_PREFIXES) else "Global",
                f"{int(ctx) // 1000}k ctx" if isinstance(ctx, (int, float)) and ctx >= 1000 else "Live catalog",
            ))
        live.sort(key=lambda m: (0 if m.origin == "China" else 1, m.model_id))
        return list(MODEL_PRESETS) + live

    def _resolve_telegram_token(self, bot_token: str | None) -> str:
        if (cleaned := (bot_token or "").strip()) or (cleaned := self._load_secrets().get_telegram_bot_token() or ""):
            return cleaned
        raise ValueError("Enter your Telegram Bot Token from @BotFather first.")

    def _resolve_telegram_chat_id(self, chat_id: str | None) -> str:
        if (cleaned := (chat_id or "").strip()) or (cleaned := self._load_secrets().telegram_chat_id or ""):
            return cleaned
        raise ValueError("Enter your Telegram Chat ID (or send /start to your bot and click 'Detect Chat ID').")

    def detect_telegram_chat(self, bot_token: str | None = None, *, client: httpx.Client | None = None) -> tuple[str | None, str | None, str]:
        token = self._resolve_telegram_token(bot_token)
        install_httpx_token_redaction()
        with _managed_http(client) as http:
            try:
                me_resp = http.get(f"{DEFAULT_TELEGRAM_API_BASE_URL}/bot{token}/getMe")
                if me_resp.status_code in {401, 403, 404}:
                    raise RuntimeError(f"Telegram rejected the bot token (HTTP {me_resp.status_code}). Double-check the token copied from @BotFather.")
                me_resp.raise_for_status()
                me_data = me_resp.json()
                if not me_data.get("ok"):
                    raise RuntimeError(f"Telegram getMe failed: {_redact_tg(str(me_data.get('description') or 'unknown error'), token)}")
                bot_info = me_data.get("result") or {}
                bot_username = bot_info.get("username") or bot_info.get("first_name")
                upd_resp = http.get(f"{DEFAULT_TELEGRAM_API_BASE_URL}/bot{token}/getUpdates", params={"limit": 20})
                upd_resp.raise_for_status()
                upd_data = upd_resp.json()
                updates = upd_data.get("result") if isinstance(upd_data, dict) else []
            except httpx.HTTPError as exc:
                raise RuntimeError(f"Telegram API request failed: {_redact_tg(str(exc), token)}") from None

        det_id, det_lbl = None, ""
        for item in reversed(updates) if isinstance(updates, list) else ():
            if not isinstance(item, dict):
                continue
            for key in ("message", "edited_message", "channel_post", "my_chat_member"):
                if isinstance(c := item.get(key), dict) and isinstance(chat := c.get("chat"), dict) and (rid := chat.get("id")) is not None:
                    det_id = str(rid)
                    det_lbl = str(chat.get("title") or "").strip() or str(chat.get("username") or "").strip() or str(chat.get("first_name") or "").strip()
                    break
            if det_id is not None:
                break

        bot_tag, uname = (f"@{bot_username}" if bot_username else "Bot"), (str(bot_username) if bot_username else None)
        if det_id is not None:
            return uname, det_id, f"Connected to {bot_tag} — detected Chat ID {det_id}{f' ({det_lbl})' if det_lbl else ''}."
        return uname, None, f"Verified {bot_tag}, but no messages found yet. Open {bot_tag} in Telegram, send /start, then click 'Detect Chat ID' again."

    def save_telegram_settings(self, *, bot_token: str | None = None, chat_id: str | None = None, set_default_channel: bool = False) -> Path:
        updates: dict[str, str | None] = {}
        if bot_token and bot_token.strip():
            updates["TELEGRAM_BOT_TOKEN"] = bot_token.strip()
        if chat_id is not None:
            updates["TELEGRAM_CHAT_ID"] = chat_id.strip()
        env_path = self.save_env_values(updates)
        if set_default_channel and self.paths.profile_path.exists():
            try:
                prof = load_profile(self.paths.profile_path)
                if prof.delivery.default_channel != "telegram":
                    self.save_profile_config(prof.model_copy(update={"delivery": DeliveryConfig(default_channel="telegram")}))
            except ConfigError:
                pass
        return env_path

    def send_telegram_test_message(self, *, bot_token: str | None = None, chat_id: str | None = None, client: httpx.Client | None = None) -> str:
        token, resolved_chat = self._resolve_telegram_token(bot_token), self._resolve_telegram_chat_id(chat_id)
        install_httpx_token_redaction()
        with _managed_http(client) as http:
            try:
                resp = http.post(
                    f"{DEFAULT_TELEGRAM_API_BASE_URL}/bot{token}/sendMessage",
                    json={"chat_id": resolved_chat, "text": "✅ PashasJobAgent Telegram bot connected!\nYou will receive verified job digests in this chat."},
                )
                if resp.status_code != 200:
                    try:
                        detail = str(resp.json().get("description") or "")
                    except Exception:
                        detail = resp.text[:200]
                    raise RuntimeError(f"Telegram sendMessage failed (HTTP {resp.status_code}): {_redact_tg(detail, token)}")
                data = resp.json()
                if not data.get("ok"):
                    raise RuntimeError(f"Telegram sendMessage failed: {_redact_tg(str(data.get('description') or 'unknown error'), token)}")
            except httpx.HTTPError as exc:
                raise RuntimeError(f"Telegram API request failed: {_redact_tg(str(exc), token)}") from None
        return f"Test message sent to Chat ID {resolved_chat}!"

    def save_env_values(self, updates: Mapping[str, str | None]) -> Path:
        """Atomically upsert/remove keys in `~/.config/job-crawler/.env` with 0o600 mode."""
        env_path = self.paths.config_env_path
        env_path.parent.mkdir(parents=True, exist_ok=True)
        existing = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
        clean: dict[str, str] = {}
        for k, raw in updates.items():
            if not _ENV_KEY_RE.fullmatch(k):
                raise ValueError(f"Invalid environment variable name: {k!r}")
            if raw is None:
                continue
            val = raw.strip()
            if "\n" in val or "\r" in val:
                raise ValueError(f"Environment value for {k} cannot contain newlines.")
            clean[k] = val

        updated_keys: set[str] = set()
        out: list[str] = []
        for line in existing:
            s = line.strip()
            matched: str | None = None
            if s and not s.startswith("#") and "=" in s:
                cand = s.split("=", 1)[0].strip()
                cand = cand[7:].strip() if cand.startswith("export ") else cand
                if cand in clean:
                    matched = cand
            if matched is not None:
                updated_keys.add(matched)
                if clean[matched]:
                    out.append(f"{matched}={_quote_env_value(clean[matched])}")
            else:
                out.append(line)
        out.extend(f"{k}={_quote_env_value(v)}" for k, v in clean.items() if k not in updated_keys and v)
        rendered = ("\n".join(out) + "\n") if out else ""
        tmp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=env_path.parent, prefix=".env.", suffix=".tmp", delete=False) as fh:
                tmp = Path(fh.name)
                os.chmod(tmp, 0o600)
                fh.write(rendered)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, env_path)
            os.chmod(env_path, 0o600)
            tmp = None
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        self._session_env_updates.update(clean)
        return env_path


def _quote_env_value(val: str) -> str:
    return ('"' + val.replace("\\", "\\\\").replace('"', '\\"') + '"') if any(c in val for c in (" ", "\t", "#", '"', "'", "$")) else val


def open_url_in_browser(url: str) -> bool:
    cleaned = url.strip()
    if not _SAFE_URL_RE.match(cleaned):
        return False
    try:
        return bool(webbrowser.open(cleaned, new=2))
    except Exception:
        return False


def copy_text_to_system_clipboard(text: str) -> bool:
    if sys.platform != "darwin":
        return False
    try:
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True, timeout=3)
        return True
    except Exception:
        return False
