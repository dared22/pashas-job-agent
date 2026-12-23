"""Backend bridge connecting the PashasJobAgent TUI to existing services & config."""

from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar
from urllib.parse import unquote, urlsplit

import httpx

from job_crawler._common import atomic_write_text
from job_crawler.apply import (
    copy_text_to_system_clipboard,
    open_path_in_os as _apply_open_path,
    open_url_in_browser as _apply_open_url,
)
from job_crawler.cli.app import (
    CLIContext,
    CLIServices,
    DeliverOptions,
    InitOptions,
    RunOptions,
    RunResult,
    ScheduleFormat,
    ScheduleOptions,
    build_default_schedule_snippet,
    get_default_services,
    run_builtin_doctor_checks,
)
from job_crawler.cli.components import DoctorCheck
from job_crawler.cli.services import read_packet_files
from job_crawler.cli.theme import build_console
from job_crawler.config import (
    OPENROUTER_BASE_URL,
    AppPaths,
    ConfigError,
    SecretsConfig,
    default_sources_config,
    legacy_default_profile,
    load_profile,
    load_secrets,
    load_sources,
    resolve_paths,
    save_profile,
    save_sources,
)
from job_crawler.delivery import (
    DEFAULT_TELEGRAM_API_BASE_URL,
    DeliveryStore,
    install_httpx_token_redaction,
    redact_bot_paths,
)
from job_crawler.dossier import load_dossier
from job_crawler.llm import OpenAICompatClient
from job_crawler.models import (
    ApplicationPacketResult,
    ApplicationRecord,
    ApplicationStatus,
    CandidateProfile,
    DeliveryChannelType,
    DeliveryConfig,
    DeliveryRecord,
    DeliveryResult,
    PostingSnapshot,
    SAFE_JOB_ID_RE,
    SelectedJob,
    SourcesConfig,
)
from job_crawler.onboarding import (
    MAX_CV_PROMPT_CHARS,
    PrivacyDisclosure,
    SUPPORTED_CV_EXTENSIONS,
    extract_cv_text,
    run_onboarding_wizard,
)
from job_crawler.pipeline import load_ledger
from job_crawler.pipeline.postings import list_posting_snapshots, load_posting_snapshot
from job_crawler.tailor.critic import build_critic_client
from job_crawler.tailor.pipeline import tailor_application_packet
from job_crawler.tracker.store import ApplicationStore

_ENV_KEY_RE, _SAFE_URL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$"), re.compile(r"^https?://", re.I)
_POSIX_ESC_RE, _OR_KEY_RE = (
    re.compile(r"\\([ \t'\"()&;<>|*?\[\]{}$`!#])"),
    re.compile(r"^sk-or-v1-[A-Za-z0-9_-]{16,}$"),
)
_DOC_EXTS = frozenset({".pdf", ".md", ".txt", ".docx", ".doc", ".rtf"})
_CN_PREFIXES = (
    "deepseek/",
    "qwen/",
    "moonshotai/",
    "z-ai/",
    "minimax/",
    "baidu/",
    "bytedance/",
    "tencent/",
    "stepfun/",
    "01-ai/",
)


_T = TypeVar("_T")


def _safe_load(fn: Callable[[], _T], default: _T) -> _T:
    try:
        return fn()
    except Exception:
        return default


@dataclass(frozen=True)
class PathInspection:
    kind: Literal["cv_file", "directory", "partial", "unsupported_file", "not_found"]
    path: Path
    candidates: tuple[Path, ...] = ()


@dataclass(frozen=True)
class SetupStatus:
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
        return "model" if not self.has_llm else ("cv" if not self.has_profile else "run")


@dataclass(frozen=True)
class ModelPreset:
    model_id: str
    name: str
    provider: str
    origin: str
    notes: str


MODEL_PRESETS: tuple[ModelPreset, ...] = tuple(
    ModelPreset(*row)
    for row in (
        (
            "deepseek/deepseek-v4.1-flash",
            "DeepSeek V4.1 Flash",
            "OpenRouter",
            "China",
            "Latest DeepSeek 4.1 fast & low-cost extraction",
        ),
        (
            "deepseek/deepseek-v4-pro",
            "DeepSeek V4 Pro",
            "OpenRouter",
            "China",
            "DeepSeek V4 flagship reasoning & analysis",
        ),
        (
            "deepseek/deepseek-v3.2",
            "DeepSeek V3.2",
            "OpenRouter",
            "China",
            "Budget-friendly structured JSON extraction",
        ),
        ("qwen/qwen4-max", "Qwen 4 Max", "OpenRouter", "China", "Alibaba Qwen 4 flagship model"),
        (
            "qwen/qwen4-35b-a3b",
            "Qwen 4 35B A3B",
            "OpenRouter",
            "China",
            "Fast Qwen 4 MoE for high-volume extraction",
        ),
        (
            "moonshotai/kimi-k3.1-pro",
            "Kimi K3.1 Pro",
            "OpenRouter",
            "China",
            "Moonshot AI Kimi flagship model",
        ),
        ("moonshotai/kimi-k3", "Kimi K3", "OpenRouter", "China", "Fast Moonshot AI model"),
        ("z-ai/glm-5.4", "GLM-5.4", "OpenRouter", "China", "Zhipu AI flagship model"),
        (
            "z-ai/glm-5.3-flash",
            "GLM-5.3 Flash",
            "OpenRouter",
            "China",
            "Fast Zhipu AI extraction model",
        ),
        ("minimax/minimax-m4", "MiniMax M4", "OpenRouter", "China", "MiniMax flagship model"),
        (
            "openai/gpt-6.2-sol",
            "GPT-6.2 Sol",
            "OpenRouter",
            "US",
            "Top OpenAI model via OpenRouter",
        ),
        (
            "anthropic/claude-sonnet-5.5",
            "Claude Sonnet 5.5",
            "OpenRouter",
            "US",
            "High nuance & CV analysis via OpenRouter",
        ),
        (
            "anthropic/claude-opus-5.5",
            "Claude Opus 5.5",
            "OpenRouter",
            "US",
            "Anthropic flagship via OpenRouter",
        ),
        (
            "google/gemini-3.8-flash",
            "Gemini 3.8 Flash",
            "OpenRouter",
            "US",
            "Ultra-fast & affordable via OpenRouter",
        ),
        (
            "gpt-4.1-mini",
            "GPT-4.1 mini",
            "OpenAI",
            "US",
            "Crisp structured output via OpenAI Direct",
        ),
        ("gpt-4o-mini", "GPT-4o mini", "OpenAI", "US", "Fast OpenAI Direct default"),
    )
)


@dataclass(frozen=True)
class JobEntry:
    title: str
    company: str
    location: str
    country: str
    url: str
    source: str
    lane: str
    seniority: str
    score: int | None
    deadline: str | None
    why: str
    signals: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class ApplyQueueItem:
    job_id: str
    title: str
    company: str
    location: str
    country: str
    url: str
    apply_url: str | None
    ats_platform: str
    match_score: int | None
    ats_score_before: float | None
    ats_score_after: float | None
    critic_score: float | None
    status: str
    has_packet: bool
    snapshot: PostingSnapshot | None = None
    record: ApplicationRecord | None = None


@dataclass(frozen=True)
class PacketView:
    job_id: str
    packet_dir: Path
    exists: bool
    ats_report: dict[str, Any] | None = None
    critic_report: dict[str, Any] | None = None
    cv_diff: str = ""
    qa_answers: tuple[dict[str, Any], ...] = ()
    cover_letter_text: str = ""
    cv_pdf_path: Path | None = None
    cover_letter_pdf_path: Path | None = None
    manifest: dict[str, Any] | None = None


@dataclass(frozen=True)
class AssistedHandoffResult:
    job_id: str
    apply_url: str
    url_opened: bool
    packet_dir: Path | None
    folder_opened: bool
    qa_text: str
    qa_copied: bool
    record: ApplicationRecord | None = None


@dataclass(frozen=True)
class TUIStateSnapshot:
    paths: AppPaths
    secrets: SecretsConfig
    profile: CandidateProfile | None
    profile_error: str | None
    sources: SourcesConfig | None
    sources_error: str | None
    ledger_jobs: tuple[JobEntry, ...]
    deliveries: tuple[DeliveryRecord, ...]
    last_digest: str
    enabled_source_names: tuple[str, ...]
    has_dossier: bool = False
    postings: tuple[PostingSnapshot, ...] = ()
    applications: tuple[ApplicationRecord, ...] = ()


def compute_setup_status(snap: TUIStateSnapshot) -> SetupStatus:
    return SetupStatus(
        snap.secrets.has_llm,
        snap.profile is not None,
        snap.secrets.has_telegram,
        bool(snap.enabled_source_names),
    )


def normalize_dropped_path(raw: str) -> str:
    if not (text := raw.strip()):
        return ""
    if text.lower().startswith("file://"):
        p = urlsplit(text)
        return unquote(p.path) if p.netloc in ("", "localhost") else text
    return (
        text[1:-1].strip()
        if (len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'))
        else _POSIX_ESC_RE.sub(r"\1", text).strip()
    )


def resolve_user_path(raw: str, *, cwd: Path | None = None, home: Path | None = None) -> Path:
    c, h = normalize_dropped_path(raw), (home if home is not None else Path.home())
    if c == "~":
        return h
    if c.startswith("~/"):
        return h / c[2:]
    p = Path(c)
    return (cwd / p) if (not p.is_absolute() and cwd is not None) else p


def _list_cv_dir(directory: Path, *, prefix: str = "", limit: int = 8) -> tuple[Path, ...]:
    cvs, dirs, pl, hidden = [], [], prefix.lower(), prefix.startswith(".")
    try:
        entries = list(directory.iterdir())
    except OSError:
        return ()
    for e in entries:
        if (not hidden and e.name.startswith(".")) or (pl and not e.name.lower().startswith(pl)):
            continue
        with contextlib.suppress(OSError):
            if e.is_dir():
                dirs.append(e)
            elif e.is_file() and e.suffix.lower() in SUPPORTED_CV_EXTENSIONS:
                cvs.append(e)
    return tuple(
        (sorted(cvs, key=lambda p: p.name.lower()) + sorted(dirs, key=lambda p: p.name.lower()))[
            :limit
        ]
    )


def inspect_path_input(
    raw: str, *, cwd: Path | None = None, home: Path | None = None
) -> PathInspection | None:
    if not (s := raw.strip()) or not (c := normalize_dropped_path(s)):
        return None
    has_pfx = s.lower().startswith("file://") or c.startswith(("/", "~/", "./", "../")) or c == "~"
    if not has_pfx and Path(c).suffix.lower() not in _DOC_EXTS:
        return None
    tgt = resolve_user_path(c, cwd=cwd, home=home)
    try:
        if tgt.is_file():
            return PathInspection(
                "cv_file" if tgt.suffix.lower() in SUPPORTED_CV_EXTENSIONS else "unsupported_file",
                tgt,
            )
        if tgt.is_dir():
            return PathInspection("directory", tgt, _list_cv_dir(tgt))
    except OSError:
        return PathInspection("not_found", tgt)
    if has_pfx:
        with contextlib.suppress(OSError):
            if tgt.parent.is_dir() and (
                m := _list_cv_dir(tgt.parent, prefix="" if c.endswith("/") else tgt.name)
            ):
                return PathInspection("partial", tgt, m)
    return PathInspection("not_found", tgt)


def detect_pasted_api_key(raw: str) -> tuple[str, str] | None:
    return ("openrouter", f"{c[:10]}…{c[-4:]}") if _OR_KEY_RE.fullmatch(c := raw.strip()) else None


def split_csv(text: str) -> tuple[str, ...]:
    seen: dict[str, str] = {}
    for p in text.split(","):
        if c := p.strip():
            seen.setdefault(c.lower(), c)
    return tuple(seen.values())


def summarize_enabled_sources(sources: SourcesConfig | None) -> tuple[str, ...]:
    return (
        ()
        if sources is None
        else tuple(
            l
            for f, l in (
                (sources.finn.enabled, "FINN.no"),
                (sources.bindeleddet.enabled, "Bindeleddet"),
                (
                    sources.greenhouse.enabled,
                    f"Greenhouse({sum(b.enabled for b in sources.greenhouse.boards)})",
                ),
                (sources.lever.enabled, f"Lever({sum(b.enabled for b in sources.lever.boards)})"),
                (sources.brave_search.enabled, "Brave"),
                (sources.linkedin_staging.enabled, "LinkedIn"),
            )
            if f
        )
    )


def selected_job_to_entry(j: SelectedJob, *, status: str = "matched") -> JobEntry:
    return JobEntry(
        j.title,
        j.company,
        j.location,
        j.country,
        j.url,
        j.source,
        j.lane,
        j.seniority,
        j.score,
        j.deadline,
        j.why,
        tuple(j.signals),
        status,
    )


@contextlib.contextmanager
def _http(client: httpx.Client | None) -> Iterator[httpx.Client]:
    h = client or httpx.Client(timeout=12.0, follow_redirects=False)
    try:
        yield h
    finally:
        if client is None:
            h.close()


class TUIBackend:
    """Stateful helper facade connecting PashasJobAgentApp to services & config."""

    def __init__(
        self,
        *,
        paths: AppPaths | None = None,
        services: CLIServices | None = None,
        env: Mapping[str, str] | None = None,
        home: Path | None = None,
    ) -> None:
        self.env, self.home = env, home
        self.paths = paths or resolve_paths(env=env, home=home)
        self.services = services if services is not None else get_default_services()
        self._session_env: dict[str, str] = {}

    def _eff_env(self) -> Mapping[str, str]:
        base = dict(os.environ if self.env is None else self.env)
        for k, v in self._session_env.items():
            base[k] = v if v else ""
            if not v:
                base.pop(k, None)
        return base

    def _secrets(self) -> SecretsConfig:
        return load_secrets(paths=self.paths, env=self._eff_env(), home=self.home)

    def build_cli_context(self) -> CLIContext:
        e = self._eff_env()
        return CLIContext(
            self.paths,
            load_secrets(paths=self.paths, env=e, home=self.home),
            True,
            True,
            build_console(plain=True, is_tty=False, env=e),
            build_console(plain=True, is_tty=False, env=e, stderr=True),
            self.services,
            e,
            self.home,
        )

    def load_snapshot(self) -> TUIStateSnapshot:
        def _cfg(p: Path, fn: Any) -> tuple[Any, str | None]:
            if not p.exists():
                return None, None
            try:
                return fn(p), None
            except ConfigError as exc:
                return None, str(exc)

        prof, pe = _cfg(self.paths.profile_path, load_profile)
        srcs, se = _cfg(self.paths.sources_path, load_sources)
        jobs: list[JobEntry] = []
        with contextlib.suppress(Exception):
            rj = load_ledger(self.paths.ledger_path, self.paths.legacy_seen_path).get("jobs", {})
            if isinstance(rj, dict):
                jobs = [
                    JobEntry(
                        str(v.get("title") or k),
                        str(v.get("company") or ""),
                        str(v.get("location") or ""),
                        str(v.get("country") or ""),
                        str(v.get("url") or k),
                        str(v.get("source") or "ledger"),
                        str(v.get("lane") or ""),
                        str(v.get("seniority") or ""),
                        int(v["score"]) if isinstance(v.get("score"), (int, float)) else None,
                        str(v["deadline"]) if v.get("deadline") else None,
                        str(v.get("why") or ""),
                        tuple(str(s) for s in (v.get("signals") or ()) if s),
                        str(v.get("status") or "seen"),
                    )
                    for k, v in rj.items()
                    if isinstance(v, dict)
                ]
        jobs.sort(
            key=lambda e: (e.score if e.score is not None else -1, e.title.lower()), reverse=True
        )
        delivs = _safe_load(
            lambda: tuple(reversed(DeliveryStore(self.paths.deliveries_path).load_all())), ()
        )
        last_dig = _safe_load(
            lambda: (
                self.paths.last_digest_path.read_text(encoding="utf-8")
                if self.paths.last_digest_path.exists()
                else ""
            ),
            "",
        )
        postings = _safe_load(lambda: tuple(list_posting_snapshots(self.paths.postings_dir)), ())
        apps = _safe_load(
            lambda: tuple(ApplicationStore(self.paths.applications_path).list_records()), ()
        )
        return TUIStateSnapshot(
            self.paths,
            self._secrets(),
            prof,
            pe,
            srcs,
            se,
            tuple(jobs),
            delivs,
            last_dig,
            summarize_enabled_sources(srcs),
            self.paths.dossier_path.exists(),
            postings,
            apps,
        )

    def application_summary_counts(self) -> dict[str, int]:
        return _safe_load(
            lambda: ApplicationStore(self.paths.applications_path).summary_counts(), {}
        )

    def list_apply_queue(self, snapshot: TUIStateSnapshot | None = None) -> list[ApplyQueueItem]:
        snap = snapshot or self.load_snapshot()
        p_map, a_map = (
            {p.job_id: p for p in snap.postings},
            {a.job_id: a for a in snap.applications},
        )
        items = []
        for jid in dict.fromkeys([*a_map, *p_map]):
            p, r = p_map.get(jid), a_map.get(jid)
            pd = self.paths.packets_dir / jid
            hp = (
                (pd.is_dir() and any(pd.iterdir()))
                if pd.is_dir()
                else bool(r and (r.packet_dir or r.cv_pdf_path or r.cover_letter_pdf_path))
            )
            items.append(
                ApplyQueueItem(
                    jid,
                    r.title if r else (p.title if p else jid),
                    (r.company if r and r.company else (p.company if p else "")),
                    p.location if p else "",
                    r.country if r else (p.country if p else "EU"),
                    r.url if r else (p.url if p else ""),
                    p.apply_url if p else None,
                    r.ats_platform if r else (p.ats_platform if p else "custom"),
                    r.match_score
                    if (r and r.match_score is not None)
                    else (p.score if p else None),
                    r.ats_score_before if r else None,
                    r.ats_score_after if r else None,
                    r.critic_score if r else None,
                    r.status if r else ("packet_ready" if hp else "cached"),
                    hp,
                    p,
                    r,
                )
            )
        items.sort(
            key=lambda it: (
                it.has_packet,
                it.match_score if it.match_score is not None else -1,
                it.company.lower(),
                it.title.lower(),
            ),
            reverse=True,
        )
        return items

    def load_packet_view(self, job_id: str) -> PacketView:
        c = job_id.strip() if isinstance(job_id, str) else ""
        if not SAFE_JOB_ID_RE.fullmatch(c):
            return PacketView(c, self.paths.packets_dir, False)
        pd = self.paths.packets_dir / c
        if not pd.is_dir():
            with contextlib.suppress(Exception):
                if (
                    (rec := ApplicationStore(self.paths.applications_path).get(c))
                    and rec.packet_dir
                    and (cand := Path(rec.packet_dir)).is_dir()
                ):
                    pd = cand
        if not pd.is_dir():
            return PacketView(c, pd, False)
        pf = read_packet_files(pd)
        has_any = any(
            pf[k] is not None
            for k in (
                "manifest",
                "ats_report",
                "critic_report",
                "cv_pdf_path",
                "cover_letter_pdf_path",
            )
        ) or any(bool(pf[k]) for k in ("cv_diff", "qa_answers", "cover_letter_text"))
        return PacketView(c, pd, has_any, **pf)

    def generate_packet(
        self, job_id: str, *, enable_critic: bool = True
    ) -> ApplicationPacketResult:
        sec = self._secrets()
        if not sec.has_llm:
            raise RuntimeError(
                "An LLM API key (OPENAI_API_KEY or OPENROUTER_API_KEY) is required to generate packets. Configure it in Settings first."
            )
        if not self.paths.dossier_path.exists():
            raise RuntimeError(
                f"Master dossier not found at {self.paths.dossier_path}. Run `job-crawler dossier init` first."
            )
        if (snap := load_posting_snapshot(job_id, self.paths.postings_dir)) is None:
            raise RuntimeError(f"Cached job posting snapshot not found for job_id={job_id!r}.")
        llm, critic = (
            OpenAICompatClient.from_secrets(sec),
            (
                build_critic_client(sec)
                if (enable_critic and sec.has_dedicated_critic and sec.effective_critic_api_key())
                else None
            ),
        )
        try:
            return tailor_application_packet(
                load_dossier(self.paths.dossier_path),
                snap,
                llm,
                output_root=self.paths.packets_dir,
                critic_client=critic,
                tracker_store=ApplicationStore(self.paths.applications_path),
                enable_critic=enable_critic,
            )
        finally:
            for res in (llm, critic):
                if res is not None and callable(cl := getattr(res, "close", None)):
                    cl()

    def _tracked_store(self, job_id: str) -> ApplicationStore:
        st = ApplicationStore(self.paths.applications_path)
        if (
            st.get(job_id) is None
            and (snap := load_posting_snapshot(job_id, self.paths.postings_dir)) is not None
        ):
            st.upsert_from_snapshot(snap)
        return st

    def update_application_status(
        self, job_id: str, status: ApplicationStatus, note: str = ""
    ) -> ApplicationRecord:
        return self._tracked_store(job_id).transition(job_id, status, note=note)

    def add_application_note(self, job_id: str, note: str) -> ApplicationRecord:
        return self._tracked_store(job_id).add_note(job_id, note)

    def assisted_handoff(self, job_id: str) -> AssistedHandoffResult:
        c = job_id.strip() if isinstance(job_id, str) else ""
        snap, ex = (
            load_posting_snapshot(c, self.paths.postings_dir),
            ApplicationStore(self.paths.applications_path).get(c),
        )
        url = ((snap.apply_url or snap.url) if snap else (ex.url if ex else "") or "").strip()
        pkt = self.load_packet_view(c)
        qa = "\n\n".join(
            f"Q: {q}\nA: {str(it.get('answer') or '').strip() or '[Needs user input]'}"
            for it in pkt.qa_answers
            if (q := str(it.get("question") or "").strip())
        )
        upd = (
            self.update_application_status(c, "approved", note="Approved for assisted handoff")
            if (
                (ex or snap)
                and (ex is None or ex.status not in {"submitted", "interviewing", "offer"})
            )
            else ex
        )
        return AssistedHandoffResult(
            c,
            url,
            open_url_in_browser(url) if url else False,
            pkt.packet_dir if pkt.exists else None,
            open_path_in_os(pkt.packet_dir) if pkt.exists else False,
            qa,
            copy_text_to_system_clipboard(qa) if qa else False,
            upd,
        )

    def run_crawl(self, opts: RunOptions) -> RunResult:
        if self.services.run_handler is None:
            raise RuntimeError("Discovery run service is not configured.")
        return self.services.run_handler(self.build_cli_context(), opts)

    def run_deliver(self, opts: DeliverOptions) -> list[DeliveryResult]:
        if self.services.deliver_handler is None:
            raise RuntimeError("Delivery service is not configured.")
        res: Any = self.services.deliver_handler(self.build_cli_context(), opts)
        return [] if res is None else ([res] if isinstance(res, DeliveryResult) else list(res))

    def run_doctor(self, *, check_network: bool = False) -> list[DoctorCheck]:
        return run_builtin_doctor_checks(self.build_cli_context(), check_network=check_network)

    def generate_schedule(self, fmt: ScheduleFormat, cron_expr: str) -> str:
        return build_default_schedule_snippet(
            self.paths, ScheduleOptions(format=fmt, cron_expression=cron_expr)
        )

    def prepare_cv_disclosure(self, cv_path: Path) -> tuple[str, PrivacyDisclosure]:
        sec, txt = self._secrets(), extract_cv_text(cv_path)
        return txt, PrivacyDisclosure(
            cv_path.name,
            min(len(txt), MAX_CV_PROMPT_CHARS),
            len(txt),
            len(txt) > MAX_CV_PROMPT_CHARS,
            sec.effective_llm_base_url() or "https://api.openai.com/v1",
            sec.openai_model,
            "Extracted CV text (skills, education, experience) sent for one-shot career track & keyword extraction.",
        )

    def run_cv_onboarding(
        self,
        *,
        cv_path: Path,
        countries: tuple[str, ...],
        seniority: tuple[str, ...],
        delivery: DeliveryChannelType,
    ) -> tuple[CandidateProfile, SourcesConfig]:
        ctx = self.build_cli_context()
        if self.services.init_handler is not None:
            r = self.services.init_handler(
                ctx, InitOptions(cv_path, True, True, True, countries, seniority, delivery)
            )
            return r.profile, r.sources
        if not ctx.secrets.has_llm:
            raise RuntimeError(
                "An LLM API key (OPENAI_API_KEY or OPENROUTER_API_KEY) is required for CV onboarding. Set it in Doctor & Settings first."
            )
        llm = OpenAICompatClient.from_secrets(ctx.secrets)
        try:
            w = run_onboarding_wizard(
                cv_path,
                llm_client=llm,
                paths=self.paths,
                non_interactive=True,
                yes=True,
                accept_disclosure=True,
                primary_countries=countries,
                seniority_targets=seniority,
                delivery_channel=delivery,
                plain=True,
                console=ctx.console,
            )
            return w.profile, w.sources
        finally:
            if callable(cl := getattr(llm, "close", None)):
                cl()

    def apply_model_selection(
        self, model_id: str, *, provider_mode: str = "auto", openrouter_api_key: str | None = None
    ) -> Path:
        if not (c := model_id.strip()):
            raise ValueError("Model ID cannot be empty.")
        use_or = (m := provider_mode.strip().lower()) == "openrouter" or (m == "auto" and "/" in c)
        upd: dict[str, str | None] = {
            "OPENAI_MODEL": c,
            "OPENAI_BASE_URL": OPENROUTER_BASE_URL if use_or else "",
        }
        if openrouter_api_key and openrouter_api_key.strip():
            upd["OPENROUTER_API_KEY"] = openrouter_api_key.strip()
        return self.save_env_values(upd)

    def fetch_openrouter_models(self, *, client: httpx.Client | None = None) -> list[ModelPreset]:
        with _http(client) as h:
            r = h.get(f"{OPENROUTER_BASE_URL}/models", headers={"User-Agent": "job-crawler/1.0"})
            r.raise_for_status()
            raw = r.json().get("data", [])
        seen, live = {p.model_id for p in MODEL_PRESETS}, []
        for it in raw:
            if (
                not isinstance(it, dict)
                or not (mid := str(it.get("id") or "").strip())
                or mid in seen
                or ":batch" in mid
                or ":tee" in mid
            ):
                continue
            seen.add(mid)
            ctx = it.get("context_length")
            live.append(
                ModelPreset(
                    mid,
                    str(it.get("name") or mid).strip()[:36],
                    "OpenRouter",
                    "China" if mid.startswith(_CN_PREFIXES) else "Global",
                    f"{int(ctx) // 1000}k ctx"
                    if isinstance(ctx, (int, float)) and ctx >= 1000
                    else "Live catalog",
                )
            )
        live.sort(key=lambda m: (0 if m.origin == "China" else 1, m.model_id))
        return list(MODEL_PRESETS) + live

    def _tg_redact(self, msg: str, tok: str) -> str:
        return redact_bot_paths(msg).replace(tok, "[REDACTED]")

    def detect_telegram_chat(
        self, bot_token: str | None = None, *, client: httpx.Client | None = None
    ) -> tuple[str | None, str | None, str]:
        if not (
            tok := (bot_token or "").strip() or (self._secrets().get_telegram_bot_token() or "")
        ):
            raise ValueError("Enter your Telegram Bot Token from @BotFather first.")
        install_httpx_token_redaction()
        with _http(client) as h:
            try:
                me = h.get(f"{DEFAULT_TELEGRAM_API_BASE_URL}/bot{tok}/getMe")
                if me.status_code in {401, 403, 404}:
                    raise RuntimeError(
                        f"Telegram rejected the bot token (HTTP {me.status_code}). Double-check the token copied from @BotFather."
                    )
                me.raise_for_status()
                if not (md := me.json()).get("ok"):
                    raise RuntimeError(
                        f"Telegram getMe failed: {self._tg_redact(str(md.get('description') or 'unknown error'), tok)}"
                    )
                bname = (md.get("result") or {}).get("username") or (md.get("result") or {}).get(
                    "first_name"
                )
                upd = h.get(
                    f"{DEFAULT_TELEGRAM_API_BASE_URL}/bot{tok}/getUpdates", params={"limit": 20}
                )
                upd.raise_for_status()
                updates = upd.json().get("result") if isinstance(upd.json(), dict) else []
            except httpx.HTTPError as exc:
                raise RuntimeError(
                    f"Telegram API request failed: {self._tg_redact(str(exc), tok)}"
                ) from None
        did, dlbl = None, ""
        for it in reversed(updates) if isinstance(updates, list) else ():
            if isinstance(it, dict):
                for k in ("message", "edited_message", "channel_post", "my_chat_member"):
                    if (
                        isinstance(c := it.get(k), dict)
                        and isinstance(ch := c.get("chat"), dict)
                        and (rid := ch.get("id")) is not None
                    ):
                        did = str(rid)
                        dlbl = str(
                            ch.get("title") or ch.get("username") or ch.get("first_name") or ""
                        ).strip()
                        break
            if did is not None:
                break
        tag, un = (f"@{bname}" if bname else "Bot"), (str(bname) if bname else None)
        return (
            (un, did, f"Connected to {tag} — detected Chat ID {did}{f' ({dlbl})' if dlbl else ''}.")
            if did is not None
            else (
                un,
                None,
                f"Verified {tag}, but no messages found yet. Open {tag} in Telegram, send /start, then click 'Detect Chat ID' again.",
            )
        )

    def save_telegram_settings(
        self,
        *,
        bot_token: str | None = None,
        chat_id: str | None = None,
        set_default_channel: bool = False,
    ) -> Path:
        upd: dict[str, str | None] = (
            {}
            | ({"TELEGRAM_BOT_TOKEN": bot_token.strip()} if bot_token and bot_token.strip() else {})
            | ({"TELEGRAM_CHAT_ID": chat_id.strip()} if chat_id is not None else {})
        )
        ep = self.save_env_values(upd)
        if set_default_channel and self.paths.profile_path.exists():
            with contextlib.suppress(ConfigError):
                if (
                    p := load_profile(self.paths.profile_path)
                ).delivery.default_channel != "telegram":
                    save_profile(
                        p.model_copy(
                            update={"delivery": DeliveryConfig(default_channel="telegram")}
                        ),
                        self.paths.profile_path,
                    )
        return ep

    def send_telegram_test_message(
        self,
        *,
        bot_token: str | None = None,
        chat_id: str | None = None,
        client: httpx.Client | None = None,
    ) -> str:
        sec = self._secrets()
        if not (tok := (bot_token or "").strip() or (sec.get_telegram_bot_token() or "")):
            raise ValueError("Enter your Telegram Bot Token from @BotFather first.")
        if not (cid := (chat_id or "").strip() or (sec.telegram_chat_id or "")):
            raise ValueError(
                "Enter your Telegram Chat ID (or send /start to your bot and click 'Detect Chat ID')."
            )
        install_httpx_token_redaction()
        with _http(client) as h:
            try:
                r = h.post(
                    f"{DEFAULT_TELEGRAM_API_BASE_URL}/bot{tok}/sendMessage",
                    json={
                        "chat_id": cid,
                        "text": "✅ PashasJobAgent Telegram bot connected!\nYou will receive verified job digests in this chat.",
                    },
                )
                if r.status_code != 200 or not (d := r.json()).get("ok"):
                    try:
                        det = str(r.json().get("description") or "")
                    except Exception:
                        det = r.text[:200]
                    raise RuntimeError(
                        f"Telegram sendMessage failed (HTTP {r.status_code}): {self._tg_redact(det or 'unknown error', tok)}"
                    )
            except httpx.HTTPError as exc:
                raise RuntimeError(
                    f"Telegram API request failed: {self._tg_redact(str(exc), tok)}"
                ) from None
        return f"Test message sent to Chat ID {cid}!"

    def save_env_values(self, updates: Mapping[str, str | None]) -> Path:
        ep, clean = self.paths.config_env_path, {}
        for k, raw in updates.items():
            if not _ENV_KEY_RE.fullmatch(k):
                raise ValueError(f"Invalid environment variable name: {k!r}")
            if raw is not None:
                if "\n" in (v := raw.strip()) or "\r" in v:
                    raise ValueError(f"Environment value for {k} cannot contain newlines.")
                clean[k] = v

        def _quote(v: str) -> str:
            return (
                ('"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"')
                if any(c in v for c in (" ", "\t", "#", '"', "'", "$"))
                else v
            )

        seen, out = set(), []
        for ln in ep.read_text(encoding="utf-8").splitlines() if ep.exists() else []:
            s, m = ln.strip(), None
            if s and not s.startswith("#") and "=" in s:
                c = s.split("=", 1)[0].strip()
                if (c := c[7:].strip() if c.startswith("export ") else c) in clean:
                    m = c
            if m is not None:
                seen.add(m)
                if clean[m]:
                    out.append(f"{m}={_quote(clean[m])}")
            else:
                out.append(ln)
        out.extend(f"{k}={_quote(v)}" for k, v in clean.items() if k not in seen and v)
        atomic_write_text(ep, ("\n".join(out) + "\n") if out else "")
        os.chmod(ep, 0o600)
        self._session_env.update(clean)
        return ep


def open_url_in_browser(url: str) -> bool:
    return bool(_SAFE_URL_RE.match(c := url.strip()) and _apply_open_url(c))


def open_path_in_os(path: Path | str) -> bool:
    return Path(path).exists() and _apply_open_path(path)
