"""PashasJobAgent Typer CLI with injectable service hooks."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import stat
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, cast
from urllib.parse import parse_qsl, urlsplit
from xml.sax.saxutils import escape as xml_escape

import typer
from pydantic import ValidationError
from rich.console import Console
from typer.core import TyperCommand, TyperGroup
from typer.core import _main as typer_core_main

from job_crawler import __version__
from job_crawler.apply import AssistedApplyResult, run_assisted_apply
from job_crawler.cli.components import (
    BannerMetadata,
    DoctorCheck,
    render_applications_table,
    render_banner,
    render_delivery_result,
    render_doctor_checks,
    render_job_cards,
    render_match_summary,
    render_message_panel,
    render_snippet,
    render_source_health,
    render_summary_panel,
)
from job_crawler.cli.theme import BRAND_NAME, build_console, should_use_plain
from job_crawler.config import (
    AppPaths,
    ConfigError,
    SecretsConfig,
    candidate_env_files,
    load_profile,
    load_secrets,
    load_sources,
    resolve_paths,
)
from job_crawler.delivery.schedule import (
    expand_launchd_intervals,
    parse_cron_expression,
    quote_cron_shell_arg,
)
from job_crawler.dossier import (
    DossierError,
    DossierValidationResult,
    load_dossier,
    validate_dossier,
)
from job_crawler.llm import JevError, LLMError, validate_and_split_base_url, validate_jev_api_url
from job_crawler.models import (
    APPLICATION_STATUSES,
    ApplicationPacketResult,
    ApplicationStatus,
    CandidateProfile,
    DeliveryChannelType,
    DeliveryRecord,
    DeliveryResult,
    DigestArtifact,
    LedgerRecord,
    PostingSnapshot,
    SourcesConfig,
    normalize_country_code,
)
from job_crawler.models.dossier import CandidateDossier
from job_crawler.pipeline.postings import load_posting_snapshot
from job_crawler.tracker.store import ApplicationStore, ApplicationStoreError

ScheduleFormat = Literal["cron", "launchd"]
_URL_USERINFO_RE, _URL_TOKEN_RE = (
    re.compile(r"(https?://)([^/\s@]+)@", re.I),
    re.compile(r"https?://[^\s<>\"{}]+", re.I),
)
_DIGEST_LINK_RE = re.compile(r"^(\s*🔗\s+)(\S+)(\s*)$", re.M)
_LAUNCHD_LABEL, _MAX_LAUNCHD_ENTRIES, _TRAILING_URL = (
    "com.pashasjobagent.job-crawler",
    60,
    ".,!?)']",
)
_KNOWN_SUBS = frozenset(
    {
        "init",
        "run",
        "deliver",
        "doctor",
        "schedule",
        "tui",
        "dossier",
        "tailor",
        "review",
        "apply",
        "track",
    }
)
_ROOT_VAL_OPTS = frozenset({"--config-dir", "--state-dir"})
_SUB_VAL_OPTS: Mapping[str, frozenset[str]] = {
    "init": _ROOT_VAL_OPTS | {"--cv", "--countries", "--seniority", "--delivery"},
    "run": _ROOT_VAL_OPTS | {"--max-extractions", "--max-triage"},
    "schedule": _ROOT_VAL_OPTS | {"--format", "--cron", "--log-file"},
    "dossier": _ROOT_VAL_OPTS | {"--from-cv"},
    "tailor": _ROOT_VAL_OPTS
    | {
        "--top",
        "--max-rounds",
        "--feedback-file",
        "--case-answer-file",
        "--review-model",
        "--letter-model",
        "--target-score",
    },
    "track": _ROOT_VAL_OPTS | {"--status", "--note"},
}
_PLAIN_HELP: ContextVar[bool] = ContextVar("job_crawler_plain_help_mode", default=False)
_JOB_STR_F = ("title", "company", "location", "lane", "seniority")
_JOB_OPT_F = (
    "why",
    "posted_at",
    "deadline",
    "work_authorization",
    "language_requirement",
    "compensation",
    "source",
)


@dataclass(frozen=True)
class InitOptions:
    cv_path: Path | None = None
    non_interactive: bool = False
    yes: bool = False
    accept_disclosure: bool = False
    countries: tuple[str, ...] = ()
    seniority: tuple[str, ...] = ()
    delivery: DeliveryChannelType | None = None


@dataclass(frozen=True)
class InitResult:
    profile: CandidateProfile
    sources: SourcesConfig
    profile_path: Path
    sources_path: Path
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunOptions:
    dry_run: bool = False
    no_deliver: bool = False
    terminal: bool = False
    strict_coverage: bool = False
    max_extractions: int | None = None
    use_jev: bool | None = None
    broad_recall: bool | None = None
    max_triage: int | None = None


@dataclass(frozen=True)
class RunResult:
    artifact: DigestArtifact
    profile: CandidateProfile | None = None
    delivery_result: DeliveryResult | None = None
    dry_run: bool = False
    delivered_via: DeliveryChannelType | None = None
    rendered_terminal: bool = False
    triage_summary: str | None = None
    jev_warning: str | None = None


@dataclass(frozen=True)
class DeliverOptions:
    retry: bool = False
    latest: bool = False


@dataclass(frozen=True)
class ScheduleOptions:
    format: ScheduleFormat = "cron"
    cron_expression: str = "0 8 * * *"
    log_file: Path | None = None


@dataclass(frozen=True)
class DossierInitOptions:
    cv_path: Path
    yes: bool = False
    accept_disclosure: bool = False


@dataclass(frozen=True)
class DossierInitResult:
    dossier: CandidateDossier
    dossier_path: Path
    validation: DossierValidationResult


@dataclass(frozen=True)
class TailorOptions:
    job_id: str | None = None
    top: int | None = None
    no_critic: bool = False
    max_rounds: int = 3
    review_notes: str = ""
    review_models: tuple[str, ...] = ()
    letter_model: str | None = None
    case_response: str = ""
    target_score: float = 8.5


@dataclass(frozen=True)
class TailorItemResult:
    snapshot: PostingSnapshot
    packet: ApplicationPacketResult
    true_gaps: tuple[str, ...] = ()


@dataclass(frozen=True)
class ApplyOptions:
    job_id: str
    assisted: bool = True
    mark_submitted: bool = False
    dry_run: bool = False


InitHandler = Callable[["CLIContext", InitOptions], InitResult]
RunHandler = Callable[["CLIContext", RunOptions], RunResult]
DeliverHandler = Callable[["CLIContext", DeliverOptions], DeliveryResult]
DoctorHandler = Callable[["CLIContext", bool], Sequence[DoctorCheck]]
DoctorNetworkChecker = Callable[
    ["CLIContext", CandidateProfile | None, SourcesConfig | None], Sequence[DoctorCheck]
]
ScheduleHandler = Callable[["CLIContext", ScheduleOptions], str]
TUIHandler = Callable[["CLIContext"], None]
DossierInitHandler = Callable[["CLIContext", DossierInitOptions], DossierInitResult]
TailorHandler = Callable[["CLIContext", TailorOptions], Sequence[TailorItemResult]]
ApplyHandler = Callable[["CLIContext", ApplyOptions], AssistedApplyResult]


@dataclass(frozen=True)
class CLIServices:
    init_handler: InitHandler | None = None
    run_handler: RunHandler | None = None
    deliver_handler: DeliverHandler | None = None
    doctor_handler: DoctorHandler | None = None
    doctor_network_checker: DoctorNetworkChecker | None = None
    schedule_handler: ScheduleHandler | None = None
    tui_handler: TUIHandler | None = None
    dossier_init_handler: DossierInitHandler | None = None
    tailor_handler: TailorHandler | None = None
    apply_handler: ApplyHandler | None = None


@dataclass(frozen=True)
class _GlobalState:
    config_dir: Path | None = None
    state_dir: Path | None = None
    plain: bool = False
    no_color: bool = False


@dataclass(frozen=True)
class CLIContext:
    paths: AppPaths
    secrets: SecretsConfig
    plain: bool
    no_color: bool
    console: Console
    err_console: Console
    services: CLIServices
    env: Mapping[str, str] | None = None
    home: Path | None = None


_DEFAULT_SERVICES = CLIServices()


def configure_services(services: CLIServices) -> None:
    global _DEFAULT_SERVICES
    _DEFAULT_SERVICES = services


def get_default_services() -> CLIServices:
    return _DEFAULT_SERVICES


def _argv_plain_flags(args: Sequence[str]) -> tuple[bool, bool]:
    hp = hnc = skip = False
    st, sub = "root", None
    for tok in args:
        if skip:
            skip = False
        elif st == "after_sep":
            if tok not in _KNOWN_SUBS:
                break
            sub, st = tok, "sub"
        elif tok == "--":
            if st == "sub":
                break
            st = "after_sep"
        elif tok in (
            _ROOT_VAL_OPTS if st == "root" else _SUB_VAL_OPTS.get(sub or "", _ROOT_VAL_OPTS)
        ):
            skip = True
        elif tok == "--plain":
            hp = True
        elif tok == "--no-color":
            hnc = True
        elif st == "root" and not tok.startswith("-") and tok in _KNOWN_SUBS:
            sub, st = tok, "sub"
    return hp, hnc


def _url_key(raw: str) -> tuple[str, str, int, str] | None:
    try:
        p = urlsplit(raw)
        port = p.port
    except ValueError:
        return None
    sc = p.scheme.lower()
    return (
        (
            sc,
            p.hostname.lower(),
            port if port is not None else (443 if sc == "https" else 80),
            p.path.rstrip("/"),
        )
        if sc in {"http", "https"} and p.hostname
        else None
    )


def _redact_secrets(text: str, secrets: SecretsConfig, *, whole_url: bool = False) -> str:
    if not text:
        return text
    sens = [
        v
        for v in (
            secrets.get_openai_api_key(),
            secrets.get_openrouter_api_key(),
            secrets.get_critic_api_key(),
            secrets.get_brave_api_key(),
            secrets.get_telegram_bot_token(),
            secrets.telegram_chat_id,
        )
        if v
    ]
    for raw_url in (secrets.openai_base_url, secrets.critic_base_url):
        if not (c := (raw_url or "").strip()):
            continue
        try:
            p = urlsplit(c)
            _ = p.port
            sens.extend(x for x in (p.username, p.password) if x)
            q = p.query
        except ValueError:
            sens.append(c)
            q = c.split("?", 1)[1].split("#", 1)[0] if "?" in c else ""
        if q:
            sens.extend((q, *(v for _k, v in parse_qsl(q, keep_blank_values=False) if v)))

    raw_jev = (secrets.jev_api_url or "").strip()
    jkey = _url_key(raw_jev) if raw_jev else None
    bad_jev = raw_jev if (raw_jev and jkey is None) else None
    out = text
    if jkey is not None or bad_jev is not None:
        mjev = (lambda s: _url_key(s) == jkey) if jkey is not None else (lambda s: s == bad_jev)
        if whole_url:
            if mjev(out.strip()):
                return "[REDACTED]"
        else:

            def _sub_u(m: re.Match[str], line: str) -> str:
                tok = m.group(0)
                if mjev(tok):
                    return "[REDACTED]"
                if m.start() > 0 and line[m.start() - 1] == "'":
                    q = tok.rfind("'")
                    while q > 0:
                        if all(ch in ".,:;!?)]" for ch in tok[q + 1 :]) and mjev(tok[:q]):
                            return f"[REDACTED]{tok[q:]}"
                        q = tok.rfind("'", 0, q)
                end = len(tok)
                while end > 0 and tok[end - 1] in _TRAILING_URL:
                    end -= 1
                    if mjev(tok[:end]):
                        return f"[REDACTED]{tok[end:]}"
                return tok

            out = "".join(
                _DIGEST_LINK_RE.sub(
                    lambda m: (
                        f"{m.group(1)}[REDACTED]{m.group(3)}" if mjev(m.group(2)) else m.group(0)
                    ),
                    ln,
                    count=1,
                )
                if _DIGEST_LINK_RE.match(ln)
                else _URL_TOKEN_RE.sub(lambda m, line=ln: _sub_u(m, line), ln)
                for ln in out.splitlines(keepends=True)
            )
    for tok in sorted(set(sens), key=len, reverse=True):
        out = out.replace(tok, "[REDACTED]")
    return _URL_USERINFO_RE.sub(r"\1[REDACTED]@", out)


def _sanitize_artifact(art: DigestArtifact, sec: SecretsConfig) -> DigestArtifact:
    r = lambda v, w=False: _redact_secrets(v, sec, whole_url=w)
    jobs = tuple(
        j.model_copy(
            update={
                **{f: r(getattr(j, f)) for f in _JOB_STR_F},
                **{f: r(v) if (v := getattr(j, f)) is not None else None for f in _JOB_OPT_F},
                "url": r(j.url, True),
                "alternate_urls": tuple(r(u, True) for u in j.alternate_urls),
                "signals": tuple(r(s) for s in j.signals),
                "compensation_source_url": r(j.compensation_source_url, True)
                if j.compensation_source_url is not None
                else None,
            }
        )
        for j in art.selected_jobs
    )
    return art.model_copy(
        update={
            "sources": tuple(
                a.model_copy(update={"warning": r(a.warning)}) if a.warning is not None else a
                for a in art.sources
            ),
            "coverage_warnings": tuple(r(w) for w in art.coverage_warnings),
            "selected_urls": tuple(r(u, True) for u in art.selected_urls),
            "selected_jobs": jobs,
            "message": r(art.message),
        }
    )


def _inspect_endpoint(raw_url: str | None) -> tuple[str | None, str | None]:
    if not raw_url:
        return None, None
    c = raw_url.strip()
    if any(ch.isspace() or ord(ch) < 32 for ch in c):
        return None, "Invalid OPENAI_BASE_URL (must not contain whitespace or control characters)."
    try:
        clean_url, _ = validate_and_split_base_url(c.split("?", 1)[0].split("#", 1)[0])
    except LLMError as exc:
        return None, str(exc)
    p = urlsplit(clean_url)
    return f"{p.scheme}://{p.netloc}", None


def _inspect_store(
    name: str,
    path: Path,
    missing: str,
    extract: Callable[[Any], Iterable[tuple[str, object]] | str],
    model_cls: Any,
    kind: str,
    flagged_fn: Callable[[Any], bool],
    ok_fn: Callable[[int], str],
    warn_fn: Callable[[int, int], str],
) -> DoctorCheck:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return DoctorCheck(name, "skip", missing)
    except OSError as exc:
        return DoctorCheck(name, "error", f"Inaccessible at {path}: {exc}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return DoctorCheck(name, "error", f"Inaccessible or invalid JSON at {path}: {exc}")
    if isinstance(items := extract(raw), str):
        return DoctorCheck(name, "error", items)
    total = flagged = 0
    for lbl, val in items:
        if not isinstance(val, dict):
            return DoctorCheck(
                name, "error", f"Malformed {kind} {lbl} in {path}: expected a JSON object."
            )
        try:
            rec = model_cls.model_validate(val)
        except ValidationError as exc:
            return DoctorCheck(
                name,
                "error",
                f"Invalid {kind} {lbl} in {path}: {exc.errors()[0]['msg'] if exc.errors() else exc}",
            )
        total += 1
        flagged += int(flagged_fn(rec))
    return (
        DoctorCheck(name, "warn", warn_fn(total, flagged))
        if flagged
        else DoctorCheck(name, "ok", ok_fn(total))
    )


def run_builtin_doctor_checks(
    cli_ctx: CLIContext, *, check_network: bool = False
) -> list[DoctorCheck]:
    checks, paths, sec = [], cli_ctx.paths, cli_ctx.secrets
    add = lambda n, s, d: checks.append(DoctorCheck(n, s, d))

    def _cfg(lbl: str, path: Path, loader: Any, ok_fn: Callable[[Any], str]) -> Any:
        try:
            obj = loader(path)
            add(lbl, "ok", ok_fn(obj))
            return obj
        except ConfigError as exc:
            miss = isinstance(exc.__cause__, FileNotFoundError)
            if miss:
                try:
                    os.lstat(path)
                    miss = False
                except FileNotFoundError:
                    pass
                except OSError:
                    miss = False
            add(
                lbl,
                "error",
                f"Missing at {path} — run 'job-crawler init'."
                if miss
                else _redact_secrets(str(exc), sec),
            )
            return None

    profile = _cfg(
        "profile.yaml",
        paths.profile_path,
        load_profile,
        lambda p: (
            f"{len(p.tracks)} track(s), countries=[{', '.join(p.all_target_countries()) or 'none'}], default delivery={p.delivery.default_channel}"
        ),
    )
    sources = _cfg(
        "sources.yaml",
        paths.sources_path,
        load_sources,
        lambda s: (
            "Valid ("
            + (
                ", ".join(
                    l
                    for f, l in (
                        (s.bindeleddet.enabled, "bindeleddet"),
                        (s.finn.enabled, "finn"),
                        (s.greenhouse.enabled, f"greenhouse({len(s.greenhouse.boards)})"),
                        (s.lever.enabled, f"lever({len(s.lever.boards)})"),
                        (s.brave_search.enabled, "brave_search"),
                        (s.linkedin_staging.enabled, "linkedin_staging"),
                    )
                    if f
                )
                or "none enabled"
            )
            + ")."
        ),
    )

    ex_env, bad_env = [], []
    for ep in candidate_env_files(paths=paths, env=cli_ctx.env, home=cli_ctx.home):
        try:
            if stat.S_ISREG(os.stat(ep).st_mode):
                ex_env.append(str(ep))
        except FileNotFoundError:
            continue
        except OSError:
            bad_env.append(str(ep))
    add(
        ".env files",
        *("warn", f"Could not inspect {', '.join(bad_env)} (permission error).")
        if bad_env
        else (
            ("ok", f"Loaded from {', '.join(ex_env)}.")
            if ex_env
            else ("skip", "No .env file found (using process environment variables only).")
        ),
    )

    ep_d, ep_e = _inspect_endpoint(sec.openai_base_url)
    eff_d, _ = _inspect_endpoint(sec.effective_llm_base_url())
    if sec.has_llm:
        kn, disp = (
            (
                "OPENROUTER_API_KEY"
                if sec.uses_openrouter and sec.has_openrouter
                else "OPENAI_API_KEY"
            ),
            (ep_d or eff_d),
        )
        add(
            kn,
            "ok",
            f"Configured (model={sec.openai_model}{f', endpoint={disp}' if disp else ''}).",
        )
    else:
        kn = "OPENROUTER_API_KEY" if sec.uses_openrouter else "OPENAI_API_KEY"
        add(kn, "error", f"Missing — set {kn} (or OPENAI_API_KEY) in .env or environment.")
    if ep_e:
        add("OPENAI_BASE_URL", "error", ep_e)

    jev_err = None
    if sec.jev_api_url:
        try:
            validate_jev_api_url(sec.jev_api_url)
        except JevError as exc:
            jev_err = str(exc)
            add("JEV_API_URL", "error", jev_err)

    je, jcap, jm = (
        (profile is not None and profile.jev.enabled),
        (profile.jev.max_triage_leads if profile else 300),
        sec.effective_jev_model(profile.jev.model if profile else None),
    )
    if jev_err:
        add(
            "Jev triage (OpenRouter)",
            "error",
            "Unavailable — fix invalid JEV_API_URL configuration before enabling Jev.",
        )
    elif sec.has_jev:
        add(
            "Jev triage (OpenRouter)",
            *(
                "warn",
                f"Configured (model={jm}), but disabled by profile.jev.max_triage_leads=0 (pass --max-triage N or raise max_triage_leads).",
            )
            if jcap == 0
            else (
                "ok",
                f"Configured (model={jm}, {'enabled in profile, cap=' + str(jcap) if je else 'ready via --jev or profile.jev.enabled'}).",
            ),
        )
    elif je and jcap > 0:
        add(
            "Jev triage (OpenRouter)",
            "warn",
            "profile.jev.enabled is true, but OPENROUTER_API_KEY is not set (triage will be skipped).",
        )
    else:
        add(
            "Jev triage (OpenRouter)",
            "skip",
            "Not configured (optional; set OPENROUTER_API_KEY to enable Jev triage).",
        )

    add(
        "BRAVE_API_KEY",
        *("ok", "Configured (web search discovery enabled).")
        if sec.has_brave
        else ("skip", "Not set (optional; Brave web search will be skipped)."),
    )

    req_tg, htok, hchat = (
        (profile is not None and profile.delivery.default_channel == "telegram"),
        (sec.telegram_bot_token is not None),
        bool(sec.telegram_chat_id),
    )
    if sec.has_telegram:
        add("Telegram credentials", "ok", "TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are configured.")
    elif htok != hchat:
        add(
            "Telegram credentials",
            "error" if req_tg else "warn",
            f"Incomplete — {'TELEGRAM_CHAT_ID' if htok else 'TELEGRAM_BOT_TOKEN'} is missing.",
        )
    elif req_tg:
        add(
            "Telegram credentials",
            "error",
            "Missing — set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID for Telegram delivery.",
        )
    else:
        add(
            "Telegram credentials",
            "skip",
            "Not set (not required when default delivery is terminal).",
        )

    checks.extend(
        (
            _inspect_store(
                "Ledger (jobs.json)",
                paths.ledger_path,
                f"Not created yet ({paths.ledger_path}); will be initialized on first run.",
                lambda r: (
                    ((f"for {k!r}", v) for k, v in r["jobs"].items())
                    if isinstance(r, dict) and isinstance(r.get("jobs"), dict)
                    else f"Expected v2 ledger with a 'jobs' mapping in {paths.ledger_path}."
                ),
                LedgerRecord,
                "ledger entry",
                lambda r: r.status == "pending_delivery",
                lambda n: f"{n} records loaded from {paths.ledger_path}.",
                lambda n, p: (
                    f"{n} records ({p} pending_delivery); run 'job-crawler deliver --retry'."
                ),
            ),
            _inspect_store(
                "Delivery store (deliveries.json)",
                paths.deliveries_path,
                f"Not created yet ({paths.deliveries_path}).",
                lambda r: (
                    (
                        (f"at index {i}", x)
                        for i, x in enumerate(
                            r
                            if isinstance(r, list)
                            else (list(c.values()) if isinstance(c, dict) else c)
                        )
                    )
                    if isinstance(r, list)
                    or (
                        isinstance(r, dict)
                        and isinstance(
                            c := (
                                r.get("deliveries")
                                if r.get("deliveries") is not None
                                else r.get("records")
                            ),
                            (list, dict),
                        )
                    )
                    else f"Unexpected delivery store structure at {paths.deliveries_path}."
                ),
                DeliveryRecord,
                "delivery record",
                lambda r: r.status in {"pending", "partially_sent", "failed"},
                lambda n: f"{n} deliveries tracked at {paths.deliveries_path}.",
                lambda n, p: (
                    f"{n} deliveries ({p} pending/partial/failed); run 'job-crawler deliver --retry'."
                ),
            ),
        )
    )
    if check_network:
        if cli_ctx.services.doctor_network_checker is not None:
            try:
                checks.extend(
                    DoctorCheck(i.name, i.status, _redact_secrets(i.detail, sec))
                    for i in cli_ctx.services.doctor_network_checker(cli_ctx, profile, sources)
                )
            except Exception as exc:
                add(
                    "Network connectivity",
                    "error",
                    f"Network check failed ({type(exc).__name__}): {_redact_secrets(str(exc), sec)}",
                )
        else:
            add(
                "Network connectivity",
                "skip",
                "Live network check hook is not configured in this build.",
            )
    return checks


def _abs(p: Path | str) -> str:
    return os.path.abspath(os.path.expanduser(str(p)))


def _resolve_cmd(binary_path: str | None = None) -> list[str]:
    if binary_path is not None:
        exp = os.path.expanduser(binary_path)
        return (
            [os.path.abspath(exp)]
            if (os.sep in exp or (os.altsep and os.altsep in exp) or os.path.isfile(exp))
            else [os.path.abspath(shutil.which(binary_path) or exp)]
        )
    if (
        sys.argv
        and sys.argv[0]
        and Path(a0 := os.path.expanduser(sys.argv[0])).name == "job-crawler"
        and os.path.isfile(a0)
    ):
        return [os.path.abspath(a0)]
    if (vb := Path(sys.executable).parent / "job-crawler").is_file():
        return [os.path.abspath(str(vb))]
    if found := shutil.which("job-crawler"):
        return [os.path.abspath(found)]
    return [os.path.abspath(sys.executable), "-m", "job_crawler.cli.app"]


def build_default_schedule_snippet(
    paths: AppPaths,
    options: ScheduleOptions,
    *,
    binary_path: str | None = None,
    working_dir: Path | str | None = None,
) -> str:
    fields, _ = parse_cron_expression(options.cron_expression, validate_step_bounds=True)
    cmd_argv, abs_cfg, abs_state = (
        _resolve_cmd(binary_path),
        _abs(paths.config_dir),
        _abs(paths.state_dir),
    )
    abs_log = _abs(
        options.log_file if options.log_file is not None else (paths.state_dir / "job-crawler.log")
    )
    abs_log_dir, abs_cwd = (
        (os.path.dirname(abs_log) or "/"),
        _abs(working_dir if working_dir is not None else Path.cwd()),
    )
    for v in (*cmd_argv, abs_cfg, abs_state, abs_log, abs_log_dir, abs_cwd):
        if "\x00" in v or (options.format == "cron" and ("\n" in v or "\r" in v)):
            raise ValueError(
                "schedule paths cannot contain NUL bytes, newlines, or carriage returns"
            )
    full_args = [*cmd_argv, "--plain", "--config-dir", abs_cfg, "--state-dir", abs_state, "run"]
    if options.format == "cron":
        q = quote_cron_shell_arg
        return f"# PashasJobAgent scheduled run (paste into `crontab -e`; not installed automatically)\n{' '.join(fields)} cd {q(abs_cwd)} && mkdir -p {q(abs_log_dir)} && {' '.join(q(a) for a in full_args)} >> {q(abs_log)} 2>&1"
    entries = expand_launchd_intervals(
        options.cron_expression,
        max_intervals=_MAX_LAUNCHD_ENTRIES,
        reject_stepped_wildcard_day_intersection=True,
        intersect_single_day_weekday=True,
        validate_step_bounds=True,
    )
    ren = lambda e, ind: (
        [f"{ind}<dict/>"]
        if not e
        else [
            f"{ind}<dict>",
            *(
                ln
                for k, v in e.items()
                for ln in (f"{ind}  <key>{k}</key>", f"{ind}  <integer>{v}</integer>")
            ),
            f"{ind}</dict>",
        ]
    )
    cal = "\n".join(
        [
            "  <key>StartCalendarInterval</key>",
            *(
                ren(entries[0], "  ")
                if len(entries) == 1
                else ["  <array>", *(ln for e in entries for ln in ren(e, "    ")), "  </array>"]
            ),
        ]
    )
    args_xml, esc_log, esc_cwd = (
        "\n".join(f"    <string>{xml_escape(a)}</string>" for a in full_args),
        xml_escape(abs_log),
        xml_escape(abs_cwd),
    )
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n<plist version="1.0">\n<!-- Before loading with launchctl, create the parent directory of StandardOutPath / StandardErrorPath if it does not exist. -->\n<dict>\n  <key>Label</key>\n  <string>{_LAUNCHD_LABEL}</string>\n  <key>WorkingDirectory</key>\n  <string>{esc_cwd}</string>\n  <key>ProgramArguments</key>\n  <array>\n{args_xml}\n  </array>\n{cal}\n  <key>StandardOutPath</key>\n  <string>{esc_log}</string>\n  <key>StandardErrorPath</key>\n  <string>{esc_log}</string>\n</dict>\n</plist>'


def _plain_typer_classes(
    *, env: Mapping[str, str] | None, is_tty: bool | None
) -> tuple[type[TyperGroup], type[TyperCommand]]:
    class _Cmd(TyperCommand):
        def format_help(self, ctx: Any, formatter: Any) -> None:
            (super(TyperCommand, self) if _PLAIN_HELP.get() else super()).format_help(
                ctx, formatter
            )

    class _Grp(TyperGroup):
        def format_help(self, ctx: Any, formatter: Any) -> None:
            (super(TyperGroup, self) if _PLAIN_HELP.get() else super()).format_help(ctx, formatter)

        def main(
            self,
            args: Sequence[str] | None = None,
            prog_name: str | None = None,
            complete_var: str | None = None,
            standalone_mode: bool = True,
            windows_expand_args: bool = True,
            **extra: Any,
        ) -> Any:
            hp, hnc = _argv_plain_flags(list(sys.argv[1:]) if args is None else list(args))
            up = should_use_plain(plain_flag=hp, no_color_flag=hnc, is_tty=is_tty, env=env)
            if up:
                extra["color"] = False
            tok = _PLAIN_HELP.set(up)
            try:
                return typer_core_main(
                    self,
                    args=args,
                    prog_name=prog_name,
                    complete_var=complete_var,
                    standalone_mode=standalone_mode,
                    windows_expand_args=windows_expand_args,
                    rich_markup_mode=None if up else self.rich_markup_mode,
                    **extra,
                )
            finally:
                _PLAIN_HELP.reset(tok)

    return _Grp, _Cmd


_OptCfg = Annotated[
    Path | None,
    typer.Option(
        "--config-dir",
        readable=False,
        rich_help_panel="Global Options",
        help="Override config directory.",
    ),
]
_OptState = Annotated[
    Path | None,
    typer.Option(
        "--state-dir",
        readable=False,
        rich_help_panel="Global Options",
        help="Override state directory.",
    ),
]
_OptPlain = Annotated[
    bool,
    typer.Option(
        "--plain", rich_help_panel="Global Options", help="Disable banners and ANSI styling."
    ),
]
_OptNoColor = Annotated[
    bool,
    typer.Option("--no-color", rich_help_panel="Global Options", help="Disable ANSI color output."),
]


def create_app(
    services: CLIServices | None = None,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    is_tty: bool | None = None,
) -> typer.Typer:
    group_cls, cmd_cls = _plain_typer_classes(env=env, is_tty=is_tty)
    cli = typer.Typer(
        name="job-crawler",
        help=f"{BRAND_NAME} — standalone early-career job discovery and verified digest CLI.",
        no_args_is_help=False,
        pretty_exceptions_enable=False,
        cls=group_cls,
    )

    def _ctx(
        tctx: typer.Context,
        cfg: Path | None = None,
        st: Path | None = None,
        plain: bool = False,
        nc: bool = False,
        *,
        banner: bool = True,
    ) -> CLIContext:
        gs = tctx.obj if isinstance(tctx.obj, _GlobalState) else _GlobalState()
        ep, enc = bool(plain or gs.plain), bool(nc or gs.no_color)
        paths = resolve_paths(
            config_dir=cfg if cfg is not None else gs.config_dir,
            state_dir=st if st is not None else gs.state_dir,
            env=env,
            home=home,
        )
        c = CLIContext(
            paths,
            load_secrets(paths=paths, env=env, home=home),
            should_use_plain(ep, enc, is_tty, env),
            enc,
            build_console(ep, enc, is_tty=is_tty, env=env),
            build_console(ep, enc, is_tty=is_tty, env=env, stderr=True),
            services if services is not None else _DEFAULT_SERVICES,
            env,
            home,
        )
        if banner:
            prof = None
            try:
                prof = load_profile(paths.profile_path) if paths.profile_path.is_file() else None
            except (ConfigError, OSError):
                pass
            render_banner(
                c.console,
                BannerMetadata(
                    __version__,
                    paths.config_dir,
                    c.secrets.openai_model,
                    prof.delivery.default_channel if prof else "terminal",
                ),
                plain=c.plain,
            )
        return c

    def _fail(
        c: CLIContext, title: str, body: str, code: int = 2, exc: Exception | None = None
    ) -> Any:
        render_message_panel(c.err_console, title, body, level="error", plain=c.plain)
        raise typer.Exit(code=code) from exc

    def _call(
        c: CLIContext, fn: Callable[..., Any] | None, name: str, title: str, *args: Any
    ) -> Any:
        if fn is None:
            _fail(
                c, "Service Not Wired", f"The {name} service is not wired into this CLI instance."
            )
        try:
            return fn(c, *args)
        except Exception as exc:
            _fail(c, title, _redact_secrets(str(exc), c.secrets), 1, exc)

    def _safe(c: CLIContext, title: str, fn: Callable[[], Any], code: int = 1) -> Any:
        try:
            return fn()
        except Exception as exc:
            _fail(c, title, _redact_secrets(str(exc), c.secrets), code, exc)

    def _launch_tui(c: CLIContext) -> None:
        if c.services.tui_handler is not None:
            c.services.tui_handler(c)
        else:
            from job_crawler.tui.app import launch_tui

            launch_tui(paths=c.paths, services=c.services, env=c.env, home=c.home)

    def _san_del(res: DeliveryResult, sec: SecretsConfig) -> DeliveryResult:
        return (
            res
            if res.error is None
            else res.model_copy(update={"error": _redact_secrets(res.error, sec)})
        )

    def _val_status(c: CLIContext, raw: str) -> ApplicationStatus:
        if (s := raw.strip().lower()) not in APPLICATION_STATUSES:
            _fail(
                c,
                "Invalid Status",
                f"Unsupported status {raw!r}. Choose one of: {', '.join(APPLICATION_STATUSES)}.",
            )
        return cast(ApplicationStatus, s)

    def _version_cb(val: bool) -> None:
        if val:
            typer.echo(f"{BRAND_NAME} {__version__}")
            raise typer.Exit()

    @cli.callback(invoke_without_command=True)
    def _root(
        ctx: typer.Context,
        config_dir: Path | None = typer.Option(None, "--config-dir", readable=False),
        state_dir: Path | None = typer.Option(None, "--state-dir", readable=False),
        plain: bool = typer.Option(False, "--plain"),
        no_color: bool = typer.Option(False, "--no-color"),
        version: bool = typer.Option(False, "--version", callback=_version_cb, is_eager=True),
    ) -> None:
        _ = version
        ctx.obj = _GlobalState(config_dir, state_dir, plain, no_color)
        if ctx.invoked_subcommand is None:
            c = _ctx(ctx, banner=False)
            if c.plain:
                typer.echo(ctx.get_help())
                raise typer.Exit(code=0)
            _launch_tui(c)

    @cli.command("tui", cls=cmd_cls)
    def tui_cmd(
        ctx: typer.Context,
        config_dir: Path | None = typer.Option(None, "--config-dir", readable=False),
        state_dir: Path | None = typer.Option(None, "--state-dir", readable=False),
    ) -> None:
        _launch_tui(_ctx(ctx, config_dir, state_dir, banner=False))

    @cli.command("init", cls=cmd_cls)
    def init_cmd(
        ctx: typer.Context,
        cv: Path | None = typer.Option(None, "--cv"),
        non_interactive: bool = typer.Option(False, "--non-interactive"),
        yes: bool = typer.Option(False, "--yes", "-y"),
        accept_disclosure: bool = typer.Option(False, "--accept-disclosure"),
        countries: list[str] | None = typer.Option(None, "--countries"),
        seniority: list[str] | None = typer.Option(None, "--seniority"),
        delivery: str | None = typer.Option(None, "--delivery"),
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        if non_interactive and not accept_disclosure:
            _fail(
                c,
                "Privacy Disclosure Required",
                "Pass --accept-disclosure with --non-interactive to confirm sending CV text to the configured LLM.",
            )
        if cv is not None and not cv.is_file():
            _fail(c, "Invalid CV Path", f"CV file not found: {cv}")
        csv = lambda vs: tuple(
            dict.fromkeys(p.strip() for e in (vs or ()) for p in e.split(",") if p.strip())
        )
        parsed_c = _safe(
            c,
            "Invalid Country Code",
            lambda: tuple(
                dict.fromkeys(normalize_country_code(t, strict=True) for t in csv(countries))
            ),
            code=2,
        )
        parsed_d = None
        if delivery is not None:
            if (low := delivery.strip().lower()) not in {"terminal", "telegram"}:
                _fail(
                    c,
                    "Invalid Delivery Channel",
                    f"Unsupported delivery channel {delivery!r}. Choose 'terminal' or 'telegram'.",
                )
            parsed_d = cast(DeliveryChannelType, low)
        res: InitResult = _call(
            c,
            c.services.init_handler,
            "onboarding",
            "Onboarding Failed",
            InitOptions(
                cv,
                non_interactive,
                yes,
                accept_disclosure,
                parsed_c,
                tuple(dict.fromkeys(t.lower() for t in csv(seniority))),
                parsed_d,
            ),
        )
        render_summary_panel(
            c.console,
            "Onboarding Complete",
            [
                ("Profile", str(res.profile_path)),
                ("Sources", str(res.sources_path)),
                ("Tracks", ", ".join(f"{t.icon} {t.name}" for t in res.profile.tracks)),
                ("Countries", ", ".join(res.profile.all_target_countries()) or "none"),
                ("Delivery", res.profile.delivery.default_channel),
            ],
            plain=c.plain,
        )
        for note in res.notes:
            render_message_panel(c.console, "Note", _redact_secrets(note, c.secrets), plain=c.plain)

    @cli.command("run", cls=cmd_cls)
    def run_cmd(
        ctx: typer.Context,
        dry_run: bool = typer.Option(False, "--dry-run"),
        no_deliver: bool = typer.Option(False, "--no-deliver"),
        terminal: bool = typer.Option(False, "--terminal"),
        strict_coverage: bool = typer.Option(False, "--strict-coverage"),
        max_extractions: int | None = typer.Option(None, "--max-extractions", min=0),
        jev: bool | None = typer.Option(None, "--jev/--no-jev"),
        broad_recall: bool | None = typer.Option(None, "--broad-recall/--no-broad-recall"),
        max_triage: int | None = typer.Option(None, "--max-triage", min=1, max=2000),
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        res: RunResult = _call(
            c,
            c.services.run_handler,
            "discovery and pipeline",
            "Run Failed",
            RunOptions(
                dry_run,
                no_deliver,
                terminal,
                strict_coverage,
                max_extractions,
                jev,
                broad_recall,
                max_triage,
            ),
        )
        art = _sanitize_artifact(res.artifact, c.secrets)
        if res.dry_run or dry_run:
            render_message_panel(
                c.console,
                "Dry Run",
                "No ledger updates or external deliveries were persisted.",
                plain=c.plain,
            )
        if res.triage_summary:
            render_message_panel(
                c.console,
                "Jev Triage Funnel",
                _redact_secrets(res.triage_summary, c.secrets),
                plain=c.plain,
            )
        if res.jev_warning:
            render_message_panel(
                c.err_console,
                "Jev Triage Warning",
                _redact_secrets(res.jev_warning, c.secrets),
                level="warning",
                plain=c.plain,
            )
        if art.sources:
            render_source_health(c.console, art.sources, plain=c.plain)
        render_match_summary(c.console, art, profile=res.profile, plain=c.plain)
        if (terminal or res.delivered_via == "terminal") and not res.rendered_terminal:
            render_job_cards(
                c.console,
                art.selected_jobs,
                profile=res.profile,
                plain=c.plain,
                plain_digest_text=art.message or None,
            )
        if res.delivery_result is not None:
            sd = _san_del(res.delivery_result, c.secrets)
            render_delivery_result(c.console, sd, plain=c.plain)
            if not sd.delivered:
                raise typer.Exit(code=1)

    @cli.command("deliver", cls=cmd_cls)
    def deliver_cmd(
        ctx: typer.Context,
        retry: bool = typer.Option(False, "--retry"),
        latest: bool = typer.Option(False, "--latest"),
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        if retry and latest:
            _fail(c, "Invalid Options", "Choose either --retry or --latest, not both.")
        sd = _san_del(
            _call(
                c,
                c.services.deliver_handler,
                "delivery",
                "Delivery Failed",
                DeliverOptions(retry or not latest, latest),
            ),
            c.secrets,
        )
        render_delivery_result(c.console, sd, plain=c.plain)
        if not sd.delivered:
            raise typer.Exit(code=1)

    @cli.command("doctor", cls=cmd_cls)
    def doctor_cmd(
        ctx: typer.Context,
        check_network: bool = typer.Option(False, "--check-network"),
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        if c.services.doctor_handler is not None:
            try:
                checks = [
                    DoctorCheck(i.name, i.status, _redact_secrets(i.detail, c.secrets))
                    for i in c.services.doctor_handler(c, check_network)
                ]
            except Exception as exc:
                checks = [DoctorCheck("Diagnostics", "error", _redact_secrets(str(exc), c.secrets))]
        else:
            checks = run_builtin_doctor_checks(c, check_network=check_network)
        render_doctor_checks(c.console, checks, plain=c.plain)
        if any(chk.status == "error" for chk in checks):
            raise typer.Exit(code=1)

    @cli.command("schedule", cls=cmd_cls)
    def schedule_cmd(
        ctx: typer.Context,
        schedule_format: str = typer.Option("cron", "--format"),
        cron: str = typer.Option("0 8 * * *", "--cron"),
        log_file: Path | None = typer.Option(None, "--log-file", readable=False),
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color, banner=False)
        if (fmt := schedule_format.strip().lower()) not in {"cron", "launchd"}:
            _fail(
                c,
                "Invalid Format",
                f"Unsupported schedule format {schedule_format!r}. Choose 'cron' or 'launchd'.",
            )
        render_banner(
            c.console,
            BannerMetadata(__version__, c.paths.config_dir, c.secrets.openai_model),
            plain=c.plain,
        )
        opts = ScheduleOptions(cast(ScheduleFormat, fmt), cron, log_file)
        snippet = _safe(
            c,
            "Invalid Schedule",
            lambda: (
                c.services.schedule_handler(c, opts)
                if c.services.schedule_handler
                else build_default_schedule_snippet(c.paths, opts)
            ),
            code=2,
        )
        log_dir = (
            os.path.dirname(
                _abs(log_file if log_file is not None else (c.paths.state_dir / "job-crawler.log"))
            )
            or "/"
        )
        note = (
            "Copy into `crontab -e` (system crontab is never modified automatically)."
            if fmt == "cron"
            else f"Run `mkdir -p {shlex.quote(log_dir)}`, save to ~/Library/LaunchAgents/{_LAUNCHD_LABEL}.plist, and load with `launchctl load`."
        )
        render_snippet(c.console, f"Schedule Snippet ({fmt})", snippet, note=note, plain=c.plain)

    dossier_app = typer.Typer(
        name="dossier",
        help="Manage the Master Candidate Dossier (dossier.yaml).",
        no_args_is_help=True,
        pretty_exceptions_enable=False,
        cls=group_cls,
    )

    @dossier_app.command("init", cls=cmd_cls)
    def dossier_init_cmd(
        ctx: typer.Context,
        from_cv: Path = typer.Option(..., "--from-cv"),
        yes: bool = typer.Option(False, "--yes", "-y"),
        accept_disclosure: bool = typer.Option(False, "--accept-disclosure"),
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        if not from_cv.is_file():
            _fail(c, "Invalid CV Path", f"CV file not found: {from_cv}")
        res: DossierInitResult = _call(
            c,
            c.services.dossier_init_handler,
            "dossier init",
            "Dossier Init Failed",
            DossierInitOptions(from_cv, yes, accept_disclosure),
        )
        d = res.dossier
        render_summary_panel(
            c.console,
            "Dossier Initialized",
            [
                ("Dossier", str(res.dossier_path)),
                ("Name", d.identity.name or "(unset)"),
                ("Email", d.identity.email or "(unset)"),
                ("Experiences", str(len(d.experiences))),
                ("Education", str(len(d.education))),
                ("Projects", str(len(d.projects))),
                ("Publications", str(len(d.publications))),
                ("Skills", str(len(d.all_skills()))),
                ("Voice samples", str(len(d.style.voice_samples))),
                (
                    "Validation",
                    "VALID"
                    if res.validation.valid
                    else f"INVALID ({len(res.validation.errors)} error(s))",
                ),
            ],
            plain=c.plain,
        )
        for w in res.validation.warnings:
            render_message_panel(c.console, "Validation Warning", w, level="warning", plain=c.plain)
        for e in res.validation.errors:
            render_message_panel(c.err_console, "Validation Error", e, level="error", plain=c.plain)
        if not res.validation.valid:
            raise typer.Exit(code=1)

    @dossier_app.command("validate", cls=cmd_cls)
    def dossier_validate_cmd(
        ctx: typer.Context,
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        res = _safe(
            c, "Dossier Load Failed", lambda: validate_dossier(load_dossier(c.paths.dossier_path))
        )
        render_summary_panel(
            c.console,
            "Dossier Validation",
            [
                ("Path", str(c.paths.dossier_path)),
                ("Status", "VALID" if res.valid else "INVALID"),
                ("Errors", str(len(res.errors))),
                ("Warnings", str(len(res.warnings))),
            ],
            plain=c.plain,
        )
        for w in res.warnings:
            render_message_panel(c.console, "Warning", w, level="warning", plain=c.plain)
        for e in res.errors:
            render_message_panel(c.err_console, "Error", e, level="error", plain=c.plain)
        if not res.valid:
            raise typer.Exit(code=1)

    @dossier_app.command("show", cls=cmd_cls)
    def dossier_show_cmd(
        ctx: typer.Context,
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        d = _safe(c, "Dossier Load Failed", lambda: load_dossier(c.paths.dossier_path))
        render_summary_panel(
            c.console,
            "Master Candidate Dossier",
            [
                ("Path", str(c.paths.dossier_path)),
                ("Name", d.identity.name or "(unset)"),
                ("Email", d.identity.email or "(unset)"),
                ("Location", d.identity.location or "(unset)"),
                (
                    "Links",
                    ", ".join(
                        u for u in (d.identity.linkedin, d.identity.github, d.identity.website) if u
                    )
                    or "none",
                ),
                ("Summary", d.profile_summary or "(empty)"),
                (
                    "Experiences",
                    ", ".join(
                        f"{e.role} @ {e.organization} ({len(e.bullets)} bullets)"
                        for e in d.experiences
                    )
                    or "none",
                ),
                (
                    "Education",
                    ", ".join(f"{e.degree} — {e.institution}" for e in d.education) or "none",
                ),
                (
                    "Projects",
                    ", ".join(f"{p.name} ({len(p.bullets)} bullets)" for p in d.projects) or "none",
                ),
                ("Publications", str(len(d.publications))),
                ("Skills", ", ".join(f"{g.category}: {len(g.items)}" for g in d.skills) or "none"),
                (
                    "Style",
                    f"max_pages={d.style.max_pages}, locale={d.style.locale}, voice_samples={len(d.style.voice_samples)}",
                ),
            ],
            plain=c.plain,
        )

    cli.add_typer(dossier_app, name="dossier")

    @cli.command("tailor", cls=cmd_cls)
    def tailor_cmd(
        ctx: typer.Context,
        job_id: str | None = typer.Argument(None),
        top: int | None = typer.Option(None, "--top", min=1),
        no_critic: bool = typer.Option(False, "--no-critic"),
        max_rounds: int = typer.Option(3, "--max-rounds", min=1, max=10),
        feedback_file: Path | None = typer.Option(
            None, "--feedback-file", exists=True, dir_okay=False, readable=True
        ),
        case_file: Path | None = typer.Option(
            None, "--case-answer-file", exists=True, dir_okay=False, readable=True
        ),
        review_model: list[str] | None = typer.Option(None, "--review-model"),
        letter_model: str | None = typer.Option(None, "--letter-model"),
        target_score: float = typer.Option(8.5, "--target-score", min=8.5, max=10),
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        models = tuple(m.strip() for m in (review_model or ()))
        if job_id is not None and top is not None:
            _fail(c, "Invalid Options", "Specify either JOB_ID or --top N, not both.")
        if (feedback_file or case_file) and job_id is None:
            _fail(
                c,
                "Invalid Options",
                "Provide a specific JOB_ID for case answers or reviewer feedback.",
            )
        if models and (
            no_critic or len(models) < 2 or not all(models) or len(set(models)) != len(models)
        ):
            _fail(
                c,
                "Invalid Options",
                "Use at least two distinct --review-model IDs and enable review.",
            )
        if not models and target_score != 8.5:
            _fail(c, "Invalid Options", "Use --target-score with a review panel.")
        opts = _safe(
            c,
            "Tailoring Failed",
            lambda: TailorOptions(
                job_id,
                top,
                no_critic,
                max_rounds,
                feedback_file.read_text(encoding="utf-8").strip() if feedback_file else "",
                models,
                letter_model,
                case_file.read_text(encoding="utf-8").strip() if case_file else "",
                target_score,
            ),
        )
        for item in _call(c, c.services.tailor_handler, "tailoring", "Tailoring Failed", opts):
            pkt = item.packet
            render_summary_panel(
                c.console,
                f"Tailored Packet — {item.snapshot.title}",
                [
                    ("Job ID", pkt.job_id),
                    ("Company", item.snapshot.company or "(unknown)"),
                    (
                        "ATS Coverage",
                        f"{pkt.ats_before.weighted_score:.1f}% -> {pkt.ats_after.weighted_score:.1f}%",
                    ),
                    (
                        "Critic Score",
                        f"{pkt.critique.overall_score:.1f}/10 ({pkt.critique.verdict})"
                        if pkt.critique
                        else "disabled",
                    ),
                    *[
                        (m, f"CV {r.cv_score:g}/10, letter {r.cover_letter_score:g}/10")
                        for rec in pkt.rounds
                        if rec.round_number == pkt.best_round
                        for m, r in rec.reviews.items()
                    ],
                    ("Rounds", f"best={pkt.best_round} / total={len(pkt.rounds)}"),
                    ("Packet Dir", str(pkt.packet_dir)),
                    ("CV PDF", str(pkt.cv_pdf_path)),
                    ("Cover Letter", str(pkt.cover_letter_pdf_path)),
                    ("Q&A Answers", str(pkt.qa_answers_path)),
                ],
                plain=c.plain,
            )
            if item.true_gaps:
                render_message_panel(
                    c.console,
                    "True Gaps (Not Fabricated)",
                    ", ".join(item.true_gaps),
                    level="warning",
                    plain=c.plain,
                )

    @cli.command("review", cls=cmd_cls)
    def review_cmd(
        ctx: typer.Context,
        job_id: str | None = typer.Argument(None),
        no_prompt: bool = typer.Option(False, "--no-prompt"),
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        from job_crawler.cli.services import read_packet_files

        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        store = ApplicationStore(c.paths.applications_path)
        rec = _safe(
            c,
            "Application Store Error",
            lambda: (
                store.get(job_id)
                if job_id is not None
                else next(
                    iter(
                        store.list_records(status="packet_ready")
                        or [r for r in store.list_records() if r.packet_dir]
                    ),
                    None,
                )
            ),
        )
        if rec is None:
            _fail(
                c,
                "Application Not Found" if job_id else "No Packets To Review",
                f"No tracked application found for job_id {job_id!r}."
                if job_id
                else "No applications with generated packets found. Run `job-crawler tailor` first.",
                1,
            )
        pdir = Path(rec.packet_dir) if rec.packet_dir else (c.paths.packets_dir / rec.job_id)
        if not pdir.is_dir():
            _fail(c, "Packet Directory Missing", f"Packet directory not found: {pdir}", 1)
        pf = read_packet_files(
            pdir,
            cover_letter_override=Path(rec.cover_letter_pdf_path)
            if rec.cover_letter_pdf_path
            else None,
        )
        ats = pf["ats_report"] or {}
        ab, aa = (
            (
                (ats.get("ats_before") or {}).get("weighted_score")
                if isinstance(ats.get("ats_before"), dict)
                else rec.ats_score_before
            ),
            (
                (ats.get("ats_after") or {}).get("weighted_score")
                if isinstance(ats.get("ats_after"), dict)
                else rec.ats_score_after
            ),
        )
        gaps = (
            (ats.get("match_report") or {}).get("true_gaps")
            if isinstance(ats.get("match_report"), dict)
            else ()
        )
        crit = (
            (pf["critic_report"] or {}).get("critique")
            if isinstance((pf["critic_report"] or {}).get("critique"), dict)
            else None
        )
        pct = lambda v: f"{v:.1f}%" if v is not None else "n/a"
        render_summary_panel(
            c.console,
            f"Application Review — {rec.title}",
            [
                ("Job ID", rec.job_id),
                ("Company", rec.company or "(unknown)"),
                ("Status", rec.status),
                ("URL", rec.url),
                ("Packet Dir", str(pdir)),
                ("ATS Coverage", f"{pct(ab)} -> {pct(aa)}"),
                (
                    "Critic",
                    f"{crit.get('overall_score', '?')}/10 ({crit.get('verdict', '?')}) — authenticity={crit.get('human_authenticity', '?')}, plausibility={crit.get('claim_plausibility', '?')}, specificity={crit.get('specificity', '?')}"
                    if crit
                    else "disabled / not run",
                ),
                ("True Gaps", ", ".join(str(g) for g in gaps) if gaps else "none"),
            ],
            plain=c.plain,
        )
        if crit and crit.get("summary"):
            render_message_panel(c.console, "Critic Summary", str(crit["summary"]), plain=c.plain)
        if pf["cv_diff"].strip():
            render_snippet(c.console, "CV Diff (cv_diff.txt)", pf["cv_diff"].strip(), plain=c.plain)
        if cl_txt := pf["cover_letter_text"]:
            render_snippet(
                c.console,
                "Cover Letter Preview",
                cl_txt if len(cl_txt) <= 1200 else cl_txt[:1200].rstrip() + "\n...",
                plain=c.plain,
            )
        elif pf["cover_letter_pdf_path"] is not None:
            render_message_panel(
                c.console, "Cover Letter", str(pf["cover_letter_pdf_path"]), plain=c.plain
            )
        if qas := [
            f"Q: {x.get('question', '')}\nA ({x.get('source', '?')}{' [NEEDS INPUT]' if x.get('needs_user_input') else ''}): {x.get('answer', '') or '(empty)'}"
            for x in pf["qa_answers"]
        ]:
            render_snippet(
                c.console, "Screening Q&A (qa_answers.json)", "\n\n".join(qas), plain=c.plain
            )
        if not no_prompt:
            try:
                ch = (
                    typer.prompt("Decision [a]pprove / [s]kip / [q]uit", default="q")
                    .strip()
                    .lower()
                )
            except (typer.Abort, EOFError):
                ch = "q"
            if ch in {"a", "approve"}:
                u = store.transition(rec.job_id, "approved", note="approved via CLI review")
                render_message_panel(
                    c.console,
                    "Approved",
                    f"{u.job_id} marked as '{u.status}'.",
                    level="success",
                    plain=c.plain,
                )
            elif ch in {"s", "skip", "w", "withdraw"}:
                u = store.transition(rec.job_id, "withdrawn", note="skipped via CLI review")
                render_message_panel(
                    c.console,
                    "Skipped",
                    f"{u.job_id} marked as '{u.status}'.",
                    level="warning",
                    plain=c.plain,
                )
            else:
                render_message_panel(
                    c.console,
                    "Review Closed",
                    f"{rec.job_id} remains '{rec.status}'.",
                    plain=c.plain,
                )

    @cli.command("apply", cls=cmd_cls)
    def apply_cmd(
        ctx: typer.Context,
        job_id: str = typer.Argument(...),
        assisted: bool = typer.Option(True, "--assisted/--no-assisted"),
        mark_submitted: bool = typer.Option(False, "--mark-submitted"),
        dry_run: bool = typer.Option(False, "--dry-run"),
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        if not assisted:
            _fail(c, "Unsupported Apply Mode", "Only --assisted handoff mode is supported.")

        def _do() -> AssistedApplyResult:
            if c.services.apply_handler is not None:
                return c.services.apply_handler(
                    c, ApplyOptions(job_id, assisted, mark_submitted, dry_run)
                )
            store = ApplicationStore(c.paths.applications_path)
            if (rec := store.get(job_id)) is None:
                raise KeyError(f"No tracked application found for job_id {job_id!r}.")
            snap = load_posting_snapshot(rec.job_id, c.paths.postings_dir)
            return run_assisted_apply(
                rec,
                store=store,
                apply_url=snap.apply_url if (snap and snap.apply_url) else rec.url,
                mark_submitted=mark_submitted,
                dry_run=dry_run,
            )

        res = _safe(c, "Apply Failed", _do)
        if dry_run:
            render_message_panel(
                c.console,
                "Dry Run",
                "No browser, file manager, clipboard, or tracker changes were executed.",
                plain=c.plain,
            )
        yn = lambda b: "yes" if b else "no"
        render_summary_panel(
            c.console,
            "Assisted Apply Handoff",
            [
                ("Job ID", res.job_id),
                ("Apply URL", res.apply_url),
                ("Packet Dir", str(res.packet_dir) if res.packet_dir else "none"),
                ("Browser Opened", yn(res.opened_browser)),
                ("Folder Revealed", yn(res.revealed_folder)),
                ("Q&A Copied", yn(res.copied_qa)),
                ("Marked Submitted", yn(res.marked_submitted)),
                ("Receipt", str(res.receipt_path) if res.receipt_path else "none"),
            ],
            plain=c.plain,
        )

    track_app = typer.Typer(
        name="track",
        help="Inspect and update tracked job application statuses.",
        no_args_is_help=True,
        pretty_exceptions_enable=False,
        cls=group_cls,
    )

    @track_app.command("list", cls=cmd_cls)
    def track_list_cmd(
        ctx: typer.Context,
        status: str | None = typer.Option(None, "--status"),
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        parsed = _val_status(c, status) if status is not None else None
        recs = _safe(
            c,
            "Application Store Error",
            lambda: ApplicationStore(c.paths.applications_path).list_records(status=parsed),
        )
        render_applications_table(
            c.console,
            recs,
            title=f"Tracked Applications ({parsed})" if parsed else "Tracked Applications",
            plain=c.plain,
        )

    @track_app.command("set", cls=cmd_cls)
    def track_set_cmd(
        ctx: typer.Context,
        job_id: str = typer.Argument(...),
        status: str = typer.Argument(...),
        note: str | None = typer.Option(None, "--note"),
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        parsed, cleaned = _val_status(c, status), (note.strip() if note else "")

        def _upd() -> Any:
            s = ApplicationStore(c.paths.applications_path)
            u = s.transition(job_id, parsed, note=cleaned)
            return s.add_note(u.job_id, cleaned) if cleaned else u

        u = _safe(c, "Status Update Failed", _upd)
        render_summary_panel(
            c.console,
            "Application Status Updated",
            [
                ("Job ID", u.job_id),
                ("Title", u.title),
                ("Company", u.company or "(unknown)"),
                ("Status", u.status),
                *(("Note", cleaned) for _ in (1,) if cleaned),
            ],
            plain=c.plain,
        )

    @track_app.command("stats", cls=cmd_cls)
    def track_stats_cmd(
        ctx: typer.Context,
        config_dir: _OptCfg = None,
        state_dir: _OptState = None,
        plain: _OptPlain = False,
        no_color: _OptNoColor = False,
    ) -> None:
        c = _ctx(ctx, config_dir, state_dir, plain, no_color)
        recs, counts = _safe(
            c,
            "Application Store Error",
            lambda: (
                ApplicationStore(c.paths.applications_path).list_records(),
                ApplicationStore(c.paths.applications_path).summary_counts(),
            ),
        )
        ats_s, crit_s = (
            [r.ats_score_after for r in recs if r.ats_score_after is not None],
            [r.critic_score for r in recs if r.critic_score is not None],
        )
        items = [
            ("Total Tracked", str(len(recs))),
            *((st, str(cnt)) for st, cnt in counts.items()),
            *(("Avg ATS After", f"{sum(ats_s) / len(ats_s):.1f}%") for _ in (1,) if ats_s),
            *(("Avg Critic", f"{sum(crit_s) / len(crit_s):.1f}/10") for _ in (1,) if crit_s),
        ]
        render_summary_panel(c.console, "Application Tracker Stats", items, plain=c.plain)

    cli.add_typer(track_app, name="track")
    return cli


def _install_default_services() -> None:
    from job_crawler.cli.services import build_default_services

    configure_services(build_default_services())


_install_default_services()
app = create_app()


def main() -> None:
    app()


if __name__ == "__main__":
    main()

__all__ = [
    "ApplyHandler",
    "ApplyOptions",
    "CLIContext",
    "CLIServices",
    "DeliverHandler",
    "DeliverOptions",
    "DoctorHandler",
    "DoctorNetworkChecker",
    "DossierInitHandler",
    "DossierInitOptions",
    "DossierInitResult",
    "InitHandler",
    "InitOptions",
    "InitResult",
    "RunHandler",
    "RunOptions",
    "RunResult",
    "ScheduleFormat",
    "ScheduleHandler",
    "ScheduleOptions",
    "TUIHandler",
    "TailorHandler",
    "TailorItemResult",
    "TailorOptions",
    "app",
    "build_default_schedule_snippet",
    "configure_services",
    "create_app",
    "get_default_services",
    "main",
    "run_builtin_doctor_checks",
]
