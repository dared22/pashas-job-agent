"""PashasJobAgent 5-command Typer CLI with injectable service hooks."""

from __future__ import annotations

import ipaddress
import itertools
import json
import os
import re
import shlex
import shutil
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import parse_qsl, urlsplit
from xml.sax.saxutils import escape as xml_escape

import typer
from pydantic import ValidationError
from rich.console import Console
from typer.core import TyperCommand, TyperGroup
from typer.core import _main as typer_core_main

from job_crawler import __version__
from job_crawler.cli.banner import BannerMetadata, render_banner
from job_crawler.cli.components import (
    DoctorCheck, render_delivery_result, render_doctor_checks, render_job_cards,
    render_match_summary, render_message_panel, render_snippet, render_source_health,
    render_summary_panel,
)
from job_crawler.cli.theme import BRAND_NAME, build_console, should_use_plain
from job_crawler.config.loader import ConfigError, load_profile, load_sources
from job_crawler.config.paths import AppPaths, resolve_paths
from job_crawler.config.secrets import SecretsConfig, candidate_env_files, load_secrets
from job_crawler.models.delivery import DeliveryChannelType, DeliveryRecord, DeliveryResult
from job_crawler.models.job import DigestArtifact, LedgerRecord
from job_crawler.models.profile import CandidateProfile, normalize_country_code
from job_crawler.models.source import SourcesConfig

ScheduleFormat = Literal["cron", "launchd"]

_CRON_FIELD_RE = re.compile(r"^[0-9*,/-]+$")
_URL_USERINFO_RE = re.compile(r"(https?://)([^/\s@]+)@", re.IGNORECASE)
_URL_TOKEN_RE = re.compile(r"https?://[^\s<>\"{}]+", re.IGNORECASE)
_DIGEST_LINK_LINE_RE = re.compile(r"^(\s*🔗\s+)(\S+)(\s*)$", re.MULTILINE)
_TRAILING_PROSE_URL_CHARS = ".,!?)']"
_HOSTNAME_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_LAUNCHD_LABEL = "com.pashasjobagent.job-crawler"
_MAX_LAUNCHD_CALENDAR_ENTRIES = 60

_KNOWN_SUBCOMMANDS: frozenset[str] = frozenset({"init", "run", "deliver", "doctor", "schedule", "tui"})
_ROOT_VALUE_OPTIONS: frozenset[str] = frozenset({"--config-dir", "--state-dir"})
_SUBCOMMAND_VALUE_OPTIONS: Mapping[str, frozenset[str]] = {
    "init": _ROOT_VALUE_OPTIONS | {"--cv", "--countries", "--seniority", "--delivery"},
    "run": _ROOT_VALUE_OPTIONS | {"--max-extractions", "--max-triage"},
    "deliver": _ROOT_VALUE_OPTIONS,
    "doctor": _ROOT_VALUE_OPTIONS,
    "schedule": _ROOT_VALUE_OPTIONS | {"--format", "--cron", "--log-file"},
    "tui": _ROOT_VALUE_OPTIONS,
}
_PLAIN_HELP_MODE: ContextVar[bool] = ContextVar("job_crawler_plain_help_mode", default=False)

_JOB_STR_FIELDS = ("title", "company", "location", "lane", "seniority")
_JOB_OPT_STR_FIELDS = ("why", "posted_at", "deadline", "work_authorization", "language_requirement", "compensation", "source")


@dataclass(frozen=True)
class InitOptions:
    """Validated CLI options passed to the onboarding (`init`) service."""
    cv_path: Path | None = None
    non_interactive: bool = False
    yes: bool = False
    accept_disclosure: bool = False
    countries: tuple[str, ...] = ()
    seniority: tuple[str, ...] = ()
    delivery: DeliveryChannelType | None = None


@dataclass(frozen=True)
class InitResult:
    """Result returned by the onboarding (`init`) service."""
    profile: CandidateProfile
    sources: SourcesConfig
    profile_path: Path
    sources_path: Path
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunOptions:
    """Validated CLI options passed to the discovery & pipeline (`run`) service."""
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
    """Result returned by the discovery & pipeline (`run`) service."""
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
    """Validated CLI options passed to the delivery (`deliver`) service."""
    retry: bool = False
    latest: bool = False


@dataclass(frozen=True)
class ScheduleOptions:
    """Validated CLI options passed to the schedule snippet generator."""
    format: ScheduleFormat = "cron"
    cron_expression: str = "0 8 * * *"
    log_file: Path | None = None


InitHandler = Callable[["CLIContext", InitOptions], InitResult]
RunHandler = Callable[["CLIContext", RunOptions], RunResult]
DeliverHandler = Callable[["CLIContext", DeliverOptions], DeliveryResult]
DoctorHandler = Callable[["CLIContext", bool], Sequence[DoctorCheck]]
DoctorNetworkChecker = Callable[["CLIContext", CandidateProfile | None, SourcesConfig | None], Sequence[DoctorCheck]]
ScheduleHandler = Callable[["CLIContext", ScheduleOptions], str]
TUIHandler = Callable[["CLIContext"], None]


@dataclass(frozen=True)
class CLIServices:
    """Injectable service hooks wired by tests in Stage 2 and real modules in Stage 3."""
    init_handler: InitHandler | None = None
    run_handler: RunHandler | None = None
    deliver_handler: DeliverHandler | None = None
    doctor_handler: DoctorHandler | None = None
    doctor_network_checker: DoctorNetworkChecker | None = None
    schedule_handler: ScheduleHandler | None = None
    tui_handler: TUIHandler | None = None


@dataclass(frozen=True)
class _GlobalState:
    config_dir: Path | None = None
    state_dir: Path | None = None
    plain: bool = False
    no_color: bool = False


@dataclass(frozen=True)
class CLIContext:
    """Resolved runtime context passed into CLI subcommand handlers."""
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
    """Register default CLI service implementations (used by Stage 3 wiring)."""
    global _DEFAULT_SERVICES
    _DEFAULT_SERVICES = services


def get_default_services() -> CLIServices:
    """Return the currently configured default CLI services."""
    return _DEFAULT_SERVICES


def _argv_plain_flags(args: Sequence[str]) -> tuple[bool, bool]:
    """Scan root and subcommand options in argv for `--plain` / `--no-color`."""
    has_plain = has_no_color = skip_next = False
    state: Literal["root", "after_root_sep", "subcommand"] = "root"
    active_sub: str | None = None
    for token in args:
        if skip_next:
            skip_next = False
            continue
        if state == "root":
            if token == "--":
                state = "after_root_sep"
            elif token in _ROOT_VALUE_OPTIONS:
                skip_next = True
            elif token == "--plain":
                has_plain = True
            elif token == "--no-color":
                has_no_color = True
            elif not token.startswith("-") and token in _KNOWN_SUBCOMMANDS:
                active_sub, state = token, "subcommand"
        elif state == "after_root_sep":
            if token in _KNOWN_SUBCOMMANDS:
                active_sub, state = token, "subcommand"
            else:
                break
        else:
            if token == "--":
                break
            if token in _SUBCOMMAND_VALUE_OPTIONS.get(active_sub or "", _ROOT_VALUE_OPTIONS):
                skip_next = True
            elif token == "--plain":
                has_plain = True
            elif token == "--no-color":
                has_no_color = True
    return has_plain, has_no_color


def _parse_url_endpoint_key(raw: str) -> tuple[str, str, int | None, str] | None:
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        return None
    return (scheme, parsed.hostname.lower(), port if port is not None else (443 if scheme == "https" else 80), parsed.path.rstrip("/"))


def _append_query_secrets(sensitive: list[str], query: str) -> None:
    if query:
        sensitive.append(query)
        sensitive.extend(v for _k, v in parse_qsl(query, keep_blank_values=False) if v)


def _redact_secrets(text: str, secrets: SecretsConfig, *, whole_url: bool = False) -> str:
    """Redact all configured secret values and embedded URL credentials from output text."""
    if not text:
        return text
    sensitive = [
        raw for raw in (
            secrets.get_openai_api_key(), secrets.get_openrouter_api_key(),
            secrets.get_brave_api_key(), secrets.get_telegram_bot_token(), secrets.telegram_chat_id,
        )
        if raw
    ]
    if secrets.openai_base_url:
        raw_url = secrets.openai_base_url.strip()
        try:
            parsed = urlsplit(raw_url)
            _ = parsed.port
            for part in (parsed.username, parsed.password):
                if part:
                    sensitive.append(part)
            _append_query_secrets(sensitive, parsed.query)
        except ValueError:
            sensitive.append(raw_url)
            if "?" in raw_url:
                _append_query_secrets(sensitive, raw_url.split("?", 1)[1].split("#", 1)[0])

    raw_jev = secrets.jev_api_url.strip() if secrets.jev_api_url else ""
    jev_key = _parse_url_endpoint_key(raw_jev) if raw_jev else None
    malformed_jev = raw_jev if (raw_jev and jev_key is None) else None

    redacted = text
    if jev_key is not None or malformed_jev is not None:
        def _matches_jev(cand: str) -> bool:
            return (_parse_url_endpoint_key(cand) == jev_key) if jev_key is not None else (cand == malformed_jev)

        if whole_url:
            if _matches_jev(redacted.strip()):
                return "[REDACTED]"
        else:
            def _sub_url(m: re.Match[str], line: str) -> str:
                tok = m.group(0)
                if _matches_jev(tok):
                    return "[REDACTED]"
                if m.start() > 0 and line[m.start() - 1] == "'":
                    q = tok.rfind("'")
                    while q > 0:
                        if all(ch in ".,:;!?)]" for ch in tok[q + 1 :]) and _matches_jev(tok[:q]):
                            return f"[REDACTED]{tok[q:]}"
                        q = tok.rfind("'", 0, q)
                end = len(tok)
                while end > 0 and tok[end - 1] in _TRAILING_PROSE_URL_CHARS:
                    end -= 1
                    if _matches_jev(tok[:end]):
                        return f"[REDACTED]{tok[end:]}"
                return tok

            def _sub_link(m: re.Match[str]) -> str:
                return f"{m.group(1)}[REDACTED]{m.group(3)}" if _matches_jev(m.group(2)) else m.group(0)

            redacted = "".join(
                _DIGEST_LINK_LINE_RE.sub(_sub_link, ln, count=1) if _DIGEST_LINK_LINE_RE.match(ln)
                else _URL_TOKEN_RE.sub(lambda m, line=ln: _sub_url(m, line), ln)
                for ln in redacted.splitlines(keepends=True)
            )

    for tok in sorted({s for s in sensitive if s}, key=len, reverse=True):
        redacted = redacted.replace(tok, "[REDACTED]")
    return _URL_USERINFO_RE.sub(r"\1[REDACTED]@", redacted)


def _sanitize_delivery_result(result: DeliveryResult, secrets: SecretsConfig) -> DeliveryResult:
    if result.error is None:
        return result
    safe = _redact_secrets(result.error, secrets)
    return result if safe == result.error else result.model_copy(update={"error": safe})


def _sanitize_artifact(artifact: DigestArtifact, secrets: SecretsConfig) -> DigestArtifact:
    """Redact configured credentials from source warnings, coverage warnings, jobs, and digest text."""
    def _r(val: str, *, whole_url: bool = False) -> str:
        return _redact_secrets(val, secrets, whole_url=whole_url)

    safe_jobs = []
    for job in artifact.selected_jobs:
        upd: dict[str, Any] = {f: _r(getattr(job, f)) for f in _JOB_STR_FIELDS}
        upd.update({f: _r(v) if (v := getattr(job, f)) is not None else None for f in _JOB_OPT_STR_FIELDS})
        upd["url"] = _r(job.url, whole_url=True)
        upd["alternate_urls"] = tuple(_r(u, whole_url=True) for u in job.alternate_urls)
        upd["signals"] = tuple(_r(s) for s in job.signals)
        upd["compensation_source_url"] = (
            _r(job.compensation_source_url, whole_url=True) if job.compensation_source_url is not None else None
        )
        safe_jobs.append(job.model_copy(update=upd))

    return artifact.model_copy(update={
        "sources": tuple(a.model_copy(update={"warning": _r(a.warning)}) if a.warning is not None else a for a in artifact.sources),
        "coverage_warnings": tuple(_r(w) for w in artifact.coverage_warnings),
        "selected_urls": tuple(_r(u, whole_url=True) for u in artifact.selected_urls),
        "selected_jobs": tuple(safe_jobs),
        "message": _r(artifact.message),
    })


def _split_csv_tokens(raw_values: Sequence[str] | None) -> tuple[str, ...]:
    if not raw_values:
        return ()
    return tuple(dict.fromkeys(p.strip() for entry in raw_values for p in entry.split(",") if p.strip()))


def _parse_countries(raw_values: Sequence[str] | None) -> tuple[str, ...]:
    return tuple(dict.fromkeys(normalize_country_code(tok, strict=True) for tok in _split_csv_tokens(raw_values)))


def _parse_seniority(raw_values: Sequence[str] | None) -> tuple[str, ...]:
    return tuple(dict.fromkeys(tok.lower() for tok in _split_csv_tokens(raw_values)))


def _validate_http_hostname(hostname: str) -> tuple[bool, bool]:
    if not hostname or any(ch.isspace() or ord(ch) < 32 for ch in hostname):
        return False, False
    try:
        return True, isinstance(ipaddress.ip_address(hostname), ipaddress.IPv6Address)
    except ValueError:
        pass
    cand = hostname[:-1] if hostname.endswith(".") else hostname
    if not cand or len(cand) > 253 or any(not _HOSTNAME_LABEL_RE.match(lbl) for lbl in cand.split(".")):
        return False, False
    return True, False


def _parse_endpoint_port(port_str: str) -> tuple[int | None, str | None]:
    if not port_str or not port_str.isascii() or not port_str.isdigit():
        return None, "Invalid OPENAI_BASE_URL (port must be a numeric value between 1 and 65535)."
    port = int(port_str)
    if not (1 <= port <= 65535):
        return None, "Invalid OPENAI_BASE_URL (port must be between 1 and 65535)."
    return port, None


def _inspect_openai_endpoint(raw_url: str | None) -> tuple[str | None, str | None]:
    """Validate OPENAI_BASE_URL as an HTTP(S) endpoint and return (safe_display, error_msg)."""
    if not raw_url:
        return None, None
    cleaned = raw_url.strip()
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return None, "Invalid OPENAI_BASE_URL (must not contain whitespace or control characters)."
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None, "Invalid OPENAI_BASE_URL (malformed URL; must be http(s)://host[:port])."
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None, "Invalid OPENAI_BASE_URL (must use http or https with a valid hostname)."

    hostport = parsed.netloc.rsplit("@", 1)[-1]
    if not hostport:
        return None, "Invalid OPENAI_BASE_URL (missing hostname)."

    port: int | None = None
    if hostport.startswith("["):
        close = hostport.find("]")
        if close == -1:
            return None, "Invalid OPENAI_BASE_URL (unclosed IPv6 bracket)."
        host, rest = hostport[1:close], hostport[close + 1 :]
        if rest:
            if not rest.startswith(":"):
                return None, "Invalid OPENAI_BASE_URL (unexpected characters after IPv6 bracket)."
            port, err = _parse_endpoint_port(rest[1:])
            if err:
                return None, err
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            return None, "Invalid OPENAI_BASE_URL (invalid IPv6 address inside brackets)."
        if not isinstance(addr, ipaddress.IPv6Address):
            return None, "Invalid OPENAI_BASE_URL (bracketed host must be an IPv6 address)."
        host_display = f"[{host}]"
    else:
        if "[" in hostport or "]" in hostport:
            return None, "Invalid OPENAI_BASE_URL (unexpected bracket in hostname)."
        if ":" in hostport:
            if hostport.count(":") > 1:
                return None, "Invalid OPENAI_BASE_URL (malformed host:port; wrap IPv6 addresses in brackets)."
            host, port_str = hostport.split(":", 1)
            port, err = _parse_endpoint_port(port_str)
            if err:
                return None, err
        else:
            host = hostport
        valid, is_v6 = _validate_http_hostname(host)
        if not valid or is_v6:
            return None, "Invalid OPENAI_BASE_URL (hostname is not a valid domain or IP address)."
        host_display = host

    return f"{parsed.scheme}://{host_display}{f':{port}' if port is not None else ''}", None


def _try_load_profile_quietly(paths: AppPaths) -> CandidateProfile | None:
    try:
        return load_profile(paths.profile_path) if paths.profile_path.is_file() else None
    except (ConfigError, OSError):
        return None


def _build_banner_metadata(
    paths: AppPaths, secrets: SecretsConfig, profile: CandidateProfile | None = None,
) -> BannerMetadata:
    loaded = profile if profile is not None else _try_load_profile_quietly(paths)
    return BannerMetadata(
        version=__version__, config_path=paths.config_dir, llm_model=secrets.openai_model,
        delivery_mode=loaded.delivery.default_channel if loaded is not None else "terminal",
    )


def _is_missing_path_error(exc: ConfigError, path: Path) -> bool:
    if not isinstance(exc.__cause__, FileNotFoundError):
        return False
    try:
        os.lstat(path)
        return False
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _load_doctor_json(name: str, path: Path, missing_detail: str) -> tuple[Any, DoctorCheck | None]:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return None, DoctorCheck(name, "skip", missing_detail)
    except OSError as exc:
        return None, DoctorCheck(name, "error", f"Inaccessible at {path}: {exc}")
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, DoctorCheck(name, "error", f"Inaccessible or invalid JSON at {path}: {exc}")


def _inspect_ledger(path: Path) -> DoctorCheck:
    name = "Ledger (jobs.json)"
    raw, err = _load_doctor_json(name, path, f"Not created yet ({path}); will be initialized on first run.")
    if err is not None:
        return err
    if not isinstance(raw, dict):
        return DoctorCheck(name, "error", f"Expected a JSON object in {path}.")
    jobs_map = raw.get("jobs")
    if not isinstance(jobs_map, dict):
        return DoctorCheck(name, "error", f"Expected v2 ledger with a 'jobs' mapping in {path}.")
    total = pending = 0
    for key, val in jobs_map.items():
        if not isinstance(val, dict):
            return DoctorCheck(name, "error", f"Malformed ledger entry for {key!r} in {path}: expected a JSON object.")
        try:
            rec = LedgerRecord.model_validate(val)
        except ValidationError as exc:
            msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
            return DoctorCheck(name, "error", f"Invalid ledger record for {key!r} in {path}: {msg}")
        total += 1
        pending += int(rec.status == "pending_delivery")
    if pending:
        return DoctorCheck(name, "warn", f"{total} records ({pending} pending_delivery); run 'job-crawler deliver --retry'.")
    return DoctorCheck(name, "ok", f"{total} records loaded from {path}.")


def _inspect_delivery_store(path: Path) -> DoctorCheck:
    name = "Delivery store (deliveries.json)"
    raw, err = _load_doctor_json(name, path, f"Not created yet ({path}).")
    if err is not None:
        return err
    if isinstance(raw, list):
        records: list[object] = raw
    elif isinstance(raw, dict):
        cand = raw.get("deliveries")
        if cand is None:
            cand = raw.get("records")
        if isinstance(cand, list):
            records = cand
        elif isinstance(cand, dict):
            records = list(cand.values())
        else:
            return DoctorCheck(name, "error", f"Unexpected delivery store structure at {path}.")
    else:
        return DoctorCheck(name, "error", f"Expected a JSON list or object in {path}.")

    incomplete = 0
    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            return DoctorCheck(name, "error", f"Malformed delivery record at index {idx} in {path}: expected a JSON object.")
        try:
            rec = DeliveryRecord.model_validate(item)
        except ValidationError as exc:
            msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
            return DoctorCheck(name, "error", f"Invalid delivery record at index {idx} in {path}: {msg}")
        incomplete += int(rec.status in {"pending", "partially_sent", "failed"})
    if incomplete:
        return DoctorCheck(name, "warn", f"{len(records)} deliveries ({incomplete} pending/partial/failed); run 'job-crawler deliver --retry'.")
    return DoctorCheck(name, "ok", f"{len(records)} deliveries tracked at {path}.")


def run_builtin_doctor_checks(cli_ctx: CLIContext, *, check_network: bool = False) -> list[DoctorCheck]:
    """Run local configuration, secret-presence, state-store, and optional network checks."""
    checks: list[DoctorCheck] = []
    paths, secrets = cli_ctx.paths, cli_ctx.secrets

    profile: CandidateProfile | None = None
    try:
        profile = load_profile(paths.profile_path)
        countries = ", ".join(profile.all_target_countries()) or "none"
        checks.append(DoctorCheck(
            "profile.yaml", "ok",
            f"{len(profile.tracks)} track(s), countries=[{countries}], default delivery={profile.delivery.default_channel}",
        ))
    except ConfigError as exc:
        detail = f"Missing at {paths.profile_path} — run 'job-crawler init'." if _is_missing_path_error(exc, paths.profile_path) else _redact_secrets(str(exc), secrets)
        checks.append(DoctorCheck("profile.yaml", "error", detail))

    sources: SourcesConfig | None = None
    try:
        sources = load_sources(paths.sources_path)
        enabled = [
            lbl for flag, lbl in (
                (sources.bindeleddet.enabled, "bindeleddet"),
                (sources.finn.enabled, "finn"),
                (sources.greenhouse.enabled, f"greenhouse({len(sources.greenhouse.boards)})"),
                (sources.lever.enabled, f"lever({len(sources.lever.boards)})"),
                (sources.brave_search.enabled, "brave_search"),
                (sources.linkedin_staging.enabled, "linkedin_staging"),
            )
            if flag
        ]
        checks.append(DoctorCheck("sources.yaml", "ok", f"Valid ({', '.join(enabled) if enabled else 'none enabled'})."))
    except ConfigError as exc:
        detail = f"Missing at {paths.sources_path} — run 'job-crawler init'." if _is_missing_path_error(exc, paths.sources_path) else _redact_secrets(str(exc), secrets)
        checks.append(DoctorCheck("sources.yaml", "error", detail))

    existing_env: list[str] = []
    inaccessible_env: list[str] = []
    for env_path in candidate_env_files(paths=paths, env=cli_ctx.env, home=cli_ctx.home):
        try:
            st = os.stat(env_path)
        except FileNotFoundError:
            continue
        except OSError:
            inaccessible_env.append(str(env_path))
            continue
        if stat.S_ISREG(st.st_mode):
            existing_env.append(str(env_path))
    if inaccessible_env:
        checks.append(DoctorCheck(".env files", "warn", f"Could not inspect {', '.join(inaccessible_env)} (permission error)."))
    elif existing_env:
        checks.append(DoctorCheck(".env files", "ok", f"Loaded from {', '.join(existing_env)}."))
    else:
        checks.append(DoctorCheck(".env files", "skip", "No .env file found (using process environment variables only)."))

    ep_display, ep_err = _inspect_openai_endpoint(secrets.openai_base_url)
    eff_display, _ = _inspect_openai_endpoint(secrets.effective_llm_base_url())
    if secrets.has_llm:
        key_name = "OPENROUTER_API_KEY" if secrets.uses_openrouter and secrets.has_openrouter else "OPENAI_API_KEY"
        disp = ep_display or eff_display
        checks.append(DoctorCheck(key_name, "ok", f"Configured (model={secrets.openai_model}{f', endpoint={disp}' if disp else ''})."))
    else:
        key_name = "OPENROUTER_API_KEY" if secrets.uses_openrouter else "OPENAI_API_KEY"
        checks.append(DoctorCheck(key_name, "error", f"Missing — set {key_name} (or OPENAI_API_KEY) in .env or environment."))
    if ep_err is not None:
        checks.append(DoctorCheck("OPENAI_BASE_URL", "error", ep_err))

    jev_url_err: str | None = None
    if secrets.jev_api_url:
        from job_crawler.llm.jev_client import JevError, _validate_jev_api_url
        try:
            _validate_jev_api_url(secrets.jev_api_url)
        except JevError as exc:
            jev_url_err = str(exc)
            checks.append(DoctorCheck("JEV_API_URL", "error", jev_url_err))

    jev_enabled = profile is not None and profile.jev.enabled
    jev_cap = profile.jev.max_triage_leads if profile is not None else 300
    jev_model = secrets.effective_jev_model(profile.jev.model if profile is not None else None)
    if jev_url_err is not None:
        checks.append(DoctorCheck("Jev triage (OpenRouter)", "error", "Unavailable — fix invalid JEV_API_URL configuration before enabling Jev."))
    elif secrets.has_jev:
        if jev_cap == 0:
            checks.append(DoctorCheck("Jev triage (OpenRouter)", "warn", f"Configured (model={jev_model}), but disabled by profile.jev.max_triage_leads=0 (triage requires a positive cap; pass --max-triage N or raise max_triage_leads)."))
        else:
            mode = f"enabled in profile, cap={jev_cap}" if jev_enabled else "ready via --jev or profile.jev.enabled"
            checks.append(DoctorCheck("Jev triage (OpenRouter)", "ok", f"Configured (model={jev_model}, {mode})."))
    elif jev_enabled and jev_cap > 0:
        checks.append(DoctorCheck("Jev triage (OpenRouter)", "warn", "profile.jev.enabled is true, but OPENROUTER_API_KEY is not set (triage will be skipped)."))
    else:
        checks.append(DoctorCheck("Jev triage (OpenRouter)", "skip", "Not configured (optional; set OPENROUTER_API_KEY to enable Jev triage)."))

    checks.append(
        DoctorCheck("BRAVE_API_KEY", "ok", "Configured (web search discovery enabled).")
        if secrets.has_brave
        else DoctorCheck("BRAVE_API_KEY", "skip", "Not set (optional; Brave web search will be skipped).")
    )

    req_tg = profile is not None and profile.delivery.default_channel == "telegram"
    has_tok, has_chat = secrets.telegram_bot_token is not None, bool(secrets.telegram_chat_id)
    if secrets.has_telegram:
        checks.append(DoctorCheck("Telegram credentials", "ok", "TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are configured."))
    elif has_tok != has_chat:
        missing = "TELEGRAM_CHAT_ID" if has_tok else "TELEGRAM_BOT_TOKEN"
        checks.append(DoctorCheck("Telegram credentials", "error" if req_tg else "warn", f"Incomplete — {missing} is missing."))
    elif req_tg:
        checks.append(DoctorCheck("Telegram credentials", "error", "Missing — set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID for Telegram delivery."))
    else:
        checks.append(DoctorCheck("Telegram credentials", "skip", "Not set (not required when default delivery is terminal)."))

    checks.extend((_inspect_ledger(paths.ledger_path), _inspect_delivery_store(paths.deliveries_path)))

    if check_network:
        if cli_ctx.services.doctor_network_checker is not None:
            try:
                for item in cli_ctx.services.doctor_network_checker(cli_ctx, profile, sources):
                    checks.append(DoctorCheck(item.name, item.status, _redact_secrets(item.detail, secrets)))
            except Exception as exc:
                checks.append(DoctorCheck("Network connectivity", "error", f"Network check failed ({type(exc).__name__}): {_redact_secrets(str(exc), secrets)}"))
        else:
            checks.append(DoctorCheck("Network connectivity", "skip", "Live network check hook is not configured in this build."))
    return checks


def _expand_cron_segment(segment: str, name: str, lo: int, hi: int) -> list[int]:
    if not segment:
        raise ValueError(f"empty segment in cron {name} field")
    step = 1
    base = segment
    if "/" in segment:
        base, sep, step_str = segment.partition("/")
        if "/" in step_str or not sep or not step_str.isdigit():
            raise ValueError(f"invalid step in cron {name} field: {segment!r}")
        step = int(step_str)
        if not (1 <= step <= hi - lo + 1):
            raise ValueError(f"cron {name} step out of range: {step}")
    if base == "*":
        return list(range(lo, hi + 1, step))
    if "-" in base:
        s0, _, s1 = base.partition("-")
        if "-" in s1 or not s0.isdigit() or not s1.isdigit():
            raise ValueError(f"invalid range in cron {name} field: {segment!r}")
        start, end = int(s0), int(s1)
        if not (lo <= start <= hi and lo <= end <= hi) or start > end:
            raise ValueError(f"cron {name} range out of bounds ({lo}-{hi}): {segment!r}")
        return list(range(start, end + 1, step))
    if not base.isdigit():
        raise ValueError(f"invalid value in cron {name} field: {segment!r}")
    val = int(base)
    if not (lo <= val <= hi):
        raise ValueError(f"cron {name} out of range ({lo}-{hi}): {val}")
    return list(range(val, hi + 1, step)) if "/" in segment else [val]


def _expand_cron_field(part: str, name: str, lo: int, hi: int, *, normalize_sunday: bool = False) -> tuple[int, ...] | None:
    if not _CRON_FIELD_RE.match(part):
        raise ValueError(f"invalid cron {name} field: {part!r}")
    if part == "*":
        return None
    vals = {
        0 if (normalize_sunday and v == 7) else v
        for seg in part.split(",") for v in _expand_cron_segment(seg, name, lo, hi)
    }
    return tuple(sorted(vals))


_CronExpanded = tuple[
    tuple[int, ...] | None, tuple[int, ...] | None, tuple[int, ...] | None,
    tuple[int, ...] | None, tuple[int, ...] | None,
]


def _validate_cron_expression(expr: str) -> tuple[tuple[str, str, str, str, str], _CronExpanded]:
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError(f"cron expression must have 5 fields (minute hour day month weekday), got: {expr!r}")
    expanded: _CronExpanded = (
        _expand_cron_field(parts[0], "minute", 0, 59),
        _expand_cron_field(parts[1], "hour", 0, 23),
        _expand_cron_field(parts[2], "day-of-month", 1, 31),
        _expand_cron_field(parts[3], "month", 1, 12),
        _expand_cron_field(parts[4], "day-of-week", 0, 7, normalize_sunday=True),
    )
    return (parts[0], parts[1], parts[2], parts[3], parts[4]), expanded


def _resolve_absolute_path(path: Path | str) -> str:
    return os.path.abspath(os.path.expanduser(str(path)))


def _quote_cron_shell_arg(value: str) -> str:
    """Quote a shell argument for crontab(5) across both Apple cron and Cronie."""
    if not value:
        return "''"
    special = {"'": "\"'\"", "\\": "'\\'", "%": r"'\%'"}
    parts: list[str] = []
    buf: list[str] = []
    for ch in value:
        if ch in special:
            if buf:
                parts.append("'" + "".join(buf) + "'")
                buf.clear()
            parts.append(special[ch])
        else:
            buf.append(ch)
    if buf:
        parts.append("'" + "".join(buf) + "'")
    return "".join(parts)


def _validate_schedule_paths(paths: Sequence[str], *, for_cron: bool) -> None:
    for val in paths:
        if "\x00" in val:
            raise ValueError("schedule paths cannot contain NUL bytes")
        if for_cron and ("\n" in val or "\r" in val):
            raise ValueError("cron schedule entries cannot represent paths containing newlines or carriage returns")


def _resolve_schedule_command(binary_path: str | None = None) -> list[str]:
    """Resolve an absolute command argv for cron / launchd without relying on ambient PATH."""
    if binary_path is not None:
        exp = os.path.expanduser(binary_path)
        if os.sep in exp or (os.altsep and os.altsep in exp) or os.path.isfile(exp):
            return [os.path.abspath(exp)]
        return [os.path.abspath(shutil.which(binary_path) or exp)]
    if sys.argv and sys.argv[0]:
        argv0 = os.path.expanduser(sys.argv[0])
        if Path(argv0).name == "job-crawler" and os.path.isfile(argv0):
            return [os.path.abspath(argv0)]
    venv_bin = Path(sys.executable).parent / "job-crawler"
    if venv_bin.is_file():
        return [os.path.abspath(str(venv_bin))]
    if found := shutil.which("job-crawler"):
        return [os.path.abspath(found)]
    return [os.path.abspath(sys.executable), "-m", "job_crawler.cli.app"]


def _build_launchd_schedule_block(
    expr: str, raw_fields: tuple[str, str, str, str, str], expanded: _CronExpanded,
) -> str:
    minute, hour, dom, month, dow = expanded
    if all(f is None for f in expanded):
        return "  <key>StartCalendarInterval</key>\n  <dict/>"

    too_many = (
        f"cron expression {expr!r} expands to more than {_MAX_LAUNCHD_CALENDAR_ENTRIES} "
        "launchd StartCalendarInterval entries; simplify the schedule or use --format cron."
    )

    def _expand(specs: Sequence[tuple[str, tuple[int, ...] | None]]) -> list[dict[str, int]]:
        active = [(k, v) for k, v in specs if v is not None]
        if not active:
            return [{}]
        total = 1
        for _, vals in active:
            total *= len(vals)
            if total > _MAX_LAUNCHD_CALENDAR_ENTRIES:
                raise ValueError(too_many)
        keys = [k for k, _ in active]
        return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*(v for _, v in active))]

    if dom is not None and dow is not None:
        if raw_fields[2].startswith("*") or raw_fields[4].startswith("*"):
            raise ValueError(f"launchd cannot represent stepped-wildcard day intersection in {expr!r}; use --format cron instead.")
        if len(dom) == 1 and len(dow) == 1:
            entries = _expand((("Month", month), ("Day", dom), ("Weekday", dow), ("Hour", hour), ("Minute", minute)))
        else:
            entries = (
                _expand((("Month", month), ("Day", dom), ("Hour", hour), ("Minute", minute)))
                + _expand((("Month", month), ("Weekday", dow), ("Hour", hour), ("Minute", minute)))
            )
            if len(entries) > _MAX_LAUNCHD_CALENDAR_ENTRIES:
                raise ValueError(too_many)
    else:
        entries = _expand((("Month", month), ("Day", dom), ("Weekday", dow), ("Hour", hour), ("Minute", minute)))

    def _render_dict(entry: dict[str, int], ind: str) -> list[str]:
        if not entry:
            return [f"{ind}<dict/>"]
        return [f"{ind}<dict>", *(ln for k, v in entry.items() for ln in (f"{ind}  <key>{k}</key>", f"{ind}  <integer>{v}</integer>")), f"{ind}</dict>"]

    if len(entries) == 1:
        return "\n".join(["  <key>StartCalendarInterval</key>", *_render_dict(entries[0], "  ")])
    return "\n".join(["  <key>StartCalendarInterval</key>", "  <array>", *(ln for e in entries for ln in _render_dict(e, "    ")), "  </array>"])


def build_default_schedule_snippet(
    paths: AppPaths, options: ScheduleOptions,
    *, binary_path: str | None = None, working_dir: Path | str | None = None,
) -> str:
    """Generate a copy-pasteable cron or macOS launchd snippet without touching OS config."""
    fields, expanded = _validate_cron_expression(options.cron_expression)
    cmd_argv = _resolve_schedule_command(binary_path=binary_path)
    abs_cfg = _resolve_absolute_path(paths.config_dir)
    abs_state = _resolve_absolute_path(paths.state_dir)
    abs_log = _resolve_absolute_path(options.log_file if options.log_file is not None else (paths.state_dir / "job-crawler.log"))
    abs_log_dir = os.path.dirname(abs_log) or "/"
    abs_cwd = _resolve_absolute_path(working_dir if working_dir is not None else Path.cwd())
    _validate_schedule_paths([*cmd_argv, abs_cfg, abs_state, abs_log, abs_log_dir, abs_cwd], for_cron=(options.format == "cron"))

    full_args = [*cmd_argv, "--plain", "--config-dir", abs_cfg, "--state-dir", abs_state, "run"]
    if options.format == "cron":
        cmd = " ".join(_quote_cron_shell_arg(a) for a in full_args)
        cron_line = f"cd {_quote_cron_shell_arg(abs_cwd)} && mkdir -p {_quote_cron_shell_arg(abs_log_dir)} && {cmd} >> {_quote_cron_shell_arg(abs_log)} 2>&1"
        return f"# PashasJobAgent scheduled run (paste into `crontab -e`; not installed automatically)\n{' '.join(fields)} {cron_line}"

    interval_block = _build_launchd_schedule_block(options.cron_expression, fields, expanded)
    arg_lines = "\n".join(f"    <string>{xml_escape(a)}</string>" for a in full_args)
    esc_log, esc_cwd = xml_escape(abs_log), xml_escape(abs_cwd)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<!-- Before loading with launchctl, create the parent directory of StandardOutPath / StandardErrorPath if it does not exist. -->\n"
        "<dict>\n"
        f"  <key>Label</key>\n  <string>{_LAUNCHD_LABEL}</string>\n"
        f"  <key>WorkingDirectory</key>\n  <string>{esc_cwd}</string>\n"
        f"  <key>ProgramArguments</key>\n  <array>\n{arg_lines}\n  </array>\n"
        f"{interval_block}\n"
        f"  <key>StandardOutPath</key>\n  <string>{esc_log}</string>\n"
        f"  <key>StandardErrorPath</key>\n  <string>{esc_log}</string>\n"
        "</dict>\n</plist>"
    )


def _make_plain_aware_typer_classes(*, env: Mapping[str, str] | None, is_tty: bool | None) -> tuple[type[TyperGroup], type[TyperCommand]]:
    class _PlainAwareTyperCommand(TyperCommand):
        def format_help(self, ctx: Any, formatter: Any) -> None:
            (super(TyperCommand, self) if _PLAIN_HELP_MODE.get() else super()).format_help(ctx, formatter)

    class _PlainAwareTyperGroup(TyperGroup):
        def format_help(self, ctx: Any, formatter: Any) -> None:
            (super(TyperGroup, self) if _PLAIN_HELP_MODE.get() else super()).format_help(ctx, formatter)

        def main(
            self, args: Sequence[str] | None = None, prog_name: str | None = None,
            complete_var: str | None = None, standalone_mode: bool = True,
            windows_expand_args: bool = True, **extra: Any,
        ) -> Any:
            has_plain, has_no_color = _argv_plain_flags(list(sys.argv[1:]) if args is None else list(args))
            use_plain = should_use_plain(plain_flag=has_plain, no_color_flag=has_no_color, is_tty=is_tty, env=env)
            if use_plain:
                extra["color"] = False
            token = _PLAIN_HELP_MODE.set(use_plain)
            try:
                return typer_core_main(
                    self, args=args, prog_name=prog_name, complete_var=complete_var,
                    standalone_mode=standalone_mode, windows_expand_args=windows_expand_args,
                    rich_markup_mode=None if use_plain else self.rich_markup_mode, **extra,
                )
            finally:
                _PLAIN_HELP_MODE.reset(token)

    return _PlainAwareTyperGroup, _PlainAwareTyperCommand


def _opt_config_dir(panel: str | None = "Global Options", help_text: str = "Override config directory.") -> Any:
    return typer.Option(None, "--config-dir", readable=False, rich_help_panel=panel, help=help_text)


def _opt_state_dir(panel: str | None = "Global Options", help_text: str = "Override state directory.") -> Any:
    return typer.Option(None, "--state-dir", readable=False, rich_help_panel=panel, help=help_text)


def _opt_plain(panel: str | None = "Global Options", help_text: str = "Disable banners and ANSI styling.") -> Any:
    return typer.Option(False, "--plain", rich_help_panel=panel, help=help_text)


def _opt_no_color(panel: str | None = "Global Options", help_text: str = "Disable ANSI color output.") -> Any:
    return typer.Option(False, "--no-color", rich_help_panel=panel, help=help_text)


def create_app(
    services: CLIServices | None = None,
    *, env: Mapping[str, str] | None = None, home: Path | None = None, is_tty: bool | None = None,
) -> typer.Typer:
    """Create a PashasJobAgent Typer CLI application with injectable services."""
    group_cls, command_cls = _make_plain_aware_typer_classes(env=env, is_tty=is_tty)
    cli = typer.Typer(
        name="job-crawler",
        help=f"{BRAND_NAME} — standalone early-career job discovery and verified digest CLI.",
        no_args_is_help=False, pretty_exceptions_enable=False, cls=group_cls,
    )

    def _resolve_context(
        typer_ctx: typer.Context, *, config_dir: Path | None = None, state_dir: Path | None = None,
        plain: bool = False, no_color: bool = False,
    ) -> CLIContext:
        gs = typer_ctx.obj if isinstance(typer_ctx.obj, _GlobalState) else _GlobalState()
        eff_plain_flag, eff_nc = bool(plain or gs.plain), bool(no_color or gs.no_color)
        paths = resolve_paths(
            config_dir=config_dir if config_dir is not None else gs.config_dir,
            state_dir=state_dir if state_dir is not None else gs.state_dir,
            env=env, home=home,
        )
        return CLIContext(
            paths=paths, secrets=load_secrets(paths=paths, env=env, home=home),
            plain=should_use_plain(plain_flag=eff_plain_flag, no_color_flag=eff_nc, is_tty=is_tty, env=env),
            no_color=eff_nc,
            console=build_console(plain=eff_plain_flag, no_color=eff_nc, is_tty=is_tty, env=env),
            err_console=build_console(plain=eff_plain_flag, no_color=eff_nc, is_tty=is_tty, env=env, stderr=True),
            services=services if services is not None else _DEFAULT_SERVICES, env=env, home=home,
        )

    def _fail(cli_ctx: CLIContext, title: str, body: str, *, code: int = 2, exc: Exception | None = None) -> None:
        render_message_panel(cli_ctx.err_console, title, body, level="error", plain=cli_ctx.plain)
        if exc is not None:
            raise typer.Exit(code=code) from exc
        raise typer.Exit(code=code)

    def _banner(cli_ctx: CLIContext) -> None:
        render_banner(cli_ctx.console, _build_banner_metadata(cli_ctx.paths, cli_ctx.secrets), plain=cli_ctx.plain)

    def _version_callback(value: bool) -> None:
        if value:
            typer.echo(f"{BRAND_NAME} {__version__}")
            raise typer.Exit()

    def _launch_tui_app(cli_ctx: CLIContext) -> None:
        if cli_ctx.services.tui_handler is not None:
            cli_ctx.services.tui_handler(cli_ctx)
            return
        from job_crawler.tui.app import launch_tui
        launch_tui(paths=cli_ctx.paths, services=cli_ctx.services, env=cli_ctx.env, home=cli_ctx.home)

    @cli.callback(invoke_without_command=True)
    def _root(
        ctx: typer.Context,
        config_dir: Path | None = _opt_config_dir(None, "Override configuration directory (profile.yaml, sources.yaml)."),
        state_dir: Path | None = _opt_state_dir(None, "Override runtime state directory (jobs.json, deliveries.json)."),
        plain: bool = _opt_plain(None, "Disable banners, spinners, and ANSI styling."),
        no_color: bool = _opt_no_color(None, "Disable ANSI color output (also respects NO_COLOR)."),
        version: bool = typer.Option(False, "--version", callback=_version_callback, is_eager=True, help="Show PashasJobAgent version and exit."),
    ) -> None:
        """PashasJobAgent — launch the interactive TUI or run a CLI subcommand."""
        _ = version
        ctx.obj = _GlobalState(config_dir=config_dir, state_dir=state_dir, plain=plain, no_color=no_color)
        if ctx.invoked_subcommand is None:
            cli_ctx = _resolve_context(ctx)
            if cli_ctx.plain:
                typer.echo(ctx.get_help())
                raise typer.Exit(code=0)
            _launch_tui_app(cli_ctx)

    @cli.command("tui", cls=command_cls)
    def tui_cmd(
        ctx: typer.Context,
        config_dir: Path | None = _opt_config_dir(None, "Override configuration directory (profile.yaml, sources.yaml)."),
        state_dir: Path | None = _opt_state_dir(None, "Override runtime state directory (jobs.json, deliveries.json)."),
    ) -> None:
        """Launch the full-screen interactive PashasJobAgent terminal app."""
        _launch_tui_app(_resolve_context(ctx, config_dir=config_dir, state_dir=state_dir))

    @cli.command("init", cls=command_cls)
    def init_cmd(
        ctx: typer.Context,
        cv: Path | None = typer.Option(None, "--cv", help="Path to CV file (.pdf, .md, or .txt)."),
        non_interactive: bool = typer.Option(False, "--non-interactive", help="Run onboarding without interactive prompts."),
        yes: bool = typer.Option(False, "--yes", "-y", help="Accept suggested defaults automatically."),
        accept_disclosure: bool = typer.Option(False, "--accept-disclosure", help="Confirm pre-LLM CV privacy disclosure in non-interactive mode."),
        countries: list[str] | None = typer.Option(None, "--countries", help="Primary target ISO-2 country codes (comma-separated or repeated)."),
        seniority: list[str] | None = typer.Option(None, "--seniority", help="Target seniority levels (comma-separated or repeated)."),
        delivery: str | None = typer.Option(None, "--delivery", help="Default delivery channel (terminal or telegram)."),
        config_dir: Path | None = _opt_config_dir(),
        state_dir: Path | None = _opt_state_dir(),
        plain: bool = _opt_plain(),
        no_color: bool = _opt_no_color(),
    ) -> None:
        """Run CV onboarding to generate profile.yaml and sources.yaml."""
        cli_ctx = _resolve_context(ctx, config_dir=config_dir, state_dir=state_dir, plain=plain, no_color=no_color)
        _banner(cli_ctx)
        if non_interactive and not accept_disclosure:
            _fail(cli_ctx, "Privacy Disclosure Required", "Pass --accept-disclosure with --non-interactive to confirm sending CV text to the configured LLM.")
        if cv is not None and not cv.is_file():
            _fail(cli_ctx, "Invalid CV Path", f"CV file not found: {cv}")
        try:
            parsed_countries = _parse_countries(countries)
        except ValueError as exc:
            _fail(cli_ctx, "Invalid Country Code", str(exc), exc=exc)
        parsed_delivery: DeliveryChannelType | None = None
        if delivery is not None:
            lowered = delivery.strip().lower()
            if lowered not in {"terminal", "telegram"}:
                _fail(cli_ctx, "Invalid Delivery Channel", f"Unsupported delivery channel {delivery!r}. Choose 'terminal' or 'telegram'.")
            parsed_delivery = cast(DeliveryChannelType, lowered)
        if cli_ctx.services.init_handler is None:
            _fail(cli_ctx, "Service Not Wired", "The onboarding service is not wired into this CLI instance.")

        opts = InitOptions(
            cv_path=cv, non_interactive=non_interactive, yes=yes, accept_disclosure=accept_disclosure,
            countries=parsed_countries, seniority=_parse_seniority(seniority), delivery=parsed_delivery,
        )
        try:
            result = cli_ctx.services.init_handler(cli_ctx, opts)
        except Exception as exc:
            _fail(cli_ctx, "Onboarding Failed", _redact_secrets(str(exc), cli_ctx.secrets), code=1, exc=exc)

        render_summary_panel(cli_ctx.console, "Onboarding Complete", [
            ("Profile", str(result.profile_path)),
            ("Sources", str(result.sources_path)),
            ("Tracks", ", ".join(f"{t.icon} {t.name}" for t in result.profile.tracks)),
            ("Countries", ", ".join(result.profile.all_target_countries()) or "none"),
            ("Delivery", result.profile.delivery.default_channel),
        ], plain=cli_ctx.plain)
        for note in result.notes:
            render_message_panel(cli_ctx.console, "Note", _redact_secrets(note, cli_ctx.secrets), level="info", plain=cli_ctx.plain)

    @cli.command("run", cls=command_cls)
    def run_cmd(
        ctx: typer.Context,
        dry_run: bool = typer.Option(False, "--dry-run", help="Run discovery and ranking without persisting ledger updates or delivering."),
        no_deliver: bool = typer.Option(False, "--no-deliver", help="Update state and show summary without delivering to external channels."),
        terminal: bool = typer.Option(False, "--terminal", help="Render matched job cards in the terminal."),
        strict_coverage: bool = typer.Option(False, "--strict-coverage", help="Fail the run if source coverage falls below profile minimums."),
        max_extractions: int | None = typer.Option(None, "--max-extractions", min=0, help="Override maximum number of LLM posting extractions for this run."),
        jev: bool | None = typer.Option(None, "--jev/--no-jev", help="Enable or disable OpenRouter Jev System One triage for this run."),
        broad_recall: bool | None = typer.Option(None, "--broad-recall/--no-broad-recall", help="Widen discovery queries and relax Stage A keyword filtering for this run."),
        max_triage: int | None = typer.Option(None, "--max-triage", min=1, max=2000, help="Override maximum leads passed to Stage A.5 Jev triage (replaces profile default, 1-2000; use --no-jev to disable)."),
        config_dir: Path | None = _opt_config_dir(),
        state_dir: Path | None = _opt_state_dir(),
        plain: bool = _opt_plain(),
        no_color: bool = _opt_no_color(),
    ) -> None:
        """Discover, verify, rank, and deliver early-career job matches."""
        cli_ctx = _resolve_context(ctx, config_dir=config_dir, state_dir=state_dir, plain=plain, no_color=no_color)
        _banner(cli_ctx)
        if cli_ctx.services.run_handler is None:
            _fail(cli_ctx, "Service Not Wired", "The discovery and pipeline service is not wired into this CLI instance.")

        opts = RunOptions(
            dry_run=dry_run, no_deliver=no_deliver, terminal=terminal, strict_coverage=strict_coverage,
            max_extractions=max_extractions, use_jev=jev, broad_recall=broad_recall, max_triage=max_triage,
        )
        try:
            result = cli_ctx.services.run_handler(cli_ctx, opts)
        except Exception as exc:
            _fail(cli_ctx, "Run Failed", _redact_secrets(str(exc), cli_ctx.secrets), code=1, exc=exc)

        safe_artifact = _sanitize_artifact(result.artifact, cli_ctx.secrets)
        if result.dry_run or dry_run:
            render_message_panel(cli_ctx.console, "Dry Run", "No ledger updates or external deliveries were persisted.", level="info", plain=cli_ctx.plain)
        if result.triage_summary:
            render_message_panel(cli_ctx.console, "Jev Triage Funnel", _redact_secrets(result.triage_summary, cli_ctx.secrets), level="info", plain=cli_ctx.plain)
        if result.jev_warning:
            render_message_panel(cli_ctx.err_console, "Jev Triage Warning", _redact_secrets(result.jev_warning, cli_ctx.secrets), level="warning", plain=cli_ctx.plain)
        if safe_artifact.sources:
            render_source_health(cli_ctx.console, safe_artifact.sources, plain=cli_ctx.plain)
        render_match_summary(cli_ctx.console, safe_artifact, profile=result.profile, plain=cli_ctx.plain)
        if (terminal or result.delivered_via == "terminal") and not result.rendered_terminal:
            render_job_cards(cli_ctx.console, safe_artifact.selected_jobs, profile=result.profile, plain=cli_ctx.plain, plain_digest_text=safe_artifact.message or None)
        if result.delivery_result is not None:
            safe_del = _sanitize_delivery_result(result.delivery_result, cli_ctx.secrets)
            render_delivery_result(cli_ctx.console, safe_del, plain=cli_ctx.plain)
            if not safe_del.delivered:
                raise typer.Exit(code=1)

    @cli.command("deliver", cls=command_cls)
    def deliver_cmd(
        ctx: typer.Context,
        retry: bool = typer.Option(False, "--retry", help="Resume pending or partially sent deliveries from the first unsent chunk."),
        latest: bool = typer.Option(False, "--latest", help="Re-send the latest validated digest."),
        config_dir: Path | None = _opt_config_dir(),
        state_dir: Path | None = _opt_state_dir(),
        plain: bool = _opt_plain(),
        no_color: bool = _opt_no_color(),
    ) -> None:
        """Retry pending/partial deliveries or re-send the latest digest."""
        cli_ctx = _resolve_context(ctx, config_dir=config_dir, state_dir=state_dir, plain=plain, no_color=no_color)
        _banner(cli_ctx)
        if retry and latest:
            _fail(cli_ctx, "Invalid Options", "Choose either --retry or --latest, not both.")
        if cli_ctx.services.deliver_handler is None:
            _fail(cli_ctx, "Service Not Wired", "The delivery service is not wired into this CLI instance.")
        try:
            result = cli_ctx.services.deliver_handler(cli_ctx, DeliverOptions(retry=retry or not latest, latest=latest))
        except Exception as exc:
            _fail(cli_ctx, "Delivery Failed", _redact_secrets(str(exc), cli_ctx.secrets), code=1, exc=exc)
        safe = _sanitize_delivery_result(result, cli_ctx.secrets)
        render_delivery_result(cli_ctx.console, safe, plain=cli_ctx.plain)
        if not safe.delivered:
            raise typer.Exit(code=1)

    @cli.command("doctor", cls=command_cls)
    def doctor_cmd(
        ctx: typer.Context,
        check_network: bool = typer.Option(False, "--check-network", help="Run optional live connectivity checks."),
        config_dir: Path | None = _opt_config_dir(),
        state_dir: Path | None = _opt_state_dir(),
        plain: bool = _opt_plain(),
        no_color: bool = _opt_no_color(),
    ) -> None:
        """Inspect configuration, secret presence, state stores, and connectivity."""
        cli_ctx = _resolve_context(ctx, config_dir=config_dir, state_dir=state_dir, plain=plain, no_color=no_color)
        _banner(cli_ctx)
        if cli_ctx.services.doctor_handler is not None:
            try:
                checks = [
                    DoctorCheck(i.name, i.status, _redact_secrets(i.detail, cli_ctx.secrets))
                    for i in cli_ctx.services.doctor_handler(cli_ctx, check_network)
                ]
            except Exception as exc:
                checks = [DoctorCheck("Diagnostics", "error", _redact_secrets(str(exc), cli_ctx.secrets))]
        else:
            checks = run_builtin_doctor_checks(cli_ctx, check_network=check_network)
        render_doctor_checks(cli_ctx.console, checks, plain=cli_ctx.plain)
        if any(c.status == "error" for c in checks):
            raise typer.Exit(code=1)

    @cli.command("schedule", cls=command_cls)
    def schedule_cmd(
        ctx: typer.Context,
        schedule_format: str = typer.Option("cron", "--format", help="Snippet format: cron or launchd."),
        cron: str = typer.Option("0 8 * * *", "--cron", help="5-field cron expression (default: daily at 08:00)."),
        log_file: Path | None = typer.Option(None, "--log-file", readable=False, help="Override log file path used by the scheduled job."),
        config_dir: Path | None = _opt_config_dir(),
        state_dir: Path | None = _opt_state_dir(),
        plain: bool = _opt_plain(),
        no_color: bool = _opt_no_color(),
    ) -> None:
        """Print copy-pasteable cron or macOS launchd scheduling snippets."""
        cli_ctx = _resolve_context(ctx, config_dir=config_dir, state_dir=state_dir, plain=plain, no_color=no_color)
        fmt = schedule_format.strip().lower()
        if fmt not in {"cron", "launchd"}:
            _fail(cli_ctx, "Invalid Format", f"Unsupported schedule format {schedule_format!r}. Choose 'cron' or 'launchd'.")
        _banner(cli_ctx)
        opts = ScheduleOptions(format=cast(ScheduleFormat, fmt), cron_expression=cron, log_file=log_file)
        try:
            snippet = (
                cli_ctx.services.schedule_handler(cli_ctx, opts)
                if cli_ctx.services.schedule_handler is not None
                else build_default_schedule_snippet(cli_ctx.paths, opts)
            )
        except ValueError as exc:
            _fail(cli_ctx, "Invalid Schedule", _redact_secrets(str(exc), cli_ctx.secrets), exc=exc)

        log_dir = os.path.dirname(_resolve_absolute_path(log_file if log_file is not None else (cli_ctx.paths.state_dir / "job-crawler.log"))) or "/"
        note = (
            "Copy into `crontab -e` (system crontab is never modified automatically)."
            if fmt == "cron"
            else f"Run `mkdir -p {shlex.quote(log_dir)}`, save to ~/Library/LaunchAgents/com.pashasjobagent.job-crawler.plist, and load with `launchctl load`."
        )
        render_snippet(cli_ctx.console, title=f"Schedule Snippet ({fmt})", content=snippet, note=note, plain=cli_ctx.plain)

    return cli


def _install_default_services() -> None:
    from job_crawler.cli.services import build_default_services
    configure_services(build_default_services())


_install_default_services()
app = create_app()


def main() -> None:
    """Console script entrypoint for `job-crawler`."""
    app()


if __name__ == "__main__":
    main()

__all__ = [
    "CLIContext", "CLIServices", "DeliverHandler", "DeliverOptions", "DoctorHandler",
    "DoctorNetworkChecker", "InitHandler", "InitOptions", "InitResult", "RunHandler",
    "RunOptions", "RunResult", "ScheduleFormat", "ScheduleHandler", "ScheduleOptions",
    "TUIHandler", "app", "build_default_schedule_snippet", "configure_services", "create_app",
    "get_default_services", "main", "run_builtin_doctor_checks",
]
