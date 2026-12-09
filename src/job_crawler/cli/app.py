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
    DoctorCheck,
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

_KNOWN_SUBCOMMANDS: frozenset[str] = frozenset(
    {"init", "run", "deliver", "doctor", "schedule", "tui"}
)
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
DoctorNetworkChecker = Callable[
    ["CLIContext", CandidateProfile | None, SourcesConfig | None],
    Sequence[DoctorCheck],
]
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
    """Scan root and subcommand options in argv for `--plain` / `--no-color`.

    Handles Click/Typer's two-level option parsing: a root `--` ends root
    options while still allowing a subcommand and its own options to follow,
    whereas a second `--` inside the subcommand ends subcommand options. Only
    options accepted by the selected subcommand consume a following value.
    """
    has_plain = False
    has_no_color = False
    state: Literal["root", "after_root_sep", "subcommand"] = "root"
    active_subcommand: str | None = None
    skip_next = False

    for token in args:
        if skip_next:
            skip_next = False
            continue

        if state == "root":
            if token == "--":
                state = "after_root_sep"
                continue
            if token in _ROOT_VALUE_OPTIONS:
                skip_next = True
                continue
            if token == "--plain":
                has_plain = True
            elif token == "--no-color":
                has_no_color = True
            elif not token.startswith("-") and token in _KNOWN_SUBCOMMANDS:
                active_subcommand = token
                state = "subcommand"
        elif state == "after_root_sep":
            if token in _KNOWN_SUBCOMMANDS:
                active_subcommand = token
                state = "subcommand"
            else:
                break
        else:
            if token == "--":
                break
            sub_value_opts = _SUBCOMMAND_VALUE_OPTIONS.get(
                active_subcommand or "", _ROOT_VALUE_OPTIONS
            )
            if token in sub_value_opts:
                skip_next = True
                continue
            if token == "--plain":
                has_plain = True
            elif token == "--no-color":
                has_no_color = True

    return has_plain, has_no_color


def _parse_url_endpoint_key(raw: str) -> tuple[str, str, int | None, str] | None:
    """Parse an http(s) URL into a normalized (scheme, host, effective_port, path) key."""
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError:
        return None
    if not parsed.scheme or not parsed.hostname:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return None
    eff_port = port if port is not None else (443 if scheme == "https" else 80)
    return (scheme, parsed.hostname.lower(), eff_port, parsed.path.rstrip("/"))


def _redact_secrets(text: str, secrets: SecretsConfig, *, whole_url: bool = False) -> str:
    """Redact all configured secret values and embedded URL credentials from output text."""
    if not text:
        return text

    sensitive: list[str] = []
    for raw in (
        secrets.get_openai_api_key(),
        secrets.get_openrouter_api_key(),
        secrets.get_brave_api_key(),
        secrets.get_telegram_bot_token(),
        secrets.telegram_chat_id,
    ):
        if raw:
            sensitive.append(raw)

    jev_endpoint_key: tuple[str, str, int | None, str] | None = None
    malformed_jev_url: str | None = None
    if secrets.openai_base_url:
        raw_url = secrets.openai_base_url.strip()
        try:
            parsed = urlsplit(raw_url)
            _ = parsed.port
            if parsed.username:
                sensitive.append(parsed.username)
            if parsed.password:
                sensitive.append(parsed.password)
            if parsed.query:
                sensitive.append(parsed.query)
                for _k, v in parse_qsl(parsed.query, keep_blank_values=False):
                    if v:
                        sensitive.append(v)
        except ValueError:
            sensitive.append(raw_url)
            if "?" in raw_url:
                query_part = raw_url.split("?", 1)[1].split("#", 1)[0]
                if query_part:
                    sensitive.append(query_part)
                    for _k, v in parse_qsl(query_part, keep_blank_values=False):
                        if v:
                            sensitive.append(v)

    if secrets.jev_api_url:
        raw_jev = secrets.jev_api_url.strip()
        jev_endpoint_key = _parse_url_endpoint_key(raw_jev)
        if jev_endpoint_key is None and raw_jev:
            malformed_jev_url = raw_jev

    # Replace configured secret literals BEFORE rewriting generic URL userinfo.
    redacted = text
    if jev_endpoint_key is not None or malformed_jev_url is not None:
        if whole_url:
            stripped_whole = redacted.strip()
            if (
                jev_endpoint_key is not None
                and _parse_url_endpoint_key(stripped_whole) == jev_endpoint_key
            ) or (malformed_jev_url is not None and stripped_whole == malformed_jev_url):
                return "[REDACTED]"
        else:
            def _matches_jev_candidate(candidate: str) -> bool:
                if jev_endpoint_key is not None:
                    return _parse_url_endpoint_key(candidate) == jev_endpoint_key
                return malformed_jev_url is not None and candidate == malformed_jev_url

            def _redact_jev_url_match(match: re.Match[str], source_line: str) -> str:
                token = match.group(0)
                if _matches_jev_candidate(token):
                    return "[REDACTED]"
                # When wrapped in single quotes (e.g. endpoint='https://.../secret';),
                # recognize the matching closing quote even when followed by prose `;` or `,`.
                if match.start() > 0 and source_line[match.start() - 1] == "'":
                    quote_idx = token.rfind("'")
                    while quote_idx > 0:
                        trailing_after_quote = token[quote_idx + 1 :]
                        if all(ch in ".,:;!?)]" for ch in trailing_after_quote):
                            if _matches_jev_candidate(token[:quote_idx]):
                                return f"[REDACTED]{token[quote_idx:]}"
                        quote_idx = token.rfind("'", 0, quote_idx)
                end = len(token)
                while end > 0 and token[end - 1] in _TRAILING_PROSE_URL_CHARS:
                    end -= 1
                    candidate = token[:end]
                    if _matches_jev_candidate(candidate):
                        return f"[REDACTED]{token[end:]}"
                return token

            # Handle standalone digest link lines (`🔗 <url>`) as whole URLs first so
            # valid URL characters at the end of a job link are never trimmed as prose.
            def _redact_digest_link_line(match: re.Match[str]) -> str:
                prefix, url_part, suffix = match.group(1), match.group(2), match.group(3)
                if _matches_jev_candidate(url_part):
                    return f"{prefix}[REDACTED]{suffix}"
                return match.group(0)

            lines = redacted.splitlines(keepends=True)
            out_lines: list[str] = []
            for line in lines:
                if _DIGEST_LINK_LINE_RE.match(line):
                    out_lines.append(_DIGEST_LINK_LINE_RE.sub(_redact_digest_link_line, line, count=1))
                else:
                    out_lines.append(
                        _URL_TOKEN_RE.sub(lambda m, ln=line: _redact_jev_url_match(m, ln), line)
                    )
            redacted = "".join(out_lines)
    for token in sorted({s for s in sensitive if s}, key=len, reverse=True):
        redacted = redacted.replace(token, "[REDACTED]")
    redacted = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", redacted)
    return redacted


def _sanitize_delivery_result(result: DeliveryResult, secrets: SecretsConfig) -> DeliveryResult:
    """Return a copy of DeliveryResult with any configured secrets redacted from error text."""
    if result.error is None:
        return result
    safe_error = _redact_secrets(result.error, secrets)
    if safe_error == result.error:
        return result
    return result.model_copy(update={"error": safe_error})


def _sanitize_artifact(artifact: DigestArtifact, secrets: SecretsConfig) -> DigestArtifact:
    """Redact configured credentials from source warnings, coverage warnings, jobs, and digest text."""
    safe_sources = tuple(
        attempt.model_copy(update={"warning": _redact_secrets(attempt.warning, secrets)})
        if attempt.warning is not None
        else attempt
        for attempt in artifact.sources
    )
    safe_warnings = tuple(
        _redact_secrets(warning, secrets) for warning in artifact.coverage_warnings
    )
    safe_jobs = tuple(
        job.model_copy(
            update={
                "title": _redact_secrets(job.title, secrets),
                "company": _redact_secrets(job.company, secrets),
                "location": _redact_secrets(job.location, secrets),
                "url": _redact_secrets(job.url, secrets, whole_url=True),
                "alternate_urls": tuple(
                    _redact_secrets(u, secrets, whole_url=True) for u in job.alternate_urls
                ),
                "lane": _redact_secrets(job.lane, secrets),
                "seniority": _redact_secrets(job.seniority, secrets),
                "signals": tuple(_redact_secrets(s, secrets) for s in job.signals),
                "why": _redact_secrets(job.why, secrets) if job.why is not None else None,
                "posted_at": (
                    _redact_secrets(job.posted_at, secrets)
                    if job.posted_at is not None
                    else None
                ),
                "deadline": (
                    _redact_secrets(job.deadline, secrets)
                    if job.deadline is not None
                    else None
                ),
                "work_authorization": (
                    _redact_secrets(job.work_authorization, secrets)
                    if job.work_authorization is not None
                    else None
                ),
                "language_requirement": (
                    _redact_secrets(job.language_requirement, secrets)
                    if job.language_requirement is not None
                    else None
                ),
                "compensation": (
                    _redact_secrets(job.compensation, secrets)
                    if job.compensation is not None
                    else None
                ),
                "compensation_source_url": (
                    _redact_secrets(job.compensation_source_url, secrets, whole_url=True)
                    if job.compensation_source_url is not None
                    else None
                ),
                "source": (
                    _redact_secrets(job.source, secrets)
                    if job.source is not None
                    else None
                ),
            }
        )
        for job in artifact.selected_jobs
    )
    safe_selected_urls = tuple(
        _redact_secrets(u, secrets, whole_url=True) for u in artifact.selected_urls
    )
    safe_message = _redact_secrets(artifact.message, secrets)
    return artifact.model_copy(
        update={
            "sources": safe_sources,
            "coverage_warnings": safe_warnings,
            "selected_urls": safe_selected_urls,
            "selected_jobs": safe_jobs,
            "message": safe_message,
        }
    )


def _split_csv_tokens(raw_values: Sequence[str] | None) -> tuple[str, ...]:
    if not raw_values:
        return ()
    tokens: list[str] = []
    seen: set[str] = set()
    for entry in raw_values:
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                tokens.append(cleaned)
    return tuple(tokens)


def _parse_countries(raw_values: Sequence[str] | None) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    for token in _split_csv_tokens(raw_values):
        code = normalize_country_code(token, strict=True)
        if code not in seen:
            seen.add(code)
            normalized.append(code)
    return tuple(normalized)


def _parse_seniority(raw_values: Sequence[str] | None) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    for token in _split_csv_tokens(raw_values):
        lowered = token.lower()
        if lowered not in seen:
            seen.add(lowered)
            normalized.append(lowered)
    return tuple(normalized)


def _validate_http_hostname(hostname: str) -> tuple[bool, bool]:
    """Return (is_valid, is_ipv6) for a parsed URL hostname."""
    if not hostname or any(ch.isspace() or ord(ch) < 32 for ch in hostname):
        return False, False
    try:
        addr = ipaddress.ip_address(hostname)
        return True, isinstance(addr, ipaddress.IPv6Address)
    except ValueError:
        pass

    candidate = hostname[:-1] if hostname.endswith(".") else hostname
    if not candidate or len(candidate) > 253:
        return False, False
    labels = candidate.split(".")
    if any(not _HOSTNAME_LABEL_RE.match(label) for label in labels):
        return False, False
    return True, False


def _inspect_openai_endpoint(raw_url: str | None) -> tuple[str | None, str | None]:
    """Validate OPENAI_BASE_URL as an HTTP(S) endpoint and return (safe_display, error_msg).

    Validates the full authority after removing userinfo so trailing bracket text
    (e.g. `[::1]suffix:443`) and explicit empty ports (e.g. `example.com:`) are
    rejected. Never includes credentials, query strings, or the raw malformed URL.
    """
    if not raw_url:
        return None, None
    cleaned = raw_url.strip()
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return (
            None,
            "Invalid OPENAI_BASE_URL (must not contain whitespace or control characters).",
        )
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return (
            None,
            "Invalid OPENAI_BASE_URL (malformed URL; must be http(s)://host[:port]).",
        )
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return (
            None,
            "Invalid OPENAI_BASE_URL (must use http or https with a valid hostname).",
        )

    hostport = parsed.netloc.rsplit("@", 1)[-1]
    if not hostport:
        return (
            None,
            "Invalid OPENAI_BASE_URL (missing hostname).",
        )

    port: int | None = None
    if hostport.startswith("["):
        close_idx = hostport.find("]")
        if close_idx == -1:
            return (
                None,
                "Invalid OPENAI_BASE_URL (unclosed IPv6 bracket).",
            )
        host = hostport[1:close_idx]
        rest = hostport[close_idx + 1 :]
        if rest:
            if not rest.startswith(":"):
                return (
                    None,
                    "Invalid OPENAI_BASE_URL (unexpected characters after IPv6 bracket).",
                )
            port_str = rest[1:]
            if not port_str or not port_str.isascii() or not port_str.isdigit():
                return (
                    None,
                    "Invalid OPENAI_BASE_URL (port must be a numeric value between 1 and 65535).",
                )
            port = int(port_str)
            if not (1 <= port <= 65535):
                return (
                    None,
                    "Invalid OPENAI_BASE_URL (port must be between 1 and 65535).",
                )
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            return (
                None,
                "Invalid OPENAI_BASE_URL (invalid IPv6 address inside brackets).",
            )
        if not isinstance(addr, ipaddress.IPv6Address):
            return (
                None,
                "Invalid OPENAI_BASE_URL (bracketed host must be an IPv6 address).",
            )
        host_display = f"[{host}]"
    else:
        if "[" in hostport or "]" in hostport:
            return (
                None,
                "Invalid OPENAI_BASE_URL (unexpected bracket in hostname).",
            )
        if ":" in hostport:
            if hostport.count(":") > 1:
                return (
                    None,
                    "Invalid OPENAI_BASE_URL (malformed host:port; wrap IPv6 addresses in brackets).",
                )
            host, port_str = hostport.split(":", 1)
            if not port_str or not port_str.isascii() or not port_str.isdigit():
                return (
                    None,
                    "Invalid OPENAI_BASE_URL (port must be a numeric value between 1 and 65535).",
                )
            port = int(port_str)
            if not (1 <= port <= 65535):
                return (
                    None,
                    "Invalid OPENAI_BASE_URL (port must be between 1 and 65535).",
                )
        else:
            host = hostport
        valid_host, is_ipv6 = _validate_http_hostname(host)
        if not valid_host or is_ipv6:
            return (
                None,
                "Invalid OPENAI_BASE_URL (hostname is not a valid domain or IP address).",
            )
        host_display = host

    port_suffix = f":{port}" if port is not None else ""
    return f"{parsed.scheme}://{host_display}{port_suffix}", None


def _try_load_profile_quietly(paths: AppPaths) -> CandidateProfile | None:
    try:
        if not paths.profile_path.is_file():
            return None
        return load_profile(paths.profile_path)
    except (ConfigError, OSError):
        return None


def _build_banner_metadata(
    paths: AppPaths,
    secrets: SecretsConfig,
    profile: CandidateProfile | None = None,
) -> BannerMetadata:
    loaded = profile if profile is not None else _try_load_profile_quietly(paths)
    delivery_mode = loaded.delivery.default_channel if loaded is not None else "terminal"
    return BannerMetadata(
        version=__version__,
        config_path=paths.config_dir,
        llm_model=secrets.openai_model,
        delivery_mode=delivery_mode,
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


def _inspect_ledger(path: Path) -> DoctorCheck:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return DoctorCheck(
            name="Ledger (jobs.json)",
            status="skip",
            detail=f"Not created yet ({path}); will be initialized on first run.",
        )
    except OSError as exc:
        return DoctorCheck(
            name="Ledger (jobs.json)",
            status="error",
            detail=f"Inaccessible at {path}: {exc}",
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return DoctorCheck(
            name="Ledger (jobs.json)",
            status="error",
            detail=f"Inaccessible or invalid JSON at {path}: {exc}",
        )
    if not isinstance(raw, dict):
        return DoctorCheck(
            name="Ledger (jobs.json)",
            status="error",
            detail=f"Expected a JSON object in {path}.",
        )

    jobs_map = raw.get("jobs")
    if not isinstance(jobs_map, dict):
        return DoctorCheck(
            name="Ledger (jobs.json)",
            status="error",
            detail=f"Expected v2 ledger with a 'jobs' mapping in {path}.",
        )

    total = 0
    pending = 0
    for key, value in jobs_map.items():
        if not isinstance(value, dict):
            return DoctorCheck(
                name="Ledger (jobs.json)",
                status="error",
                detail=f"Malformed ledger entry for {key!r} in {path}: expected a JSON object.",
            )
        try:
            record = LedgerRecord.model_validate(value)
        except ValidationError as exc:
            first_err = exc.errors()[0]["msg"] if exc.errors() else str(exc)
            return DoctorCheck(
                name="Ledger (jobs.json)",
                status="error",
                detail=f"Invalid ledger record for {key!r} in {path}: {first_err}",
            )
        total += 1
        if record.status == "pending_delivery":
            pending += 1

    if pending > 0:
        return DoctorCheck(
            name="Ledger (jobs.json)",
            status="warn",
            detail=f"{total} records ({pending} pending_delivery); run 'job-crawler deliver --retry'.",
        )
    return DoctorCheck(
        name="Ledger (jobs.json)",
        status="ok",
        detail=f"{total} records loaded from {path}.",
    )


def _inspect_delivery_store(path: Path) -> DoctorCheck:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return DoctorCheck(
            name="Delivery store (deliveries.json)",
            status="skip",
            detail=f"Not created yet ({path}).",
        )
    except OSError as exc:
        return DoctorCheck(
            name="Delivery store (deliveries.json)",
            status="error",
            detail=f"Inaccessible at {path}: {exc}",
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return DoctorCheck(
            name="Delivery store (deliveries.json)",
            status="error",
            detail=f"Inaccessible or invalid JSON at {path}: {exc}",
        )

    records: list[object]
    if isinstance(raw, list):
        records = raw
    elif isinstance(raw, dict):
        candidate = raw.get("deliveries")
        if candidate is None:
            candidate = raw.get("records")
        if isinstance(candidate, list):
            records = candidate
        elif isinstance(candidate, dict):
            records = list(candidate.values())
        else:
            return DoctorCheck(
                name="Delivery store (deliveries.json)",
                status="error",
                detail=f"Unexpected delivery store structure at {path}.",
            )
    else:
        return DoctorCheck(
            name="Delivery store (deliveries.json)",
            status="error",
            detail=f"Expected a JSON list or object in {path}.",
        )

    incomplete = 0
    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            return DoctorCheck(
                name="Delivery store (deliveries.json)",
                status="error",
                detail=f"Malformed delivery record at index {idx} in {path}: expected a JSON object.",
            )
        try:
            record = DeliveryRecord.model_validate(item)
        except ValidationError as exc:
            first_err = exc.errors()[0]["msg"] if exc.errors() else str(exc)
            return DoctorCheck(
                name="Delivery store (deliveries.json)",
                status="error",
                detail=f"Invalid delivery record at index {idx} in {path}: {first_err}",
            )
        if record.status in {"pending", "partially_sent", "failed"}:
            incomplete += 1

    if incomplete > 0:
        return DoctorCheck(
            name="Delivery store (deliveries.json)",
            status="warn",
            detail=(
                f"{len(records)} deliveries ({incomplete} pending/partial/failed); "
                "run 'job-crawler deliver --retry'."
            ),
        )
    return DoctorCheck(
        name="Delivery store (deliveries.json)",
        status="ok",
        detail=f"{len(records)} deliveries tracked at {path}.",
    )


def run_builtin_doctor_checks(
    cli_ctx: CLIContext,
    *,
    check_network: bool = False,
) -> list[DoctorCheck]:
    """Run local configuration, secret-presence, state-store, and optional network checks.

    Never prints or exposes raw secret values.
    """
    checks: list[DoctorCheck] = []
    paths = cli_ctx.paths
    secrets = cli_ctx.secrets

    profile: CandidateProfile | None = None
    try:
        profile = load_profile(paths.profile_path)
        countries = ", ".join(profile.all_target_countries()) or "none"
        checks.append(
            DoctorCheck(
                name="profile.yaml",
                status="ok",
                detail=(
                    f"{len(profile.tracks)} track(s), countries=[{countries}], "
                    f"default delivery={profile.delivery.default_channel}"
                ),
            )
        )
    except ConfigError as exc:
        if _is_missing_path_error(exc, paths.profile_path):
            checks.append(
                DoctorCheck(
                    name="profile.yaml",
                    status="error",
                    detail=f"Missing at {paths.profile_path} — run 'job-crawler init'.",
                )
            )
        else:
            checks.append(
                DoctorCheck(
                    name="profile.yaml",
                    status="error",
                    detail=_redact_secrets(str(exc), secrets),
                )
            )

    sources: SourcesConfig | None = None
    try:
        sources = load_sources(paths.sources_path)
        enabled: list[str] = []
        if sources.bindeleddet.enabled:
            enabled.append("bindeleddet")
        if sources.finn.enabled:
            enabled.append("finn")
        if sources.greenhouse.enabled:
            enabled.append(f"greenhouse({len(sources.greenhouse.boards)})")
        if sources.lever.enabled:
            enabled.append(f"lever({len(sources.lever.boards)})")
        if sources.brave_search.enabled:
            enabled.append("brave_search")
        if sources.linkedin_staging.enabled:
            enabled.append("linkedin_staging")
        summary = ", ".join(enabled) if enabled else "none enabled"
        checks.append(
            DoctorCheck(
                name="sources.yaml",
                status="ok",
                detail=f"Valid ({summary}).",
            )
        )
    except ConfigError as exc:
        if _is_missing_path_error(exc, paths.sources_path):
            checks.append(
                DoctorCheck(
                    name="sources.yaml",
                    status="error",
                    detail=f"Missing at {paths.sources_path} — run 'job-crawler init'.",
                )
            )
        else:
            checks.append(
                DoctorCheck(
                    name="sources.yaml",
                    status="error",
                    detail=_redact_secrets(str(exc), secrets),
                )
            )

    env_paths = candidate_env_files(paths=paths, env=cli_ctx.env, home=cli_ctx.home)
    existing_env_files: list[str] = []
    inaccessible_env_files: list[str] = []
    for env_path in env_paths:
        try:
            st = os.stat(env_path)
        except FileNotFoundError:
            continue
        except OSError:
            inaccessible_env_files.append(str(env_path))
            continue
        if stat.S_ISREG(st.st_mode):
            existing_env_files.append(str(env_path))

    if inaccessible_env_files:
        checks.append(
            DoctorCheck(
                name=".env files",
                status="warn",
                detail=f"Could not inspect {', '.join(inaccessible_env_files)} (permission error).",
            )
        )
    elif existing_env_files:
        checks.append(
            DoctorCheck(
                name=".env files",
                status="ok",
                detail=f"Loaded from {', '.join(existing_env_files)}.",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name=".env files",
                status="skip",
                detail="No .env file found (using process environment variables only).",
            )
        )

    effective_base = secrets.effective_llm_base_url()
    endpoint_display, endpoint_error = _inspect_openai_endpoint(secrets.openai_base_url)
    effective_display, _ = _inspect_openai_endpoint(effective_base)
    if secrets.has_llm:
        key_name = (
            "OPENROUTER_API_KEY"
            if secrets.uses_openrouter and secrets.has_openrouter
            else "OPENAI_API_KEY"
        )
        display_ep = endpoint_display or effective_display
        endpoint_note = f", endpoint={display_ep}" if display_ep else ""
        checks.append(
            DoctorCheck(
                name=key_name,
                status="ok",
                detail=f"Configured (model={secrets.openai_model}{endpoint_note}).",
            )
        )
    else:
        key_name = "OPENROUTER_API_KEY" if secrets.uses_openrouter else "OPENAI_API_KEY"
        checks.append(
            DoctorCheck(
                name=key_name,
                status="error",
                detail=f"Missing — set {key_name} (or OPENAI_API_KEY) in .env or environment.",
            )
        )

    if endpoint_error is not None:
        checks.append(
            DoctorCheck(
                name="OPENAI_BASE_URL",
                status="error",
                detail=endpoint_error,
            )
        )

    jev_url_error: str | None = None
    if secrets.jev_api_url:
        from job_crawler.llm.jev_client import JevError, _validate_jev_api_url

        try:
            _validate_jev_api_url(secrets.jev_api_url)
        except JevError as exc:
            jev_url_error = str(exc)
            checks.append(
                DoctorCheck(
                    name="JEV_API_URL",
                    status="error",
                    detail=jev_url_error,
                )
            )

    jev_enabled_in_profile = profile is not None and profile.jev.enabled
    jev_profile_cap = profile.jev.max_triage_leads if profile is not None else 300
    jev_model = secrets.effective_jev_model(profile.jev.model if profile is not None else None)
    if jev_url_error is not None:
        checks.append(
            DoctorCheck(
                name="Jev triage (OpenRouter)",
                status="error",
                detail="Unavailable — fix invalid JEV_API_URL configuration before enabling Jev.",
            )
        )
    elif secrets.has_jev:
        if jev_profile_cap == 0:
            checks.append(
                DoctorCheck(
                    name="Jev triage (OpenRouter)",
                    status="warn",
                    detail=(
                        f"Configured (model={jev_model}), but disabled by profile.jev.max_triage_leads=0 "
                        "(triage requires a positive cap; pass --max-triage N or raise max_triage_leads)."
                    ),
                )
            )
        else:
            mode_note = (
                f"enabled in profile, cap={jev_profile_cap}"
                if jev_enabled_in_profile
                else "ready via --jev or profile.jev.enabled"
            )
            checks.append(
                DoctorCheck(
                    name="Jev triage (OpenRouter)",
                    status="ok",
                    detail=f"Configured (model={jev_model}, {mode_note}).",
                )
            )
    elif jev_enabled_in_profile and jev_profile_cap > 0:
        checks.append(
            DoctorCheck(
                name="Jev triage (OpenRouter)",
                status="warn",
                detail="profile.jev.enabled is true, but OPENROUTER_API_KEY is not set (triage will be skipped).",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name="Jev triage (OpenRouter)",
                status="skip",
                detail="Not configured (optional; set OPENROUTER_API_KEY to enable Jev triage).",
            )
        )

    if secrets.has_brave:
        checks.append(
            DoctorCheck(
                name="BRAVE_API_KEY",
                status="ok",
                detail="Configured (web search discovery enabled).",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name="BRAVE_API_KEY",
                status="skip",
                detail="Not set (optional; Brave web search will be skipped).",
            )
        )

    require_telegram = (
        profile is not None and profile.delivery.default_channel == "telegram"
    )
    has_token = secrets.telegram_bot_token is not None
    has_chat_id = bool(secrets.telegram_chat_id)
    if secrets.has_telegram:
        checks.append(
            DoctorCheck(
                name="Telegram credentials",
                status="ok",
                detail="TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are configured.",
            )
        )
    elif has_token != has_chat_id:
        missing_var = "TELEGRAM_CHAT_ID" if has_token else "TELEGRAM_BOT_TOKEN"
        checks.append(
            DoctorCheck(
                name="Telegram credentials",
                status="error" if require_telegram else "warn",
                detail=f"Incomplete — {missing_var} is missing.",
            )
        )
    elif require_telegram:
        checks.append(
            DoctorCheck(
                name="Telegram credentials",
                status="error",
                detail="Missing — set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID for Telegram delivery.",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name="Telegram credentials",
                status="skip",
                detail="Not set (not required when default delivery is terminal).",
            )
        )

    checks.append(_inspect_ledger(paths.ledger_path))
    checks.append(_inspect_delivery_store(paths.deliveries_path))

    if check_network:
        if cli_ctx.services.doctor_network_checker is not None:
            try:
                net_checks = cli_ctx.services.doctor_network_checker(
                    cli_ctx, profile, sources
                )
                for item in net_checks:
                    checks.append(
                        DoctorCheck(
                            name=item.name,
                            status=item.status,
                            detail=_redact_secrets(item.detail, secrets),
                        )
                    )
            except Exception as exc:
                checks.append(
                    DoctorCheck(
                        name="Network connectivity",
                        status="error",
                        detail=f"Network check failed ({type(exc).__name__}): {_redact_secrets(str(exc), secrets)}",
                    )
                )
        else:
            checks.append(
                DoctorCheck(
                    name="Network connectivity",
                    status="skip",
                    detail="Live network check hook is not configured in this build.",
                )
            )

    return checks


def _expand_cron_segment(segment: str, name: str, lo: int, hi: int) -> list[int]:
    if not segment:
        raise ValueError(f"empty segment in cron {name} field")

    step = 1
    if "/" in segment:
        base, sep, step_str = segment.partition("/")
        if "/" in step_str or not sep or not step_str.isdigit():
            raise ValueError(f"invalid step in cron {name} field: {segment!r}")
        step = int(step_str)
        if step < 1 or step > (hi - lo + 1):
            raise ValueError(f"cron {name} step out of range: {step}")
    else:
        base = segment

    if base == "*":
        return list(range(lo, hi + 1, step))
    if "-" in base:
        start_s, _, end_s = base.partition("-")
        if "-" in end_s or not start_s.isdigit() or not end_s.isdigit():
            raise ValueError(f"invalid range in cron {name} field: {segment!r}")
        start, end = int(start_s), int(end_s)
        if not (lo <= start <= hi and lo <= end <= hi) or start > end:
            raise ValueError(f"cron {name} range out of bounds ({lo}-{hi}): {segment!r}")
        return list(range(start, end + 1, step))
    if not base.isdigit():
        raise ValueError(f"invalid value in cron {name} field: {segment!r}")
    val = int(base)
    if not (lo <= val <= hi):
        raise ValueError(f"cron {name} out of range ({lo}-{hi}): {val}")
    if "/" in segment:
        return list(range(val, hi + 1, step))
    return [val]


def _expand_cron_field(
    part: str,
    name: str,
    lo: int,
    hi: int,
    *,
    normalize_sunday: bool = False,
) -> tuple[int, ...] | None:
    if not _CRON_FIELD_RE.match(part):
        raise ValueError(f"invalid cron {name} field: {part!r}")
    if part == "*":
        return None
    values: set[int] = set()
    for segment in part.split(","):
        for val in _expand_cron_segment(segment, name, lo, hi):
            values.add(0 if (normalize_sunday and val == 7) else val)
    return tuple(sorted(values))


def _validate_cron_expression(
    expr: str,
) -> tuple[
    tuple[str, str, str, str, str],
    tuple[
        tuple[int, ...] | None,
        tuple[int, ...] | None,
        tuple[int, ...] | None,
        tuple[int, ...] | None,
        tuple[int, ...] | None,
    ],
]:
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError(
            f"cron expression must have 5 fields (minute hour day month weekday), got: {expr!r}"
        )
    expanded = (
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
    """Quote a shell argument for crontab(5) across both Apple cron and Cronie.

    Adjacent single-quoted fragments keep every literal backslash isolated from
    neighboring backslashes (preventing Apple cron's `\\\\` collapse) and from
    `%` escapes (preventing `\\\\%` from exposing an unescaped `%`).
    """
    if not value:
        return "''"

    parts: list[str] = []
    buf: list[str] = []

    def _flush() -> None:
        if buf:
            parts.append("'" + "".join(buf) + "'")
            buf.clear()

    for ch in value:
        if ch == "'":
            _flush()
            parts.append("\"'\"")
        elif ch == "\\":
            _flush()
            parts.append("'\\'")
        elif ch == "%":
            _flush()
            parts.append(r"'\%'")
        else:
            buf.append(ch)
    _flush()
    return "".join(parts)


def _validate_schedule_paths(
    paths: Sequence[str],
    *,
    for_cron: bool,
) -> None:
    for value in paths:
        if "\x00" in value:
            raise ValueError("schedule paths cannot contain NUL bytes")
        if for_cron and ("\n" in value or "\r" in value):
            raise ValueError(
                "cron schedule entries cannot represent paths containing newlines or carriage returns"
            )


def _resolve_schedule_command(binary_path: str | None = None) -> list[str]:
    """Resolve an absolute command argv for cron / launchd without relying on ambient PATH."""
    if binary_path is not None:
        expanded = os.path.expanduser(binary_path)
        if os.sep in expanded or (os.altsep and os.altsep in expanded) or os.path.isfile(expanded):
            return [os.path.abspath(expanded)]
        found = shutil.which(binary_path)
        if found:
            return [os.path.abspath(found)]
        return [os.path.abspath(expanded)]

    if sys.argv and sys.argv[0]:
        argv0 = os.path.expanduser(sys.argv[0])
        if Path(argv0).name == "job-crawler" and os.path.isfile(argv0):
            return [os.path.abspath(argv0)]

    venv_bin = Path(sys.executable).parent / "job-crawler"
    if venv_bin.is_file():
        return [os.path.abspath(str(venv_bin))]

    found_on_path = shutil.which("job-crawler")
    if found_on_path:
        return [os.path.abspath(found_on_path)]

    return [os.path.abspath(sys.executable), "-m", "job_crawler.cli.app"]


def _build_launchd_schedule_block(
    expr: str,
    raw_fields: tuple[str, str, str, str, str],
    expanded: tuple[
        tuple[int, ...] | None,
        tuple[int, ...] | None,
        tuple[int, ...] | None,
        tuple[int, ...] | None,
        tuple[int, ...] | None,
    ],
) -> str:
    minute, hour, dom, month, dow = expanded
    dom_raw, dow_raw = raw_fields[2], raw_fields[4]

    # Every-minute (* * * * *) aligns to the clock minute using an empty StartCalendarInterval dict.
    if minute is None and hour is None and dom is None and month is None and dow is None:
        return "  <key>StartCalendarInterval</key>\n  <dict/>"

    def _expand_dict_entries(
        field_specs: Sequence[tuple[str, tuple[int, ...] | None]],
    ) -> list[dict[str, int]]:
        active = [(k, v) for k, v in field_specs if v is not None]
        if not active:
            return [{}]
        total = 1
        for _, vals in active:
            total *= len(vals)
            if total > _MAX_LAUNCHD_CALENDAR_ENTRIES:
                raise ValueError(
                    f"cron expression {expr!r} expands to more than {_MAX_LAUNCHD_CALENDAR_ENTRIES} "
                    "launchd StartCalendarInterval entries; simplify the schedule or use --format cron."
                )
        keys = [k for k, _ in active]
        return [
            dict(zip(keys, combo, strict=True))
            for combo in itertools.product(*(vals for _, vals in active))
        ]

    # In Vixie/Apple cron, when both day-of-month and day-of-week are non-wildcard:
    # - If EITHER field starts with `*` (e.g. `0 8 */2 * 1` or `0 8 1 * */2`), cron
    #   intersects DOM AND DOW, which launchd StartCalendarInterval cannot express.
    # - Otherwise (neither starts with `*`, e.g. `0 8 1 * 1`), cron unions DOM OR DOW,
    #   matching launchd.plist(5) when Day and Weekday appear together.
    if dom is not None and dow is not None:
        if dom_raw.startswith("*") or dow_raw.startswith("*"):
            raise ValueError(
                f"launchd cannot represent stepped-wildcard day intersection in {expr!r}; "
                "use --format cron instead."
            )
        if len(dom) == 1 and len(dow) == 1:
            entries = _expand_dict_entries(
                (
                    ("Month", month),
                    ("Day", dom),
                    ("Weekday", dow),
                    ("Hour", hour),
                    ("Minute", minute),
                )
            )
        else:
            dom_entries = _expand_dict_entries(
                (
                    ("Month", month),
                    ("Day", dom),
                    ("Hour", hour),
                    ("Minute", minute),
                )
            )
            dow_entries = _expand_dict_entries(
                (
                    ("Month", month),
                    ("Weekday", dow),
                    ("Hour", hour),
                    ("Minute", minute),
                )
            )
            entries = dom_entries + dow_entries
            if len(entries) > _MAX_LAUNCHD_CALENDAR_ENTRIES:
                raise ValueError(
                    f"cron expression {expr!r} expands to more than {_MAX_LAUNCHD_CALENDAR_ENTRIES} "
                    "launchd StartCalendarInterval entries; simplify the schedule or use --format cron."
                )
    else:
        entries = _expand_dict_entries(
            (
                ("Month", month),
                ("Day", dom),
                ("Weekday", dow),
                ("Hour", hour),
                ("Minute", minute),
            )
        )

    def _render_dict(entry: dict[str, int], indent: str) -> list[str]:
        if not entry:
            return [f"{indent}<dict/>"]
        lines = [f"{indent}<dict>"]
        for key, val in entry.items():
            lines.append(f"{indent}  <key>{key}</key>")
            lines.append(f"{indent}  <integer>{val}</integer>")
        lines.append(f"{indent}</dict>")
        return lines

    if len(entries) == 1:
        lines = ["  <key>StartCalendarInterval</key>", *_render_dict(entries[0], "  ")]
        return "\n".join(lines)

    lines = ["  <key>StartCalendarInterval</key>", "  <array>"]
    for entry in entries:
        lines.extend(_render_dict(entry, "    "))
    lines.append("  </array>")
    return "\n".join(lines)


def build_default_schedule_snippet(
    paths: AppPaths,
    options: ScheduleOptions,
    *,
    binary_path: str | None = None,
    working_dir: Path | str | None = None,
) -> str:
    """Generate a copy-pasteable cron or macOS launchd snippet without touching OS config."""
    (minute, hour, dom, month, dow), expanded = _validate_cron_expression(
        options.cron_expression
    )
    command_argv = _resolve_schedule_command(binary_path=binary_path)
    abs_config_dir = _resolve_absolute_path(paths.config_dir)
    abs_state_dir = _resolve_absolute_path(paths.state_dir)
    abs_log_path = _resolve_absolute_path(
        options.log_file if options.log_file is not None else (paths.state_dir / "job-crawler.log")
    )
    abs_log_dir = os.path.dirname(abs_log_path) or "/"
    abs_cwd = _resolve_absolute_path(working_dir if working_dir is not None else Path.cwd())

    _validate_schedule_paths(
        [*command_argv, abs_config_dir, abs_state_dir, abs_log_path, abs_log_dir, abs_cwd],
        for_cron=(options.format == "cron"),
    )

    full_args = [
        *command_argv,
        "--plain",
        "--config-dir",
        abs_config_dir,
        "--state-dir",
        abs_state_dir,
        "run",
    ]

    if options.format == "cron":
        cmd = " ".join(_quote_cron_shell_arg(arg) for arg in full_args)
        cron_line = (
            f"cd {_quote_cron_shell_arg(abs_cwd)} && "
            f"mkdir -p {_quote_cron_shell_arg(abs_log_dir)} && "
            f"{cmd} >> {_quote_cron_shell_arg(abs_log_path)} 2>&1"
        )
        return (
            "# PashasJobAgent scheduled run (paste into `crontab -e`; not installed automatically)\n"
            f"{minute} {hour} {dom} {month} {dow} {cron_line}"
        )

    interval_block = _build_launchd_schedule_block(
        options.cron_expression, (minute, hour, dom, month, dow), expanded
    )
    arg_lines = "\n".join(f"    <string>{xml_escape(arg)}</string>" for arg in full_args)
    escaped_log = xml_escape(abs_log_path)
    escaped_cwd = xml_escape(abs_cwd)

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<!-- Before loading with launchctl, create the parent directory of StandardOutPath / StandardErrorPath if it does not exist. -->\n"
        "<dict>\n"
        f"  <key>Label</key>\n"
        f"  <string>{_LAUNCHD_LABEL}</string>\n"
        "  <key>WorkingDirectory</key>\n"
        f"  <string>{escaped_cwd}</string>\n"
        "  <key>ProgramArguments</key>\n"
        "  <array>\n"
        f"{arg_lines}\n"
        "  </array>\n"
        f"{interval_block}\n"
        "  <key>StandardOutPath</key>\n"
        f"  <string>{escaped_log}</string>\n"
        "  <key>StandardErrorPath</key>\n"
        f"  <string>{escaped_log}</string>\n"
        "</dict>\n"
        "</plist>"
    )


def _make_plain_aware_typer_classes(
    *,
    env: Mapping[str, str] | None,
    is_tty: bool | None,
) -> tuple[type[TyperGroup], type[TyperCommand]]:
    """Build Typer group/command subclasses whose help and parse errors honor plain mode."""

    class _PlainAwareTyperCommand(TyperCommand):
        def format_help(self, ctx: Any, formatter: Any) -> None:
            if _PLAIN_HELP_MODE.get():
                super(TyperCommand, self).format_help(ctx, formatter)
                return
            super().format_help(ctx, formatter)

    class _PlainAwareTyperGroup(TyperGroup):
        def format_help(self, ctx: Any, formatter: Any) -> None:
            if _PLAIN_HELP_MODE.get():
                super(TyperGroup, self).format_help(ctx, formatter)
                return
            super().format_help(ctx, formatter)

        def main(
            self,
            args: Sequence[str] | None = None,
            prog_name: str | None = None,
            complete_var: str | None = None,
            standalone_mode: bool = True,
            windows_expand_args: bool = True,
            **extra: Any,
        ) -> Any:
            raw_args = list(sys.argv[1:]) if args is None else list(args)
            has_plain, has_no_color = _argv_plain_flags(raw_args)
            use_plain = should_use_plain(
                plain_flag=has_plain,
                no_color_flag=has_no_color,
                is_tty=is_tty,
                env=env,
            )
            if use_plain:
                extra["color"] = False
            token = _PLAIN_HELP_MODE.set(use_plain)
            try:
                return typer_core_main(
                    self,
                    args=args,
                    prog_name=prog_name,
                    complete_var=complete_var,
                    standalone_mode=standalone_mode,
                    windows_expand_args=windows_expand_args,
                    rich_markup_mode=None if use_plain else self.rich_markup_mode,
                    **extra,
                )
            finally:
                _PLAIN_HELP_MODE.reset(token)

    return _PlainAwareTyperGroup, _PlainAwareTyperCommand


def create_app(
    services: CLIServices | None = None,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    is_tty: bool | None = None,
) -> typer.Typer:
    """Create a PashasJobAgent Typer CLI application with injectable services."""
    group_cls, command_cls = _make_plain_aware_typer_classes(env=env, is_tty=is_tty)

    cli = typer.Typer(
        name="job-crawler",
        help=f"{BRAND_NAME} — standalone early-career job discovery and verified digest CLI.",
        no_args_is_help=False,
        pretty_exceptions_enable=False,
        cls=group_cls,
    )

    def _resolve_context(
        typer_ctx: typer.Context,
        *,
        config_dir: Path | None = None,
        state_dir: Path | None = None,
        plain: bool = False,
        no_color: bool = False,
    ) -> CLIContext:
        global_state = (
            typer_ctx.obj if isinstance(typer_ctx.obj, _GlobalState) else _GlobalState()
        )
        eff_config_dir = config_dir if config_dir is not None else global_state.config_dir
        eff_state_dir = state_dir if state_dir is not None else global_state.state_dir
        eff_plain_flag = bool(plain or global_state.plain)
        eff_no_color_flag = bool(no_color or global_state.no_color)

        eff_plain = should_use_plain(
            plain_flag=eff_plain_flag,
            no_color_flag=eff_no_color_flag,
            is_tty=is_tty,
            env=env,
        )
        console = build_console(
            plain=eff_plain_flag,
            no_color=eff_no_color_flag,
            is_tty=is_tty,
            env=env,
        )
        err_console = build_console(
            plain=eff_plain_flag,
            no_color=eff_no_color_flag,
            is_tty=is_tty,
            env=env,
            stderr=True,
        )
        paths = resolve_paths(
            config_dir=eff_config_dir,
            state_dir=eff_state_dir,
            env=env,
            home=home,
        )
        secrets = load_secrets(paths=paths, env=env, home=home)
        active_services = services if services is not None else _DEFAULT_SERVICES
        return CLIContext(
            paths=paths,
            secrets=secrets,
            plain=eff_plain,
            no_color=eff_no_color_flag,
            console=console,
            err_console=err_console,
            services=active_services,
            env=env,
            home=home,
        )

    def _version_callback(value: bool) -> None:
        if value:
            typer.echo(f"{BRAND_NAME} {__version__}")
            raise typer.Exit()

    def _launch_tui_app(cli_ctx: CLIContext) -> None:
        if cli_ctx.services.tui_handler is not None:
            cli_ctx.services.tui_handler(cli_ctx)
            return
        from job_crawler.tui.app import launch_tui

        launch_tui(
            paths=cli_ctx.paths,
            services=cli_ctx.services,
            env=cli_ctx.env,
            home=cli_ctx.home,
        )

    @cli.callback(invoke_without_command=True)
    def _root(
        ctx: typer.Context,
        config_dir: Path | None = typer.Option(
            None,
            "--config-dir",
            readable=False,
            help="Override configuration directory (profile.yaml, sources.yaml).",
        ),
        state_dir: Path | None = typer.Option(
            None,
            "--state-dir",
            readable=False,
            help="Override runtime state directory (jobs.json, deliveries.json).",
        ),
        plain: bool = typer.Option(
            False,
            "--plain",
            help="Disable banners, spinners, and ANSI styling.",
        ),
        no_color: bool = typer.Option(
            False,
            "--no-color",
            help="Disable ANSI color output (also respects NO_COLOR).",
        ),
        version: bool = typer.Option(
            False,
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show PashasJobAgent version and exit.",
        ),
    ) -> None:
        """PashasJobAgent — launch the interactive TUI or run a CLI subcommand."""
        _ = version
        ctx.obj = _GlobalState(
            config_dir=config_dir,
            state_dir=state_dir,
            plain=plain,
            no_color=no_color,
        )
        if ctx.invoked_subcommand is None:
            cli_ctx = _resolve_context(ctx)
            if cli_ctx.plain:
                typer.echo(ctx.get_help())
                raise typer.Exit(code=0)
            _launch_tui_app(cli_ctx)

    @cli.command("tui", cls=command_cls)
    def tui_cmd(
        ctx: typer.Context,
        config_dir: Path | None = typer.Option(
            None,
            "--config-dir",
            readable=False,
            help="Override configuration directory (profile.yaml, sources.yaml).",
        ),
        state_dir: Path | None = typer.Option(
            None,
            "--state-dir",
            readable=False,
            help="Override runtime state directory (jobs.json, deliveries.json).",
        ),
    ) -> None:
        """Launch the full-screen interactive PashasJobAgent terminal app."""
        cli_ctx = _resolve_context(ctx, config_dir=config_dir, state_dir=state_dir)
        _launch_tui_app(cli_ctx)

    @cli.command("init", cls=command_cls)
    def init_cmd(
        ctx: typer.Context,
        cv: Path | None = typer.Option(
            None,
            "--cv",
            help="Path to CV file (.pdf, .md, or .txt).",
        ),
        non_interactive: bool = typer.Option(
            False,
            "--non-interactive",
            help="Run onboarding without interactive prompts.",
        ),
        yes: bool = typer.Option(
            False,
            "--yes",
            "-y",
            help="Accept suggested defaults automatically.",
        ),
        accept_disclosure: bool = typer.Option(
            False,
            "--accept-disclosure",
            help="Confirm pre-LLM CV privacy disclosure in non-interactive mode.",
        ),
        countries: list[str] | None = typer.Option(
            None,
            "--countries",
            help="Primary target ISO-2 country codes (comma-separated or repeated).",
        ),
        seniority: list[str] | None = typer.Option(
            None,
            "--seniority",
            help="Target seniority levels (comma-separated or repeated).",
        ),
        delivery: str | None = typer.Option(
            None,
            "--delivery",
            help="Default delivery channel (terminal or telegram).",
        ),
        config_dir: Path | None = typer.Option(
            None, "--config-dir", readable=False, rich_help_panel="Global Options", help="Override config directory."
        ),
        state_dir: Path | None = typer.Option(
            None, "--state-dir", readable=False, rich_help_panel="Global Options", help="Override state directory."
        ),
        plain: bool = typer.Option(
            False, "--plain", rich_help_panel="Global Options", help="Disable banners and ANSI styling."
        ),
        no_color: bool = typer.Option(
            False, "--no-color", rich_help_panel="Global Options", help="Disable ANSI color output."
        ),
    ) -> None:
        """Run CV onboarding to generate profile.yaml and sources.yaml."""
        cli_ctx = _resolve_context(
            ctx,
            config_dir=config_dir,
            state_dir=state_dir,
            plain=plain,
            no_color=no_color,
        )
        render_banner(
            cli_ctx.console,
            _build_banner_metadata(cli_ctx.paths, cli_ctx.secrets),
            plain=cli_ctx.plain,
        )

        if non_interactive and not accept_disclosure:
            render_message_panel(
                cli_ctx.err_console,
                "Privacy Disclosure Required",
                "Pass --accept-disclosure with --non-interactive to confirm sending CV text to the configured LLM.",
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=2)

        if cv is not None and not cv.is_file():
            render_message_panel(
                cli_ctx.err_console,
                "Invalid CV Path",
                f"CV file not found: {cv}",
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=2)

        try:
            parsed_countries = _parse_countries(countries)
        except ValueError as exc:
            render_message_panel(
                cli_ctx.err_console,
                "Invalid Country Code",
                str(exc),
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=2) from exc

        parsed_seniority = _parse_seniority(seniority)

        parsed_delivery: DeliveryChannelType | None = None
        if delivery is not None:
            lowered = delivery.strip().lower()
            if lowered not in {"terminal", "telegram"}:
                render_message_panel(
                    cli_ctx.err_console,
                    "Invalid Delivery Channel",
                    f"Unsupported delivery channel {delivery!r}. Choose 'terminal' or 'telegram'.",
                    level="error",
                    plain=cli_ctx.plain,
                )
                raise typer.Exit(code=2)
            parsed_delivery = cast(DeliveryChannelType, lowered)

        if cli_ctx.services.init_handler is None:
            render_message_panel(
                cli_ctx.err_console,
                "Service Not Wired",
                "The onboarding service is not wired into this CLI instance.",
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=2)

        options = InitOptions(
            cv_path=cv,
            non_interactive=non_interactive,
            yes=yes,
            accept_disclosure=accept_disclosure,
            countries=parsed_countries,
            seniority=parsed_seniority,
            delivery=parsed_delivery,
        )
        try:
            result = cli_ctx.services.init_handler(cli_ctx, options)
        except Exception as exc:
            render_message_panel(
                cli_ctx.err_console,
                "Onboarding Failed",
                _redact_secrets(str(exc), cli_ctx.secrets),
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=1) from exc

        summary_items = [
            ("Profile", str(result.profile_path)),
            ("Sources", str(result.sources_path)),
            ("Tracks", ", ".join(f"{t.icon} {t.name}" for t in result.profile.tracks)),
            ("Countries", ", ".join(result.profile.all_target_countries()) or "none"),
            ("Delivery", result.profile.delivery.default_channel),
        ]
        render_summary_panel(
            cli_ctx.console,
            "Onboarding Complete",
            summary_items,
            plain=cli_ctx.plain,
        )
        for note in result.notes:
            render_message_panel(
                cli_ctx.console,
                "Note",
                _redact_secrets(note, cli_ctx.secrets),
                level="info",
                plain=cli_ctx.plain,
            )

    @cli.command("run", cls=command_cls)
    def run_cmd(
        ctx: typer.Context,
        dry_run: bool = typer.Option(
            False,
            "--dry-run",
            help="Run discovery and ranking without persisting ledger updates or delivering.",
        ),
        no_deliver: bool = typer.Option(
            False,
            "--no-deliver",
            help="Update state and show summary without delivering to external channels.",
        ),
        terminal: bool = typer.Option(
            False,
            "--terminal",
            help="Render matched job cards in the terminal.",
        ),
        strict_coverage: bool = typer.Option(
            False,
            "--strict-coverage",
            help="Fail the run if source coverage falls below profile minimums.",
        ),
        max_extractions: int | None = typer.Option(
            None,
            "--max-extractions",
            min=0,
            help="Override maximum number of LLM posting extractions for this run.",
        ),
        jev: bool | None = typer.Option(
            None,
            "--jev/--no-jev",
            help="Enable or disable OpenRouter Jev System One triage for this run.",
        ),
        broad_recall: bool | None = typer.Option(
            None,
            "--broad-recall/--no-broad-recall",
            help="Widen discovery queries and relax Stage A keyword filtering for this run.",
        ),
        max_triage: int | None = typer.Option(
            None,
            "--max-triage",
            min=1,
            max=2000,
            help="Override maximum leads passed to Stage A.5 Jev triage (replaces profile default, 1-2000; use --no-jev to disable).",
        ),
        config_dir: Path | None = typer.Option(
            None, "--config-dir", readable=False, rich_help_panel="Global Options", help="Override config directory."
        ),
        state_dir: Path | None = typer.Option(
            None, "--state-dir", readable=False, rich_help_panel="Global Options", help="Override state directory."
        ),
        plain: bool = typer.Option(
            False, "--plain", rich_help_panel="Global Options", help="Disable banners and ANSI styling."
        ),
        no_color: bool = typer.Option(
            False, "--no-color", rich_help_panel="Global Options", help="Disable ANSI color output."
        ),
    ) -> None:
        """Discover, verify, rank, and deliver early-career job matches."""
        cli_ctx = _resolve_context(
            ctx,
            config_dir=config_dir,
            state_dir=state_dir,
            plain=plain,
            no_color=no_color,
        )
        render_banner(
            cli_ctx.console,
            _build_banner_metadata(cli_ctx.paths, cli_ctx.secrets),
            plain=cli_ctx.plain,
        )

        if cli_ctx.services.run_handler is None:
            render_message_panel(
                cli_ctx.err_console,
                "Service Not Wired",
                "The discovery and pipeline service is not wired into this CLI instance.",
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=2)

        options = RunOptions(
            dry_run=dry_run,
            no_deliver=no_deliver,
            terminal=terminal,
            strict_coverage=strict_coverage,
            max_extractions=max_extractions,
            use_jev=jev,
            broad_recall=broad_recall,
            max_triage=max_triage,
        )
        try:
            result = cli_ctx.services.run_handler(cli_ctx, options)
        except Exception as exc:
            render_message_panel(
                cli_ctx.err_console,
                "Run Failed",
                _redact_secrets(str(exc), cli_ctx.secrets),
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=1) from exc

        safe_artifact = _sanitize_artifact(result.artifact, cli_ctx.secrets)

        if result.dry_run or dry_run:
            render_message_panel(
                cli_ctx.console,
                "Dry Run",
                "No ledger updates or external deliveries were persisted.",
                level="info",
                plain=cli_ctx.plain,
            )

        if result.triage_summary:
            render_message_panel(
                cli_ctx.console,
                "Jev Triage Funnel",
                _redact_secrets(result.triage_summary, cli_ctx.secrets),
                level="info",
                plain=cli_ctx.plain,
            )

        if result.jev_warning:
            render_message_panel(
                cli_ctx.err_console,
                "Jev Triage Warning",
                _redact_secrets(result.jev_warning, cli_ctx.secrets),
                level="warning",
                plain=cli_ctx.plain,
            )

        if safe_artifact.sources:
            render_source_health(
                cli_ctx.console,
                safe_artifact.sources,
                plain=cli_ctx.plain,
            )

        render_match_summary(
            cli_ctx.console,
            safe_artifact,
            profile=result.profile,
            plain=cli_ctx.plain,
        )

        if (terminal or result.delivered_via == "terminal") and not result.rendered_terminal:
            render_job_cards(
                cli_ctx.console,
                safe_artifact.selected_jobs,
                profile=result.profile,
                plain=cli_ctx.plain,
                plain_digest_text=safe_artifact.message or None,
            )

        if result.delivery_result is not None:
            safe_delivery = _sanitize_delivery_result(
                result.delivery_result, cli_ctx.secrets
            )
            render_delivery_result(
                cli_ctx.console,
                safe_delivery,
                plain=cli_ctx.plain,
            )
            if not safe_delivery.delivered:
                raise typer.Exit(code=1)

    @cli.command("deliver", cls=command_cls)
    def deliver_cmd(
        ctx: typer.Context,
        retry: bool = typer.Option(
            False,
            "--retry",
            help="Resume pending or partially sent deliveries from the first unsent chunk.",
        ),
        latest: bool = typer.Option(
            False,
            "--latest",
            help="Re-send the latest validated digest.",
        ),
        config_dir: Path | None = typer.Option(
            None, "--config-dir", readable=False, rich_help_panel="Global Options", help="Override config directory."
        ),
        state_dir: Path | None = typer.Option(
            None, "--state-dir", readable=False, rich_help_panel="Global Options", help="Override state directory."
        ),
        plain: bool = typer.Option(
            False, "--plain", rich_help_panel="Global Options", help="Disable banners and ANSI styling."
        ),
        no_color: bool = typer.Option(
            False, "--no-color", rich_help_panel="Global Options", help="Disable ANSI color output."
        ),
    ) -> None:
        """Retry pending/partial deliveries or re-send the latest digest."""
        cli_ctx = _resolve_context(
            ctx,
            config_dir=config_dir,
            state_dir=state_dir,
            plain=plain,
            no_color=no_color,
        )
        render_banner(
            cli_ctx.console,
            _build_banner_metadata(cli_ctx.paths, cli_ctx.secrets),
            plain=cli_ctx.plain,
        )

        if retry and latest:
            render_message_panel(
                cli_ctx.err_console,
                "Invalid Options",
                "Choose either --retry or --latest, not both.",
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=2)

        effective_retry = retry or not latest
        if cli_ctx.services.deliver_handler is None:
            render_message_panel(
                cli_ctx.err_console,
                "Service Not Wired",
                "The delivery service is not wired into this CLI instance.",
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=2)

        options = DeliverOptions(retry=effective_retry, latest=latest)
        try:
            result = cli_ctx.services.deliver_handler(cli_ctx, options)
        except Exception as exc:
            render_message_panel(
                cli_ctx.err_console,
                "Delivery Failed",
                _redact_secrets(str(exc), cli_ctx.secrets),
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=1) from exc

        safe_result = _sanitize_delivery_result(result, cli_ctx.secrets)
        render_delivery_result(cli_ctx.console, safe_result, plain=cli_ctx.plain)
        if not safe_result.delivered:
            raise typer.Exit(code=1)

    @cli.command("doctor", cls=command_cls)
    def doctor_cmd(
        ctx: typer.Context,
        check_network: bool = typer.Option(
            False,
            "--check-network",
            help="Run optional live connectivity checks.",
        ),
        config_dir: Path | None = typer.Option(
            None, "--config-dir", readable=False, rich_help_panel="Global Options", help="Override config directory."
        ),
        state_dir: Path | None = typer.Option(
            None, "--state-dir", readable=False, rich_help_panel="Global Options", help="Override state directory."
        ),
        plain: bool = typer.Option(
            False, "--plain", rich_help_panel="Global Options", help="Disable banners and ANSI styling."
        ),
        no_color: bool = typer.Option(
            False, "--no-color", rich_help_panel="Global Options", help="Disable ANSI color output."
        ),
    ) -> None:
        """Inspect configuration, secret presence, state stores, and connectivity."""
        cli_ctx = _resolve_context(
            ctx,
            config_dir=config_dir,
            state_dir=state_dir,
            plain=plain,
            no_color=no_color,
        )
        render_banner(
            cli_ctx.console,
            _build_banner_metadata(cli_ctx.paths, cli_ctx.secrets),
            plain=cli_ctx.plain,
        )

        if cli_ctx.services.doctor_handler is not None:
            try:
                raw_checks = cli_ctx.services.doctor_handler(cli_ctx, check_network)
                checks = [
                    DoctorCheck(
                        name=item.name,
                        status=item.status,
                        detail=_redact_secrets(item.detail, cli_ctx.secrets),
                    )
                    for item in raw_checks
                ]
            except Exception as exc:
                checks = [
                    DoctorCheck(
                        name="Diagnostics",
                        status="error",
                        detail=_redact_secrets(str(exc), cli_ctx.secrets),
                    )
                ]
        else:
            checks = run_builtin_doctor_checks(cli_ctx, check_network=check_network)

        render_doctor_checks(cli_ctx.console, checks, plain=cli_ctx.plain)
        if any(check.status == "error" for check in checks):
            raise typer.Exit(code=1)

    @cli.command("schedule", cls=command_cls)
    def schedule_cmd(
        ctx: typer.Context,
        schedule_format: str = typer.Option(
            "cron",
            "--format",
            help="Snippet format: cron or launchd.",
        ),
        cron: str = typer.Option(
            "0 8 * * *",
            "--cron",
            help="5-field cron expression (default: daily at 08:00).",
        ),
        log_file: Path | None = typer.Option(
            None,
            "--log-file",
            readable=False,
            help="Override log file path used by the scheduled job.",
        ),
        config_dir: Path | None = typer.Option(
            None, "--config-dir", readable=False, rich_help_panel="Global Options", help="Override config directory."
        ),
        state_dir: Path | None = typer.Option(
            None, "--state-dir", readable=False, rich_help_panel="Global Options", help="Override state directory."
        ),
        plain: bool = typer.Option(
            False, "--plain", rich_help_panel="Global Options", help="Disable banners and ANSI styling."
        ),
        no_color: bool = typer.Option(
            False, "--no-color", rich_help_panel="Global Options", help="Disable ANSI color output."
        ),
    ) -> None:
        """Print copy-pasteable cron or macOS launchd scheduling snippets."""
        cli_ctx = _resolve_context(
            ctx,
            config_dir=config_dir,
            state_dir=state_dir,
            plain=plain,
            no_color=no_color,
        )

        normalized_format = schedule_format.strip().lower()
        if normalized_format not in {"cron", "launchd"}:
            render_message_panel(
                cli_ctx.err_console,
                "Invalid Format",
                f"Unsupported schedule format {schedule_format!r}. Choose 'cron' or 'launchd'.",
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=2)

        render_banner(
            cli_ctx.console,
            _build_banner_metadata(cli_ctx.paths, cli_ctx.secrets),
            plain=cli_ctx.plain,
        )

        options = ScheduleOptions(
            format=cast(ScheduleFormat, normalized_format),
            cron_expression=cron,
            log_file=log_file,
        )
        try:
            if cli_ctx.services.schedule_handler is not None:
                snippet = cli_ctx.services.schedule_handler(cli_ctx, options)
            else:
                snippet = build_default_schedule_snippet(cli_ctx.paths, options)
        except ValueError as exc:
            render_message_panel(
                cli_ctx.err_console,
                "Invalid Schedule",
                _redact_secrets(str(exc), cli_ctx.secrets),
                level="error",
                plain=cli_ctx.plain,
            )
            raise typer.Exit(code=2) from exc

        resolved_log = _resolve_absolute_path(
            log_file if log_file is not None else (cli_ctx.paths.state_dir / "job-crawler.log")
        )
        log_dir = os.path.dirname(resolved_log) or "/"
        note = (
            "Copy into `crontab -e` (system crontab is never modified automatically)."
            if normalized_format == "cron"
            else (
                f"Run `mkdir -p {shlex.quote(log_dir)}`, save to "
                "~/Library/LaunchAgents/com.pashasjobagent.job-crawler.plist, "
                "and load with `launchctl load`."
            )
        )
        render_snippet(
            cli_ctx.console,
            title=f"Schedule Snippet ({normalized_format})",
            content=snippet,
            note=note,
            plain=cli_ctx.plain,
        )

    return cli


def _install_default_services() -> None:
    """Wire default concrete Stage 2 services into the CLI on module load."""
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
    "CLIContext",
    "CLIServices",
    "DeliverHandler",
    "DeliverOptions",
    "DoctorHandler",
    "DoctorNetworkChecker",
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
    "app",
    "build_default_schedule_snippet",
    "configure_services",
    "create_app",
    "get_default_services",
    "main",
    "run_builtin_doctor_checks",
]
