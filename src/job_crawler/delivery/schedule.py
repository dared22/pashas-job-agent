"""Shared cron-expression parser and copy-pasteable cron / macOS launchd schedule generators."""

from __future__ import annotations

import itertools
import os
import plistlib
import re
import shlex
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from xml.sax.saxutils import escape as xml_escape

from job_crawler.config.settings import AppPaths, resolve_paths

ScheduleFormat = Literal["cron", "launchd"]
DEFAULT_CRON_EXPRESSION, DEFAULT_LAUNCHD_LABEL = "0 9 * * 1", "com.pashasjobagent.job-crawler"
_APP_LAUNCHD_INTERVAL_LIMIT = 60
_CRON_FIELD_RE = re.compile(r"^[0-9*,/-]+$")
_CronExpanded = tuple[
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    tuple[int, ...] | None,
]


def _safe(value: str, field: str) -> str:
    if not value or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(
            f"{field} must be non-empty and must not contain control characters or newlines"
        )
    return value


def _digits(s: str) -> bool:
    return bool(s) and s.isascii() and s.isdigit()


def _parse_field(
    raw: str, name: str, lo: int, hi: int, *, sunday: bool = False, check_step: bool = False
) -> tuple[int, ...] | None:
    if not (field := raw.strip()) or not _CRON_FIELD_RE.match(field):
        raise ValueError(f"invalid cron {name} field: {raw!r}")
    if field == "*":
        return None
    vals: set[int] = set()
    for part in field.split(","):
        if not part:
            raise ValueError(f"invalid cron {name} field: {raw!r}")
        if "/" in part:
            base, _, s_str = part.partition("/")
            if (
                "/" in s_str
                or not _digits(s_str)
                or (step := int(s_str)) <= 0
                or (check_step and step > hi - lo + 1)
            ):
                raise ValueError(f"invalid cron {name} step: {part!r}")
        else:
            step, base = 1, part
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            b0, _, b1 = base.partition("-")
            if (
                "-" in b1
                or not _digits(b0)
                or not _digits(b1)
                or (start := int(b0)) > (end := int(b1))
                or start < lo
                or end > hi
            ):
                raise ValueError(f"invalid cron {name} range: {base!r}")
        elif _digits(base) and lo <= (val := int(base)) <= hi:
            start, end = val, (hi if "/" in part else val)
        else:
            raise ValueError(f"invalid cron {name} token: {part!r}")
        vals.update(0 if (sunday and n == 7) else n for n in range(start, end + 1, step))
    if not vals:
        raise ValueError(f"cron {name} field produced no values: {raw!r}")
    return tuple(sorted(vals))


def parse_cron_expression(
    cron_expression: str, *, validate_step_bounds: bool = False
) -> tuple[tuple[str, str, str, str, str], _CronExpanded]:
    fields = _safe(cron_expression.strip(), "cron_expression").split()
    if len(fields) != 5:
        raise ValueError(
            f"cron_expression must have exactly 5 fields (min hour dom month dow), got {len(fields)}"
        )
    specs = (
        ("minute", 0, 59, False),
        ("hour", 0, 23, False),
        ("day", 1, 31, False),
        ("month", 1, 12, False),
        ("weekday", 0, 7, True),
    )
    expanded = tuple(
        _parse_field(f, n, lo, hi, sunday=sun, check_step=validate_step_bounds)
        for f, (n, lo, hi, sun) in zip(fields, specs, strict=True)
    )
    return (fields[0], fields[1], fields[2], fields[3], fields[4]), expanded  # type: ignore[return-value]


def expand_launchd_intervals(
    cron_expression: str,
    *,
    max_intervals: int = 200,
    reject_stepped_wildcard_day_intersection: bool = False,
    intersect_single_day_weekday: bool = False,
    validate_step_bounds: bool = False,
) -> list[dict[str, int]]:
    raw_fields, (minutes, hours, days, months, weekdays) = parse_cron_expression(
        cron_expression, validate_step_bounds=validate_step_bounds
    )
    too_many = f"cron expression {' '.join(raw_fields)!r} expands to too many launchd intervals (limit {max_intervals})"

    def _expand(specs: Sequence[tuple[str, tuple[int, ...] | None]]) -> list[dict[str, int]]:
        active = [(k, v) for k, v in specs if v is not None]
        if not active:
            return [{}]
        total = 1
        for _, vs in active:
            if (total := total * len(vs)) > max_intervals:
                raise ValueError(too_many)
        return [
            dict(zip([k for k, _ in active], combo, strict=True))
            for combo in itertools.product(*(v for _, v in active))
        ]

    if days is not None and weekdays is not None:
        if reject_stepped_wildcard_day_intersection and (
            raw_fields[2].startswith("*") or raw_fields[4].startswith("*")
        ):
            raise ValueError(
                f"launchd cannot represent stepped-wildcard day intersection in {cron_expression!r}; use --format cron instead."
            )
        if intersect_single_day_weekday and len(days) == 1 and len(weekdays) == 1:
            return _expand(
                (
                    ("Month", months),
                    ("Day", days),
                    ("Weekday", weekdays),
                    ("Hour", hours),
                    ("Minute", minutes),
                )
            )
        intervals = _expand(
            (("Month", months), ("Day", days), ("Hour", hours), ("Minute", minutes))
        ) + _expand(
            (("Month", months), ("Weekday", weekdays), ("Hour", hours), ("Minute", minutes))
        )
        if len(intervals) > max_intervals:
            raise ValueError(too_many)
        return intervals
    return _expand(
        (
            ("Month", months),
            ("Day", days),
            ("Weekday", weekdays),
            ("Hour", hours),
            ("Minute", minutes),
        )
    )


def quote_cron_shell_arg(value: str) -> str:
    if not value:
        return "''"
    special = {"'": '"\'"', "\\": "'\\'", "%": r"'\%'"}
    return "".join(special.get(p, f"'{p}'") for p in re.split(r"(['\\%])", value) if p)


def resolve_job_crawler_binary(explicit_binary: Path | str | None = None) -> str:
    if explicit_binary is not None:
        raw = _safe(str(explicit_binary).strip(), "binary")
        return (
            str(Path(raw).expanduser().resolve())
            if (
                raw.startswith("~") or (("/" in raw or "\\" in raw) and not Path(raw).is_absolute())
            )
            else raw
        )
    if found := shutil.which("job-crawler"):
        return _safe(str(Path(found).resolve()), "binary")
    if (venv_bin := Path(sys.executable).parent / "job-crawler").exists():
        return _safe(str(venv_bin.resolve()), "binary")
    return "job-crawler"


def resolve_schedule_command(binary_path: str | None = None) -> list[str]:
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
        and Path(argv0 := os.path.expanduser(sys.argv[0])).name == "job-crawler"
        and os.path.isfile(argv0)
    ):
        return [os.path.abspath(argv0)]
    if (venv_bin := Path(sys.executable).parent / "job-crawler").is_file():
        return [os.path.abspath(str(venv_bin))]
    if found := shutil.which("job-crawler"):
        return [os.path.abspath(found)]
    return [os.path.abspath(sys.executable), "-m", "job_crawler.cli.app"]


def _resolve_inputs(
    *,
    paths: AppPaths | None = None,
    config_dir: Path | str | None = None,
    state_dir: Path | str | None = None,
    binary: Path | str | None = None,
    log_file: Path | str | None = None,
    extra_args: Sequence[str] = (),
) -> tuple[str, Path, Path, Path, tuple[str, ...]]:
    to_path = lambda raw, n: Path(_safe(str(raw).strip(), n)).expanduser().resolve()
    cfg_arg, st_arg = (
        (to_path(config_dir, "config_dir") if config_dir is not None else None),
        (to_path(state_dir, "state_dir") if state_dir is not None else None),
    )
    base = paths or resolve_paths(config_dir=cfg_arg, state_dir=st_arg)
    cfg, st = (
        cfg_arg or base.config_dir.expanduser().resolve(),
        st_arg or base.state_dir.expanduser().resolve(),
    )
    log = to_path(log_file, "log_file") if log_file is not None else (st / "job-crawler.log")
    for p, n in ((cfg, "config_dir"), (st, "state_dir"), (log, "log_file")):
        _safe(str(p), n)
    return (
        resolve_job_crawler_binary(binary),
        cfg,
        st,
        log,
        tuple(_safe(str(a), "extra_args") for a in extra_args),
    )


def generate_cron_snippet(*, cron_expression: str = DEFAULT_CRON_EXPRESSION, **kwargs: Any) -> str:
    raw_fields, _ = parse_cron_expression(cron_expression)
    r_bin, r_cfg, r_st, r_log, r_extra = _resolve_inputs(**kwargs)
    cmd = " ".join(
        shlex.quote(a)
        for a in (r_bin, "--config-dir", str(r_cfg), "--state-dir", str(r_st), "run", *r_extra)
    )
    full = f"mkdir -p {shlex.quote(str(r_log.parent))} && {cmd} >> {shlex.quote(str(r_log))} 2>&1".replace(
        "%", r"\%"
    )
    return (
        f"# PashasJobAgent scheduled run — paste into `crontab -e`\n{' '.join(raw_fields)} {full}\n"
    )


def generate_launchd_plist(
    *,
    cron_expression: str = DEFAULT_CRON_EXPRESSION,
    error_log_file: Path | str | None = None,
    label: str = DEFAULT_LAUNCHD_LABEL,
    **kwargs: Any,
) -> str:
    intervals = expand_launchd_intervals(cron_expression)
    r_bin, r_cfg, r_st, r_log, r_extra = _resolve_inputs(**kwargs)
    r_err = (
        Path(_safe(str(error_log_file).strip(), "error_log_file")).expanduser().resolve()
        if error_log_file is not None
        else r_log
    )
    _safe(str(r_err), "error_log_file")
    return plistlib.dumps(
        {
            "Label": _safe(label.strip(), "label"),
            "ProgramArguments": [
                r_bin,
                "--config-dir",
                str(r_cfg),
                "--state-dir",
                str(r_st),
                "run",
                *r_extra,
            ],
            "StartCalendarInterval": intervals[0] if len(intervals) == 1 else intervals,
            "StandardOutPath": str(r_log),
            "StandardErrorPath": str(r_err),
            "RunAtLoad": False,
        },
        fmt=plistlib.FMT_XML,
        sort_keys=False,
    ).decode("utf-8")


def generate_schedule_snippet(
    schedule_format: ScheduleFormat, *, label: str = DEFAULT_LAUNCHD_LABEL, **kwargs: Any
) -> str:
    if schedule_format == "cron":
        return generate_cron_snippet(**kwargs)
    if schedule_format == "launchd":
        return generate_launchd_plist(label=label, **kwargs)
    raise ValueError(
        f"unsupported schedule format: {schedule_format!r} (expected 'cron' or 'launchd')"
    )


@dataclass(frozen=True)
class ScheduleOptions:
    format: ScheduleFormat = "cron"
    cron_expression: str = "0 8 * * *"
    log_file: Path | None = None


def _absolute_path(p: Path | str) -> str:
    return os.path.abspath(os.path.expanduser(str(p)))


def schedule_log_path(paths: AppPaths, log_file: Path | None) -> str:
    return _absolute_path(log_file if log_file is not None else paths.state_dir / "job-crawler.log")


def _launchd_interval_xml(interval: dict[str, int], indent: str) -> str:
    if not interval:
        return f"{indent}<dict/>"
    entries = "".join(
        f"{indent}  <key>{key}</key>\n{indent}  <integer>{value}</integer>\n"
        for key, value in interval.items()
    )
    return f"{indent}<dict>\n{entries}{indent}</dict>"


def build_default_schedule_snippet(
    paths: AppPaths,
    options: ScheduleOptions,
    *,
    binary_path: str | None = None,
    working_dir: Path | str | None = None,
) -> str:
    """Render the copyable schedule shared by the CLI and TUI."""
    fields, _ = parse_cron_expression(options.cron_expression, validate_step_bounds=True)
    command = resolve_schedule_command(binary_path)
    config_dir = _absolute_path(paths.config_dir)
    state_dir = _absolute_path(paths.state_dir)
    log_path = schedule_log_path(paths, options.log_file)
    log_dir = os.path.dirname(log_path) or "/"
    cwd = _absolute_path(working_dir if working_dir is not None else Path.cwd())
    forbidden = "\x00\n\r" if options.format == "cron" else "\x00"
    for value in (*command, config_dir, state_dir, log_path, log_dir, cwd):
        if any(character in value for character in forbidden):
            raise ValueError(
                "schedule paths cannot contain NUL bytes, newlines, or carriage returns"
            )

    args = [*command, "--plain", "--config-dir", config_dir, "--state-dir", state_dir, "run"]
    if options.format == "cron":
        command_line = " ".join(quote_cron_shell_arg(arg) for arg in args)
        return (
            "# PashasJobAgent scheduled run (paste into `crontab -e`; not installed automatically)\n"
            f"{' '.join(fields)} cd {quote_cron_shell_arg(cwd)} && "
            f"mkdir -p {quote_cron_shell_arg(log_dir)} && "
            f"{command_line} >> {quote_cron_shell_arg(log_path)} 2>&1"
        )

    intervals = expand_launchd_intervals(
        options.cron_expression,
        max_intervals=_APP_LAUNCHD_INTERVAL_LIMIT,
        reject_stepped_wildcard_day_intersection=True,
        intersect_single_day_weekday=True,
        validate_step_bounds=True,
    )
    if len(intervals) == 1:
        calendar_xml = _launchd_interval_xml(intervals[0], "  ")
    else:
        items_xml = "\n".join(_launchd_interval_xml(interval, "    ") for interval in intervals)
        calendar_xml = f"  <array>\n{items_xml}\n  </array>"

    args_xml = "\n".join(f"    <string>{xml_escape(arg)}</string>" for arg in args)
    log_xml = xml_escape(log_path)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<!-- Before loading with launchctl, create the parent directory of StandardOutPath / StandardErrorPath if it does not exist. -->
<dict>
  <key>Label</key>
  <string>{DEFAULT_LAUNCHD_LABEL}</string>
  <key>WorkingDirectory</key>
  <string>{xml_escape(cwd)}</string>
  <key>ProgramArguments</key>
  <array>
{args_xml}
  </array>
  <key>StartCalendarInterval</key>
{calendar_xml}
  <key>StandardOutPath</key>
  <string>{log_xml}</string>
  <key>StandardErrorPath</key>
  <string>{log_xml}</string>
</dict>
</plist>"""
