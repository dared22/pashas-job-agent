"""Copy-pasteable cron and macOS launchd schedule snippet generators."""

from __future__ import annotations

import itertools
import plistlib
import shlex
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from job_crawler.config.paths import AppPaths, resolve_paths

ScheduleFormat = Literal["cron", "launchd"]
DEFAULT_CRON_EXPRESSION = "0 9 * * 1"
DEFAULT_LAUNCHD_LABEL = "com.pashasjobagent.job-crawler"
_MAX_LAUNCHD_INTERVALS = 200


def _validate_safe_string(value: str, field_name: str) -> str:
    if not value:
        raise ValueError(f"{field_name} must not be empty")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(f"{field_name} must not contain control characters or newlines")
    return value


def resolve_job_crawler_binary(explicit_binary: Path | str | None = None) -> str:
    if explicit_binary is not None:
        raw = _validate_safe_string(str(explicit_binary).strip(), "binary")
        if raw.startswith("~") or (("/" in raw or "\\" in raw) and not Path(raw).is_absolute()):
            raw = str(Path(raw).expanduser().resolve())
        return raw
    if discovered := shutil.which("job-crawler"):
        return _validate_safe_string(str(Path(discovered).resolve()), "binary")
    if (venv_bin := Path(sys.executable).parent / "job-crawler").exists():
        return _validate_safe_string(str(venv_bin.resolve()), "binary")
    return "job-crawler"


def _is_digits(text: str) -> bool:
    return bool(text) and text.isascii() and text.isdigit()


def _parse_cron_field(raw: str, *, name: str, minimum: int, maximum: int, normalize_sunday: bool = False) -> tuple[int, ...] | None:
    if not (field := raw.strip()):
        raise ValueError(f"cron {name} field is empty")
    if field == "*":
        return None
    values: set[int] = set()
    for part in field.split(","):
        if not part:
            raise ValueError(f"invalid cron {name} field: {raw!r}")
        if "/" in part:
            pieces = part.split("/")
            if len(pieces) != 2 or not _is_digits(pieces[1]) or (step := int(pieces[1])) <= 0:
                raise ValueError(f"invalid cron {name} step: {part!r}")
            base = pieces[0]
        else:
            step, base = 1, part

        if base == "*":
            start, end = minimum, maximum
        elif "-" in base:
            b = base.split("-")
            if len(b) != 2 or not _is_digits(b[0]) or not _is_digits(b[1]):
                raise ValueError(f"invalid cron {name} range: {base!r}")
            start, end = int(b[0]), int(b[1])
            if start > end or start < minimum or end > maximum:
                raise ValueError(f"cron {name} range {start}-{end} out of bounds [{minimum}, {maximum}]")
        elif _is_digits(base):
            val = int(base)
            if not (minimum <= val <= maximum):
                raise ValueError(f"cron {name} value {val} out of bounds [{minimum}, {maximum}]")
            start, end = val, (maximum if "/" in part else val)
        else:
            raise ValueError(f"invalid cron {name} token: {part!r}")

        values.update(0 if (normalize_sunday and n == 7) else n for n in range(start, end + 1, step))
    if not values:
        raise ValueError(f"cron {name} field produced no values: {raw!r}")
    return tuple(sorted(values))


def _validate_cron_expression(
    cron_expression: str,
) -> tuple[str, tuple[int, ...] | None, tuple[int, ...] | None, tuple[int, ...] | None, tuple[int, ...] | None, tuple[int, ...] | None]:
    fields = _validate_safe_string(cron_expression.strip(), "cron_expression").split()
    if len(fields) != 5:
        raise ValueError(f"cron_expression must have exactly 5 fields (min hour dom month dow), got {len(fields)}")
    return (
        " ".join(fields),
        _parse_cron_field(fields[0], name="minute", minimum=0, maximum=59),
        _parse_cron_field(fields[1], name="hour", minimum=0, maximum=23),
        _parse_cron_field(fields[2], name="day", minimum=1, maximum=31),
        _parse_cron_field(fields[3], name="month", minimum=1, maximum=12),
        _parse_cron_field(fields[4], name="weekday", minimum=0, maximum=7, normalize_sunday=True),
    )


def _cron_to_launchd_intervals(cron_expression: str) -> list[dict[str, int]]:
    norm, minutes, hours, days, months, weekdays = _validate_cron_expression(cron_expression)

    def _expand(specs: list[tuple[str, tuple[int, ...] | None]]) -> list[dict[str, int]]:
        active = [(k, v) for k, v in specs if v is not None]
        if not active:
            return [{}]
        total = 1
        for _, vals in active:
            total *= len(vals)
            if total > _MAX_LAUNCHD_INTERVALS:
                raise ValueError(f"cron expression {norm!r} expands to too many launchd intervals (limit {_MAX_LAUNCHD_INTERVALS})")
        keys = [k for k, _ in active]
        return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*(v for _, v in active))]

    if days is not None and weekdays is not None:
        intervals = _expand([("Month", months), ("Day", days), ("Hour", hours), ("Minute", minutes)]) + _expand([("Month", months), ("Weekday", weekdays), ("Hour", hours), ("Minute", minutes)])
        if len(intervals) > _MAX_LAUNCHD_INTERVALS:
            raise ValueError(f"cron expression {norm!r} expands to too many launchd intervals (limit {_MAX_LAUNCHD_INTERVALS})")
        return intervals
    return _expand([("Month", months), ("Day", days), ("Weekday", weekdays), ("Hour", hours), ("Minute", minutes)])


def _resolve_path(raw: Path | str, name: str) -> Path:
    return Path(_validate_safe_string(str(raw).strip(), name)).expanduser().resolve()


def _resolve_schedule_inputs(
    *, paths: AppPaths | None = None, config_dir: Path | str | None = None, state_dir: Path | str | None = None,
    binary: Path | str | None = None, log_file: Path | str | None = None, extra_args: Sequence[str] = (),
) -> tuple[str, Path, Path, Path, tuple[str, ...]]:
    cfg_arg = _resolve_path(config_dir, "config_dir") if config_dir is not None else None
    st_arg = _resolve_path(state_dir, "state_dir") if state_dir is not None else None
    base = paths or resolve_paths(config_dir=cfg_arg, state_dir=st_arg)
    cfg = cfg_arg or base.config_dir.expanduser().resolve()
    st = st_arg or base.state_dir.expanduser().resolve()
    log = _resolve_path(log_file, "log_file") if log_file is not None else (st / "job-crawler.log")
    for p, n in ((cfg, "config_dir"), (st, "state_dir"), (log, "log_file")):
        _validate_safe_string(str(p), n)
    return resolve_job_crawler_binary(binary), cfg, st, log, tuple(_validate_safe_string(str(a), "extra_args") for a in extra_args)


def generate_cron_snippet(
    *, paths: AppPaths | None = None, config_dir: Path | str | None = None, state_dir: Path | str | None = None,
    binary: Path | str | None = None, cron_expression: str = DEFAULT_CRON_EXPRESSION,
    log_file: Path | str | None = None, extra_args: Sequence[str] = (),
) -> str:
    norm, *_ = _validate_cron_expression(cron_expression)
    r_bin, r_cfg, r_st, r_log, r_extra = _resolve_schedule_inputs(paths=paths, config_dir=config_dir, state_dir=state_dir, binary=binary, log_file=log_file, extra_args=extra_args)
    cmd = " ".join(shlex.quote(a) for a in (r_bin, "--config-dir", str(r_cfg), "--state-dir", str(r_st), "run", *r_extra))
    full = f"mkdir -p {shlex.quote(str(r_log.parent))} && {cmd} >> {shlex.quote(str(r_log))} 2>&1".replace("%", r"\%")
    return f"# PashasJobAgent scheduled run — paste into `crontab -e`\n{norm} {full}\n"


def generate_launchd_plist(
    *, paths: AppPaths | None = None, config_dir: Path | str | None = None, state_dir: Path | str | None = None,
    binary: Path | str | None = None, cron_expression: str = DEFAULT_CRON_EXPRESSION,
    log_file: Path | str | None = None, error_log_file: Path | str | None = None,
    label: str = DEFAULT_LAUNCHD_LABEL, extra_args: Sequence[str] = (),
) -> str:
    intervals = _cron_to_launchd_intervals(cron_expression)
    cleaned_label = _validate_safe_string(label.strip(), "label")
    r_bin, r_cfg, r_st, r_log, r_extra = _resolve_schedule_inputs(paths=paths, config_dir=config_dir, state_dir=state_dir, binary=binary, log_file=log_file, extra_args=extra_args)
    r_err = _resolve_path(error_log_file, "error_log_file") if error_log_file is not None else r_log
    _validate_safe_string(str(r_err), "error_log_file")
    payload: dict[str, Any] = {
        "Label": cleaned_label,
        "ProgramArguments": [r_bin, "--config-dir", str(r_cfg), "--state-dir", str(r_st), "run", *r_extra],
        "StartCalendarInterval": intervals[0] if len(intervals) == 1 else intervals,
        "StandardOutPath": str(r_log), "StandardErrorPath": str(r_err), "RunAtLoad": False,
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=False).decode("utf-8")


def generate_schedule_snippet(
    schedule_format: ScheduleFormat,
    *,
    paths: AppPaths | None = None,
    config_dir: Path | str | None = None,
    state_dir: Path | str | None = None,
    binary: Path | str | None = None,
    cron_expression: str = DEFAULT_CRON_EXPRESSION,
    log_file: Path | str | None = None,
    label: str = DEFAULT_LAUNCHD_LABEL,
    extra_args: Sequence[str] = (),
) -> str:
    common: dict[str, Any] = dict(paths=paths, config_dir=config_dir, state_dir=state_dir, binary=binary, cron_expression=cron_expression, log_file=log_file, extra_args=extra_args)
    if schedule_format == "cron":
        return generate_cron_snippet(**common)
    if schedule_format == "launchd":
        return generate_launchd_plist(**common, label=label)
    raise ValueError(f"unsupported schedule format: {schedule_format!r} (expected 'cron' or 'launchd')")
