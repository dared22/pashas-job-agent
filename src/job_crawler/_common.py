"""Shared atomic file I/O, locking, UTC, URL redaction, and log suppression utilities."""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

_LOCKS_GUARD, _LOG_LOCK = threading.Lock(), threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}
_SUPPRESSED: ContextVar[tuple[tuple[tuple[str, ...], int], ...]] = ContextVar(
    "_suppressed_log_rules", default=()
)


def ensure_utc(dt: datetime | None = None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_replace(path: Path, data: str | bytes, *, binary: bool) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    parent, tmp = path.parent.resolve(), None
    kw: dict[str, Any] = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8"}
    try:
        with tempfile.NamedTemporaryFile(
            dir=parent, prefix=f".{path.name}.", suffix=".tmp", delete=False, **kw
        ) as fh:
            tmp = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, parent / path.name)
        tmp = None
    except BaseException:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        raise
    return parent


def atomic_write_text(
    path: Path, content: str, *, on_replaced: Callable[[Path], None] | None = None
) -> Path:
    parent = _atomic_replace(path, content, binary=False)
    if on_replaced is not None:
        on_replaced(parent)
    return path


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    fsync_fn: Callable[[Path], None] | None = fsync_directory,
    on_replaced: Callable[[], None] | None = None,
) -> Path:
    parent = _atomic_replace(path, data, binary=True)
    if on_replaced is not None:
        on_replaced()
    if fsync_fn is not None:
        fsync_fn(parent)
    return path


def atomic_write_json(
    path: Path, payload: Any, *, fsync_fn: Callable[[Path], None] | None = fsync_directory
) -> Path:
    return atomic_write_text(
        path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n", on_replaced=fsync_fn
    )


@contextlib.contextmanager
def interprocess_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    resolved = lock_path.parent.resolve() / lock_path.name
    with _LOCKS_GUARD:
        tlock = _THREAD_LOCKS.setdefault(resolved, threading.Lock())
    with contextlib.ExitStack() as stack:
        stack.enter_context(tlock)
        fd = os.open(resolved, os.O_CREAT | os.O_RDWR, 0o600)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        stack.callback(fcntl.flock, fd, fcntl.LOCK_UN)
        yield


def format_hostport(host: str, port: int | None) -> str:
    h = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"{h}:{port}" if port is not None else h


def strip_url_userinfo(url: str) -> str:
    try:
        p = urlsplit(url)
        port = p.port
    except ValueError:
        return "[REDACTED_URL]" if "@" in url else url
    if "@" in url and (not p.netloc or not p.hostname):
        return "[REDACTED_URL]"
    if (
        p.username is None
        and p.password is None
        and "@" not in p.netloc
        and not p.query
        and not p.fragment
    ):
        return url
    return urlunsplit((p.scheme, format_hostport(p.hostname or "", port), p.path, "", ""))


class _ContextLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not any(
            record.levelno <= lvl
            and any(record.name == p or record.name.startswith(f"{p}.") for p in prefixes)
            for prefixes, lvl in _SUPPRESSED.get()
        )


_LOG_FILTER = _ContextLogFilter()


@contextlib.contextmanager
def suppress_sdk_logs(prefixes: tuple[str, ...], max_level: int) -> Iterator[None]:
    with _LOG_LOCK:
        dots = tuple(f"{p}." for p in prefixes)
        for lg in [
            logging.getLogger(),
            *(logging.getLogger(p) for p in prefixes),
            *(
                o
                for n, o in list(logging.Logger.manager.loggerDict.items())
                if isinstance(o, logging.Logger) and n.startswith(dots)
            ),
        ]:
            if (lg.name in prefixes or lg.name.startswith(dots)) and _LOG_FILTER not in lg.filters:
                lg.addFilter(_LOG_FILTER)
            for h in list(lg.handlers):
                if _LOG_FILTER not in h.filters:
                    h.addFilter(_LOG_FILTER)
    token = _SUPPRESSED.set((*_SUPPRESSED.get(), (prefixes, max_level)))
    try:
        yield
    finally:
        _SUPPRESSED.reset(token)


@contextlib.contextmanager
def suppress_pypdf_logs() -> Iterator[None]:
    saved = [
        (o, o.level)
        for n in (
            "pypdf",
            *(k for k in list(logging.root.manager.loggerDict) if k.startswith("pypdf.")),
        )
        if isinstance(
            o := (
                logging.getLogger("pypdf")
                if n == "pypdf"
                else logging.root.manager.loggerDict.get(n)
            ),
            logging.Logger,
        )
    ]
    for lg, _ in saved:
        lg.setLevel(logging.CRITICAL + 1)
    if (lr := logging.lastResort) is not None and _LOG_FILTER not in lr.filters:
        lr.addFilter(_LOG_FILTER)
    try:
        with suppress_sdk_logs(("pypdf",), logging.CRITICAL):
            yield
    finally:
        for lg, lvl in saved:
            lg.setLevel(lvl)
