"""Shared low-level atomic file I/O, locking, and UTC utilities."""

from __future__ import annotations

import fcntl
import os
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}


def ensure_utc(dt: datetime | None = None) -> datetime:
    """Return a timezone-aware UTC datetime (defaulting to current UTC time)."""
    if dt is None:
        return datetime.now(timezone.utc)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def fsync_directory(directory: Path) -> None:
    """Sync the containing directory so os.replace entries survive crashes."""
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_text(path: Path, content: str, *, on_replaced: Callable[[Path], None] | None = None) -> Path:
    """Atomically write UTF-8 text via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved_parent = path.parent.resolve()
    target = resolved_parent / path.name
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=resolved_parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        if on_replaced is not None:
            on_replaced(resolved_parent)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return path


@contextmanager
def interprocess_lock(lock_path: Path) -> Iterator[None]:
    """Serialize access across threads and processes using a thread lock + flock."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    resolved = lock_path.parent.resolve() / lock_path.name
    with _THREAD_LOCKS_GUARD:
        tlock = _THREAD_LOCKS.setdefault(resolved, threading.Lock())
    with ExitStack() as stack:
        stack.enter_context(tlock)
        fd = os.open(resolved, os.O_CREAT | os.O_RDWR, 0o600)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        stack.callback(fcntl.flock, fd, fcntl.LOCK_UN)
        yield
