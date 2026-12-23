"""Human-in-the-loop assisted application handoff, OS launchers, and receipt recording."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from job_crawler._common import atomic_write_text, ensure_utc, fsync_directory
from job_crawler.models import ApplicationRecord
from job_crawler.tracker.store import ApplicationStore

OpenBrowserFn = Callable[[str], bool]
RevealFolderFn = Callable[[Path], bool]
CopyClipboardFn = Callable[[str], bool]


@dataclass(frozen=True)
class AssistedApplyResult:
    job_id: str
    apply_url: str
    packet_dir: Path | None
    opened_browser: bool
    revealed_folder: bool
    copied_qa: bool
    marked_submitted: bool
    receipt_path: Path | None


def validate_apply_url(raw_url: str) -> str:
    if not isinstance(raw_url, str):
        raise ValueError(f"apply_url must be a string, got {type(raw_url).__name__}")
    if not (cleaned := raw_url.strip()):
        raise ValueError("apply_url must be non-empty")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(f"apply_url contains whitespace or control characters: {raw_url!r}")
    try:
        parsed = urlsplit(cleaned)
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"malformed apply_url: {raw_url!r}") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(
            f"apply_url must use http:// or https:// with a valid hostname: {raw_url!r}"
        )
    return cleaned


def open_url_in_browser(url: str) -> bool:
    try:
        return bool(webbrowser.open(url))
    except Exception:
        return False


def open_path_in_os(folder: Path | str) -> bool:
    target = str(folder)
    try:
        if sys.platform == "win32" and callable(sf := getattr(os, "startfile", None)):
            sf(target)
            return True
        cmd = (
            ["open", target]
            if sys.platform == "darwin"
            else (["explorer", target] if sys.platform == "win32" else ["xdg-open", target])
        )
        return subprocess.run(cmd, check=False).returncode == 0
    except OSError:
        return False


def copy_text_to_system_clipboard(text: str) -> bool:
    try:
        cmds = (
            (["pbcopy"],)
            if sys.platform == "darwin"
            else (
                (["clip"],)
                if sys.platform == "win32"
                else (
                    ["wl-copy"],
                    ["xclip", "-selection", "clipboard"],
                    ["xsel", "--clipboard", "--input"],
                )
            )
        )
        for cmd in cmds:
            if sys.platform in {"darwin", "win32"} or shutil.which(cmd[0]):
                return subprocess.run(cmd, input=text, text=True, check=False).returncode == 0
        return False
    except OSError:
        return False


def format_qa_answers_for_clipboard(qa_answers_path: Path) -> str | None:
    if not qa_answers_path.is_file():
        return None
    try:
        payload = json.loads(qa_answers_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(payload, dict)
        or not isinstance(raw_answers := payload.get("answers"), list)
        or not raw_answers
    ):
        return None
    blocks = []
    for item in raw_answers:
        if isinstance(item, dict) and (q := str(item.get("question") or "").strip()):
            a = str(item.get("answer") or "").strip()
            a = (
                "[NEEDS USER INPUT]"
                if not a
                else (f"{a} [VERIFY]" if item.get("needs_user_input") else a)
            )
            blocks.append(f"Q: {q}\nA: {a}")
    return "\n\n".join(blocks) if blocks else None


def run_assisted_apply(
    record: ApplicationRecord,
    *,
    store: ApplicationStore,
    apply_url: str | None = None,
    open_browser_fn: OpenBrowserFn | None = None,
    reveal_folder_fn: RevealFolderFn | None = None,
    copy_clipboard_fn: CopyClipboardFn | None = None,
    mark_submitted: bool = False,
    dry_run: bool = False,
    now: datetime | None = None,
) -> AssistedApplyResult:
    target_url = validate_apply_url(apply_url if apply_url is not None else record.url)
    packet_dir = Path(record.packet_dir) if record.packet_dir else None
    valid_dir = packet_dir if (packet_dir is not None and packet_dir.is_dir()) else None
    opened = revealed = copied = marked = False
    receipt_path: Path | None = None
    if not dry_run:
        opened = bool((open_browser_fn or open_url_in_browser)(target_url))
        if valid_dir is not None:
            revealed = bool((reveal_folder_fn or open_path_in_os)(valid_dir))
            if qa := format_qa_answers_for_clipboard(valid_dir / "qa_answers.json"):
                copied = bool((copy_clipboard_fn or copy_text_to_system_clipboard)(qa))
        if mark_submitted:
            ts = ensure_utc(now)
            store.transition(
                record.job_id, "submitted", note="submitted via assisted apply", now=ts
            )
            marked = True
            if valid_dir is not None:
                receipt_path = valid_dir / "receipt.json"
                receipt = {
                    "job_id": record.job_id,
                    "title": record.title,
                    "company": record.company,
                    "apply_url": target_url,
                    "submitted_at": ts.isoformat(),
                    "mode": "assisted",
                    "packet_dir": str(valid_dir),
                    "cv_pdf_path": record.cv_pdf_path,
                    "cover_letter_pdf_path": record.cover_letter_pdf_path,
                }
                atomic_write_text(
                    receipt_path,
                    json.dumps(receipt, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                    on_replaced=fsync_directory,
                )
    return AssistedApplyResult(
        job_id=record.job_id,
        apply_url=target_url,
        packet_dir=valid_dir,
        opened_browser=opened,
        revealed_folder=revealed,
        copied_qa=copied,
        marked_submitted=marked,
        receipt_path=receipt_path,
    )


__all__ = [
    "AssistedApplyResult",
    "CopyClipboardFn",
    "OpenBrowserFn",
    "RevealFolderFn",
    "copy_text_to_system_clipboard",
    "format_qa_answers_for_clipboard",
    "open_path_in_os",
    "open_url_in_browser",
    "run_assisted_apply",
    "validate_apply_url",
]
