"""Human-in-the-loop assisted application handoff and receipt recording."""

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
from job_crawler.models.application import ApplicationRecord
from job_crawler.tracker.store import ApplicationStore

OpenBrowserFn = Callable[[str], bool]
RevealFolderFn = Callable[[Path], bool]
CopyClipboardFn = Callable[[str], bool]


@dataclass(frozen=True)
class AssistedApplyResult:
    """Summary of an assisted application handoff execution."""

    job_id: str
    apply_url: str
    packet_dir: Path | None
    opened_browser: bool
    revealed_folder: bool
    copied_qa: bool
    marked_submitted: bool
    receipt_path: Path | None


def validate_apply_url(raw_url: str) -> str:
    """Validate that an application target URL uses http:// or https:// with a valid hostname."""
    if not isinstance(raw_url, str):
        raise ValueError(f"apply_url must be a string, got {type(raw_url).__name__}")
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("apply_url must be non-empty")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(f"apply_url contains whitespace or control characters: {raw_url!r}")
    try:
        parsed = urlsplit(cleaned)
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"malformed apply_url: {raw_url!r}") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"apply_url must use http:// or https:// with a valid hostname: {raw_url!r}")
    return cleaned


def _default_open_browser(url: str) -> bool:
    try:
        return bool(webbrowser.open(url))
    except Exception:
        return False


def _default_reveal_folder(folder: Path) -> bool:
    try:
        if sys.platform == "darwin":
            return subprocess.run(["open", str(folder)], check=False).returncode == 0
        if sys.platform == "win32":
            startfile = getattr(os, "startfile", None)
            if callable(startfile):
                startfile(str(folder))
                return True
            return subprocess.run(["explorer", str(folder)], check=False).returncode == 0
        return subprocess.run(["xdg-open", str(folder)], check=False).returncode == 0
    except OSError:
        return False


def _default_copy_clipboard(text: str) -> bool:
    try:
        if sys.platform == "darwin":
            return subprocess.run(["pbcopy"], input=text, text=True, check=False).returncode == 0
        if sys.platform == "win32":
            return subprocess.run(["clip"], input=text, text=True, check=False).returncode == 0
        for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
            if shutil.which(cmd[0]):
                return subprocess.run(cmd, input=text, text=True, check=False).returncode == 0
        return False
    except OSError:
        return False


def format_qa_answers_for_clipboard(qa_answers_path: Path) -> str | None:
    """Format generated Q&A screening answers from qa_answers.json for clipboard pasting."""
    if not qa_answers_path.is_file():
        return None
    try:
        payload = json.loads(qa_answers_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    raw_answers = payload.get("answers")
    if not isinstance(raw_answers, list) or not raw_answers:
        return None

    blocks: list[str] = []
    for item in raw_answers:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        if not question:
            continue
        answer = str(item.get("answer") or "").strip()
        needs_input = bool(item.get("needs_user_input"))
        if not answer:
            answer = "[NEEDS USER INPUT]"
        elif needs_input:
            answer = f"{answer} [VERIFY]"
        blocks.append(f"Q: {question}\nA: {answer}")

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
    """Open the job apply URL, reveal the packet folder, copy Q&A answers, and optionally record submission."""
    target_url = validate_apply_url(apply_url if apply_url is not None else record.url)

    packet_dir = Path(record.packet_dir) if record.packet_dir else None
    has_packet_dir = packet_dir is not None and packet_dir.is_dir()

    open_fn = open_browser_fn or _default_open_browser
    reveal_fn = reveal_folder_fn or _default_reveal_folder
    copy_fn = copy_clipboard_fn or _default_copy_clipboard

    opened_browser = False
    revealed_folder = False
    copied_qa = False
    marked_submitted = False
    receipt_path: Path | None = None

    if not dry_run:
        opened_browser = bool(open_fn(target_url))

        if has_packet_dir and packet_dir is not None:
            revealed_folder = bool(reveal_fn(packet_dir))
            formatted_qa = format_qa_answers_for_clipboard(packet_dir / "qa_answers.json")
            if formatted_qa:
                copied_qa = bool(copy_fn(formatted_qa))

        if mark_submitted:
            ts = ensure_utc(now)
            store.transition(
                record.job_id,
                "submitted",
                note="submitted via assisted apply",
                now=ts,
            )
            marked_submitted = True
            if has_packet_dir and packet_dir is not None:
                receipt_path = packet_dir / "receipt.json"
                receipt_payload = {
                    "job_id": record.job_id,
                    "title": record.title,
                    "company": record.company,
                    "apply_url": target_url,
                    "submitted_at": ts.isoformat(),
                    "mode": "assisted",
                    "packet_dir": str(packet_dir),
                    "cv_pdf_path": record.cv_pdf_path,
                    "cover_letter_pdf_path": record.cover_letter_pdf_path,
                }
                atomic_write_text(
                    receipt_path,
                    json.dumps(receipt_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                    on_replaced=fsync_directory,
                )

    return AssistedApplyResult(
        job_id=record.job_id,
        apply_url=target_url,
        packet_dir=packet_dir if has_packet_dir else None,
        opened_browser=opened_browser,
        revealed_folder=revealed_folder,
        copied_qa=copied_qa,
        marked_submitted=marked_submitted,
        receipt_path=receipt_path,
    )


__all__ = [
    "AssistedApplyResult",
    "CopyClipboardFn",
    "OpenBrowserFn",
    "RevealFolderFn",
    "format_qa_answers_for_clipboard",
    "run_assisted_apply",
    "validate_apply_url",
]
