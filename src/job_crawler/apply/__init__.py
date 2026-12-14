"""Human-in-the-loop application handoff workflows."""

from __future__ import annotations

from job_crawler.apply.assisted import (
    AssistedApplyResult,
    CopyClipboardFn,
    OpenBrowserFn,
    RevealFolderFn,
    format_qa_answers_for_clipboard,
    run_assisted_apply,
    validate_apply_url,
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
