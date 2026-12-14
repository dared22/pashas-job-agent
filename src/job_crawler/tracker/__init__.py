"""Application lifecycle tracker and ghost-job telemetry."""

from __future__ import annotations

from job_crawler.tracker.ghost import REPOST_GAP_DAYS, STALE_POSTING_DAYS, detect_ghost_signals
from job_crawler.tracker.store import STORE_VERSION, ApplicationStore, ApplicationStoreError

__all__ = [
    "ApplicationStore",
    "ApplicationStoreError",
    "REPOST_GAP_DAYS",
    "STALE_POSTING_DAYS",
    "STORE_VERSION",
    "detect_ghost_signals",
]
