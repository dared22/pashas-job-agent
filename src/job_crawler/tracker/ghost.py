"""Ghost-job and stale-posting telemetry heuristics."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any
from job_crawler._common import ensure_utc
from job_crawler.models.application import ApplicationRecord, PostingSnapshot
from job_crawler.models.job import LedgerRecord, SelectedJob, VerifiedCandidate
from job_crawler.pipeline.gates import _FINN_TZ, _is_finn_job
from job_crawler.pipeline.normalize import parse_datetime

STALE_POSTING_DAYS = 30
REPOST_GAP_DAYS = 14
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SnapshotOrRecord = PostingSnapshot | ApplicationRecord | VerifiedCandidate | SelectedJob | Mapping[str, Any]
LedgerLike = LedgerRecord | Mapping[str, Any] | None


def _get_field(obj: object, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


_POSTING_METADATA_KEYS = frozenset({"deadline", "posted_at", "rolling"})


def _has_posting_metadata(obj: object) -> bool:
    if isinstance(obj, Mapping):
        return bool(_POSTING_METADATA_KEYS.intersection(obj.keys()))
    return hasattr(obj, "deadline")


def _is_date_only(raw_value: object) -> bool:
    if isinstance(raw_value, date) and not isinstance(raw_value, datetime):
        return True
    return isinstance(raw_value, str) and bool(_DATE_ONLY_RE.fullmatch(raw_value.strip()))


def _is_finn_posting(obj: object) -> bool:
    return _is_finn_job({
        "source": _get_field(obj, "source"),
        "source_id": _get_field(obj, "source_id"),
        "url": _get_field(obj, "url"),
    })


def detect_ghost_signals(
    snapshot_or_record: SnapshotOrRecord,
    ledger_entry: LedgerLike = None,
    *,
    now: datetime | None = None,
) -> tuple[str, ...]:
    """Return human-readable ghost-job / staleness warning strings for a posting."""
    ref_now = ensure_utc(now)
    warnings: list[str] = []

    posted_at = parse_datetime(_get_field(snapshot_or_record, "posted_at"))
    raw_deadline = _get_field(snapshot_or_record, "deadline")
    deadline = parse_datetime(raw_deadline)
    rolling = _get_field(snapshot_or_record, "rolling") is True

    first_seen = parse_datetime(_get_field(ledger_entry, "first_seen"))
    if first_seen is None:
        first_seen = parse_datetime(_get_field(snapshot_or_record, "first_seen"))

    # 1. Stale posting (>30 days since posted_at or first_seen without rolling admissions)
    if not rolling:
        posted_age = (ref_now - posted_at).days if posted_at is not None else None
        seen_age = (ref_now - first_seen).days if first_seen is not None else None
        if posted_age is not None and posted_age > STALE_POSTING_DAYS:
            warnings.append(f"stale_posting: posted {posted_age} days ago without rolling admissions")
        elif seen_age is not None and seen_age > STALE_POSTING_DAYS:
            warnings.append(f"stale_posting: first seen {seen_age} days ago without rolling admissions")

    # 2. Repeated reposting pattern (first_seen significantly older than posted_at by >14 days)
    if first_seen is not None and posted_at is not None:
        repost_gap = (posted_at - first_seen).days
        if repost_gap > REPOST_GAP_DAYS:
            warnings.append(f"reposted_listing: first seen {repost_gap} days before stated posted_at")

    # 3. Missing or expired deadlines (matching pipeline's Oslo calendar-date rule for date-only FINN deadlines)
    if deadline is not None:
        if _is_date_only(raw_deadline):
            ref_date = ref_now.astimezone(_FINN_TZ).date() if _is_finn_posting(snapshot_or_record) else ref_now.date()
            expired = deadline.date() < ref_date
        else:
            expired = deadline < ref_now
        if expired:
            warnings.append(f"expired_deadline: application deadline {deadline.date().isoformat()} has passed")
    elif _has_posting_metadata(snapshot_or_record) and not rolling:
        warnings.append("missing_deadline: no application deadline or rolling status specified")

    return tuple(dict.fromkeys(warnings))
