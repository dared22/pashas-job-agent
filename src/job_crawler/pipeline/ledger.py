"""Version-2 job ledger persistence, URL alias coalescing, and delivery promotion."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from job_crawler._common import atomic_write_text, ensure_utc
from job_crawler.models.job import VerifiedCandidate
from job_crawler.pipeline.normalize import (
    candidate_to_dict,
    canonicalize_url,
    clean_text,
    parse_datetime,
    record_urls,
)

LEDGER_VERSION = 2
SUPPRESSED_STATUSES = frozenset({"reported", "legacy_seen", "pending_delivery"})
_STATUS_PRIORITY = {"pending_delivery": 0, "reported": 1, "legacy_seen": 2, "eligible_unreported": 3, "rejected": 4}
_LINKEDIN_URL_RE = re.compile(r"https?://(?:[^/]+\.)?linkedin\.com/")


def load_ledger(path: Path, legacy_path: Path | None = None) -> dict[str, Any]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("jobs"), dict):
                data.setdefault("version", LEDGER_VERSION)
                return data
        except (json.JSONDecodeError, OSError):
            pass
    jobs: dict[str, dict[str, Any]] = {}
    if legacy_path is not None and legacy_path.exists():
        try:
            legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            legacy = []
        if isinstance(legacy, list):
            for raw in legacy:
                if fp := canonicalize_url(str(raw)):
                    jobs[fp] = {"url": str(raw), "status": "legacy_seen", "first_seen": None, "last_seen": None}
    return {"version": LEDGER_VERSION, "jobs": jobs}


def save_ledger(path: Path, ledger: dict[str, Any]) -> Path:
    return atomic_write_text(path, json.dumps(ledger, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def coalesce_candidates(candidates: Sequence[VerifiedCandidate | Mapping[str, Any]], ledger: Mapping[str, Any]) -> list[dict[str, Any]]:
    ledger_jobs = ledger.get("jobs") if isinstance(ledger.get("jobs"), Mapping) else {}
    known_entries = [(k, record_urls({**rec, "url": k})) for k, rec in ledger_jobs.items() if isinstance(rec, Mapping)]

    groups: list[dict[str, Any]] = []
    for raw_item in candidates:
        if not isinstance(raw_item, (VerifiedCandidate, Mapping)):
            continue
        raw = candidate_to_dict(raw_item)
        urls = record_urls(raw)
        while True:
            before = len(urls)
            for _, known in known_entries:
                if urls & known:
                    urls |= known
            if len(urls) == before:
                break
        matching = [g for g in groups if urls & g["urls"]]
        rows = [raw]
        for g in matching:
            urls |= g["urls"]
            rows.extend(g["rows"])
            groups.remove(g)
        groups.append({"urls": urls, "rows": rows})

    result: list[dict[str, Any]] = []
    for g in groups:
        rows = sorted(
            g["rows"],
            key=lambda r: (
                not bool(canonicalize_url(clean_text(r.get("url")))),
                bool(_LINKEDIN_URL_RE.match(str(r.get("url", "")))),
                -len(clean_text(r.get("description"))),
                clean_text(r.get("url")),
            ),
        )
        job = dict(rows[0])
        job["url"] = canonicalize_url(clean_text(job.get("url")))
        job["alternate_urls"] = sorted(g["urls"] - {job["url"]})
        job["_previous_keys"] = [k for k, known in known_entries if known & g["urls"]]
        result.append(job)
    return result


def previous_record(job: Mapping[str, Any], ledger: Mapping[str, Any]) -> dict[str, Any]:
    ledger_jobs = ledger.get("jobs") if isinstance(ledger.get("jobs"), Mapping) else {}
    records = [ledger_jobs[k] for k in job.get("_previous_keys", ()) if k in ledger_jobs and isinstance(ledger_jobs[k], Mapping)]
    if not records:
        return {}
    prev = dict(min(records, key=lambda r: (_STATUS_PRIORITY.get(str(r.get("status") or ""), 99), r.get("content_hash") is None)))
    if first_seen := [r["first_seen"] for r in records if r.get("first_seen")]:
        prev["first_seen"] = min(first_seen, key=lambda s: parse_datetime(s) or datetime.max.replace(tzinfo=timezone.utc))
    if reported := [r["reported_at"] for r in records if r.get("reported_at")]:
        prev["reported_at"] = max(reported, key=lambda s: parse_datetime(s) or datetime.min.replace(tzinfo=timezone.utc))
    return prev


def update_ledger(
    ledger: dict[str, Any], processed: Sequence[Mapping[str, Any]], selected: Sequence[Mapping[str, Any]],
    now: datetime, *, selected_status: Literal["reported", "pending_delivery"] = "reported",
) -> None:
    ledger.setdefault("version", LEDGER_VERSION)
    jobs = ledger.setdefault("jobs", {})
    selected_urls = {j["url"] for j in selected if j.get("url")}
    ts = ensure_utc(now).isoformat()
    for job in processed:
        if not (fp := job.get("url")):
            continue
        prev = previous_record(job, ledger)
        for key in job.get("_previous_keys", ()):
            jobs.pop(key, None)
        is_sel = fp in selected_urls
        status = selected_status if is_sel else job["status"]
        score = prev.get("score") if (job.get("score") is None and status in SUPPRESSED_STATUSES) else job.get("score")
        entry: dict[str, Any] = {
            "url": fp, "alternate_urls": list(job.get("alternate_urls", ())),
            "title": clean_text(job.get("title")), "company": clean_text(job.get("company")),
            "country": job.get("country"), "lane": job.get("lane"), "score": score, "status": status,
            "rejection_reason": job.get("rejection_reason"), "content_hash": job.get("content_hash"),
            "first_seen": prev.get("first_seen") or ts, "last_seen": ts,
            "reported_at": ts if (is_sel and selected_status == "reported") else prev.get("reported_at"),
        }
        src_hash = (
            prev.get("source_content_hash") or job.get("source_content_hash")
            if (status == "pending_delivery" and prev.get("status") == "pending_delivery")
            else job.get("source_content_hash") or prev.get("source_content_hash")
        )
        if src_hash:
            entry["source_content_hash"] = src_hash
        jobs[fp] = entry


def promote_pending_delivery(ledger: dict[str, Any], urls: Iterable[str], now: datetime | None = None) -> list[str]:
    jobs = ledger.get("jobs")
    targets = {c for raw in urls if (c := canonicalize_url(raw))}
    if not isinstance(jobs, dict) or not targets:
        return []
    ts = ensure_utc(now).isoformat()
    promoted: list[str] = []
    for key, rec in jobs.items():
        if isinstance(rec, dict) and rec.get("status") == "pending_delivery" and (key in targets or (record_urls({**rec, "url": key}) & targets)):
            rec["status"] = "reported"
            rec["reported_at"] = rec["last_seen"] = ts
            promoted.append(key)
    return promoted
