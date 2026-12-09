#!/usr/bin/env python3
"""Deterministic pre-fetch for bindeleddet.no (works in venv or bare stdlib Python 3)."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    from job_crawler.sources._utils import strip_html as _pkg_strip_html
    from job_crawler.sources.bindeleddet import (
        BINDELEDDET_API_URL as API_URL,
        BINDELEDDET_FRONTEND_URL_TMPL as FRONTEND_URL_TMPL,
    )
except ImportError:
    _pkg_strip_html = None
    API_URL = "https://apiv2.bindeleddet.no/jobs/"
    FRONTEND_URL_TMPL = "https://bindeleddet.no/jobs/{id}/"

BASE_DIR = Path(__file__).resolve().parent
SEEN_PATH = BASE_DIR / "state" / "seen_jobs.json"
LEDGER_PATH = BASE_DIR / "state" / "jobs.json"
OUT_PATH = BASE_DIR / "state" / "bindeleddet_candidates.json"
STALE_UNDATED_AFTER = timedelta(weeks=6)
TAG_RE = re.compile(r"<[^>]+>")


def strip_html(text: str) -> str:
    return _pkg_strip_html(text) if _pkg_strip_html is not None else re.sub(r"\s+", " ", TAG_RE.sub(" ", text or "")).strip()


def _pipeline_clean(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().replace("*", "")


def _hash_fields(job: dict, description: str, deadline: object) -> str:
    stable = {
        "title": _pipeline_clean(job.get("title")),
        "company": _pipeline_clean(job.get("company_name")),
        "location": _pipeline_clean(job.get("location")),
        "description": _pipeline_clean(description),
        "deadline": _pipeline_clean(deadline),
        "requirements": "",
    }
    return hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def _job_content_hash(job: dict, description: str) -> str:
    return _hash_fields(job, description, job.get("deadline"))


def _normalize_url_key(url: str) -> str:
    return url.strip().rstrip("/")


def load_ledger_entries() -> dict[str, tuple[str, str | None, str | None]]:
    """Return normalized URL -> (status, content_hash, source_content_hash)."""
    try:
        ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        entries: dict[str, tuple[str, str | None, str | None]] = {}
        priority = {"pending_delivery": 3, "reported": 2, "legacy_seen": 1}
        for fp, rec in ledger.get("jobs", {}).items():
            if not isinstance(rec, dict) or (status := rec.get("status")) not in priority:
                continue
            ch = rc.strip() if isinstance(rc := rec.get("content_hash"), str) and rc.strip() else None
            sh = rs.strip() if isinstance(rs := rec.get("source_content_hash"), str) and rs.strip() else None
            urls = [fp, *(u for u in (rec.get("url"), *(rec.get("alternate_urls") or ())) if isinstance(u, str) and u)]
            for cand in urls:
                if (key := _normalize_url_key(cand)) and (key not in entries or priority[status] > priority[entries[key][0]]):
                    entries[key] = (status, ch, sh)
        return entries
    except (FileNotFoundError, json.JSONDecodeError, AttributeError):
        pass
    try:
        return {
            _normalize_url_key(u): ("legacy_seen", None, None)
            for u in json.loads(SEEN_PATH.read_text(encoding="utf-8"))
            if isinstance(u, str) and u.strip()
        }
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def load_seen() -> set[str]:
    """Return URLs unconditionally suppressed (pending_delivery or hashless reported/legacy)."""
    return {u for u, (st, ch, sh) in load_ledger_entries().items() if st == "pending_delivery" or (ch is None and sh is None)}


def _adapter_formatted_description(job: dict, body: str) -> str:
    parts = [body] if body else []
    meta: list[str] = []
    if jt := re.sub(r"\s+", " ", str(job.get("job_type") or "")).strip():
        meta.append(f"Job type: {jt}")
    yl = job.get("year_levels")
    if isinstance(yl, list) and yl:
        if lvls := ", ".join(s for lvl in yl if (s := re.sub(r"\s+", " ", str(lvl)).strip())):
            meta.append(f"Year levels: {lvls}")
    elif isinstance(yl, str) and yl.strip():
        meta.append(f"Year levels: {yl.strip()}")
    if meta:
        parts.append(" | ".join(meta))
    return "\n".join(parts).strip()


def _adapter_source_hash(job: dict, body: str) -> str:
    dl = parse_dt(job.get("deadline"))
    return _hash_fields(job, _adapter_formatted_description(job, body), dl.isoformat() if dl is not None else "")


def _should_suppress(url: str, job: dict, description: str, entries: dict[str, tuple[str, str | None, str | None]]) -> bool:
    if (entry := entries.get(_normalize_url_key(url))) is None:
        return False
    status, ch, sh = entry
    if status == "pending_delivery" or (ch is None and sh is None):
        return True
    if not description:
        return False
    return (sh is not None and _adapter_source_hash(job, description) == sh) or (ch is not None and _job_content_hash(job, description) == ch)


def fetch_jobs() -> list:
    req = urllib.request.Request(API_URL, headers={"User-Agent": "job-crawler/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_dt(value):
    if not value:
        return None
    parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    return (parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def main() -> int:
    try:
        jobs = fetch_jobs()
    except Exception as exc:
        print(f"FETCH FAILED: {exc}", file=sys.stderr)
        return 1

    entries, now, candidates = load_ledger_entries(), datetime.now(timezone.utc), []
    for job in jobs:
        url = FRONTEND_URL_TMPL.format(id=job["id"])
        desc = strip_html(job.get("description", ""))
        if _should_suppress(url, job, desc, entries):
            continue
        deadline, created_at = parse_dt(job.get("deadline")), parse_dt(job.get("created_at"))
        if (deadline is not None and deadline < now) or (deadline is None and created_at is not None and (now - created_at) > STALE_UNDATED_AFTER):
            continue
        candidates.append({
            "id": job["id"], "url": url, "title": job.get("title"), "company_name": job.get("company_name"),
            "location": job.get("location"), "job_type": job.get("job_type"), "year_levels": job.get("year_levels"),
            "deadline": job.get("deadline"), "created_at": job.get("created_at"), "description": desc,
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps({"fetched_at": now.isoformat(), "source": API_URL, "total_open_postings": len(jobs), "new_candidates": len(candidates), "candidates": candidates}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"bindeleddet: {len(jobs)} open postings, {len(candidates)} new candidates -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
