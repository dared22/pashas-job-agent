"""Atomic versioned JSON application tracker and ghost-job telemetry."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from job_crawler._common import atomic_write_text, ensure_utc, fsync_directory, interprocess_lock
from job_crawler.models import (
    APPLICATION_STATUSES,
    SAFE_JOB_ID_RE,
    ApplicationRecord,
    ApplicationStatus,
    ATSPlatform,
    LedgerRecord,
    PostingSnapshot,
    SelectedJob,
    StatusTransition,
    VerifiedCandidate,
)
from job_crawler.pipeline.normalize import (
    FINN_TZ,
    canonicalize_url,
    is_date_only,
    is_finn_job,
    parse_datetime,
)
from job_crawler.pipeline.postings import job_id_for_url

STORE_VERSION = 1
STALE_POSTING_DAYS = 30
REPOST_GAP_DAYS = 14
_VALID_STATUSES = frozenset(APPLICATION_STATUSES)
_MIN_UTC = datetime.min.replace(tzinfo=timezone.utc)
_SUBMITTED_STATUSES = frozenset({"submitted", "interviewing", "offer"})
_STATUS_RANK: dict[ApplicationStatus, int] = {
    "queued": 0,
    "packet_ready": 1,
    "approved": 2,
    "needs_manual_submit": 3,
    "submitted": 4,
    "interviewing": 5,
    "rejected": 6,
    "withdrawn": 6,
    "offer": 7,
}
_ATS_RANK: dict[ATSPlatform, int] = {
    "custom": 0,
    "finn": 1,
    "bindeleddet": 1,
    "greenhouse": 2,
    "lever": 2,
    "ashby": 2,
    "workday": 2,
}
_POSTING_META_KEYS = frozenset({"deadline", "posted_at", "rolling"})
SnapshotOrRecord = (
    PostingSnapshot | ApplicationRecord | VerifiedCandidate | SelectedJob | Mapping[str, Any]
)
LedgerLike = LedgerRecord | Mapping[str, Any] | None


class _UnsetType:
    pass


_UNSET = _UnsetType()


class ApplicationStoreError(ValueError):
    """Raised when the application store file is corrupt or has an unsupported schema."""


@dataclass
class _StoreAliases:
    job_ids: dict[str, str] = field(default_factory=dict)
    urls: dict[str, str] = field(default_factory=dict)


def detect_ghost_signals(
    snapshot_or_record: SnapshotOrRecord,
    ledger_entry: LedgerLike = None,
    *,
    now: datetime | None = None,
) -> tuple[str, ...]:
    """Return human-readable ghost-job / staleness warning strings for a posting."""
    get = lambda obj, k: (
        None if obj is None else (obj.get(k) if isinstance(obj, Mapping) else getattr(obj, k, None))
    )
    ref_now, warnings = ensure_utc(now), []
    posted_at, raw_dl, rolling = (
        parse_datetime(get(snapshot_or_record, "posted_at")),
        get(snapshot_or_record, "deadline"),
        get(snapshot_or_record, "rolling") is True,
    )
    deadline = parse_datetime(raw_dl)
    first_seen = parse_datetime(get(ledger_entry, "first_seen")) or parse_datetime(
        get(snapshot_or_record, "first_seen")
    )
    if not rolling:
        if posted_at is not None and (age := (ref_now - posted_at).days) > STALE_POSTING_DAYS:
            warnings.append(f"stale_posting: posted {age} days ago without rolling admissions")
        elif first_seen is not None and (age := (ref_now - first_seen).days) > STALE_POSTING_DAYS:
            warnings.append(f"stale_posting: first seen {age} days ago without rolling admissions")
    if (
        first_seen is not None
        and posted_at is not None
        and (gap := (posted_at - first_seen).days) > REPOST_GAP_DAYS
    ):
        warnings.append(f"reposted_listing: first seen {gap} days before stated posted_at")
    if deadline is not None:
        if is_date_only(raw_dl):
            ref_date = (
                ref_now.astimezone(FINN_TZ).date()
                if is_finn_job(
                    {k: get(snapshot_or_record, k) for k in ("source", "source_id", "url")}
                )
                else ref_now.date()
            )
            expired = deadline.date() < ref_date
        else:
            expired = deadline < ref_now
        if expired:
            warnings.append(
                f"expired_deadline: application deadline {deadline.date().isoformat()} has passed"
            )
    elif (
        bool(_POSTING_META_KEYS & set(snapshot_or_record.keys()))
        if isinstance(snapshot_or_record, Mapping)
        else hasattr(snapshot_or_record, "deadline")
    ) and not rolling:
        warnings.append("missing_deadline: no application deadline or rolling status specified")
    return tuple(dict.fromkeys(warnings))


def _has_submission_evidence(rec: ApplicationRecord) -> bool:
    return (
        rec.submitted_at is not None
        or rec.status in _SUBMITTED_STATUSES
        or any(tr.to_status in _SUBMITTED_STATUSES for tr in rec.history)
    )


def _has_packet(rec: ApplicationRecord) -> bool:
    return any(v is not None for v in (rec.packet_dir, rec.cv_pdf_path, rec.cover_letter_pdf_path))


def _normalize_warnings(warnings: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(c for item in warnings if isinstance(item, str) and (c := item.strip()))
    )


class ApplicationStore:
    """Versioned, lock-protected, atomically persisted store of ApplicationRecord objects."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock_path = self.path.with_name(f".{self.path.name}.lock")

    def _load_state_unlocked(self) -> tuple[dict[str, ApplicationRecord], _StoreAliases]:
        if not self.path.exists():
            return {}, _StoreAliases()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApplicationStoreError(
                f"failed to read application store {self.path}: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise ApplicationStoreError(f"application store {self.path} must be a JSON object")
        if (version := payload.get("version")) != STORE_VERSION:
            raise ApplicationStoreError(f"unsupported application store version: {version!r}")
        if not isinstance(raw_apps := payload.get("applications"), dict):
            raise ApplicationStoreError(
                f"application store {self.path} has invalid 'applications' mapping"
            )

        records: dict[str, ApplicationRecord] = {}
        for key, raw_record in raw_apps.items():
            try:
                rec = ApplicationRecord.model_validate(raw_record)
            except ValidationError as exc:
                raise ApplicationStoreError(
                    f"invalid application record {key!r} in {self.path}: {exc}"
                ) from exc
            if key != rec.job_id:
                raise ApplicationStoreError(
                    f"mismatched application store key {key!r} for record job_id {rec.job_id!r}"
                )
            records[rec.job_id] = rec

        aliases = _StoreAliases()
        if (raw_aliases := payload.get("aliases")) is not None:
            if not isinstance(raw_aliases, dict):
                raise ApplicationStoreError(
                    f"application store {self.path} has invalid 'aliases' mapping"
                )
            raw_ids, raw_urls = raw_aliases.get("job_ids", {}), raw_aliases.get("urls", {})
            if not isinstance(raw_ids, dict) or not isinstance(raw_urls, dict):
                raise ApplicationStoreError(
                    f"application store {self.path} has invalid 'aliases' structure"
                )
            aliases.job_ids = {
                k: v
                for k, v in raw_ids.items()
                if isinstance(k, str)
                and isinstance(v, str)
                and SAFE_JOB_ID_RE.fullmatch(k)
                and v in records
                and k != v
            }
            aliases.urls = {
                can: v
                for u, v in raw_urls.items()
                if isinstance(u, str)
                and isinstance(v, str)
                and v in records
                and (can := canonicalize_url(u))
            }
        return records, aliases

    def _save_state_unlocked(
        self, records: Mapping[str, ApplicationRecord], aliases: _StoreAliases
    ) -> Path:
        payload: dict[str, object] = {
            "version": STORE_VERSION,
            "applications": {
                jid: rec.model_dump(mode="json") for jid, rec in sorted(records.items())
            },
        }
        if aliases.job_ids or aliases.urls:
            payload["aliases"] = {
                "job_ids": dict(sorted(aliases.job_ids.items())),
                "urls": dict(sorted(aliases.urls.items())),
            }
        return atomic_write_text(
            self.path,
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            on_replaced=fsync_directory,
        )

    @staticmethod
    def _resolve_id(
        job_id: str, records: Mapping[str, ApplicationRecord], aliases: _StoreAliases
    ) -> str | None:
        return (
            job_id
            if job_id in records
            else (t if (t := aliases.job_ids.get(job_id)) and t in records else None)
        )

    def _mutate_record(
        self, job_id: str, updater: Callable[[ApplicationRecord], ApplicationRecord]
    ) -> ApplicationRecord:
        with interprocess_lock(self._lock_path):
            records, aliases = self._load_state_unlocked()
            if (resolved_id := self._resolve_id(job_id, records, aliases)) is None:
                raise KeyError(f"unknown application job_id: {job_id!r}")
            updated = updater(records[resolved_id])
            records[resolved_id] = updated
            self._save_state_unlocked(records, aliases)
            return updated

    def load(self) -> dict[str, ApplicationRecord]:
        with interprocess_lock(self._lock_path):
            return self._load_state_unlocked()[0]

    def upsert_from_snapshot(
        self,
        snapshot: PostingSnapshot,
        ghost_warnings: Sequence[str] | None = None,
        now: datetime | None = None,
    ) -> ApplicationRecord:
        ts = ensure_utc(now).isoformat()
        with interprocess_lock(self._lock_path):
            records, aliases = self._load_state_unlocked()
            alias_urls = {
                c
                for raw in (snapshot.url, *snapshot.alternate_urls)
                if (c := canonicalize_url(raw))
            }
            cand_ids = {snapshot.job_id} | {job_id_for_url(u) for u in alias_urls}
            resolved = {
                r for cid in cand_ids if (r := self._resolve_id(cid, records, aliases)) is not None
            } | {t for u in alias_urls if (t := aliases.urls.get(u)) and t in records}
            matches = [
                r
                for r in records.values()
                if r.job_id in resolved or canonicalize_url(r.url) in alias_urls
            ]

            if not matches:
                record = ApplicationRecord(
                    job_id=snapshot.job_id,
                    url=snapshot.url,
                    title=snapshot.title,
                    company=snapshot.company,
                    country=snapshot.country,
                    lane=snapshot.lane,
                    match_score=snapshot.score,
                    ats_platform=snapshot.ats_platform,
                    status="queued",
                    ghost_warnings=_normalize_warnings(ghost_warnings or ()),
                    created_at=ts,
                    updated_at=ts,
                    history=(
                        StatusTransition(
                            from_status=None,
                            to_status="queued",
                            at=ts,
                            note="queued from posting snapshot",
                        ),
                    ),
                )
            else:
                matches.sort(
                    key=lambda r: (
                        not _has_submission_evidence(r),
                        -_STATUS_RANK.get(r.status, 0),
                        not _has_packet(r),
                        r.job_id != snapshot.job_id,
                        parse_datetime(r.created_at) or _MIN_UTC,
                        r.job_id,
                    )
                )
                primary, others = matches[0], matches[1:]
                has_scores = lambda r: any(
                    v is not None for v in (r.ats_score_before, r.ats_score_after, r.critic_score)
                )
                pkt_src = (
                    primary
                    if _has_packet(primary)
                    else next(
                        (r for r in matches if _has_packet(r)),
                        primary
                        if has_scores(primary)
                        else next((r for r in matches if has_scores(r)), primary),
                    )
                )
                best_ats = max((r.ats_platform for r in matches), key=lambda p: _ATS_RANK[p])
                ats_platform = (
                    snapshot.ats_platform
                    if (
                        snapshot.apply_url_explicit
                        or _ATS_RANK[snapshot.ats_platform] >= _ATS_RANK[best_ats]
                    )
                    else best_ats
                )
                warnings = _normalize_warnings(
                    ghost_warnings
                    if ghost_warnings is not None
                    else [w for r in matches for w in r.ghost_warnings]
                )
                merged_history = primary.history
                if others:
                    ordered_trs = sorted(
                        (
                            (parse_datetime(tr.at) or _MIN_UTC, idx, tr)
                            for idx, tr in enumerate(tr for r in matches for tr in r.history)
                        ),
                        key=lambda x: x[:2],
                    )
                    merged_history = (
                        *[tr for _, _, tr in ordered_trs],
                        StatusTransition(
                            from_status=primary.status,
                            to_status=primary.status,
                            at=ts,
                            note=f"reconciled linked application records: {', '.join(r.job_id for r in others)}",
                        ),
                    )
                sub_cands = [r.submitted_at for r in matches if r.submitted_at]
                submitted_at = (
                    (
                        primary.submitted_at
                        or (
                            min(sub_cands, key=lambda s: parse_datetime(s) or _MIN_UTC)
                            if sub_cands
                            else None
                        )
                    )
                    if _has_submission_evidence(primary)
                    else None
                )
                record = primary.model_copy(
                    update={
                        "url": snapshot.url,
                        "title": snapshot.title,
                        "company": snapshot.company,
                        "country": snapshot.country,
                        "lane": snapshot.lane,
                        "match_score": snapshot.score
                        if snapshot.score is not None
                        else next(
                            (r.match_score for r in matches if r.match_score is not None), None
                        ),
                        "ats_platform": ats_platform,
                        "packet_dir": pkt_src.packet_dir,
                        "cv_pdf_path": pkt_src.cv_pdf_path,
                        "cover_letter_pdf_path": pkt_src.cover_letter_pdf_path,
                        "ats_score_before": pkt_src.ats_score_before,
                        "ats_score_after": pkt_src.ats_score_after,
                        "critic_score": pkt_src.critic_score,
                        "ghost_warnings": warnings,
                        "notes": primary.notes
                        if not others
                        else tuple(n for r in matches for n in r.notes),
                        "created_at": min(
                            (r.created_at for r in matches),
                            key=lambda s: parse_datetime(s) or _MIN_UTC,
                        ),
                        "updated_at": ts,
                        "submitted_at": submitted_at,
                        "history": merged_history,
                    }
                )
                retired = {o.job_id for o in others}
                for old_id in retired:
                    records.pop(old_id, None)
                    aliases.job_ids[old_id] = record.job_id
                if snapshot.job_id != record.job_id:
                    aliases.job_ids[snapshot.job_id] = record.job_id
                aliases.job_ids.pop(record.job_id, None)
                for k, target in list(aliases.job_ids.items()):
                    if target in retired:
                        aliases.job_ids.pop(
                            k, None
                        ) if k == record.job_id else aliases.job_ids.__setitem__(k, record.job_id)
                for u, target in list(aliases.urls.items()):
                    if target in retired:
                        aliases.urls[u] = record.job_id

            for known_url in alias_urls | {c for r in matches if (c := canonicalize_url(r.url))}:
                aliases.urls[known_url] = record.job_id
            records[record.job_id] = record
            self._save_state_unlocked(records, aliases)
            return record

    def record_packet(
        self,
        job_id: str,
        *,
        packet_dir: str | Path | None | _UnsetType = _UNSET,
        cv_pdf_path: str | Path | None | _UnsetType = _UNSET,
        cover_letter_pdf_path: str | Path | None | _UnsetType = _UNSET,
        ats_score_before: float | None | _UnsetType = _UNSET,
        ats_score_after: float | None | _UnsetType = _UNSET,
        critic_score: float | None | _UnsetType = _UNSET,
        now: datetime | None = None,
    ) -> ApplicationRecord:
        ts = ensure_utc(now).isoformat()
        p_upd = {
            "packet_dir": packet_dir,
            "cv_pdf_path": cv_pdf_path,
            "cover_letter_pdf_path": cover_letter_pdf_path,
        }
        s_upd = {
            "ats_score_before": ats_score_before,
            "ats_score_after": ats_score_after,
            "critic_score": critic_score,
        }

        def _update(existing: ApplicationRecord) -> ApplicationRecord:
            data = existing.model_dump()
            for k, v in p_upd.items():
                if not isinstance(v, _UnsetType):
                    data[k] = (t or None) if v is not None and (t := str(v).strip()) else None
            for k, v in s_upd.items():
                if not isinstance(v, _UnsetType):
                    data[k] = v
            if existing.status == "queued" and any(data[k] is not None for k in p_upd):
                data["status"] = "packet_ready"
                data["history"] = (
                    *existing.history,
                    StatusTransition(
                        from_status="queued",
                        to_status="packet_ready",
                        at=ts,
                        note="application packet recorded",
                    ),
                )
            data["updated_at"] = ts
            return ApplicationRecord.model_validate(data)

        return self._mutate_record(job_id, _update)

    def transition(
        self,
        job_id: str,
        to_status: ApplicationStatus,
        *,
        note: str = "",
        now: datetime | None = None,
    ) -> ApplicationRecord:
        if to_status not in _VALID_STATUSES:
            raise ValueError(f"invalid application status: {to_status!r}")
        ts, cleaned_note = ensure_utc(now).isoformat(), note.strip()
        return self._mutate_record(
            job_id,
            lambda ex: ex.model_copy(
                update={
                    "status": to_status,
                    "updated_at": ts,
                    "submitted_at": ts
                    if (to_status == "submitted" and ex.submitted_at is None)
                    else ex.submitted_at,
                    "history": (
                        *ex.history,
                        StatusTransition(
                            from_status=ex.status, to_status=to_status, at=ts, note=cleaned_note
                        ),
                    ),
                }
            ),
        )

    def add_note(self, job_id: str, note: str, *, now: datetime | None = None) -> ApplicationRecord:
        if not (cleaned := note.strip()):
            raise ValueError("note must be non-empty")
        ts = ensure_utc(now).isoformat()
        return self._mutate_record(
            job_id,
            lambda ex: ex.model_copy(update={"notes": (*ex.notes, cleaned), "updated_at": ts}),
        )

    def get(self, job_id: str) -> ApplicationRecord | None:
        with interprocess_lock(self._lock_path):
            records, aliases = self._load_state_unlocked()
            return (
                records.get(rid)
                if (rid := self._resolve_id(job_id, records, aliases)) is not None
                else None
            )

    def get_by_url(self, url: str) -> ApplicationRecord | None:
        if not (canonical := canonicalize_url(url)):
            return None
        with interprocess_lock(self._lock_path):
            records, aliases = self._load_state_unlocked()
            if rid := self._resolve_id(job_id_for_url(canonical), records, aliases):
                return records[rid]
            if (tid := aliases.urls.get(canonical)) and tid in records:
                return records[tid]
            return next(
                (rec for rec in records.values() if canonicalize_url(rec.url) == canonical), None
            )

    def list_records(self, status: ApplicationStatus | None = None) -> list[ApplicationRecord]:
        if status is not None and status not in _VALID_STATUSES:
            raise ValueError(f"invalid application status filter: {status!r}")
        records = [r for r in self.load().values() if status is None or r.status == status]
        records.sort(
            key=lambda r: (parse_datetime(r.updated_at) or _MIN_UTC, r.job_id), reverse=True
        )
        return records

    def summary_counts(self) -> dict[str, int]:
        counts = Counter(rec.status for rec in self.load().values())
        return {status: counts[status] for status in APPLICATION_STATUSES if counts[status]}
