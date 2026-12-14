"""Atomic versioned JSON persistence and lifecycle transitions for job applications."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from job_crawler._common import atomic_write_text, ensure_utc, fsync_directory, interprocess_lock
from job_crawler.models.application import (
    APPLICATION_STATUSES,
    ATSPlatform,
    ApplicationRecord,
    ApplicationStatus,
    PostingSnapshot,
    SAFE_JOB_ID_RE,
    StatusTransition,
)
from job_crawler.pipeline.normalize import canonicalize_url, parse_datetime
from job_crawler.pipeline.postings import job_id_for_url

STORE_VERSION = 1
_VALID_STATUSES = frozenset(APPLICATION_STATUSES)
_MIN_UTC = datetime.min.replace(tzinfo=timezone.utc)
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
_SUBMITTED_STATUSES = frozenset({"submitted", "interviewing", "offer"})
_ATS_RANK: dict[ATSPlatform, int] = {
    "custom": 0,
    "finn": 1,
    "bindeleddet": 1,
    "greenhouse": 2,
    "lever": 2,
    "ashby": 2,
    "workday": 2,
}


@dataclass
class _StoreAliases:
    job_ids: dict[str, str] = field(default_factory=dict)
    urls: dict[str, str] = field(default_factory=dict)


def _has_submission_evidence(record: ApplicationRecord) -> bool:
    return (
        record.submitted_at is not None
        or record.status in _SUBMITTED_STATUSES
        or any(tr.to_status in _SUBMITTED_STATUSES for tr in record.history)
    )


def _has_packet(record: ApplicationRecord) -> bool:
    return any(v is not None for v in (record.packet_dir, record.cv_pdf_path, record.cover_letter_pdf_path))


def _has_scores(record: ApplicationRecord) -> bool:
    return any(v is not None for v in (record.ats_score_before, record.ats_score_after, record.critic_score))


class _UnsetType:
    pass


_UNSET = _UnsetType()


class ApplicationStoreError(ValueError):
    """Raised when the application store file is corrupt or has an unsupported schema."""


def _path_str(value: str | Path | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_warnings(warnings: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(cleaned for item in warnings if isinstance(item, str) and (cleaned := item.strip())))


class ApplicationStore:
    """Versioned, lock-protected, atomically persisted store of ApplicationRecord objects."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock_path = self.path.with_name(f".{self.path.name}.lock")

    def _load_state_unlocked(self) -> tuple[dict[str, ApplicationRecord], _StoreAliases]:
        if not self.path.exists():
            return {}, _StoreAliases()
        try:
            raw_text = self.path.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApplicationStoreError(f"failed to read application store {self.path}: {exc}") from exc

        if not isinstance(payload, dict):
            raise ApplicationStoreError(f"application store {self.path} must be a JSON object")
        version = payload.get("version")
        if version != STORE_VERSION:
            raise ApplicationStoreError(f"unsupported application store version: {version!r}")
        raw_apps = payload.get("applications")
        if not isinstance(raw_apps, dict):
            raise ApplicationStoreError(f"application store {self.path} has invalid 'applications' mapping")

        records: dict[str, ApplicationRecord] = {}
        for key, raw_record in raw_apps.items():
            try:
                record = ApplicationRecord.model_validate(raw_record)
            except ValidationError as exc:
                raise ApplicationStoreError(f"invalid application record {key!r} in {self.path}: {exc}") from exc
            if key != record.job_id:
                raise ApplicationStoreError(
                    f"mismatched application store key {key!r} for record job_id {record.job_id!r}"
                )
            records[record.job_id] = record

        aliases = _StoreAliases()
        raw_aliases = payload.get("aliases")
        if raw_aliases is not None:
            if not isinstance(raw_aliases, dict):
                raise ApplicationStoreError(f"application store {self.path} has invalid 'aliases' mapping")
            raw_id_aliases = raw_aliases.get("job_ids", {})
            raw_url_aliases = raw_aliases.get("urls", {})
            if not isinstance(raw_id_aliases, dict) or not isinstance(raw_url_aliases, dict):
                raise ApplicationStoreError(f"application store {self.path} has invalid 'aliases' structure")
            for old_id, target_id in raw_id_aliases.items():
                if (
                    isinstance(old_id, str)
                    and isinstance(target_id, str)
                    and SAFE_JOB_ID_RE.fullmatch(old_id)
                    and target_id in records
                    and old_id != target_id
                ):
                    aliases.job_ids[old_id] = target_id
            for raw_url, target_id in raw_url_aliases.items():
                if (
                    isinstance(raw_url, str)
                    and isinstance(target_id, str)
                    and target_id in records
                    and (canonical := canonicalize_url(raw_url))
                ):
                    aliases.urls[canonical] = target_id
        return records, aliases

    def _save_state_unlocked(
        self,
        records: Mapping[str, ApplicationRecord],
        aliases: _StoreAliases,
    ) -> Path:
        payload: dict[str, object] = {
            "version": STORE_VERSION,
            "applications": {
                job_id: record.model_dump(mode="json")
                for job_id, record in sorted(records.items())
            },
        }
        if aliases.job_ids or aliases.urls:
            payload["aliases"] = {
                "job_ids": dict(sorted(aliases.job_ids.items())),
                "urls": dict(sorted(aliases.urls.items())),
            }
        serialized = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        return atomic_write_text(self.path, serialized, on_replaced=fsync_directory)

    @staticmethod
    def _resolve_id(
        job_id: str,
        records: Mapping[str, ApplicationRecord],
        aliases: _StoreAliases,
    ) -> str | None:
        if job_id in records:
            return job_id
        target = aliases.job_ids.get(job_id)
        if target and target in records:
            return target
        return None

    def load(self) -> dict[str, ApplicationRecord]:
        """Load and validate all tracked ApplicationRecord objects from disk."""
        with interprocess_lock(self._lock_path):
            records, _ = self._load_state_unlocked()
            return records

    def upsert_from_snapshot(
        self,
        snapshot: PostingSnapshot,
        ghost_warnings: Sequence[str] | None = None,
        now: datetime | None = None,
    ) -> ApplicationRecord:
        """Insert a new queued application, refresh an existing record, or reconcile linked aliases."""
        ts = ensure_utc(now).isoformat()
        with interprocess_lock(self._lock_path):
            records, aliases = self._load_state_unlocked()
            alias_urls = {
                canonical
                for raw in (snapshot.url, *snapshot.alternate_urls)
                if (canonical := canonicalize_url(raw))
            }
            candidate_ids = {snapshot.job_id} | {job_id_for_url(alias) for alias in alias_urls}
            resolved_ids = {
                resolved
                for cid in candidate_ids
                if (resolved := self._resolve_id(cid, records, aliases)) is not None
            }
            for alias_url in alias_urls:
                if (target := aliases.urls.get(alias_url)) and target in records:
                    resolved_ids.add(target)

            matches = [
                rec
                for rec in records.values()
                if rec.job_id in resolved_ids or canonicalize_url(rec.url) in alias_urls
            ]

            if not matches:
                warnings = _normalize_warnings(ghost_warnings or ())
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
                    ghost_warnings=warnings,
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
                primary = matches[0]
                others = matches[1:]

                packet_source = primary if _has_packet(primary) else next(
                    (rec for rec in matches if _has_packet(rec)),
                    primary if _has_scores(primary) else next((rec for rec in matches if _has_scores(rec)), primary),
                )

                if snapshot.apply_url_explicit:
                    ats_platform = snapshot.ats_platform
                else:
                    best_existing_ats = max((r.ats_platform for r in matches), key=lambda p: _ATS_RANK[p])
                    ats_platform = (
                        snapshot.ats_platform
                        if _ATS_RANK[snapshot.ats_platform] >= _ATS_RANK[best_existing_ats]
                        else best_existing_ats
                    )

                if ghost_warnings is not None:
                    warnings = _normalize_warnings(ghost_warnings)
                else:
                    warnings = _normalize_warnings([w for rec in matches for w in rec.ghost_warnings])

                merged_notes = (
                    primary.notes
                    if not others
                    else tuple(note for rec in matches for note in rec.notes)
                )
                earliest_created = min(
                    (rec.created_at for rec in matches),
                    key=lambda s: parse_datetime(s) or _MIN_UTC,
                )

                if others:
                    indexed_transitions = [
                        (parse_datetime(tr.at) or _MIN_UTC, idx, tr)
                        for idx, tr in enumerate(tr for rec in matches for tr in rec.history)
                    ]
                    indexed_transitions.sort(key=lambda item: (item[0], item[1]))
                    merged_history_list = [tr for _, _, tr in indexed_transitions]
                    merged_ids = ", ".join(rec.job_id for rec in others)
                    merged_history_list.append(
                        StatusTransition(
                            from_status=primary.status,
                            to_status=primary.status,
                            at=ts,
                            note=f"reconciled linked application records: {merged_ids}",
                        )
                    )
                    merged_history = tuple(merged_history_list)
                else:
                    merged_history = primary.history

                match_score = (
                    snapshot.score
                    if snapshot.score is not None
                    else next((r.match_score for r in matches if r.match_score is not None), None)
                )

                if _has_submission_evidence(primary):
                    submitted_at = primary.submitted_at
                    if submitted_at is None:
                        submitted_candidates = [rec.submitted_at for rec in matches if rec.submitted_at]
                        if submitted_candidates:
                            submitted_at = min(
                                submitted_candidates,
                                key=lambda s: parse_datetime(s) or _MIN_UTC,
                            )
                else:
                    submitted_at = None

                record = primary.model_copy(
                    update={
                        "url": snapshot.url,
                        "title": snapshot.title,
                        "company": snapshot.company,
                        "country": snapshot.country,
                        "lane": snapshot.lane,
                        "match_score": match_score,
                        "ats_platform": ats_platform,
                        "packet_dir": packet_source.packet_dir,
                        "cv_pdf_path": packet_source.cv_pdf_path,
                        "cover_letter_pdf_path": packet_source.cover_letter_pdf_path,
                        "ats_score_before": packet_source.ats_score_before,
                        "ats_score_after": packet_source.ats_score_after,
                        "critic_score": packet_source.critic_score,
                        "ghost_warnings": warnings,
                        "notes": merged_notes,
                        "created_at": earliest_created,
                        "updated_at": ts,
                        "submitted_at": submitted_at,
                        "history": merged_history,
                    }
                )

                retired_ids = {other.job_id for other in others}
                for other in others:
                    records.pop(other.job_id, None)

                for old_id in retired_ids:
                    aliases.job_ids[old_id] = record.job_id
                if snapshot.job_id != record.job_id:
                    aliases.job_ids[snapshot.job_id] = record.job_id
                aliases.job_ids.pop(record.job_id, None)
                for key, target in list(aliases.job_ids.items()):
                    if target in retired_ids:
                        if key == record.job_id:
                            aliases.job_ids.pop(key, None)
                        else:
                            aliases.job_ids[key] = record.job_id
                for url_key, target in list(aliases.urls.items()):
                    if target in retired_ids:
                        aliases.urls[url_key] = record.job_id

            all_known_urls = set(alias_urls)
            for rec in matches:
                if canonical := canonicalize_url(rec.url):
                    all_known_urls.add(canonical)
            for known_url in all_known_urls:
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
        """Attach generated packet paths/scores, advancing queued -> packet_ready once a packet exists."""
        ts = ensure_utc(now).isoformat()
        with interprocess_lock(self._lock_path):
            records, aliases = self._load_state_unlocked()
            resolved_id = self._resolve_id(job_id, records, aliases)
            if resolved_id is None:
                raise KeyError(f"unknown application job_id: {job_id!r}")
            existing = records[resolved_id]

            new_packet_dir = existing.packet_dir if isinstance(packet_dir, _UnsetType) else _path_str(packet_dir)
            new_cv_pdf = existing.cv_pdf_path if isinstance(cv_pdf_path, _UnsetType) else _path_str(cv_pdf_path)
            new_cover_pdf = (
                existing.cover_letter_pdf_path
                if isinstance(cover_letter_pdf_path, _UnsetType)
                else _path_str(cover_letter_pdf_path)
            )
            new_ats_before = existing.ats_score_before if isinstance(ats_score_before, _UnsetType) else ats_score_before
            new_ats_after = existing.ats_score_after if isinstance(ats_score_after, _UnsetType) else ats_score_after
            new_critic = existing.critic_score if isinstance(critic_score, _UnsetType) else critic_score

            has_packet_artifact = any(v is not None for v in (new_packet_dir, new_cv_pdf, new_cover_pdf))
            status = existing.status
            history = existing.history
            if existing.status == "queued" and has_packet_artifact:
                status = "packet_ready"
                history = (
                    *existing.history,
                    StatusTransition(
                        from_status="queued",
                        to_status="packet_ready",
                        at=ts,
                        note="application packet recorded",
                    ),
                )

            updated = ApplicationRecord.model_validate(
                {
                    **existing.model_dump(),
                    "status": status,
                    "packet_dir": new_packet_dir,
                    "cv_pdf_path": new_cv_pdf,
                    "cover_letter_pdf_path": new_cover_pdf,
                    "ats_score_before": new_ats_before,
                    "ats_score_after": new_ats_after,
                    "critic_score": new_critic,
                    "updated_at": ts,
                    "history": history,
                }
            )
            records[resolved_id] = updated
            self._save_state_unlocked(records, aliases)
            return updated

    def transition(
        self,
        job_id: str,
        to_status: ApplicationStatus,
        *,
        note: str = "",
        now: datetime | None = None,
    ) -> ApplicationRecord:
        """Transition an application to a new status and append an audit StatusTransition."""
        if to_status not in _VALID_STATUSES:
            raise ValueError(f"invalid application status: {to_status!r}")
        ts = ensure_utc(now).isoformat()
        cleaned_note = note.strip()
        with interprocess_lock(self._lock_path):
            records, aliases = self._load_state_unlocked()
            resolved_id = self._resolve_id(job_id, records, aliases)
            if resolved_id is None:
                raise KeyError(f"unknown application job_id: {job_id!r}")
            existing = records[resolved_id]

            transition = StatusTransition(
                from_status=existing.status,
                to_status=to_status,
                at=ts,
                note=cleaned_note,
            )
            submitted_at = existing.submitted_at
            if to_status == "submitted" and submitted_at is None:
                submitted_at = ts

            updated = existing.model_copy(
                update={
                    "status": to_status,
                    "updated_at": ts,
                    "submitted_at": submitted_at,
                    "history": (*existing.history, transition),
                }
            )
            records[resolved_id] = updated
            self._save_state_unlocked(records, aliases)
            return updated

    def add_note(
        self,
        job_id: str,
        note: str,
        *,
        now: datetime | None = None,
    ) -> ApplicationRecord:
        """Append a non-empty user/agent note to an existing application record."""
        cleaned = note.strip()
        if not cleaned:
            raise ValueError("note must be non-empty")
        ts = ensure_utc(now).isoformat()
        with interprocess_lock(self._lock_path):
            records, aliases = self._load_state_unlocked()
            resolved_id = self._resolve_id(job_id, records, aliases)
            if resolved_id is None:
                raise KeyError(f"unknown application job_id: {job_id!r}")
            existing = records[resolved_id]

            updated = existing.model_copy(
                update={
                    "notes": (*existing.notes, cleaned),
                    "updated_at": ts,
                }
            )
            records[resolved_id] = updated
            self._save_state_unlocked(records, aliases)
            return updated

    def get(self, job_id: str) -> ApplicationRecord | None:
        """Fetch a single application record by job_id (or retired alias ID), or None if not tracked."""
        with interprocess_lock(self._lock_path):
            records, aliases = self._load_state_unlocked()
            resolved_id = self._resolve_id(job_id, records, aliases)
            return records.get(resolved_id) if resolved_id is not None else None

    def get_by_url(self, url: str) -> ApplicationRecord | None:
        """Fetch a single application record by canonical URL (including reconciled alias URLs)."""
        canonical = canonicalize_url(url)
        if not canonical:
            return None
        with interprocess_lock(self._lock_path):
            records, aliases = self._load_state_unlocked()
            if resolved_id := self._resolve_id(job_id_for_url(canonical), records, aliases):
                return records[resolved_id]
            if (target_id := aliases.urls.get(canonical)) and target_id in records:
                return records[target_id]
            for record in records.values():
                if canonicalize_url(record.url) == canonical:
                    return record
            return None

    def list_records(self, status: ApplicationStatus | None = None) -> list[ApplicationRecord]:
        """List tracked applications, optionally filtered by status, newest updated_at first."""
        if status is not None and status not in _VALID_STATUSES:
            raise ValueError(f"invalid application status filter: {status!r}")
        records = list(self.load().values())
        if status is not None:
            records = [rec for rec in records if rec.status == status]
        records.sort(key=lambda r: (parse_datetime(r.updated_at) or _MIN_UTC, r.job_id), reverse=True)
        return records

    def summary_counts(self) -> dict[str, int]:
        """Return counts of tracked applications keyed by non-zero status in lifecycle order."""
        counts = Counter(rec.status for rec in self.load().values())
        return {status: counts[status] for status in APPLICATION_STATUSES if counts[status]}
