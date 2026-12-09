"""Atomic chunk-level delivery store, partial-send recovery, and ledger promotion."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from job_crawler._common import atomic_write_text, fsync_directory, interprocess_lock
from job_crawler.delivery.base import DeliveryChannel, build_delivery_result, compute_record_status
from job_crawler.delivery.splitter import DEFAULT_MAX_CHUNK_CHARS, build_delivery_record
from job_crawler.models.delivery import DeliveryChannelType, DeliveryChunk, DeliveryRecord, DeliveryResult
from job_crawler.models.job import LedgerRecord

DELIVERY_STORE_VERSION = 1
_interprocess_lock = interprocess_lock
_fsync_directory = fsync_directory


class DeliveryStoreError(ValueError):
    """Raised when deliveries.json or jobs.json cannot be read, validated, or reconciled."""


def _atomic_write_json(path: Path, data: Any) -> Path:
    """Atomically persist JSON with temp file + fsync + replace + directory fsync."""
    return atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n", on_replaced=lambda d: _fsync_directory(d))


def _format_timestamp(now: datetime | str | None) -> str:
    if now is None:
        return datetime.now(timezone.utc).isoformat()
    if isinstance(now, datetime):
        return (now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)).isoformat()
    if isinstance(now, str) and now.strip():
        return now.strip()
    raise ValueError("now must be a datetime, non-empty ISO string, or None")


def is_record_fully_delivered(record: DeliveryRecord) -> bool:
    return record.status == "delivered" and not (record.selected_urls and not record.chunks) and all(c.status == "sent" for c in record.chunks)


def _validate_record_compatible(existing: DeliveryRecord, incoming: DeliveryRecord) -> None:
    checks = (
        (existing.channel != incoming.channel, f"conflicting channel for delivery_id {existing.delivery_id!r}: existing {existing.channel!r} vs incoming {incoming.channel!r}"),
        (existing.digest_hash != incoming.digest_hash, f"conflicting digest_hash for delivery_id {existing.delivery_id!r}"),
        (existing.selected_urls != incoming.selected_urls, f"conflicting selected_urls for delivery_id {existing.delivery_id!r}"),
        (tuple(c.text for c in existing.chunks) != tuple(c.text for c in incoming.chunks), f"conflicting chunk content for delivery_id {existing.delivery_id!r}"),
    )
    for bad, msg in checks:
        if bad:
            raise DeliveryStoreError(msg)


def _merge_monotone_record(existing: DeliveryRecord, incoming: DeliveryRecord) -> DeliveryRecord:
    _validate_record_compatible(existing, incoming)
    merged = tuple(
        old if old.status == "sent" else (new if new.status == "sent" or new.attempts >= old.attempts else old)
        for old, new in zip(existing.chunks, incoming.chunks, strict=True)
    )
    return incoming.model_copy(update={"chunks": merged, "status": compute_record_status(merged)})


def promote_delivered_urls(
    ledger_path: Path, selected_urls: Sequence[str], now: datetime | str | None = None, *,
    record: DeliveryRecord | None = None, require_exists: bool = False,
) -> tuple[str, ...]:
    if record is not None and not is_record_fully_delivered(record):
        return ()
    target_urls = {u.strip() for u in selected_urls if isinstance(u, str) and u.strip()}
    if not target_urls:
        return ()
    path = Path(ledger_path)
    if not path.exists():
        if require_exists:
            raise FileNotFoundError(f"ledger not found at {path}")
        return ()

    with _interprocess_lock(path.parent / f".{path.name}.lock"):
        if not path.exists():
            if require_exists:
                raise FileNotFoundError(f"ledger not found at {path}")
            return ()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DeliveryStoreError(f"failed to load ledger at {path}: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(jobs := data.get("jobs"), dict):
            raise DeliveryStoreError(f"ledger at {path} must be a JSON object with a 'jobs' mapping")

        ts = _format_timestamp(now)
        for key, entry in jobs.items():
            if not isinstance(entry, dict):
                raise DeliveryStoreError(f"ledger at {path} has non-object record for {key!r}")
            try:
                LedgerRecord.model_validate(entry)
            except ValidationError as exc:
                raise DeliveryStoreError(f"ledger at {path} has invalid record for {key!r}: {exc}") from exc

        promoted: list[str] = []
        for key, entry in jobs.items():
            if not isinstance(entry, dict) or entry.get("status") != "pending_delivery":
                continue
            alts = entry.get("alternate_urls")
            cands = {s for raw in (str(key), entry.get("url"), *(alts if isinstance(alts, (list, tuple)) else ())) if isinstance(raw, str) and (s := raw.strip())}
            if cands & target_urls:
                entry["status"], entry["reported_at"] = "reported", ts
                promoted.append(str(key))

        if promoted:
            _atomic_write_json(path, data)
        else:
            _fsync_directory(path.parent.resolve())
        return tuple(promoted)


def promote_record_urls(
    ledger_path: Path, record: DeliveryRecord, now: datetime | str | None = None, *, require_exists: bool = False,
) -> tuple[str, ...]:
    return promote_delivered_urls(ledger_path, record.selected_urls, now=now, record=record, require_exists=require_exists)


def _channel_accepts_callback(channel: DeliveryChannel) -> bool:
    try:
        params = inspect.signature(channel.deliver).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "on_record_update" or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


def _clean_promo_lists(records: Sequence[DeliveryRecord], pending: Sequence[str], completed: Sequence[str]) -> tuple[list[str], list[str]]:
    ids = {r.delivery_id for r in records}
    p_clean = list(dict.fromkeys(pid for pid in pending if pid in ids))
    c_clean = list(dict.fromkeys(pid for pid in completed if pid in ids and pid not in p_clean))
    return p_clean, c_clean


class DeliveryStore:
    """Atomic, flock-serialized JSON store for DeliveryRecord chunk state and recovery."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    @property
    def _store_lock_path(self) -> Path:
        return self.path.parent / f".{self.path.name}.lock"

    def _delivery_lock_path(self, delivery_id: str) -> Path:
        return self.path.parent / f".{self.path.name}.delivery-{hashlib.sha256(delivery_id.encode('utf-8')).hexdigest()[:16]}.lock"

    def _read_state_unlocked(self) -> tuple[list[DeliveryRecord], list[str], list[str]]:
        if not self.path.exists():
            return [], [], []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DeliveryStoreError(f"failed to load delivery store at {self.path}: {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("deliveries"), list):
            raise DeliveryStoreError(f"delivery store at {self.path} must be a JSON object with a 'deliveries' list")
        ver = payload.get("version", DELIVERY_STORE_VERSION)
        if isinstance(ver, bool) or ver != DELIVERY_STORE_VERSION:
            raise DeliveryStoreError(f"unsupported delivery store version {ver!r} in {self.path}")

        records: list[DeliveryRecord] = []
        for idx, item in enumerate(payload["deliveries"]):
            try:
                records.append(DeliveryRecord.model_validate(item))
            except Exception as exc:
                raise DeliveryStoreError(f"invalid delivery record at index {idx} in {self.path}: {exc}") from exc

        for field in ("pending_promotions", "completed_promotions"):
            val = payload.get(field, [])
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                raise DeliveryStoreError(f"invalid {field} field in {self.path}")
        pending, completed = _clean_promo_lists(records, payload.get("pending_promotions", []), payload.get("completed_promotions", []))
        return records, pending, completed

    def _write_state_unlocked(self, records: Sequence[DeliveryRecord], pending: Sequence[str], completed: Sequence[str] = ()) -> Path:
        p_clean, c_clean = _clean_promo_lists(records, pending, completed)
        payload: dict[str, Any] = {"version": DELIVERY_STORE_VERSION, "deliveries": [r.model_dump(mode="json") for r in records]}
        if p_clean:
            payload["pending_promotions"] = p_clean
        if c_clean:
            payload["completed_promotions"] = c_clean
        return _atomic_write_json(self.path, payload)

    def load_all(self) -> tuple[DeliveryRecord, ...]:
        if not self.path.exists():
            return ()
        with _interprocess_lock(self._store_lock_path):
            return tuple(self._read_state_unlocked()[0])

    def save_all(self, records: Sequence[DeliveryRecord]) -> Path:
        with _interprocess_lock(self._store_lock_path):
            _, pending, completed = self._read_state_unlocked() if self.path.exists() else ([], [], [])
            return self._write_state_unlocked(records, pending, completed)

    def get(self, delivery_id: str) -> DeliveryRecord | None:
        return next((r for r in self.load_all() if r.delivery_id == delivery_id), None)

    def latest(self, *, channel: DeliveryChannelType | None = None) -> DeliveryRecord | None:
        return next((r for r in reversed(self.load_all()) if channel is None or r.channel == channel), None)

    def list_pending(self, *, channel: DeliveryChannelType | None = None) -> tuple[DeliveryRecord, ...]:
        if not self.path.exists():
            return ()
        with _interprocess_lock(self._store_lock_path):
            records, pending, _ = self._read_state_unlocked()
            pset = set(pending)
            return tuple(r for r in records if (not is_record_fully_delivered(r) or r.delivery_id in pset) and (channel is None or r.channel == channel))

    def _upsert_unlocked(self, record: DeliveryRecord, *, mark_pending_promotion: bool = False, clear_pending_promotion: bool = False) -> DeliveryRecord:
        records, pending, completed = self._read_state_unlocked()
        stored = record
        for i, existing in enumerate(records):
            if existing.delivery_id == record.delivery_id:
                stored = _merge_monotone_record(existing, record)
                records[i] = stored
                break
        else:
            records.append(stored)
        did = stored.delivery_id
        if mark_pending_promotion:
            if did not in pending:
                pending.append(did)
            completed = [x for x in completed if x != did]
        if clear_pending_promotion:
            pending = [x for x in pending if x != did]
            if did not in completed:
                completed.append(did)
        self._write_state_unlocked(records, pending, completed)
        return stored

    def upsert(self, record: DeliveryRecord) -> DeliveryRecord:
        with _interprocess_lock(self._delivery_lock_path(record.delivery_id)), _interprocess_lock(self._store_lock_path):
            return self._upsert_unlocked(record)

    def _clear_pending_promotion(self, delivery_id: str) -> None:
        with _interprocess_lock(self._store_lock_path):
            records, pending, completed = self._read_state_unlocked()
            if delivery_id not in completed:
                completed.append(delivery_id)
            self._write_state_unlocked(records, [x for x in pending if x != delivery_id], completed)

    def create_record(
        self, digest: str, *, channel: DeliveryChannelType, selected_urls: Sequence[str] | None = None,
        delivery_id: str | None = None, created_at: str | None = None,
        max_chars: int = DEFAULT_MAX_CHUNK_CHARS, hard_max_chars: int | None = None,
    ) -> DeliveryRecord:
        record = build_delivery_record(
            digest, channel=channel, selected_urls=selected_urls, delivery_id=delivery_id,
            created_at=created_at, max_chars=max_chars, hard_max_chars=hard_max_chars,
        )
        with _interprocess_lock(self._delivery_lock_path(record.delivery_id)), _interprocess_lock(self._store_lock_path):
            records, pending, completed = self._read_state_unlocked()
            for existing in records:
                if existing.delivery_id == record.delivery_id:
                    _validate_record_compatible(existing, record)
                    return existing
            records.append(record)
            self._write_state_unlocked(records, pending, completed)
            return record

    def _promote_and_clear_if_durable(self, ledger_path: Path, record: DeliveryRecord, now: datetime | str | None) -> None:
        if record.selected_urls:
            try:
                promote_record_urls(ledger_path, record, now=now, require_exists=True)
            except FileNotFoundError:
                return
        self._clear_pending_promotion(record.delivery_id)

    def deliver_record(
        self, record: DeliveryRecord, channel: DeliveryChannel, *,
        ledger_path: Path | None = None, now: datetime | str | None = None, on_record_update: Any = None,
    ) -> DeliveryResult:
        if record.channel != channel.channel_name:
            raise ValueError(f"channel mismatch: record targets {record.channel!r}, got channel {channel.channel_name!r}")
        if record.selected_urls and not record.chunks:
            raise DeliveryStoreError(f"cannot deliver zero-chunk record {record.delivery_id!r} with selected_urls")

        with _interprocess_lock(self._delivery_lock_path(record.delivery_id)):
            with _interprocess_lock(self._store_lock_path):
                records, pending, completed = self._read_state_unlocked()
                existing = next((r for r in records if r.delivery_id == record.delivery_id), None)
                if existing is not None:
                    _validate_record_compatible(existing, record)
                    current = existing
                    already_done = is_record_fully_delivered(existing) and existing.delivery_id in completed
                else:
                    records.append(record)
                    self._write_state_unlocked(records, pending, completed)
                    current, already_done = record, False

            if current.selected_urls and not current.chunks:
                raise DeliveryStoreError(f"cannot deliver zero-chunk record {current.delivery_id!r} with selected_urls")
            if already_done:
                return build_delivery_result(current)

            track_ledger = ledger_path is not None and bool(current.selected_urls)
            if all(c.status == "sent" for c in current.chunks):
                exp = compute_record_status(current.chunks)
                changed = current.status != exp
                if changed:
                    current = current.model_copy(update={"status": exp})
                if changed or (track_ledger and is_record_fully_delivered(current)):
                    with _interprocess_lock(self._store_lock_path):
                        current = self._upsert_unlocked(current, mark_pending_promotion=(track_ledger and is_record_fully_delivered(current)))
                    if changed and on_record_update is not None:
                        on_record_update(current)
                if ledger_path is not None and is_record_fully_delivered(current):
                    self._promote_and_clear_if_durable(ledger_path, current, now)
                return build_delivery_result(current)

            last_persisted, last_marked = current, False

            def on_update(updated: DeliveryRecord) -> None:
                nonlocal last_persisted, last_marked
                mark = track_ledger and is_record_fully_delivered(updated)
                with _interprocess_lock(self._store_lock_path):
                    persisted = self._upsert_unlocked(updated, mark_pending_promotion=mark)
                last_persisted, last_marked = persisted, mark
                if on_record_update is not None:
                    on_record_update(persisted)

            if callable(direct := getattr(channel, "_deliver_direct", None)):
                result = direct(current, on_record_update=on_update)
            elif _channel_accepts_callback(channel):
                result = channel.deliver(current, on_record_update=on_update)  # type: ignore[call-arg]
            else:
                result = channel.deliver(current)

            final = result.record
            fully = result.delivered and is_record_fully_delivered(final)
            should_mark = track_ledger and fully
            if final != last_persisted or (should_mark and not last_marked):
                with _interprocess_lock(self._store_lock_path):
                    final = self._upsert_unlocked(final, mark_pending_promotion=should_mark)
                if on_record_update is not None and final != last_persisted:
                    on_record_update(final)
            if ledger_path is not None and fully:
                self._promote_and_clear_if_durable(ledger_path, final, now)
            return build_delivery_result(final, error=result.error) if final != result.record else result

    def retry_pending(
        self, channel: DeliveryChannel, *, delivery_id: str | None = None,
        ledger_path: Path | None = None, now: datetime | str | None = None,
    ) -> tuple[DeliveryResult, ...]:
        if delivery_id is not None:
            if (target := self.get(delivery_id)) is None:
                raise KeyError(f"delivery record not found: {delivery_id}")
            return (self.deliver_record(target, channel, ledger_path=ledger_path, now=now),)
        return tuple(self.deliver_record(r, channel, ledger_path=ledger_path, now=now) for r in self.list_pending(channel=channel.channel_name))
