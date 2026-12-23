"""Card-boundary digest splitter, atomic delivery store, partial-send recovery, and ledger promotion."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from job_crawler._common import atomic_write_text, fsync_directory, interprocess_lock
from job_crawler.delivery.channels import (
    TELEGRAM_MAX_MESSAGE_CHARS,
    DeliveryChannel,
    build_delivery_result,
    compute_record_status,
)
from job_crawler.models.pipeline import (
    DeliveryChannelType,
    DeliveryChunk,
    DeliveryRecord,
    DeliveryResult,
    LedgerRecord,
)

DEFAULT_MAX_CHUNK_CHARS, DELIVERY_STORE_VERSION = 4000, 1
_BLANK_LINE_RE, _JOB_URL_RE = re.compile(r"\n[ \t]*\n+"), re.compile(r"^\s*🔗\s+(https?://\S+)")
_interprocess_lock, _fsync_directory = interprocess_lock, fsync_directory


class DeliveryStoreError(ValueError):
    pass


def _norm(digest: str) -> str:
    return digest.replace("\r\n", "\n").replace("\r", "\n").strip()


def extract_job_urls(text: str) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            m.group(1).strip()
            for ln in text.splitlines()
            if (m := _JOB_URL_RE.match(ln)) and m.group(1).strip()
        )
    )


def compute_digest_hash(digest: str, *, preserve_exact: bool = False) -> str:
    return hashlib.sha256((digest if preserve_exact else _norm(digest)).encode("utf-8")).hexdigest()


def _split_long_block(block: str, max_chars: int) -> list[str]:
    pieces, cur, cur_len = [], [], 0
    for raw in block.splitlines():
        segs, rem = [], raw
        while len(rem) > max_chars:
            at = rem.rfind(" ", 0, max_chars + 1)
            piece = rem[:at].rstrip() if at > 0 else ""
            segs.append(piece or rem[:max_chars])
            rem = rem[at + 1 :].lstrip() if piece else rem[max_chars:]
        for seg in segs + ([rem] if rem or not segs else []):
            if cur and cur_len + len(seg) + 1 > max_chars:
                pieces.append("\n".join(cur))
                cur, cur_len = [], 0
            cur.append(seg)
            cur_len += len(seg) + (1 if len(cur) > 1 else 0)
    return pieces + (["\n".join(cur)] if cur else [])


def _compact_card(card: str, hard_max: int) -> str:
    if not (lines := card.splitlines()):
        return card
    url_idx = {i for i, ln in enumerate(lines) if _JOB_URL_RE.match(ln)}
    url_block = "\n".join(lines[i] for i in sorted(url_idx))
    if len(url_block) > hard_max:
        raise ValueError(
            f"job card URL lines ({len(url_block)} chars) exceed hard limit of {hard_max} characters"
        )
    mut = list(lines)
    while (total := len("\n".join(mut))) > hard_max:
        if not (cands := [i for i in range(len(mut)) if i not in url_idx and len(mut[i]) > 1]):
            break
        ti = max(
            [i for i in cands if mut[i].lstrip().startswith("💡") and len(mut[i]) > 4] or cands,
            key=lambda i: len(mut[i]),
        )
        ln = mut[ti]
        nl = min(
            len(ln) - 1, max(4 if ln.lstrip().startswith("💡") else 1, len(ln) - (total - hard_max))
        )
        mut[ti] = (
            "…" if nl <= 1 else ((ln[: nl - 1].rstrip() + "…") if ln[: nl - 1].rstrip() else "…")
        )
    if len(res := "\n".join(mut)) <= hard_max:
        return res
    if 0 not in url_idx and (budget := hard_max - len(url_block) - 1) >= 2:
        t = lines[0]
        return (
            f"{t if len(t) <= budget else (t[: budget - 1].rstrip() or t[:1]) + '…'}\n{url_block}"
        )
    return url_block


def split_digest(
    digest: str, *, max_chars: int = DEFAULT_MAX_CHUNK_CHARS, hard_max_chars: int | None = None
) -> tuple[DeliveryChunk, ...]:
    if (
        isinstance(max_chars, bool)
        or not isinstance(max_chars, int)
        or not (1 <= max_chars <= TELEGRAM_MAX_MESSAGE_CHARS)
    ):
        raise ValueError(
            f"max_chars must be an integer between 1 and {TELEGRAM_MAX_MESSAGE_CHARS}, got {max_chars}"
        )
    eff_hard = (
        (TELEGRAM_MAX_MESSAGE_CHARS if max_chars == DEFAULT_MAX_CHUNK_CHARS else max_chars)
        if hard_max_chars is None
        else hard_max_chars
    )
    if (
        isinstance(eff_hard, bool)
        or not isinstance(eff_hard, int)
        or not (max_chars <= eff_hard <= TELEGRAM_MAX_MESSAGE_CHARS)
    ):
        raise ValueError(
            f"hard_max_chars must be an integer between max_chars ({max_chars}) and {TELEGRAM_MAX_MESSAGE_CHARS}, got {eff_hard}"
        )
    if not (norm := _norm(digest)):
        return ()
    if len(norm) <= max_chars:
        return (DeliveryChunk(index=0, text=norm, job_urls=extract_job_urls(norm)),)
    raw_chunks: list[str] = []
    for blk in (b.strip() for b in _BLANK_LINE_RE.split(norm) if b.strip()):
        if len(blk) <= max_chars:
            if raw_chunks and len(raw_chunks[-1]) + 2 + len(blk) <= max_chars:
                raw_chunks[-1] = f"{raw_chunks[-1]}\n\n{blk}"
            else:
                raw_chunks.append(blk)
        elif len(blk) <= eff_hard:
            raw_chunks.append(blk)
        else:
            raw_chunks.extend(
                [_compact_card(blk, eff_hard)]
                if extract_job_urls(blk)
                else _split_long_block(blk, max_chars)
            )
    return tuple(
        DeliveryChunk(index=i, text=t, job_urls=extract_job_urls(t))
        for i, t in enumerate(raw_chunks)
    )


def build_delivery_record(
    digest: str,
    *,
    channel: DeliveryChannelType,
    selected_urls: Sequence[str] | None = None,
    delivery_id: str | None = None,
    created_at: str | None = None,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    hard_max_chars: int | None = None,
) -> DeliveryRecord:
    if channel == "terminal":
        chunks, d_hash = (
            (
                (DeliveryChunk(index=0, text=digest, job_urls=extract_job_urls(digest)),)
                if digest.strip()
                else ()
            ),
            compute_digest_hash(digest, preserve_exact=True),
        )
    elif channel == "telegram":
        chunks, d_hash = (
            split_digest(digest, max_chars=max_chars, hard_max_chars=hard_max_chars),
            compute_digest_hash(digest, preserve_exact=False),
        )
    else:
        raise ValueError(f"unsupported delivery channel: {channel!r}")
    urls = (
        tuple(dict.fromkeys(u for c in chunks for u in c.job_urls))
        if selected_urls is None
        else tuple(dict.fromkeys(u.strip() for u in selected_urls if u.strip()))
    )
    if not chunks and urls:
        raise ValueError("cannot build a zero-chunk delivery record with non-empty selected_urls")
    return DeliveryRecord(
        delivery_id=delivery_id or f"del-{uuid4().hex[:12]}",
        created_at=created_at or datetime.now(timezone.utc).isoformat(),
        channel=channel,
        digest_hash=d_hash,
        selected_urls=urls,
        chunks=chunks,
        status="pending" if chunks else "delivered",
    )


def _atomic_write_json(path: Path, data: Any) -> Path:
    return atomic_write_text(
        path,
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        on_replaced=lambda d: _fsync_directory(d),
    )


def _fmt_ts(now: datetime | str | None) -> str:
    if now is None:
        return datetime.now(timezone.utc).isoformat()
    if isinstance(now, datetime):
        return (now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)).isoformat()
    if isinstance(now, str) and now.strip():
        return now.strip()
    raise ValueError("now must be a datetime, non-empty ISO string, or None")


def is_record_fully_delivered(record: DeliveryRecord) -> bool:
    return (
        record.status == "delivered"
        and not (record.selected_urls and not record.chunks)
        and all(c.status == "sent" for c in record.chunks)
    )


def _check_compatible(ex: DeliveryRecord, inc: DeliveryRecord) -> None:
    if ex.channel != inc.channel:
        raise DeliveryStoreError(
            f"conflicting channel for delivery_id {ex.delivery_id!r}: existing {ex.channel!r} vs incoming {inc.channel!r}"
        )
    if (
        ex.digest_hash != inc.digest_hash
        or ex.selected_urls != inc.selected_urls
        or tuple(c.text for c in ex.chunks) != tuple(c.text for c in inc.chunks)
    ):
        raise DeliveryStoreError(f"conflicting record payload for delivery_id {ex.delivery_id!r}")


def _merge_monotone(ex: DeliveryRecord, inc: DeliveryRecord) -> DeliveryRecord:
    _check_compatible(ex, inc)
    merged = tuple(
        o if o.status == "sent" else (n if n.status == "sent" or n.attempts >= o.attempts else o)
        for o, n in zip(ex.chunks, inc.chunks, strict=True)
    )
    return inc.model_copy(update={"chunks": merged, "status": compute_record_status(merged)})


def promote_delivered_urls(
    ledger_path: Path,
    selected_urls: Sequence[str],
    now: datetime | str | None = None,
    *,
    record: DeliveryRecord | None = None,
    require_exists: bool = False,
) -> tuple[str, ...]:
    if (record is not None and not is_record_fully_delivered(record)) or not (
        targets := {u.strip() for u in selected_urls if isinstance(u, str) and u.strip()}
    ):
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
            raise DeliveryStoreError(
                f"ledger at {path} must be a JSON object with a 'jobs' mapping"
            )
        ts, promoted = _fmt_ts(now), []
        for k, entry in jobs.items():
            if not isinstance(entry, dict):
                raise DeliveryStoreError(f"ledger at {path} has non-object record for {k!r}")
            try:
                LedgerRecord.model_validate(entry)
            except ValidationError as exc:
                raise DeliveryStoreError(
                    f"ledger at {path} has invalid record for {k!r}: {exc}"
                ) from exc
            if entry.get("status") == "pending_delivery":
                alts = entry.get("alternate_urls")
                if {
                    s
                    for raw in (
                        str(k),
                        entry.get("url"),
                        *(alts if isinstance(alts, (list, tuple)) else ()),
                    )
                    if isinstance(raw, str) and (s := raw.strip())
                } & targets:
                    promoted.append(str(k))
        for k in promoted:
            jobs[k]["status"], jobs[k]["reported_at"] = "reported", ts
        _atomic_write_json(path, data) if promoted else _fsync_directory(path.parent.resolve())
        return tuple(promoted)


def promote_record_urls(
    ledger_path: Path,
    record: DeliveryRecord,
    now: datetime | str | None = None,
    *,
    require_exists: bool = False,
) -> tuple[str, ...]:
    return promote_delivered_urls(
        ledger_path, record.selected_urls, now=now, record=record, require_exists=require_exists
    )


def _accepts_callback(channel: DeliveryChannel) -> bool:
    try:
        return any(
            p.name == "on_record_update" or p.kind == inspect.Parameter.VAR_KEYWORD
            for p in inspect.signature(channel.deliver).parameters.values()
        )
    except (TypeError, ValueError):
        return False


def _clean_promos(
    records: Sequence[DeliveryRecord], pending: Sequence[str], completed: Sequence[str]
) -> tuple[list[str], list[str]]:
    ids = {r.delivery_id for r in records}
    p = list(dict.fromkeys(x for x in pending if x in ids))
    return p, list(dict.fromkeys(x for x in completed if x in ids and x not in p))


class DeliveryStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    @property
    def _store_lock_path(self) -> Path:
        return self.path.parent / f".{self.path.name}.lock"

    def _delivery_lock_path(self, delivery_id: str) -> Path:
        return (
            self.path.parent
            / f".{self.path.name}.delivery-{hashlib.sha256(delivery_id.encode('utf-8')).hexdigest()[:16]}.lock"
        )

    def _read_unlocked(self) -> tuple[list[DeliveryRecord], list[str], list[str]]:
        if not self.path.exists():
            return [], [], []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DeliveryStoreError(
                f"failed to load delivery store at {self.path}: {exc}"
            ) from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("deliveries"), list):
            raise DeliveryStoreError(
                f"delivery store at {self.path} must be a JSON object with a 'deliveries' list"
            )
        if (
            isinstance(ver := payload.get("version", DELIVERY_STORE_VERSION), bool)
            or ver != DELIVERY_STORE_VERSION
        ):
            raise DeliveryStoreError(f"unsupported delivery store version {ver!r} in {self.path}")
        try:
            records = [DeliveryRecord.model_validate(item) for item in payload["deliveries"]]
        except Exception as exc:
            raise DeliveryStoreError(f"invalid delivery record in {self.path}: {exc}") from exc
        for f in ("pending_promotions", "completed_promotions"):
            if not isinstance(v := payload.get(f, []), list) or not all(
                isinstance(x, str) for x in v
            ):
                raise DeliveryStoreError(f"invalid {f} field in {self.path}")
        return records, *_clean_promos(
            records, payload.get("pending_promotions", []), payload.get("completed_promotions", [])
        )

    def _write_unlocked(
        self,
        records: Sequence[DeliveryRecord],
        pending: Sequence[str],
        completed: Sequence[str] = (),
    ) -> Path:
        p, c = _clean_promos(records, pending, completed)
        payload: dict[str, Any] = {
            "version": DELIVERY_STORE_VERSION,
            "deliveries": [r.model_dump(mode="json") for r in records],
        }
        if p:
            payload["pending_promotions"] = p
        if c:
            payload["completed_promotions"] = c
        return _atomic_write_json(self.path, payload)

    def load_all(self) -> tuple[DeliveryRecord, ...]:
        if not self.path.exists():
            return ()
        with _interprocess_lock(self._store_lock_path):
            return tuple(self._read_unlocked()[0])

    def save_all(self, records: Sequence[DeliveryRecord]) -> Path:
        with _interprocess_lock(self._store_lock_path):
            _, p, c = self._read_unlocked() if self.path.exists() else ([], [], [])
            return self._write_unlocked(records, p, c)

    def get(self, delivery_id: str) -> DeliveryRecord | None:
        return next((r for r in self.load_all() if r.delivery_id == delivery_id), None)

    def latest(self, *, channel: DeliveryChannelType | None = None) -> DeliveryRecord | None:
        return next(
            (r for r in reversed(self.load_all()) if channel is None or r.channel == channel), None
        )

    def list_pending(
        self, *, channel: DeliveryChannelType | None = None
    ) -> tuple[DeliveryRecord, ...]:
        if not self.path.exists():
            return ()
        with _interprocess_lock(self._store_lock_path):
            records, pending, _ = self._read_unlocked()
            pset = set(pending)
            return tuple(
                r
                for r in records
                if (not is_record_fully_delivered(r) or r.delivery_id in pset)
                and (channel is None or r.channel == channel)
            )

    def _upsert_unlocked(
        self, record: DeliveryRecord, *, mark_pending: bool = False
    ) -> DeliveryRecord:
        records, pending, completed = self._read_unlocked()
        stored = record
        for i, ex in enumerate(records):
            if ex.delivery_id == record.delivery_id:
                stored = records[i] = _merge_monotone(ex, record)
                break
        else:
            records.append(stored)
        if mark_pending:
            if stored.delivery_id not in pending:
                pending.append(stored.delivery_id)
            completed = [x for x in completed if x != stored.delivery_id]
        self._write_unlocked(records, pending, completed)
        return stored

    def upsert(self, record: DeliveryRecord) -> DeliveryRecord:
        with (
            _interprocess_lock(self._delivery_lock_path(record.delivery_id)),
            _interprocess_lock(self._store_lock_path),
        ):
            return self._upsert_unlocked(record)

    def create_record(
        self, digest: str, *, channel: DeliveryChannelType, **kwargs: Any
    ) -> DeliveryRecord:
        record = build_delivery_record(digest, channel=channel, **kwargs)
        with (
            _interprocess_lock(self._delivery_lock_path(record.delivery_id)),
            _interprocess_lock(self._store_lock_path),
        ):
            records, pending, completed = self._read_unlocked()
            if (
                ex := next((r for r in records if r.delivery_id == record.delivery_id), None)
            ) is not None:
                _check_compatible(ex, record)
                return ex
            records.append(record)
            self._write_unlocked(records, pending, completed)
            return record

    def _promote_and_clear(
        self, ledger_path: Path, record: DeliveryRecord, now: datetime | str | None
    ) -> None:
        if record.selected_urls:
            try:
                promote_record_urls(ledger_path, record, now=now, require_exists=True)
            except FileNotFoundError:
                return
        with _interprocess_lock(self._store_lock_path):
            records, pending, completed = self._read_unlocked()
            if record.delivery_id not in completed:
                completed.append(record.delivery_id)
            self._write_unlocked(
                records, [x for x in pending if x != record.delivery_id], completed
            )

    def deliver_record(
        self,
        record: DeliveryRecord,
        channel: DeliveryChannel,
        *,
        ledger_path: Path | None = None,
        now: datetime | str | None = None,
        on_record_update: Any = None,
    ) -> DeliveryResult:
        if record.channel != channel.channel_name:
            raise ValueError(
                f"channel mismatch: record targets {record.channel!r}, got channel {channel.channel_name!r}"
            )
        if record.selected_urls and not record.chunks:
            raise DeliveryStoreError(
                f"cannot deliver zero-chunk record {record.delivery_id!r} with selected_urls"
            )
        with _interprocess_lock(self._delivery_lock_path(record.delivery_id)):
            with _interprocess_lock(self._store_lock_path):
                records, pending, completed = self._read_unlocked()
                if (
                    ex := next((r for r in records if r.delivery_id == record.delivery_id), None)
                ) is not None:
                    _check_compatible(ex, record)
                    current, done = (
                        ex,
                        is_record_fully_delivered(ex) and ex.delivery_id in completed,
                    )
                else:
                    records.append(record)
                    self._write_unlocked(records, pending, completed)
                    current, done = record, False
            if current.selected_urls and not current.chunks:
                raise DeliveryStoreError(
                    f"cannot deliver zero-chunk record {current.delivery_id!r} with selected_urls"
                )
            if done:
                return build_delivery_result(current)

            track, last_persisted, last_marked = (
                (ledger_path is not None and bool(current.selected_urls)),
                current,
                False,
            )

            def _persist(updated: DeliveryRecord, *, force_notify: bool = True) -> DeliveryRecord:
                nonlocal last_persisted, last_marked
                mark = track and is_record_fully_delivered(updated)
                with _interprocess_lock(self._store_lock_path):
                    persisted = self._upsert_unlocked(updated, mark_pending=mark)
                changed = persisted != last_persisted
                last_persisted, last_marked = persisted, mark
                if on_record_update is not None and (force_notify or changed):
                    on_record_update(persisted)
                return persisted

            if all(c.status == "sent" for c in current.chunks):
                exp = compute_record_status(current.chunks)
                changed = current.status != exp
                if changed:
                    current = current.model_copy(update={"status": exp})
                if changed or (track and is_record_fully_delivered(current)):
                    current = _persist(current, force_notify=changed)
                if ledger_path is not None and is_record_fully_delivered(current):
                    self._promote_and_clear(ledger_path, current, now)
                return build_delivery_result(current)

            if callable(direct := getattr(channel, "_deliver_direct", None)):
                res = direct(current, on_record_update=_persist)
            elif _accepts_callback(channel):
                res = channel.deliver(current, on_record_update=_persist)  # type: ignore[call-arg]
            else:
                res = channel.deliver(current)

            final, fully = res.record, res.delivered and is_record_fully_delivered(res.record)
            if final != last_persisted or (track and fully and not last_marked):
                final = _persist(final, force_notify=False)
            if ledger_path is not None and fully:
                self._promote_and_clear(ledger_path, final, now)
            return build_delivery_result(final, error=res.error) if final != res.record else res

    def retry_pending(
        self,
        channel: DeliveryChannel,
        *,
        delivery_id: str | None = None,
        ledger_path: Path | None = None,
        now: datetime | str | None = None,
    ) -> tuple[DeliveryResult, ...]:
        if delivery_id is not None:
            if (target := self.get(delivery_id)) is None:
                raise KeyError(f"delivery record not found: {delivery_id}")
            return (self.deliver_record(target, channel, ledger_path=ledger_path, now=now),)
        return tuple(
            self.deliver_record(r, channel, ledger_path=ledger_path, now=now)
            for r in self.list_pending(channel=channel.channel_name)
        )
