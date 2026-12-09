"""Protocol and shared helpers for digest delivery channels (terminal, Telegram)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from job_crawler.models.delivery import (
    DeliveryChannelType,
    DeliveryChunk,
    DeliveryRecord,
    DeliveryResult,
    DeliveryStatus,
)

if TYPE_CHECKING:
    from job_crawler.delivery.store import DeliveryStore

RecordUpdateCallback = Callable[[DeliveryRecord], None]


def compute_record_status(chunks: Sequence[DeliveryChunk]) -> DeliveryStatus:
    if not chunks:
        return "delivered"
    sent = sum(1 for c in chunks if c.status == "sent")
    if sent == len(chunks):
        return "delivered"
    if sent > 0:
        return "partially_sent"
    return "failed" if any(c.status == "failed" for c in chunks) else "pending"


def build_delivery_result(record: DeliveryRecord, *, error: str | None = None) -> DeliveryResult:
    total = len(record.chunks)
    sent = sum(1 for c in record.chunks if c.status == "sent")
    failed = sum(1 for c in record.chunks if c.status == "failed")
    return DeliveryResult(
        record=record, delivered=(record.status == "delivered" and sent == total),
        sent_chunks=sent, failed_chunks=failed, total_chunks=total, error=error,
    )


def update_record_chunks(
    record: DeliveryRecord, chunks_list: list[DeliveryChunk], on_record_update: RecordUpdateCallback | None,
) -> DeliveryRecord:
    updated = record.model_copy(update={"chunks": tuple(chunks_list), "status": compute_record_status(chunks_list)})
    if on_record_update is not None:
        on_record_update(updated)
    return updated


class _BaseDeliveryChannel:
    """Shared channel routing, timestamp, and chunk-update helper."""

    channel_name: DeliveryChannelType
    _now_fn: Callable[[], datetime]
    _store: DeliveryStore | None

    def _now_iso(self) -> str:
        dt = self._now_fn()
        return (dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)).isoformat()

    def _deliver_direct(self, record: DeliveryRecord, *, on_record_update: RecordUpdateCallback | None = None) -> DeliveryResult:
        raise NotImplementedError

    def deliver(self, record: DeliveryRecord, *, on_record_update: RecordUpdateCallback | None = None) -> DeliveryResult:
        if record.channel != self.channel_name:
            raise ValueError(f"channel mismatch: expected {self.channel_name!r}, got {record.channel!r}")
        if self._store is not None:
            return self._store.deliver_record(record, self, on_record_update=on_record_update)  # type: ignore[arg-type]
        return self._deliver_direct(record, on_record_update=on_record_update)


@runtime_checkable
class DeliveryChannel(Protocol):
    channel_name: DeliveryChannelType
    def deliver(self, record: DeliveryRecord) -> DeliveryResult: ...
