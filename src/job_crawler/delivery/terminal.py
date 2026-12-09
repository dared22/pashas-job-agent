"""Terminal delivery channel writing plain Unicode digests or via render callback."""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, TextIO

from job_crawler.delivery.base import (
    RecordUpdateCallback,
    _BaseDeliveryChannel,
    build_delivery_result,
    update_record_chunks,
)
from job_crawler.models.delivery import DeliveryChannelType, DeliveryRecord, DeliveryResult

if TYPE_CHECKING:
    from job_crawler.delivery.store import DeliveryStore

RenderCallback = Callable[[str], None]


class TerminalDeliveryChannel(_BaseDeliveryChannel):
    """DeliveryChannel rendering digests cleanly to stdout/stream or a custom callback."""

    channel_name: DeliveryChannelType = "terminal"

    def __init__(
        self, *, stream: TextIO | None = None, render_fn: RenderCallback | None = None,
        now_fn: Callable[[], datetime] | None = None, store: DeliveryStore | None = None,
    ) -> None:
        self._stream, self._render_fn = stream, render_fn
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._store = store

    def _deliver_direct(self, record: DeliveryRecord, *, on_record_update: RecordUpdateCallback | None = None) -> DeliveryResult:
        chunks = list(record.chunks)
        cur = record
        unsent = [i for i, c in enumerate(chunks) if c.status != "sent"]
        if not unsent:
            if cur.status != "delivered":
                cur = update_record_chunks(cur, chunks, on_record_update)
            return build_delivery_result(cur)

        def fail_at(idx: int, exc: Exception) -> DeliveryResult:
            err = str(exc) or exc.__class__.__name__
            chunks[idx] = chunks[idx].model_copy(update={"status": "failed", "attempts": chunks[idx].attempts + 1, "last_error": err})
            return build_delivery_result(update_record_chunks(cur, chunks, on_record_update), error=err)

        if self._render_fn is not None:
            combined = chunks[unsent[0]].text if len(unsent) == 1 else "\n\n".join(chunks[i].text for i in unsent)
            try:
                self._render_fn(combined)
            except Exception as exc:
                return fail_at(unsent[0], exc)
            ts = self._now_iso()
            for i in unsent:
                chunks[i] = chunks[i].model_copy(update={"status": "sent", "attempts": chunks[i].attempts + 1, "sent_at": ts, "last_error": None})
            return build_delivery_result(update_record_chunks(cur, chunks, on_record_update))

        out = self._stream if self._stream is not None else sys.stdout
        for i in unsent:
            text = chunks[i].text if i == unsent[-1] else (chunks[i].text + "\n\n")
            try:
                out.write(text)
                if hasattr(out, "flush"):
                    out.flush()
            except Exception as exc:
                return fail_at(i, exc)
            chunks[i] = chunks[i].model_copy(update={"status": "sent", "attempts": chunks[i].attempts + 1, "sent_at": self._now_iso(), "last_error": None})
            cur = update_record_chunks(cur, chunks, on_record_update)
        return build_delivery_result(cur)
