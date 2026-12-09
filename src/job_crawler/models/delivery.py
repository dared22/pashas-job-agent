"""Delivery chunk, persistent delivery record, and delivery result models."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from job_crawler.models.profile import _FrozenModel

DeliveryChannelType = Literal["terminal", "telegram"]
ChunkStatus = Literal["pending", "sent", "failed"]
DeliveryStatus = Literal["pending", "partially_sent", "delivered", "failed"]


class DeliveryChunk(_FrozenModel):
    index: int = Field(ge=0)
    text: str
    job_urls: tuple[str, ...] = ()
    status: ChunkStatus = "pending"
    attempts: int = Field(default=0, ge=0)
    sent_at: str | None = None
    telegram_message_id: int | None = None
    last_error: str | None = None


class DeliveryRecord(_FrozenModel):
    delivery_id: str
    created_at: str
    channel: DeliveryChannelType
    digest_hash: str
    selected_urls: tuple[str, ...] = ()
    chunks: tuple[DeliveryChunk, ...] = ()
    status: DeliveryStatus = "pending"


class DeliveryResult(_FrozenModel):
    record: DeliveryRecord
    delivered: bool
    sent_chunks: int = Field(default=0, ge=0)
    failed_chunks: int = Field(default=0, ge=0)
    total_chunks: int = Field(default=0, ge=0)
    error: str | None = None
