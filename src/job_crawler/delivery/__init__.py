"""Digest splitting, terminal/Telegram delivery, recovery store, and scheduling."""

from __future__ import annotations

from job_crawler.delivery.base import DeliveryChannel, RecordUpdateCallback, build_delivery_result, compute_record_status
from job_crawler.delivery.schedule import (
    DEFAULT_CRON_EXPRESSION, DEFAULT_LAUNCHD_LABEL, ScheduleFormat,
    generate_cron_snippet, generate_launchd_plist, generate_schedule_snippet, resolve_job_crawler_binary,
)
from job_crawler.delivery.splitter import (
    DEFAULT_MAX_CHUNK_CHARS, TELEGRAM_MAX_MESSAGE_CHARS, build_delivery_record,
    compute_digest_hash, extract_job_urls, split_digest,
)
from job_crawler.delivery.store import (
    DELIVERY_STORE_VERSION, DeliveryStore, DeliveryStoreError,
    is_record_fully_delivered, promote_delivered_urls, promote_record_urls,
)
from job_crawler.delivery.telegram import (
    DEFAULT_TELEGRAM_API_BASE_URL, TelegramConfigurationError, TelegramDeliveryChannel,
    TelegramDeliveryError, install_httpx_token_redaction,
)
from job_crawler.delivery.terminal import RenderCallback, TerminalDeliveryChannel

__all__ = [
    "DEFAULT_CRON_EXPRESSION", "DEFAULT_LAUNCHD_LABEL", "DEFAULT_MAX_CHUNK_CHARS",
    "DEFAULT_TELEGRAM_API_BASE_URL", "DELIVERY_STORE_VERSION", "DeliveryChannel",
    "DeliveryStore", "DeliveryStoreError", "RecordUpdateCallback", "RenderCallback",
    "ScheduleFormat", "TELEGRAM_MAX_MESSAGE_CHARS", "TelegramConfigurationError",
    "TelegramDeliveryChannel", "TelegramDeliveryError", "TerminalDeliveryChannel",
    "build_delivery_record", "build_delivery_result", "compute_digest_hash",
    "compute_record_status", "extract_job_urls", "generate_cron_snippet",
    "generate_launchd_plist", "generate_schedule_snippet", "install_httpx_token_redaction",
    "is_record_fully_delivered", "promote_delivered_urls", "promote_record_urls",
    "resolve_job_crawler_binary", "split_digest",
]
