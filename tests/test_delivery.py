"""Mocked unit tests for Module 4 (delivery, recovery store, and scheduling)."""

from __future__ import annotations

import io
import json
import logging
import os
import plistlib
import stat
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import pytest
from pydantic import SecretStr

import job_crawler.delivery.store as delivery_store_mod
from job_crawler.config import AppPaths, SecretsConfig
from job_crawler.delivery import (
    DEFAULT_MAX_CHUNK_CHARS,
    TELEGRAM_MAX_MESSAGE_CHARS,
    DeliveryChannel,
    DeliveryStore,
    DeliveryStoreError,
    TelegramConfigurationError,
    TelegramDeliveryChannel,
    TelegramDeliveryError,
    TerminalDeliveryChannel,
    build_delivery_record,
    compute_digest_hash,
    extract_job_urls,
    generate_cron_snippet,
    generate_launchd_plist,
    generate_schedule_snippet,
    is_record_fully_delivered,
    promote_delivered_urls,
    promote_record_urls,
    resolve_job_crawler_binary,
    split_digest,
)
from job_crawler.models import DeliveryChunk, DeliveryRecord, DeliveryResult


def _sample_card(index: int, *, extra_why: str = "") -> str:
    medal = ["🥇", "🥈", "🥉"][index - 1] if index <= 3 else f"{index}."
    why = f"Strong match for role {index}" + (f" {extra_why}" if extra_why else "")
    return "\n".join(
        [
            f"{medal} 🧠 ML Research Engineer #{index}",
            f"🏢 Acme Lab {index} · 📍 Oslo 🇳🇴",
            f"🎓 Graduate · 🎯 {95 - index}/100 · PyTorch · Python",
            f"💡 {why}",
            "⏳ Rolling — open",
            f"🔗 https://example.com/jobs/{index}",
        ]
    )


def _sample_digest(num_cards: int, *, extra_why: str = "") -> str:
    header = "\n".join(
        [
            "💼 JOB RADAR · 5 DEC",
            f"{num_cards} fresh matches · 🧠 {num_cards}",
        ]
    )
    cards = [_sample_card(idx, extra_why=extra_why) for idx in range(1, num_cards + 1)]
    footer = f"🌍 Checked: 🇳🇴 🇳🇱 · {max(2, num_cards)} sources"
    return "\n\n".join([header, *cards, footer])


def _write_sample_ledger(path: Path, urls: list[str]) -> None:
    jobs: dict[str, Any] = {}
    for idx, url in enumerate(urls, start=1):
        jobs[url] = {
            "url": url,
            "alternate_urls": [f"https://alt.example.com/jobs/{idx}"],
            "title": f"Role {idx}",
            "company": f"Company {idx}",
            "country": "NO",
            "lane": "ai_research",
            "score": 85,
            "status": "pending_delivery",
            "rejection_reason": None,
            "content_hash": f"hash-{idx}",
            "first_seen": "2026-12-01T10:00:00+00:00",
            "last_seen": "2026-12-05T10:00:00+00:00",
            "reported_at": None,
        }
    jobs["https://example.com/jobs/rejected"] = {
        "url": "https://example.com/jobs/rejected",
        "alternate_urls": [],
        "title": "Senior Role",
        "status": "rejected",
        "reported_at": None,
    }
    jobs["https://example.com/jobs/already-reported"] = {
        "url": "https://example.com/jobs/already-reported",
        "alternate_urls": [],
        "title": "Old Role",
        "status": "reported",
        "reported_at": "2026-11-01T00:00:00+00:00",
    }
    jobs["https://example.com/jobs/eligible"] = {
        "url": "https://example.com/jobs/eligible",
        "alternate_urls": [],
        "title": "Unselected Role",
        "status": "eligible_unreported",
        "reported_at": None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": 2, "jobs": jobs}, indent=2) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Splitter tests
# ---------------------------------------------------------------------------


def test_splitter_single_chunk_and_no_matches_and_empty() -> None:
    single = _sample_digest(2)
    chunks = split_digest(single)
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert chunks[0].text == single
    assert chunks[0].job_urls == (
        "https://example.com/jobs/1",
        "https://example.com/jobs/2",
    )

    no_matches = "💼 No new job matches this week.\n🌍 Checked: 🇳🇴 · 2 sources"
    no_match_chunks = split_digest(no_matches)
    assert len(no_match_chunks) == 1
    assert no_match_chunks[0].text == no_matches
    assert no_match_chunks[0].job_urls == ()

    assert split_digest("") == ()
    assert split_digest("   \n\t  ") == ()

    empty_record = build_delivery_record("   ", channel="telegram")
    assert empty_record.chunks == ()
    assert empty_record.status == "delivered"
    assert empty_record.selected_urls == ()


def test_blank_digest_with_selected_urls_rejected_and_zero_chunk_never_promotes(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="zero-chunk"):
        build_delivery_record(
            "   \n  ",
            channel="telegram",
            selected_urls=["https://example.com/jobs/1"],
        )
    with pytest.raises(ValueError, match="zero-chunk"):
        build_delivery_record(
            "",
            channel="terminal",
            selected_urls=["https://example.com/jobs/1"],
        )

    ledger_path = tmp_path / "jobs.json"
    _write_sample_ledger(ledger_path, ["https://example.com/jobs/1"])

    zero_chunk_record = DeliveryRecord(
        delivery_id="del-zero",
        created_at="2026-12-05T10:00:00+00:00",
        channel="telegram",
        digest_hash="empty",
        selected_urls=("https://example.com/jobs/1",),
        chunks=(),
        status="delivered",
    )
    assert is_record_fully_delivered(zero_chunk_record) is False
    assert promote_record_urls(ledger_path, zero_chunk_record) == ()

    store = DeliveryStore(tmp_path / "deliveries.json")
    channel = TelegramDeliveryChannel(
        bot_token="123:tok",
        chat_id="42",
        client=httpx.Client(
            transport=httpx.MockTransport(lambda req: pytest.fail("must not send"))
        ),
    )
    with pytest.raises(DeliveryStoreError, match="zero-chunk"):
        store.deliver_record(zero_chunk_record, channel, ledger_path=ledger_path)

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["jobs"]["https://example.com/jobs/1"]["status"] == "pending_delivery"
    assert ledger["jobs"]["https://example.com/jobs/1"]["reported_at"] is None


def test_splitter_preserves_whole_cards_header_footer_and_urls() -> None:
    # Build a digest well over 4096 chars (20 rich cards).
    long_why = "Applies PyTorch, probabilistic modeling, and distributed training systems."
    digest = _sample_digest(20, extra_why=long_why)
    assert len(digest) > TELEGRAM_MAX_MESSAGE_CHARS

    chunks = split_digest(digest, max_chars=DEFAULT_MAX_CHUNK_CHARS)
    assert len(chunks) >= 2
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(0 < len(c.text) <= DEFAULT_MAX_CHUNK_CHARS for c in chunks)

    # Header on chunk 0, footer on final chunk.
    assert chunks[0].text.startswith("💼 JOB RADAR · 5 DEC")
    assert chunks[-1].text.endswith("🌍 Checked: 🇳🇴 🇳🇱 · 20 sources")
    for mid in chunks[1:]:
        assert "💼 JOB RADAR" not in mid.text
    for non_final in chunks[:-1]:
        assert "🌍 Checked:" not in non_final.text

    # Exact card-boundary preservation: joining chunks with blank lines reproduces original digest.
    assert "\n\n".join(c.text for c in chunks) == digest

    # Every individual card block stays wholly inside one chunk.
    for idx in range(1, 21):
        card = _sample_card(idx, extra_why=long_why)
        containing = [c for c in chunks if card in c.text]
        assert len(containing) == 1
        assert f"https://example.com/jobs/{idx}" in containing[0].job_urls

    all_chunk_urls = tuple(url for c in chunks for url in c.job_urls)
    assert all_chunk_urls == tuple(f"https://example.com/jobs/{idx}" for idx in range(1, 21))
    assert all_chunk_urls == extract_job_urls(digest)


def test_splitter_4050_char_card_stays_whole_and_over_4096_card_compacts_preserving_url() -> None:
    # 1. A 4,050-char single job card exceeds the 4,000 packing target but fits within
    # Telegram's 4,096 hard limit -> MUST stay intact in its own chunk without cutting!
    card_prefix = (
        "🥇 🧠 Large Research Role\n"
        "🏢 DeepLab · 📍 Zurich 🇨🇭\n"
        "💡 "
    )
    card_suffix = "\n🔗 https://example.com/jobs/card-4050"
    filler_4050 = "a" * (4050 - len(card_prefix) - len(card_suffix))
    card_4050 = f"{card_prefix}{filler_4050}{card_suffix}"
    assert len(card_4050) == 4050

    normal_card = _sample_card(2)
    digest_4050 = "\n\n".join(
        [
            "💼 JOB RADAR · 5 DEC\n2 fresh matches · 🧠 2",
            card_4050,
            normal_card,
            "🌍 Checked: 🇨🇭 🇳🇴 · 2 sources",
        ]
    )

    chunks_4050 = split_digest(digest_4050)
    assert all(0 < len(c.text) <= TELEGRAM_MAX_MESSAGE_CHARS for c in chunks_4050)
    assert chunks_4050[0].text.startswith("💼 JOB RADAR · 5 DEC")
    assert chunks_4050[-1].text.endswith("🌍 Checked: 🇨🇭 🇳🇴 · 2 sources")
    # The entire 4,050-char card sits untouched in its own single chunk!
    matching_4050 = [c for c in chunks_4050 if c.text == card_4050]
    assert len(matching_4050) == 1
    assert matching_4050[0].job_urls == ("https://example.com/jobs/card-4050",)
    assert sum(1 for c in chunks_4050 if normal_card in c.text) == 1

    # 2. A 4,250-char single job card exceeds Telegram's 4,096 hard limit -> MUST be
    # compacted to <= 4,096 in a single chunk while keeping title and URL 100% intact.
    card_4250_suffix = "\n🔗 https://example.com/jobs/card-4250"
    filler_4250 = ("research " * 600)[: 4250 - len(card_prefix) - len(card_4250_suffix)]
    card_4250 = f"{card_prefix}{filler_4250}{card_4250_suffix}"
    assert len(card_4250) == 4250

    digest_4250 = "\n\n".join(
        [
            "💼 JOB RADAR · 5 DEC\n2 fresh matches · 🧠 2",
            card_4250,
            normal_card,
            "🌍 Checked: 🇨🇭 🇳🇴 · 2 sources",
        ]
    )
    chunks_4250 = split_digest(digest_4250)
    assert all(0 < len(c.text) <= TELEGRAM_MAX_MESSAGE_CHARS for c in chunks_4250)
    card_4250_chunks = [
        c for c in chunks_4250 if "https://example.com/jobs/card-4250" in c.job_urls
    ]
    assert len(card_4250_chunks) == 1
    assert card_4250_chunks[0].text.startswith("🥇 🧠 Large Research Role")
    assert card_4250_chunks[0].text.endswith("🔗 https://example.com/jobs/card-4250")
    assert "…" in card_4250_chunks[0].text

    # 3. Card whose protected URL line itself exceeds hard_max_chars raises ValueError.
    impossible_card = "🥇 Role\n🔗 https://example.com/jobs/" + ("x" * 100)
    with pytest.raises(ValueError, match="exceed hard limit"):
        split_digest(impossible_card, max_chars=50)

    # 4. Non-card plain unspaced text exceeding max_chars still hard-splits safely.
    unspaced = "X" * 105
    hard_chunks = split_digest(unspaced, max_chars=40)
    assert [len(c.text) for c in hard_chunks] == [40, 40, 25]
    assert "".join(c.text for c in hard_chunks) == unspaced


def test_splitter_validates_max_chars() -> None:
    for invalid in (0, -10, TELEGRAM_MAX_MESSAGE_CHARS + 1, True):
        with pytest.raises(ValueError):
            split_digest("hello", max_chars=invalid)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        split_digest("hello", max_chars=200, hard_max_chars=150)
    with pytest.raises(ValueError):
        split_digest("hello", max_chars=200, hard_max_chars=TELEGRAM_MAX_MESSAGE_CHARS + 1)


def test_compute_digest_hash_normalizes_crlf() -> None:
    assert compute_digest_hash("a\r\nb\n") == compute_digest_hash("a\nb")
    assert compute_digest_hash("a\r\nb\n", preserve_exact=True) != compute_digest_hash(
        "a\nb", preserve_exact=True
    )


# ---------------------------------------------------------------------------
# Telegram channel tests
# ---------------------------------------------------------------------------


def test_telegram_sends_plain_unicode_without_parse_mode_and_lazy_unwraps_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_token = "987654321:AAFakeSecretToken_XYZ"
    secrets = SecretsConfig(
        telegram_bot_token=SecretStr(raw_token),
        telegram_chat_id="-100123456789",
    )

    unwrap_calls = 0
    original_getter = SecretsConfig.get_telegram_bot_token

    def spy_getter(self: SecretsConfig) -> str | None:
        nonlocal unwrap_calls
        unwrap_calls += 1
        return original_getter(self)

    monkeypatch.setattr(SecretsConfig, "get_telegram_bot_token", spy_getter)

    seen_requests: list[tuple[str, dict[str, Any]]] = []
    msg_counter = 100

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal msg_counter
        msg_counter += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), body))
        return httpx.Response(
            200,
            json={"ok": True, "result": {"message_id": msg_counter}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    channel = TelegramDeliveryChannel.from_secrets(
        secrets,
        client=client,
        now_fn=lambda: datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
    )

    assert isinstance(channel, DeliveryChannel)
    # Token must NOT be unwrapped before making an HTTP request.
    assert unwrap_calls == 0
    assert raw_token not in repr(channel)
    assert raw_token not in str(channel)

    digest = "💼 JOB RADAR · 5 DEC\nRole with _underscores_ [brackets] & *stars*\n🔗 https://example.com/jobs/1"
    record = build_delivery_record(digest, channel="telegram", delivery_id="del-tg-1")

    result = channel.deliver(record)
    assert unwrap_calls >= 1
    assert result.delivered is True
    assert result.sent_chunks == 1
    assert result.failed_chunks == 0
    assert result.total_chunks == 1
    assert result.record.status == "delivered"
    assert result.record.chunks[0].status == "sent"
    assert result.record.chunks[0].telegram_message_id == 101
    assert result.record.chunks[0].sent_at == "2026-12-05T12:00:00+00:00"
    assert result.record.chunks[0].attempts == 1

    assert len(seen_requests) == 1
    req_url, req_body = seen_requests[0]
    assert req_url == f"https://api.telegram.org/bot{raw_token}/sendMessage"
    assert req_body["chat_id"] == "-100123456789"
    assert req_body["text"] == digest
    assert req_body["disable_web_page_preview"] is True
    assert "parse_mode" not in req_body


def test_telegram_redacts_bot_token_in_httpx_info_logs_for_success_and_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_token = "888888:LOG_LEAK_GUARD_TOKEN_ABC"
    encoded_token = quote(secret_token, safe="")

    caplog.set_level(logging.INFO)
    caplog.set_level(logging.INFO, logger="httpx")

    # 1. Successful HTTP 200 send under HTTPX INFO logging.
    ok_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"ok": True, "result": {"message_id": 77}})
        )
    )
    ok_channel = TelegramDeliveryChannel(
        bot_token=secret_token,
        chat_id="12345",
        client=ok_client,
    )
    ok_res = ok_channel.deliver(build_delivery_record("💼 Log check ok", channel="telegram"))
    assert ok_res.delivered is True

    # 2. Failed HTTP 502 with raw token echoed in response reason_phrase (no /bot prefix!).
    fail_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                502,
                extensions={"reason_phrase": f"Proxy error for {secret_token}".encode("ascii")},
                json={"ok": False, "description": "Bad Gateway"},
            )
        )
    )
    fail_channel = TelegramDeliveryChannel(
        bot_token=secret_token,
        chat_id="12345",
        client=fail_client,
        max_retries=0,
    )
    fail_res = fail_channel.deliver(build_delivery_record("💼 Log check fail", channel="telegram"))
    assert fail_res.delivered is False

    # 3. Successful HTTP 200 with uppercase AND lowercase percent-encoded token (%3A / %3a)
    # in response reason_phrase, plus 500 API error description with lowercase %3a.
    lower_encoded_token = secret_token.replace(":", "%3a")
    ok_reason_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                extensions={
                    "reason_phrase": f"OK {encoded_token} {lower_encoded_token}".encode("ascii")
                },
                json={"ok": True, "result": {"message_id": 78}},
            )
        )
    )
    ok_reason_channel = TelegramDeliveryChannel(
        bot_token=secret_token,
        chat_id="12345",
        client=ok_reason_client,
    )
    assert (
        ok_reason_channel.deliver(
            build_delivery_record("💼 Log check ok reason", channel="telegram")
        ).delivered
        is True
    )

    lower_err_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                400,
                extensions={
                    "reason_phrase": f"Bad {lower_encoded_token}".encode("ascii")
                },
                json={
                    "ok": False,
                    "error_code": 400,
                    "description": f"Upstream rejected credential {lower_encoded_token}",
                },
            )
        )
    )
    lower_err_channel = TelegramDeliveryChannel(
        bot_token=secret_token,
        chat_id="12345",
        client=lower_err_client,
        max_retries=0,
    )
    lower_err_res = lower_err_channel.deliver(
        build_delivery_record("💼 Lowercase escape err", channel="telegram")
    )
    assert lower_err_res.delivered is False
    assert lower_err_res.error is not None
    assert lower_encoded_token not in lower_err_res.error
    assert lower_err_res.record.chunks[0].last_error is not None
    assert lower_encoded_token not in lower_err_res.record.chunks[0].last_error
    assert "[REDACTED]" in lower_err_res.record.chunks[0].last_error

    # Confirm HTTPX INFO logs were genuinely emitted, and token never appeared anywhere.
    assert "HTTP Request: POST" in caplog.text
    assert "/bot[REDACTED]/sendMessage" in caplog.text
    assert "Proxy error for [REDACTED]" in caplog.text
    assert secret_token not in caplog.text
    assert encoded_token not in caplog.text
    assert lower_encoded_token not in caplog.text


def test_telegram_retries_429_with_bounded_retry_after_and_5xx_and_network_errors() -> None:
    sleeps: list[float] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # Huge retry_after must be clamped to max_retry_after_seconds (15.0).
            return httpx.Response(
                429,
                json={
                    "ok": False,
                    "error_code": 429,
                    "description": "Too Many Requests: retry after 999",
                    "parameters": {"retry_after": 999},
                },
            )
        if attempts == 2:
            # 429 with HTTP Retry-After header fallback.
            return httpx.Response(429, headers={"Retry-After": "4"}, text="rate limited")
        if attempts == 3:
            return httpx.Response(503, json={"ok": False, "description": "Service Unavailable"})
        if attempts == 4:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 555}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    channel = TelegramDeliveryChannel(
        bot_token="111:secret-retry-token",
        chat_id="42",
        client=client,
        max_retries=4,
        base_backoff_seconds=1.5,
        max_backoff_seconds=5.0,
        max_retry_after_seconds=15.0,
        sleep_fn=sleeps.append,
    )

    record = build_delivery_record("💼 Test digest", channel="telegram")
    result = channel.deliver(record)
    assert result.delivered is True
    assert result.record.chunks[0].telegram_message_id == 555
    assert attempts == 5
    assert sleeps == [15.0, 4.0, 5.0, 5.0]


def test_telegram_does_not_retry_4xx_and_never_leaks_token_in_errors_or_store(
    tmp_path: Path,
) -> None:
    secret_token = "555555:SUPER_SECRET_BOT_TOKEN_999"
    encoded_token = quote(secret_token, safe="")
    sleeps: list[float] = []
    call_count = 0

    def failing_network_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        raise httpx.ConnectError(
            f"failed connecting to https://api.telegram.org/bot{secret_token}/sendMessage "
            f"and /bot{encoded_token}/sendMessage",
            request=request,
        )

    store = DeliveryStore(tmp_path / "deliveries.json")
    client = httpx.Client(transport=httpx.MockTransport(failing_network_handler))
    channel = TelegramDeliveryChannel(
        bot_token=secret_token,
        chat_id="77",
        client=client,
        max_retries=1,
        base_backoff_seconds=0.5,
        sleep_fn=sleeps.append,
    )

    record = store.create_record("💼 Network fail test", channel="telegram", delivery_id="del-net")
    result = store.deliver_record(record, channel)
    assert result.delivered is False
    assert result.record.status == "failed"
    assert call_count == 2
    assert sleeps == [0.5]
    assert result.error is not None
    assert secret_token not in result.error
    assert encoded_token not in result.error
    assert "[REDACTED]" in result.error

    persisted_text = (tmp_path / "deliveries.json").read_text(encoding="utf-8")
    assert secret_token not in persisted_text
    assert encoded_token not in persisted_text

    # Direct send_chunk strips __cause__ so raw request URL cannot leak.
    with pytest.raises(TelegramDeliveryError) as exc_info:
        channel.send_chunk(DeliveryChunk(index=0, text="hello"))
    assert exc_info.value.__cause__ is None
    assert secret_token not in str(exc_info.value)

    # Non-retryable 400 fails immediately with zero sleeps.
    sleeps_400: list[float] = []
    calls_400 = 0

    def bad_request_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls_400
        calls_400 += 1
        return httpx.Response(
            400,
            json={
                "ok": False,
                "error_code": 400,
                "description": f"Bad Request for /bot{secret_token}/sendMessage",
            },
        )

    channel_400 = TelegramDeliveryChannel(
        bot_token=secret_token,
        chat_id="77",
        client=httpx.Client(transport=httpx.MockTransport(bad_request_handler)),
        max_retries=3,
        sleep_fn=sleeps_400.append,
    )
    res_400 = channel_400.deliver(build_delivery_record("💼 Bad req", channel="telegram"))
    assert res_400.delivered is False
    assert calls_400 == 1
    assert sleeps_400 == []
    assert res_400.error is not None
    assert secret_token not in res_400.error


def test_telegram_configuration_validation() -> None:
    with pytest.raises(TelegramConfigurationError):
        TelegramDeliveryChannel(chat_id="123")
    with pytest.raises(TelegramConfigurationError):
        TelegramDeliveryChannel(bot_token="123:bad token", chat_id="123")
    with pytest.raises(TelegramConfigurationError):
        TelegramDeliveryChannel(bot_token="123:ok", chat_id="  ")
    with pytest.raises(TelegramConfigurationError):
        TelegramDeliveryChannel(bot_token="123:ok", chat_id="1", api_base_url="ftp://x")
    with pytest.raises(TelegramConfigurationError):
        TelegramDeliveryChannel(bot_token="123:ok", chat_id="1", api_base_url="https://")
    with pytest.raises(TelegramConfigurationError):
        TelegramDeliveryChannel(bot_token="123:ok", chat_id="1", max_retries=-1)

    channel_with_userinfo = TelegramDeliveryChannel(
        bot_token="123:ok",
        chat_id="1",
        api_base_url="https://user:topsecret@proxy.example.com",
    )
    assert "topsecret" not in repr(channel_with_userinfo)


# ---------------------------------------------------------------------------
# DeliveryStore, concurrency, partial-send recovery, and ledger promotion tests
# ---------------------------------------------------------------------------


def test_delivery_store_persists_each_chunk_immediately_and_resumes_partial_send(
    tmp_path: Path,
) -> None:
    digest = _sample_digest(6)
    urls = [f"https://example.com/jobs/{idx}" for idx in range(1, 7)]
    ledger_path = tmp_path / "jobs.json"
    _write_sample_ledger(ledger_path, urls)

    store = DeliveryStore(tmp_path / "deliveries.json")
    record = store.create_record(
        digest,
        channel="telegram",
        delivery_id="del-partial",
        max_chars=520,
    )
    assert len(record.chunks) >= 3
    assert record.status == "pending"

    sent_texts_round1: list[str] = []
    disk_snapshot_during_chunk1: DeliveryRecord | None = None
    fail_second_chunk = True

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal disk_snapshot_during_chunk1
        body = json.loads(request.content.decode("utf-8"))
        text = body["text"]
        sent_texts_round1.append(text)
        if len(sent_texts_round1) == 2 and fail_second_chunk:
            disk_snapshot_during_chunk1 = store.get("del-partial")
            return httpx.Response(502, json={"ok": False, "description": "Bad Gateway"})
        return httpx.Response(
            200,
            json={"ok": True, "result": {"message_id": 1000 + len(sent_texts_round1)}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    channel = TelegramDeliveryChannel(
        bot_token="222:token",
        chat_id="99",
        client=client,
        max_retries=0,
        now_fn=lambda: datetime(2026, 12, 5, 13, 0, tzinfo=timezone.utc),
    )

    first_result = store.deliver_record(
        record,
        channel,
        ledger_path=ledger_path,
        now=datetime(2026, 12, 5, 13, 0, tzinfo=timezone.utc),
    )

    assert disk_snapshot_during_chunk1 is not None
    assert disk_snapshot_during_chunk1.status == "partially_sent"
    assert disk_snapshot_during_chunk1.chunks[0].status == "sent"
    assert disk_snapshot_during_chunk1.chunks[0].telegram_message_id == 1001
    assert disk_snapshot_during_chunk1.chunks[1].status == "pending"

    assert first_result.delivered is False
    assert first_result.record.status == "partially_sent"
    assert first_result.sent_chunks == 1
    assert first_result.failed_chunks == 1
    assert first_result.record.chunks[0].status == "sent"
    assert first_result.record.chunks[1].status == "failed"
    assert first_result.record.chunks[2].status == "pending"
    assert len(sent_texts_round1) == 2

    # Ledger MUST NOT promote ANY job while delivery is partially_sent!
    ledger_after_partial = json.loads(ledger_path.read_text(encoding="utf-8"))
    for url in urls:
        assert ledger_after_partial["jobs"][url]["status"] == "pending_delivery"
        assert ledger_after_partial["jobs"][url]["reported_at"] is None

    # Recover on retry: chunk 0 must NOT be re-sent!
    fail_second_chunk = False
    sent_texts_round2: list[str] = []

    def retry_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_texts_round2.append(body["text"])
        return httpx.Response(
            200,
            json={"ok": True, "result": {"message_id": 2000 + len(sent_texts_round2)}},
        )

    retry_channel = TelegramDeliveryChannel(
        bot_token="222:token",
        chat_id="99",
        client=httpx.Client(transport=httpx.MockTransport(retry_handler)),
        max_retries=0,
        now_fn=lambda: datetime(2026, 12, 5, 13, 5, tzinfo=timezone.utc),
    )

    retry_results = store.retry_pending(
        retry_channel,
        ledger_path=ledger_path,
        now=datetime(2026, 12, 5, 13, 5, tzinfo=timezone.utc),
    )
    assert len(retry_results) == 1
    final_result = retry_results[0]
    assert final_result.delivered is True
    assert final_result.record.status == "delivered"
    assert is_record_fully_delivered(final_result.record)
    assert len(sent_texts_round2) == len(record.chunks) - 1
    assert record.chunks[0].text not in sent_texts_round2
    assert final_result.record.chunks[0].telegram_message_id == 1001
    assert final_result.record.chunks[0].attempts == 1
    assert final_result.record.chunks[1].attempts == 2
    assert final_result.record.chunks[1].telegram_message_id == 2001
    assert final_result.record.chunks[1].last_error is None
    assert all(c.status == "sent" for c in final_result.record.chunks)

    assert store.list_pending(channel="telegram") == ()

    ledger_after_retry = json.loads(ledger_path.read_text(encoding="utf-8"))
    for url in urls:
        assert ledger_after_retry["jobs"][url]["status"] == "reported"
        assert ledger_after_retry["jobs"][url]["reported_at"] == "2026-12-05T13:05:00+00:00"
    assert ledger_after_retry["jobs"]["https://example.com/jobs/rejected"]["status"] == "rejected"
    assert (
        ledger_after_retry["jobs"]["https://example.com/jobs/already-reported"]["reported_at"]
        == "2026-11-01T00:00:00+00:00"
    )
    assert (
        ledger_after_retry["jobs"]["https://example.com/jobs/eligible"]["status"]
        == "eligible_unreported"
    )

    # Calling deliver_record again on a fully delivered record performs zero HTTP calls.
    calls_after_done = 0

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal calls_after_done
        calls_after_done += 1
        raise AssertionError("should not re-send already delivered record")

    noop_channel = TelegramDeliveryChannel(
        bot_token="222:token",
        chat_id="99",
        client=httpx.Client(transport=httpx.MockTransport(fail_if_called)),
    )
    noop_res = store.deliver_record(final_result.record, noop_channel)
    assert noop_res.delivered is True
    assert calls_after_done == 0


def test_delivery_store_retrying_with_original_stale_snapshot_never_resends_and_rejects_conflicts(
    tmp_path: Path,
) -> None:
    digest = _sample_digest(6)
    store = DeliveryStore(tmp_path / "deliveries.json")
    original_snapshot = store.create_record(
        digest,
        channel="telegram",
        delivery_id="del-stale-snap",
        max_chars=520,
    )
    assert len(original_snapshot.chunks) >= 3
    assert all(c.status == "pending" for c in original_snapshot.chunks)

    # First attempt sends chunk 0 and fails on chunk 1.
    calls_r1: list[str] = []

    def handler_r1(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content.decode("utf-8"))["text"]
        calls_r1.append(text)
        if len(calls_r1) == 2:
            return httpx.Response(500, json={"ok": False, "description": "fail"})
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 3001}})

    ch_r1 = TelegramDeliveryChannel(
        bot_token="333:tok",
        chat_id="1",
        client=httpx.Client(transport=httpx.MockTransport(handler_r1)),
        max_retries=0,
    )
    res_r1 = store.deliver_record(original_snapshot, ch_r1)
    assert res_r1.delivered is False
    assert res_r1.record.chunks[0].status == "sent"

    # Retry by mistakenly passing the ORIGINAL stale snapshot (where chunk 0 is "pending")!
    # Store MUST load saved progress under lock and NEVER re-send chunk 0.
    calls_r2: list[str] = []

    def handler_r2(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content.decode("utf-8"))["text"]
        calls_r2.append(text)
        return httpx.Response(
            200, json={"ok": True, "result": {"message_id": 4000 + len(calls_r2)}}
        )

    ch_r2 = TelegramDeliveryChannel(
        bot_token="333:tok",
        chat_id="1",
        client=httpx.Client(transport=httpx.MockTransport(handler_r2)),
        max_retries=0,
    )
    res_r2 = store.deliver_record(original_snapshot, ch_r2)
    assert res_r2.delivered is True
    assert original_snapshot.chunks[0].text not in calls_r2
    assert len(calls_r2) == len(original_snapshot.chunks) - 1
    assert res_r2.record.chunks[0].telegram_message_id == 3001
    assert res_r2.record.chunks[0].attempts == 1

    # Conflicting digest under the same delivery_id MUST be rejected.
    conflicting_digest = build_delivery_record(
        "💼 Different digest content",
        channel="telegram",
        delivery_id="del-stale-snap",
    )
    with pytest.raises(DeliveryStoreError, match="conflicting"):
        store.deliver_record(conflicting_digest, ch_r2)

    # Conflicting channel under the same delivery_id MUST be rejected.
    conflicting_channel = build_delivery_record(
        digest,
        channel="terminal",
        delivery_id="del-stale-snap",
    )
    with pytest.raises(DeliveryStoreError, match="conflicting channel"):
        store.deliver_record(conflicting_channel, TerminalDeliveryChannel(stream=io.StringIO()))


def test_create_record_upsert_and_store_backed_channel_deliver_preserve_sent_progress(
    tmp_path: Path,
) -> None:
    digest = _sample_digest(6)
    store = DeliveryStore(tmp_path / "deliveries.json")
    initial = store.create_record(
        digest,
        channel="telegram",
        delivery_id="del-recreate",
        max_chars=520,
    )
    assert len(initial.chunks) >= 3

    # Send chunk 0, fail chunk 1.
    r1_calls: list[str] = []

    def handler_r1(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content.decode("utf-8"))["text"]
        r1_calls.append(text)
        if len(r1_calls) == 2:
            return httpx.Response(500, json={"ok": False, "description": "boom"})
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 6001}})

    ch1 = TelegramDeliveryChannel(
        bot_token="666:tok",
        chat_id="1",
        client=httpx.Client(transport=httpx.MockTransport(handler_r1)),
        max_retries=0,
        store=store,
    )
    res1 = ch1.deliver(initial)
    assert res1.delivered is False
    assert res1.record.chunks[0].status == "sent"

    # Repeated create_record with same ID MUST return saved progress (NOT reset chunks!).
    recreated = store.create_record(
        digest,
        channel="telegram",
        delivery_id="del-recreate",
        max_chars=520,
    )
    assert recreated.status == "partially_sent"
    assert recreated.chunks[0].status == "sent"
    assert recreated.chunks[0].telegram_message_id == 6001

    # Conflicting create_record with same ID MUST raise DeliveryStoreError.
    with pytest.raises(DeliveryStoreError, match="conflicting"):
        store.create_record(
            "💼 Different digest",
            channel="telegram",
            delivery_id="del-recreate",
        )

    # Stale public store.upsert(initial) MUST NOT clear chunk 0's sent state.
    merged = store.upsert(initial)
    assert merged.chunks[0].status == "sent"
    assert merged.chunks[0].telegram_message_id == 6001

    # Calling store-backed TelegramDeliveryChannel.deliver(initial, on_record_update=cb)
    # MUST STILL route through DeliveryStore.deliver_record (never re-sending chunk 0)
    # and invoke caller callback AFTER persisting each update!
    r2_calls: list[str] = []
    tg_callback_snapshots: list[tuple[str, str | None]] = []

    def handler_r2(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content.decode("utf-8"))["text"]
        r2_calls.append(text)
        return httpx.Response(
            200, json={"ok": True, "result": {"message_id": 7000 + len(r2_calls)}}
        )

    def tg_cb(updated: DeliveryRecord) -> None:
        persisted = store.get(updated.delivery_id)
        tg_callback_snapshots.append((updated.status, persisted.status if persisted else None))

    ch2 = TelegramDeliveryChannel(
        bot_token="666:tok",
        chat_id="1",
        client=httpx.Client(transport=httpx.MockTransport(handler_r2)),
        max_retries=0,
        store=store,
    )
    res2 = ch2.deliver(initial, on_record_update=tg_cb)
    assert res2.delivered is True
    assert initial.chunks[0].text not in r2_calls
    assert len(r2_calls) == len(initial.chunks) - 1
    assert res2.record.chunks[0].telegram_message_id == 6001
    assert len(tg_callback_snapshots) == len(initial.chunks) - 1
    assert all(cb_status == disk_status for cb_status, disk_status in tg_callback_snapshots)
    assert tg_callback_snapshots[-1] == ("delivered", "delivered")

    # Same guarantee for store-backed TerminalDeliveryChannel.deliver(stale_snapshot, on_record_update=cb).
    term_initial = store.create_record(
        "💼 Terminal once",
        channel="terminal",
        delivery_id="del-term-once",
    )
    buf1 = io.StringIO()
    term_cb_events: list[str] = []
    term_ch1 = TerminalDeliveryChannel(stream=buf1, store=store)
    assert term_ch1.deliver(term_initial, on_record_update=lambda r: term_cb_events.append(r.status)).delivered is True
    assert buf1.getvalue() == "💼 Terminal once"
    assert term_cb_events == ["delivered"]

    buf2 = io.StringIO()
    term_ch2 = TerminalDeliveryChannel(stream=buf2, store=store)
    assert term_ch2.deliver(term_initial, on_record_update=lambda r: term_cb_events.append(r.status)).delivered is True
    assert buf2.getvalue() == ""
    assert term_cb_events == ["delivered"]


def test_missing_ledger_retains_pending_promotion_and_dir_fsync_failure_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep delivery store and jobs ledger in SEPARATE directories!
    store_dir = tmp_path / "store_dir"
    ledger_dir = tmp_path / "ledger_dir"
    store_dir.mkdir()
    ledger_dir.mkdir()

    digest = _sample_digest(2)
    urls = ["https://example.com/jobs/1", "https://example.com/jobs/2"]
    ledger_path = ledger_dir / "jobs.json"
    assert not ledger_path.exists()

    store = DeliveryStore(store_dir / "deliveries.json")
    record = store.create_record(digest, channel="telegram", delivery_id="del-missing-ledger")

    send_count = 0

    def ok_handler(request: httpx.Request) -> httpx.Response:
        nonlocal send_count
        send_count += 1
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 800 + send_count}})

    ch = TelegramDeliveryChannel(
        bot_token="777:tok",
        chat_id="10",
        client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
        max_retries=0,
    )
    res = store.deliver_record(record, ch, ledger_path=ledger_path)
    assert res.delivered is True
    assert send_count == 1
    # Missing ledger MUST retain the pending promotion marker!
    assert [r.delivery_id for r in store.list_pending(channel="telegram")] == [
        "del-missing-ledger"
    ]

    # Restore jobs.json in ledger_dir, and fail ONLY ledger_dir's directory fsync
    # AFTER os.replace has already replaced jobs.json with "reported"!
    _write_sample_ledger(ledger_path, urls)
    real_fsync_dir = delivery_store_mod._fsync_directory
    ledger_dir_sync_calls = 0
    fail_ledger_sync = True

    def selective_fsync_dir(directory: Path) -> None:
        nonlocal ledger_dir_sync_calls
        if directory.resolve() == ledger_dir.resolve():
            ledger_dir_sync_calls += 1
            if fail_ledger_sync:
                raise OSError("simulated ledger dir fsync failure")
        real_fsync_dir(directory)

    monkeypatch.setattr(delivery_store_mod, "_fsync_directory", selective_fsync_dir)
    forbid_ch = TelegramDeliveryChannel(
        bot_token="777:tok",
        chat_id="10",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: pytest.fail("must not re-send already delivered chunks")
            )
        ),
    )
    with pytest.raises(OSError, match="simulated ledger dir fsync failure"):
        store.retry_pending(forbid_ch, ledger_path=ledger_path)

    # os.replace already updated jobs.json to "reported", yet dir fsync failed!
    assert ledger_dir_sync_calls == 1
    assert json.loads(ledger_path.read_text(encoding="utf-8"))["jobs"][urls[0]]["status"] == "reported"
    assert [r.delivery_id for r in store.list_pending(channel="telegram")] == [
        "del-missing-ledger"
    ]

    # Retry against the SAME already-updated jobs.json while ledger_dir sync still fails:
    # MUST still attempt _fsync_directory(ledger_dir) and keep the marker!
    with pytest.raises(OSError, match="simulated ledger dir fsync failure"):
        store.retry_pending(forbid_ch, ledger_path=ledger_path)
    assert ledger_dir_sync_calls == 2
    assert [r.delivery_id for r in store.list_pending(channel="telegram")] == [
        "del-missing-ledger"
    ]

    # Now allow ledger_dir fsync to succeed on the SAME already-reported jobs.json:
    # MUST fsync ledger_dir and clear the promotion marker with ZERO Telegram requests!
    fail_ledger_sync = False
    recovered = store.retry_pending(
        forbid_ch,
        ledger_path=ledger_path,
        now="2026-12-05T17:00:00+00:00",
    )
    assert ledger_dir_sync_calls == 3
    assert len(recovered) == 1
    assert recovered[0].delivered is True
    assert store.list_pending(channel="telegram") == ()
    ledger_final = json.loads(ledger_path.read_text(encoding="utf-8"))
    for url in urls:
        assert ledger_final["jobs"][url]["status"] == "reported"


def test_delivery_store_recovers_failed_ledger_promotion_on_bulk_retry_with_zero_telegram_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    digest = _sample_digest(2)
    urls = ["https://example.com/jobs/1", "https://example.com/jobs/2"]
    ledger_path = tmp_path / "jobs.json"
    _write_sample_ledger(ledger_path, urls)

    store = DeliveryStore(tmp_path / "deliveries.json")
    record = store.create_record(digest, channel="telegram", delivery_id="del-promo-crash")

    telegram_calls = 0

    def ok_handler(request: httpx.Request) -> httpx.Response:
        nonlocal telegram_calls
        telegram_calls += 1
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 700 + telegram_calls}})

    channel = TelegramDeliveryChannel(
        bot_token="444:tok",
        chat_id="88",
        client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
        max_retries=0,
    )

    # Simulate a crash/error right when ledger promotion runs AFTER final chunk is saved.
    real_promote = delivery_store_mod.promote_record_urls

    def failing_promote(*args: Any, **kwargs: Any) -> tuple[str, ...]:
        raise OSError("simulated disk error during ledger promotion")

    monkeypatch.setattr(delivery_store_mod, "promote_record_urls", failing_promote)

    with pytest.raises(OSError, match="simulated disk error"):
        store.deliver_record(record, channel, ledger_path=ledger_path)

    assert telegram_calls == len(record.chunks)
    # Delivery record is persisted as delivered, jobs.json is still pending_delivery,
    # and list_pending STILL reports the record so bulk retry can recover promotion!
    saved = store.get("del-promo-crash")
    assert saved is not None
    assert saved.status == "delivered"
    assert [r.delivery_id for r in store.list_pending(channel="telegram")] == ["del-promo-crash"]
    ledger_before = json.loads(ledger_path.read_text(encoding="utf-8"))
    for url in urls:
        assert ledger_before["jobs"][url]["status"] == "pending_delivery"

    # Restore promotion and run bulk retry_pending -> MUST make ZERO Telegram requests!
    monkeypatch.setattr(delivery_store_mod, "promote_record_urls", real_promote)
    retry_calls = 0

    def forbid_telegram(request: httpx.Request) -> httpx.Response:
        nonlocal retry_calls
        retry_calls += 1
        raise AssertionError("bulk retry must NOT re-send already-sent Telegram chunks")

    retry_channel = TelegramDeliveryChannel(
        bot_token="444:tok",
        chat_id="88",
        client=httpx.Client(transport=httpx.MockTransport(forbid_telegram)),
    )
    recovered = store.retry_pending(
        retry_channel,
        ledger_path=ledger_path,
        now=datetime(2026, 12, 5, 16, 0, tzinfo=timezone.utc),
    )
    assert len(recovered) == 1
    assert recovered[0].delivered is True
    assert retry_calls == 0

    # All jobs are now promoted and pending list is clear.
    ledger_after = json.loads(ledger_path.read_text(encoding="utf-8"))
    for url in urls:
        assert ledger_after["jobs"][url]["status"] == "reported"
        assert ledger_after["jobs"][url]["reported_at"] == "2026-12-05T16:00:00+00:00"
    assert store.list_pending(channel="telegram") == ()
    assert store.retry_pending(retry_channel, ledger_path=ledger_path) == ()


def test_delivery_store_serializes_interleaved_concurrent_upserts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_path = tmp_path / "deliveries.json"
    store_a = DeliveryStore(store_path)
    store_b = DeliveryStore(store_path)

    rec_a = build_delivery_record("💼 Run A", channel="terminal", delivery_id="del-run-a")
    rec_b = build_delivery_record("💼 Run B", channel="terminal", delivery_id="del-run-b")

    first_read_entered = threading.Event()
    release_first_writer = threading.Event()
    real_write = delivery_store_mod._atomic_write_json

    def slowed_write(path: Path, data: Any) -> Path:
        # Hold the first writer mid-write while the second thread attempts upsert.
        ids = [item["delivery_id"] for item in data.get("deliveries", [])]
        if ids == ["del-run-a"] and not first_read_entered.is_set():
            first_read_entered.set()
            release_first_writer.wait(timeout=2.0)
        return real_write(path, data)

    monkeypatch.setattr(delivery_store_mod, "_atomic_write_json", slowed_write)

    errors: list[BaseException] = []

    def writer_a() -> None:
        try:
            store_a.upsert(rec_a)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def writer_b() -> None:
        try:
            assert first_read_entered.wait(timeout=2.0)
            # Start B while A is still holding the lock, then release A slightly after.
            release_timer = threading.Timer(0.05, release_first_writer.set)
            release_timer.start()
            try:
                store_b.upsert(rec_b)
            finally:
                release_timer.join(timeout=2.0)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=writer_a)
    t2 = threading.Thread(target=writer_b)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not errors
    loaded_ids = {rec.delivery_id for rec in store_a.load_all()}
    assert loaded_ids == {"del-run-a", "del-run-b"}


def test_cross_process_flock_contention_on_store_ledger_and_same_delivery_id(
    tmp_path: Path,
) -> None:
    store_path = tmp_path / "deliveries.json"
    ledger_path = tmp_path / "jobs.json"
    url_a = "https://example.com/jobs/proc-a"
    url_b = "https://example.com/jobs/proc-b"
    _write_sample_ledger(ledger_path, [url_a, url_b])

    # Shared helper snippet for deterministic lock-contention handshakes:
    # Worker 2 waits for Worker 1's ready marker, proves non-blocking flock on the
    # expected lockfile raises BlockingIOError, schedules Worker 1's release, and then
    # runs its own operation while contending on the real OS flock.
    lock_probe_snippet = (
        "def wait_for_file(p, timeout=10.0):\n"
        "    deadline = time.monotonic() + timeout\n"
        "    while not p.exists():\n"
        "        if time.monotonic() > deadline:\n"
        "            raise TimeoutError(f'timed out waiting for {p}')\n"
        "        time.sleep(0.01)\n"
        "def assert_locked_then_release(lock_file, release_file):\n"
        "    fd = os.open(lock_file, os.O_RDWR)\n"
        "    try:\n"
        "        try:\n"
        "            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "        except BlockingIOError:\n"
        "            pass\n"
        "        else:\n"
        "            fcntl.flock(fd, fcntl.LOCK_UN)\n"
        "            raise AssertionError(f'expected {lock_file} to be locked by worker 1')\n"
        "    finally:\n"
        "        os.close(fd)\n"
        "    threading.Timer(0.05, lambda: release_file.write_text('go')).start()\n"
    )

    # 1. Two independent OS processes concurrently upsert distinct records into deliveries.json.
    upsert_worker = (
        "import fcntl, os, sys, threading, time\n"
        "from pathlib import Path\n"
        "import job_crawler.delivery.store as s\n"
        "from job_crawler.delivery import DeliveryStore, build_delivery_record\n"
        + lock_probe_snippet
        + "role, store_path, del_id, ready_p, release_p, lock_p = "
        "sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6])\n"
        "st = DeliveryStore(store_path)\n"
        "if role == 'holder':\n"
        "    real_write = s._atomic_write_json\n"
        "    def hold_write(p, d):\n"
        "        ready_p.write_text('ready')\n"
        "        wait_for_file(release_p)\n"
        "        return real_write(p, d)\n"
        "    s._atomic_write_json = hold_write\n"
        "    st.upsert(build_delivery_record('💼 ' + del_id, channel='terminal', delivery_id=del_id))\n"
        "else:\n"
        "    wait_for_file(ready_p)\n"
        "    assert_locked_then_release(lock_p, release_p)\n"
        "    st.upsert(build_delivery_record('💼 ' + del_id, channel='terminal', delivery_id=del_id))\n"
    )
    store_lock = store_path.parent / f".{store_path.name}.lock"
    s_ready, s_release = tmp_path / "store_ready", tmp_path / "store_release"
    p_a = subprocess.Popen(
        [sys.executable, "-c", upsert_worker, "holder", str(store_path), "del-proc-a", str(s_ready), str(s_release), str(store_lock)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p_b = subprocess.Popen(
        [sys.executable, "-c", upsert_worker, "contender", str(store_path), "del-proc-b", str(s_ready), str(s_release), str(store_lock)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out_a, err_a = p_a.communicate(timeout=15)
    out_b, err_b = p_b.communicate(timeout=15)
    assert p_a.returncode == 0, f"proc A failed: {out_a} {err_a}"
    assert p_b.returncode == 0, f"proc B failed: {out_b} {err_b}"
    assert {r.delivery_id for r in DeliveryStore(store_path).load_all()} == {
        "del-proc-a",
        "del-proc-b",
    }

    # 2. Two independent OS processes concurrently promote different URLs in jobs.json.
    promote_worker = (
        "import fcntl, os, sys, threading, time\n"
        "from pathlib import Path\n"
        "import job_crawler.delivery.store as s\n"
        "from job_crawler.delivery import promote_delivered_urls\n"
        + lock_probe_snippet
        + "role, lp, url, ready_p, release_p, lock_p = "
        "sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6])\n"
        "if role == 'holder':\n"
        "    real_write = s._atomic_write_json\n"
        "    def hold_write(p, d):\n"
        "        ready_p.write_text('ready')\n"
        "        wait_for_file(release_p)\n"
        "        return real_write(p, d)\n"
        "    s._atomic_write_json = hold_write\n"
        "    promote_delivered_urls(lp, [url], now='2026-12-05T18:00:00+00:00')\n"
        "else:\n"
        "    wait_for_file(ready_p)\n"
        "    assert_locked_then_release(lock_p, release_p)\n"
        "    promote_delivered_urls(lp, [url], now='2026-12-05T18:00:00+00:00')\n"
    )
    ledger_lock = ledger_path.parent / f".{ledger_path.name}.lock"
    l_ready, l_release = tmp_path / "ledger_ready", tmp_path / "ledger_release"
    lp_a = subprocess.Popen(
        [sys.executable, "-c", promote_worker, "holder", str(ledger_path), url_a, str(l_ready), str(l_release), str(ledger_lock)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    lp_b = subprocess.Popen(
        [sys.executable, "-c", promote_worker, "contender", str(ledger_path), url_b, str(l_ready), str(l_release), str(ledger_lock)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _, lerr_a = lp_a.communicate(timeout=15)
    _, lerr_b = lp_b.communicate(timeout=15)
    assert lp_a.returncode == 0, lerr_a
    assert lp_b.returncode == 0, lerr_b
    ledger_data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger_data["jobs"][url_a]["status"] == "reported"
    assert ledger_data["jobs"][url_b]["status"] == "reported"

    # 3. Two independent OS processes concurrently call deliver_record on the SAME delivery_id:
    # worker 2 proves the per-delivery flock is held by worker 1, then contends and finishes
    # with each chunk sent EXACTLY ONCE across both processes.
    shared_store = DeliveryStore(tmp_path / "shared_deliveries.json")
    digest = _sample_digest(4)
    shared_rec = shared_store.create_record(
        digest,
        channel="telegram",
        delivery_id="del-same-id-race",
        max_chars=520,
    )
    assert len(shared_rec.chunks) >= 2
    delivery_lock = shared_store._delivery_lock_path("del-same-id-race")
    send_log = tmp_path / "sent_chunks.log"
    d_ready, d_release = tmp_path / "deliver_ready", tmp_path / "deliver_release"

    deliver_worker = (
        "import fcntl, json, os, sys, threading, time\n"
        "from pathlib import Path\n"
        "import httpx\n"
        "from job_crawler.delivery import DeliveryStore, TelegramDeliveryChannel\n"
        + lock_probe_snippet
        + "role, sp, did, log_p, ready_p, release_p, lock_p = "
        "sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]), Path(sys.argv[7])\n"
        "st = DeliveryStore(sp)\n"
        "rec = st.get(did)\n"
        "counter = [0]\n"
        "def handler(req):\n"
        "    body = json.loads(req.content.decode('utf-8'))\n"
        "    if role == 'holder' and counter[0] == 0:\n"
        "        ready_p.write_text('sending')\n"
        "        wait_for_file(release_p)\n"
        "    counter[0] += 1\n"
        "    with log_p.open('a', encoding='utf-8') as f:\n"
        "        f.write(str(len(body['text'])) + ':' + body['text'].splitlines()[0] + '\\n')\n"
        "    return httpx.Response(200, json={'ok': True, 'result': {'message_id': 900 + counter[0]}})\n"
        "ch = TelegramDeliveryChannel(bot_token='999:tok', chat_id='1', client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)\n"
        "if role == 'contender':\n"
        "    wait_for_file(ready_p)\n"
        "    assert_locked_then_release(lock_p, release_p)\n"
        "res = st.deliver_record(rec, ch)\n"
        "assert res.delivered is True\n"
    )
    dp_1 = subprocess.Popen(
        [sys.executable, "-c", deliver_worker, "holder", str(shared_store.path), "del-same-id-race", str(send_log), str(d_ready), str(d_release), str(delivery_lock)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    dp_2 = subprocess.Popen(
        [sys.executable, "-c", deliver_worker, "contender", str(shared_store.path), "del-same-id-race", str(send_log), str(d_ready), str(d_release), str(delivery_lock)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _, derr_1 = dp_1.communicate(timeout=15)
    _, derr_2 = dp_2.communicate(timeout=15)
    assert dp_1.returncode == 0, derr_1
    assert dp_2.returncode == 0, derr_2

    logged_sends = [line for line in send_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(logged_sends) == len(shared_rec.chunks)
    assert len(set(logged_sends)) == len(shared_rec.chunks)


def test_atomic_write_unique_temp_files_and_symlink_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_parent = tmp_path / "real_state"
    real_child = real_parent / "nested"
    real_child.mkdir(parents=True)
    holder = tmp_path / "holder"
    holder.mkdir()
    link = holder / "link_nested"
    link.symlink_to(real_child)

    store_path = link / ".." / "deliveries.json"
    store = DeliveryStore(store_path)

    observed_srcs: list[Path] = []
    real_replace = os.replace

    def spy_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        observed_srcs.append(Path(src))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)

    store.create_record("💼 First", channel="terminal", delivery_id="del-a")
    store.create_record("💼 Second", channel="terminal", delivery_id="del-b")

    assert len(observed_srcs) == 2
    assert observed_srcs[0] != observed_srcs[1]
    assert all(src.parent == real_parent.resolve() for src in observed_srcs)
    assert (real_parent / "deliveries.json").is_file()
    assert not (holder / "deliveries.json").exists()
    assert list(real_parent.glob("*.tmp")) == []


def test_promote_delivered_urls_matches_alternate_urls_and_guards_incomplete_record(
    tmp_path: Path,
) -> None:
    ledger_path = tmp_path / "jobs.json"
    _write_sample_ledger(ledger_path, ["https://example.com/jobs/1"])

    partial_record = DeliveryRecord(
        delivery_id="del-inc",
        created_at="2026-12-05T10:00:00+00:00",
        channel="telegram",
        digest_hash="abc",
        selected_urls=("https://example.com/jobs/1",),
        chunks=(
            DeliveryChunk(index=0, text="c0", status="sent"),
            DeliveryChunk(index=1, text="c1", status="failed"),
        ),
        status="partially_sent",
    )
    assert promote_record_urls(ledger_path, partial_record) == ()
    assert (
        json.loads(ledger_path.read_text(encoding="utf-8"))["jobs"]["https://example.com/jobs/1"][
            "status"
        ]
        == "pending_delivery"
    )

    # Matching via alternate_urls promotes the canonical ledger entry atomically.
    promoted = promote_delivered_urls(
        ledger_path,
        ["https://alt.example.com/jobs/1"],
        now="2026-12-05T15:30:00+00:00",
    )
    assert promoted == ("https://example.com/jobs/1",)
    updated = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert updated["jobs"]["https://example.com/jobs/1"]["status"] == "reported"
    assert (
        updated["jobs"]["https://example.com/jobs/1"]["reported_at"]
        == "2026-12-05T15:30:00+00:00"
    )


def test_delivery_store_errors_and_custom_channel_without_callback(tmp_path: Path) -> None:
    bad_store_path = tmp_path / "corrupt.json"
    bad_store_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(DeliveryStoreError):
        DeliveryStore(bad_store_path).load_all()

    bad_version_path = tmp_path / "bad_version.json"
    bad_version_path.write_text(
        json.dumps({"version": 99, "deliveries": []}),
        encoding="utf-8",
    )
    with pytest.raises(DeliveryStoreError):
        DeliveryStore(bad_version_path).load_all()

    class PlainChannel:
        channel_name = "terminal"

        def deliver(self, record: DeliveryRecord) -> DeliveryResult:
            sent = tuple(c.model_copy(update={"status": "sent", "attempts": 1}) for c in record.chunks)
            updated = record.model_copy(update={"chunks": sent, "status": "delivered"})
            return DeliveryResult(
                record=updated,
                delivered=True,
                sent_chunks=len(sent),
                failed_chunks=0,
                total_chunks=len(sent),
            )

    store = DeliveryStore(tmp_path / "plain_deliveries.json")
    rec = store.create_record("💼 Plain channel", channel="terminal", delivery_id="del-plain")
    res = store.deliver_record(rec, PlainChannel())
    assert res.delivered is True
    assert store.get("del-plain") is not None
    assert store.get("del-plain").status == "delivered"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Terminal channel tests
# ---------------------------------------------------------------------------


def test_terminal_channel_preserves_long_digest_and_nonstandard_whitespace_verbatim(
    tmp_path: Path,
) -> None:
    # Build a >5,000-char digest with leading spaces, CRLF, triple blank lines, and trailing spaces.
    base_cards = _sample_digest(22, extra_why="Detailed robotics and Bayesian ML work.")
    assert len(base_cards) > TELEGRAM_MAX_MESSAGE_CHARS
    raw_digest = f"  {base_cards.replace('\n\n', '\r\n\n\n', 2)}   \t\n"

    ledger_path = tmp_path / "jobs.json"
    _write_sample_ledger(ledger_path, [f"https://example.com/jobs/{i}" for i in range(1, 23)])

    store = DeliveryStore(tmp_path / "deliveries.json")
    record = store.create_record(raw_digest, channel="terminal", delivery_id="del-term-verbatim")
    # Terminal records must NOT be split by Telegram limits or whitespace-normalized.
    assert len(record.chunks) == 1
    assert record.chunks[0].text == raw_digest

    buf = io.StringIO()
    channel = TerminalDeliveryChannel(
        stream=buf,
        now_fn=lambda: datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc),
    )
    assert isinstance(channel, DeliveryChannel)

    result = store.deliver_record(
        record,
        channel,
        ledger_path=ledger_path,
        now=datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc),
    )
    assert result.delivered is True
    assert result.record.status == "delivered"
    assert all(c.status == "sent" for c in result.record.chunks)
    # Exact verbatim output with zero ANSI escapes and no double newline.
    assert buf.getvalue() == raw_digest
    assert "\x1b[" not in buf.getvalue()

    # Single-chunk terminal digest WITHOUT a trailing newline MUST be written verbatim
    # without appending an extra newline.
    no_newline_digest = "  💼 JOB RADAR · 5 DEC\nLine 2 with trailing spaces   "
    no_nl_buf = io.StringIO()
    no_nl_rec = build_delivery_record(no_newline_digest, channel="terminal")
    assert len(no_nl_rec.chunks) == 1
    no_nl_res = TerminalDeliveryChannel(stream=no_nl_buf).deliver(no_nl_rec)
    assert no_nl_res.delivered is True
    assert no_nl_buf.getvalue() == no_newline_digest

    ledger_data = json.loads(ledger_path.read_text(encoding="utf-8"))
    for idx in range(1, 23):
        assert ledger_data["jobs"][f"https://example.com/jobs/{idx}"]["status"] == "reported"

    # Optional render callback receives exact digest text.
    rendered: list[str] = []
    cb_channel = TerminalDeliveryChannel(render_fn=rendered.append)
    cb_record = build_delivery_record(raw_digest, channel="terminal")
    cb_result = cb_channel.deliver(cb_record)
    assert cb_result.delivered is True
    assert rendered == [raw_digest]

    # Render callback error marks failure cleanly.
    def broken_render(text: str) -> None:
        raise RuntimeError("terminal boom")

    fail_channel = TerminalDeliveryChannel(render_fn=broken_render)
    fail_result = fail_channel.deliver(build_delivery_record("💼 Digest", channel="terminal"))
    assert fail_result.delivered is False
    assert fail_result.record.status == "failed"
    assert fail_result.error == "terminal boom"


# ---------------------------------------------------------------------------
# Schedule generator tests (cron & macOS launchd)
# ---------------------------------------------------------------------------


def test_cron_snippet_escaping_validation_and_missing_log_dir_execution(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "my config & dir"
    state_dir = tmp_path / "state 100% dir"
    missing_log_dir = tmp_path / "missing parent 50%" / "nested"
    log_file = missing_log_dir / "run%log.txt"

    # Create a tiny executable script to verify the generated cron command actually runs
    # cleanly in /bin/sh even when the log parent directory does not yet exist.
    fake_bin_dir = tmp_path / "my tools"
    fake_bin_dir.mkdir()
    fake_bin = fake_bin_dir / "job-crawler"
    fake_bin.write_text("#!/bin/sh\necho \"ran:$*\"\n", encoding="utf-8")
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

    snippet = generate_cron_snippet(
        config_dir=cfg_dir,
        state_dir=state_dir,
        binary=fake_bin,
        cron_expression="30 8 * * 1,4",
        log_file=log_file,
        extra_args=("--strict-coverage",),
    )
    lines = [line for line in snippet.splitlines() if line and not line.startswith("#")]
    assert len(lines) == 1
    cron_line = lines[0]
    assert cron_line.startswith("30 8 * * 1,4 ")
    assert "mkdir -p" in cron_line
    assert "--config-dir" in cron_line
    assert "--state-dir" in cron_line
    assert "--strict-coverage" in cron_line
    assert "100\\%" in cron_line
    assert "50\\%" in cron_line
    assert "run\\%log.txt" in cron_line
    assert ">>" in cron_line and "2>&1" in cron_line

    # Simulate cron unescaping '\%' -> '%' and executing the command with /bin/sh -c.
    assert not missing_log_dir.exists()
    shell_cmd = cron_line.split(" ", 5)[5].replace(r"\%", "%")
    completed = subprocess.run(
        ["/bin/sh", "-c", shell_cmd],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert missing_log_dir.is_dir()
    assert log_file.is_file()
    log_output = log_file.read_text(encoding="utf-8")
    assert "ran:--config-dir" in log_output
    assert "--strict-coverage" in log_output

    # Valid high-frequency cron expression accepted for cron (no launchd expansion error).
    freq_snippet = generate_cron_snippet(
        paths=AppPaths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "st"),
        binary="/usr/local/bin/job-crawler",
        cron_expression="*/1 */1 * * *",
    )
    assert "*/1 */1 * * *" in freq_snippet

    # Invalid cron expressions or newline injection rejected.
    for bad_expr in ("0 9 * *", "60 9 * * 1", "0 24 * * 1", "0 9 * * 8", "0 9 * * 1\n* * * * * rm -rf /"):
        with pytest.raises(ValueError):
            generate_cron_snippet(binary="/usr/bin/job-crawler", cron_expression=bad_expr)

    with pytest.raises(ValueError):
        generate_cron_snippet(binary="/usr/bin/job-crawler\necho pwned")
    with pytest.raises(ValueError):
        generate_cron_snippet(binary="/usr/bin/job-crawler", config_dir="   ")
    with pytest.raises(ValueError):
        generate_launchd_plist(binary="/usr/bin/job-crawler", log_file="")


def test_launchd_plist_xml_escaping_and_calendar_intervals(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfg <A&B>"
    state_dir = tmp_path / "state 'quoted'"
    log_file = state_dir / "out&err.log"
    binary = "/Users/pasha/.local/bin/job-crawler"

    plist_xml = generate_launchd_plist(
        config_dir=cfg_dir,
        state_dir=state_dir,
        binary=binary,
        cron_expression="15 9 * * 7",
        log_file=log_file,
        label="com.pashasjobagent.test&demo",
        extra_args=("--terminal",),
    )
    assert "&amp;" in plist_xml
    assert "&lt;A&amp;B&gt;" in plist_xml

    parsed = plistlib.loads(plist_xml.encode("utf-8"))
    assert parsed["Label"] == "com.pashasjobagent.test&demo"
    assert parsed["ProgramArguments"] == [
        binary,
        "--config-dir",
        str(cfg_dir.resolve()),
        "--state-dir",
        str(state_dir.resolve()),
        "run",
        "--terminal",
    ]
    assert parsed["StartCalendarInterval"] == {"Weekday": 0, "Hour": 9, "Minute": 15}
    assert parsed["StandardOutPath"] == str(log_file.resolve())
    assert parsed["StandardErrorPath"] == str(log_file.resolve())
    assert parsed["RunAtLoad"] is False

    multi_xml = generate_schedule_snippet(
        "launchd",
        paths=AppPaths(config_dir=tmp_path / "c", state_dir=tmp_path / "s"),
        binary=binary,
        cron_expression="0 9 * * 1,3,5",
    )
    multi_parsed = plistlib.loads(multi_xml.encode("utf-8"))
    assert multi_parsed["StartCalendarInterval"] == [
        {"Weekday": 1, "Hour": 9, "Minute": 0},
        {"Weekday": 3, "Hour": 9, "Minute": 0},
        {"Weekday": 5, "Hour": 9, "Minute": 0},
    ]

    with pytest.raises(ValueError):
        generate_schedule_snippet("systemd")  # type: ignore[arg-type]

    assert resolve_job_crawler_binary("/custom/job-crawler") == "/custom/job-crawler"
    assert Path(resolve_job_crawler_binary("./bin/job-crawler")).is_absolute()


def test_delivery_timestamps_preserve_non_utc_offsets(tmp_path: Path) -> None:
    from datetime import timedelta

    cet = timezone(timedelta(hours=2))
    ts = datetime(2026, 4, 21, 10, 30, tzinfo=cet)

    record = build_delivery_record("Digest", channel="terminal", selected_urls=("https://example.com/1",), created_at=ts.isoformat())
    term = TerminalDeliveryChannel(stream=io.StringIO(), now_fn=lambda: ts).deliver(record)
    assert term.record.chunks[0].sent_at == ts.isoformat()

    tg_record = build_delivery_record("Digest", channel="telegram", selected_urls=("https://example.com/1",), created_at=ts.isoformat())
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True, "result": {"message_id": 7}})))
    tg = TelegramDeliveryChannel(bot_token="123:abc", chat_id="99", client=client, now_fn=lambda: ts).deliver(tg_record)
    assert tg.record.chunks[0].sent_at == ts.isoformat()

    ledger = tmp_path / "jobs.json"
    ledger.write_text(json.dumps({"jobs": {"https://example.com/1": {"url": "https://example.com/1", "title": "Dev", "company": "Co", "status": "pending_delivery", "first_seen": ts.isoformat(), "last_seen": ts.isoformat()}}}), encoding="utf-8")
    promoted = promote_record_urls(ledger, term.record, now=ts)
    assert promoted == ("https://example.com/1",)
    assert json.loads(ledger.read_text(encoding="utf-8"))["jobs"]["https://example.com/1"]["reported_at"] == ts.isoformat()

