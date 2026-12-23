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
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import pytest
from pydantic import SecretStr

import job_crawler.delivery.store as delivery_store_mod
from _helpers import json_response, make_http_client, write_json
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

_UTC = timezone.utc


def _sample_card(index: int, *, extra_why: str = "") -> str:
    medal = ["🥇", "🥈", "🥉"][index - 1] if index <= 3 else f"{index}."
    why = f"Strong match for role {index}" + (f" {extra_why}" if extra_why else "")
    return (
        f"{medal} 🧠 ML Research Engineer #{index}\n🏢 Acme Lab {index} · 📍 Oslo 🇳🇴\n"
        f"🎓 Graduate · 🎯 {95 - index}/100 · PyTorch · Python\n"
        f"💡 {why}\n⏳ Rolling — open\n🔗 https://example.com/jobs/{index}"
    )


def _sample_digest(num_cards: int, *, extra_why: str = "") -> str:
    header = f"💼 JOB RADAR · 5 DEC\n{num_cards} fresh matches · 🧠 {num_cards}"
    cards = [_sample_card(idx, extra_why=extra_why) for idx in range(1, num_cards + 1)]
    return "\n\n".join([header, *cards, f"🌍 Checked: 🇳🇴 🇳🇱 · {max(2, num_cards)} sources"])


def _write_ledger(path: Path, urls: list[str]) -> Path:
    jobs: dict[str, Any] = {
        u: {
            "url": u,
            "alternate_urls": [f"https://alt.example.com/jobs/{i}"],
            "title": f"Role {i}",
            "company": f"Company {i}",
            "country": "NO",
            "lane": "ai_research",
            "score": 85,
            "status": "pending_delivery",
            "rejection_reason": None,
            "content_hash": f"hash-{i}",
            "first_seen": "2026-12-01T10:00:00+00:00",
            "last_seen": "2026-12-05T10:00:00+00:00",
            "reported_at": None,
        }
        for i, u in enumerate(urls, start=1)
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
    return write_json(path, {"version": 2, "jobs": jobs})


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _tg_ok(message_id: int) -> httpx.Response:
    return json_response({"ok": True, "result": {"message_id": message_id}})


def _req_text(req: httpx.Request) -> str:
    return str(json.loads(req.content.decode("utf-8"))["text"])


def _tg_client(token: str, handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    expected = f"https://api.telegram.org/bot{token}/sendMessage"

    def _checked(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST" and str(req.url) == expected, (
            f"unexpected request: {req.method} {req.url}"
        )
        return handler(req)

    return make_http_client(_checked)


def _tg_channel(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    bot_token: str = "123:tok",
    chat_id: str = "1",
    **kwargs: Any,
) -> TelegramDeliveryChannel:
    return TelegramDeliveryChannel(
        bot_token=bot_token, chat_id=chat_id, client=_tg_client(bot_token, handler), **kwargs
    )


def _recording_ok(sent: list[str], base_id: int) -> Callable[[httpx.Request], httpx.Response]:
    def _handle(req: httpx.Request) -> httpx.Response:
        sent.append(_req_text(req))
        return _tg_ok(base_id + len(sent))

    return _handle


def _partial_handler(
    sent: list[str],
    base_id: int,
    status: int,
    on_fail: Callable[[], None] | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    def _handle(req: httpx.Request) -> httpx.Response:
        sent.append(_req_text(req))
        if len(sent) == 2:
            if on_fail is not None:
                on_fail()
            return httpx.Response(status, json={"ok": False, "description": "fail"})
        return _tg_ok(base_id + len(sent) - 1)

    return _handle


def _forbid_send(req: httpx.Request) -> httpx.Response:
    pytest.fail(f"must not send request: {req.method} {req.url}")


# --- Splitter tests ---


def test_splitter_single_chunk_and_no_matches_and_empty() -> None:
    single = _sample_digest(2)
    chunks = split_digest(single)
    assert len(chunks) == 1 and (chunks[0].index, chunks[0].text) == (0, single)
    assert chunks[0].job_urls == ("https://example.com/jobs/1", "https://example.com/jobs/2")
    no_matches = "💼 No new job matches this week.\n🌍 Checked: 🇳🇴 · 2 sources"
    nm_chunks = split_digest(no_matches)
    assert len(nm_chunks) == 1 and (nm_chunks[0].text, nm_chunks[0].job_urls) == (no_matches, ())
    assert split_digest("") == () and split_digest("   \n\t  ") == ()
    empty_record = build_delivery_record("   ", channel="telegram")
    assert (empty_record.chunks, empty_record.status, empty_record.selected_urls) == (
        (),
        "delivered",
        (),
    )


def test_blank_digest_with_selected_urls_rejected_and_zero_chunk_never_promotes(
    tmp_path: Path,
) -> None:
    for text, channel_name in (("   \n  ", "telegram"), ("", "terminal")):
        with pytest.raises(ValueError, match="zero-chunk"):
            build_delivery_record(
                text, channel=channel_name, selected_urls=["https://example.com/jobs/1"]
            )
    ledger_path = _write_ledger(tmp_path / "jobs.json", ["https://example.com/jobs/1"])
    zero_record = DeliveryRecord(
        delivery_id="del-zero",
        created_at="2026-12-05T10:00:00+00:00",
        channel="telegram",
        digest_hash="empty",
        selected_urls=("https://example.com/jobs/1",),
        chunks=(),
        status="delivered",
    )
    assert is_record_fully_delivered(zero_record) is False
    assert promote_record_urls(ledger_path, zero_record) == ()
    with pytest.raises(DeliveryStoreError, match="zero-chunk"):
        DeliveryStore(tmp_path / "deliveries.json").deliver_record(
            zero_record,
            _tg_channel(_forbid_send, chat_id="42"),
            ledger_path=ledger_path,
        )
    job = _read_json(ledger_path)["jobs"]["https://example.com/jobs/1"]
    assert job["status"] == "pending_delivery" and job["reported_at"] is None


def test_splitter_preserves_whole_cards_header_footer_and_urls() -> None:
    long_why = "Applies PyTorch, probabilistic modeling, and distributed training systems."
    digest = _sample_digest(20, extra_why=long_why)
    assert len(digest) > TELEGRAM_MAX_MESSAGE_CHARS
    chunks = split_digest(digest, max_chars=DEFAULT_MAX_CHUNK_CHARS)
    assert len(chunks) >= 2 and [c.index for c in chunks] == list(range(len(chunks)))
    assert all(0 < len(c.text) <= DEFAULT_MAX_CHUNK_CHARS for c in chunks)
    assert chunks[0].text.startswith("💼 JOB RADAR · 5 DEC")
    assert chunks[-1].text.endswith("🌍 Checked: 🇳🇴 🇳🇱 · 20 sources")
    assert all("💼 JOB RADAR" not in c.text for c in chunks[1:])
    assert all("🌍 Checked:" not in c.text for c in chunks[:-1])
    assert "\n\n".join(c.text for c in chunks) == digest
    for idx in range(1, 21):
        card = _sample_card(idx, extra_why=long_why)
        containing = [c for c in chunks if card in c.text]
        assert len(containing) == 1 and f"https://example.com/jobs/{idx}" in containing[0].job_urls
    all_urls = tuple(url for c in chunks for url in c.job_urls)
    assert all_urls == tuple(f"https://example.com/jobs/{idx}" for idx in range(1, 21))
    assert all_urls == extract_job_urls(digest)


def test_splitter_4050_char_card_stays_whole_and_over_4096_card_compacts_preserving_url() -> None:
    prefix = "🥇 🧠 Large Research Role\n🏢 DeepLab · 📍 Zurich 🇨🇭\n💡 "
    header, normal_card, footer = (
        "💼 JOB RADAR · 5 DEC\n2 fresh matches · 🧠 2",
        _sample_card(2),
        "🌍 Checked: 🇨🇭 🇳🇴 · 2 sources",
    )
    # 1. 4,050-char card exceeds 4,000 target but fits 4,096 hard limit -> stays intact in its own chunk.
    s4050 = "\n🔗 https://example.com/jobs/card-4050"
    card_4050 = f"{prefix}{'a' * (4050 - len(prefix) - len(s4050))}{s4050}"
    assert len(card_4050) == 4050
    chunks_4050 = split_digest("\n\n".join([header, card_4050, normal_card, footer]))
    assert all(0 < len(c.text) <= TELEGRAM_MAX_MESSAGE_CHARS for c in chunks_4050)
    assert chunks_4050[0].text.startswith("💼 JOB RADAR · 5 DEC") and chunks_4050[-1].text.endswith(
        footer
    )
    m4050 = [c for c in chunks_4050 if c.text == card_4050]
    assert len(m4050) == 1 and m4050[0].job_urls == ("https://example.com/jobs/card-4050",)
    assert sum(1 for c in chunks_4050 if normal_card in c.text) == 1
    # 2. 4,250-char card exceeds 4,096 hard limit -> compacted in single chunk preserving title & URL.
    s4250 = "\n🔗 https://example.com/jobs/card-4250"
    card_4250 = f"{prefix}{('research ' * 600)[: 4250 - len(prefix) - len(s4250)]}{s4250}"
    assert len(card_4250) == 4250
    chunks_4250 = split_digest("\n\n".join([header, card_4250, normal_card, footer]))
    assert all(0 < len(c.text) <= TELEGRAM_MAX_MESSAGE_CHARS for c in chunks_4250)
    c4250 = [c for c in chunks_4250 if "https://example.com/jobs/card-4250" in c.job_urls]
    assert len(c4250) == 1 and c4250[0].text.startswith("🥇 🧠 Large Research Role")
    assert c4250[0].text.endswith("🔗 https://example.com/jobs/card-4250") and "…" in c4250[0].text
    # 3. Protected URL line exceeding hard_max_chars raises ValueError; plain unspaced text hard-splits.
    with pytest.raises(ValueError, match="exceed hard limit"):
        split_digest("🥇 Role\n🔗 https://example.com/jobs/" + ("x" * 100), max_chars=50)
    unspaced = "X" * 105
    hard_chunks = split_digest(unspaced, max_chars=40)
    assert [len(c.text) for c in hard_chunks] == [40, 40, 25] and "".join(
        c.text for c in hard_chunks
    ) == unspaced


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_chars": 0},
        {"max_chars": -10},
        {"max_chars": TELEGRAM_MAX_MESSAGE_CHARS + 1},
        {"max_chars": True},
        {"max_chars": 200, "hard_max_chars": 150},
        {"max_chars": 200, "hard_max_chars": TELEGRAM_MAX_MESSAGE_CHARS + 1},
    ],
)
def test_splitter_validates_max_chars(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        split_digest("hello", **kwargs)


def test_compute_digest_hash_normalizes_crlf() -> None:
    assert compute_digest_hash("a\r\nb\n") == compute_digest_hash("a\nb")
    assert compute_digest_hash("a\r\nb\n", preserve_exact=True) != compute_digest_hash(
        "a\nb", preserve_exact=True
    )


# --- Telegram channel tests ---


def test_telegram_sends_plain_unicode_without_parse_mode_and_lazy_unwraps_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_token = "987654321:AAFakeSecretToken_XYZ"
    secrets = SecretsConfig(
        telegram_bot_token=SecretStr(raw_token), telegram_chat_id="-100123456789"
    )
    unwrap_calls, original_getter = 0, SecretsConfig.get_telegram_bot_token

    def spy_getter(self: SecretsConfig) -> str | None:
        nonlocal unwrap_calls
        unwrap_calls += 1
        return original_getter(self)

    monkeypatch.setattr(SecretsConfig, "get_telegram_bot_token", spy_getter)
    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((str(req.url), json.loads(req.content.decode("utf-8"))))
        return _tg_ok(100 + len(seen))

    channel = TelegramDeliveryChannel.from_secrets(
        secrets,
        client=_tg_client(raw_token, handler),
        now_fn=lambda: datetime(2026, 12, 5, 12, 0, tzinfo=_UTC),
    )
    assert isinstance(channel, DeliveryChannel) and unwrap_calls == 0
    assert raw_token not in repr(channel) and raw_token not in str(channel)
    digest = "💼 JOB RADAR · 5 DEC\nRole with _underscores_ [brackets] & *stars*\n🔗 https://example.com/jobs/1"
    result = channel.deliver(
        build_delivery_record(digest, channel="telegram", delivery_id="del-tg-1")
    )
    assert unwrap_calls >= 1 and result.delivered is True
    assert (result.sent_chunks, result.failed_chunks, result.total_chunks) == (1, 0, 1)
    c0 = result.record.chunks[0]
    assert (result.record.status, c0.status, c0.telegram_message_id, c0.sent_at, c0.attempts) == (
        "delivered",
        "sent",
        101,
        "2026-12-05T12:00:00+00:00",
        1,
    )
    assert len(seen) == 1 and seen[0][0] == f"https://api.telegram.org/bot{raw_token}/sendMessage"
    req_body = seen[0][1]
    assert req_body["chat_id"] == "-100123456789" and req_body["text"] == digest
    assert req_body["disable_web_page_preview"] is True and "parse_mode" not in req_body


def test_telegram_redacts_bot_token_in_httpx_info_logs_for_success_and_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tok = "888888:LOG_LEAK_GUARD_TOKEN_ABC"
    enc, low = quote(tok, safe=""), tok.replace(":", "%3a")
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.INFO, logger="httpx")

    def send(title: str, resp: httpx.Response, *, max_retries: int = 2) -> DeliveryResult:
        ch = _tg_channel(lambda _req: resp, bot_token=tok, chat_id="12345", max_retries=max_retries)
        return ch.deliver(build_delivery_record(title, channel="telegram"))

    assert send("💼 Log check ok", _tg_ok(77)).delivered is True
    assert (
        send(
            "💼 Log check fail",
            httpx.Response(
                502,
                extensions={"reason_phrase": f"Proxy error for {tok}".encode("ascii")},
                json={"ok": False, "description": "Bad Gateway"},
            ),
            max_retries=0,
        ).delivered
        is False
    )
    assert (
        send(
            "💼 Log check ok reason",
            httpx.Response(
                200,
                extensions={"reason_phrase": f"OK {enc} {low}".encode("ascii")},
                json={"ok": True, "result": {"message_id": 78}},
            ),
        ).delivered
        is True
    )
    lower_res = send(
        "💼 Lowercase escape err",
        httpx.Response(
            400,
            extensions={"reason_phrase": f"Bad {low}".encode("ascii")},
            json={
                "ok": False,
                "error_code": 400,
                "description": f"Upstream rejected credential {low}",
            },
        ),
        max_retries=0,
    )
    assert lower_res.delivered is False
    assert lower_res.error is not None and low not in lower_res.error
    last_err = lower_res.record.chunks[0].last_error
    assert last_err is not None and low not in last_err and "[REDACTED]" in last_err
    assert "HTTP Request: POST" in caplog.text and "/bot[REDACTED]/sendMessage" in caplog.text
    assert "Proxy error for [REDACTED]" in caplog.text
    assert all(leaked not in caplog.text for leaked in (tok, enc, low))


def test_telegram_retries_429_with_bounded_retry_after_and_5xx_and_network_errors() -> None:
    sleeps: list[float] = []
    responses: list[Any] = [
        httpx.Response(
            429,
            json={
                "ok": False,
                "error_code": 429,
                "description": "Too Many Requests: retry after 999",
                "parameters": {"retry_after": 999},
            },
        ),
        httpx.Response(429, headers={"Retry-After": "4"}, text="rate limited"),
        httpx.Response(503, json={"ok": False, "description": "Service Unavailable"}),
        "timeout",
        _tg_ok(555),
    ]
    attempts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        nxt = responses.pop(0)
        if nxt == "timeout":
            raise httpx.ReadTimeout("timed out", request=req)
        return nxt

    ch = _tg_channel(
        handler,
        bot_token="111:secret-retry-token",
        chat_id="42",
        max_retries=4,
        base_backoff_seconds=1.5,
        max_backoff_seconds=5.0,
        max_retry_after_seconds=15.0,
        sleep_fn=sleeps.append,
    )
    res = ch.deliver(build_delivery_record("💼 Test digest", channel="telegram"))
    assert res.delivered is True and res.record.chunks[0].telegram_message_id == 555
    assert (attempts, sleeps) == (5, [15.0, 4.0, 5.0, 5.0])


def test_telegram_does_not_retry_4xx_and_never_leaks_token_in_errors_or_store(
    tmp_path: Path,
) -> None:
    tok = "555555:SUPER_SECRET_BOT_TOKEN_999"
    enc = quote(tok, safe="")
    sleeps, net_calls = [], 0

    def failing_net(req: httpx.Request) -> httpx.Response:
        nonlocal net_calls
        net_calls += 1
        raise httpx.ConnectError(
            f"failed connecting to https://api.telegram.org/bot{tok}/sendMessage and /bot{enc}/sendMessage",
            request=req,
        )

    store = DeliveryStore(tmp_path / "deliveries.json")
    ch = _tg_channel(
        failing_net,
        bot_token=tok,
        chat_id="77",
        max_retries=1,
        base_backoff_seconds=0.5,
        sleep_fn=sleeps.append,
    )
    res = store.deliver_record(
        store.create_record("💼 Network fail test", channel="telegram", delivery_id="del-net"), ch
    )
    assert res.delivered is False and (res.record.status, net_calls, sleeps) == ("failed", 2, [0.5])
    assert (
        res.error is not None
        and "[REDACTED]" in res.error
        and tok not in res.error
        and enc not in res.error
    )
    persisted = (tmp_path / "deliveries.json").read_text(encoding="utf-8")
    assert tok not in persisted and enc not in persisted
    # Direct send_chunk strips __cause__ so raw request URL cannot leak.
    with pytest.raises(TelegramDeliveryError) as exc_info:
        ch.send_chunk(DeliveryChunk(index=0, text="hello"))
    assert exc_info.value.__cause__ is None and tok not in str(exc_info.value)
    # Non-retryable 400 fails immediately with zero sleeps.
    sleeps_400, calls_400 = [], 0

    def bad_req(_req: httpx.Request) -> httpx.Response:
        nonlocal calls_400
        calls_400 += 1
        return httpx.Response(
            400,
            json={
                "ok": False,
                "error_code": 400,
                "description": f"Bad Request for /bot{tok}/sendMessage",
            },
        )

    res_400 = _tg_channel(
        bad_req, bot_token=tok, chat_id="77", max_retries=3, sleep_fn=sleeps_400.append
    ).deliver(build_delivery_record("💼 Bad req", channel="telegram"))
    assert res_400.delivered is False and (calls_400, sleeps_400) == (1, [])
    assert res_400.error is not None and tok not in res_400.error


def test_telegram_configuration_validation() -> None:
    for kwargs in (
        {"chat_id": "123"},
        {"bot_token": "123:bad token", "chat_id": "123"},
        {"bot_token": "123:ok", "chat_id": "  "},
        {"bot_token": "123:ok", "chat_id": "1", "api_base_url": "ftp://x"},
        {"bot_token": "123:ok", "chat_id": "1", "api_base_url": "https://"},
        {"bot_token": "123:ok", "chat_id": "1", "max_retries": -1},
    ):
        with pytest.raises(TelegramConfigurationError):
            TelegramDeliveryChannel(**kwargs)  # type: ignore[arg-type]
    assert "topsecret" not in repr(
        TelegramDeliveryChannel(
            bot_token="123:ok", chat_id="1", api_base_url="https://user:topsecret@proxy.example.com"
        )
    )


# --- DeliveryStore, concurrency, partial-send recovery, and ledger promotion tests ---


def test_delivery_store_persists_each_chunk_immediately_and_resumes_partial_send(
    tmp_path: Path,
) -> None:
    urls = [f"https://example.com/jobs/{idx}" for idx in range(1, 7)]
    ledger_path = _write_ledger(tmp_path / "jobs.json", urls)
    store = DeliveryStore(tmp_path / "deliveries.json")
    record = store.create_record(
        _sample_digest(6), channel="telegram", delivery_id="del-partial", max_chars=520
    )
    assert len(record.chunks) >= 3 and record.status == "pending"

    sent_r1: list[str] = []
    disk_snapshot: list[DeliveryRecord | None] = []
    t0, t1 = datetime(2026, 12, 5, 13, 0, tzinfo=_UTC), datetime(2026, 12, 5, 13, 5, tzinfo=_UTC)
    ch1 = _tg_channel(
        _partial_handler(
            sent_r1, 1001, 502, on_fail=lambda: disk_snapshot.append(store.get("del-partial"))
        ),
        bot_token="222:token",
        chat_id="99",
        max_retries=0,
        now_fn=lambda: t0,
    )
    first = store.deliver_record(record, ch1, ledger_path=ledger_path, now=t0)
    assert len(disk_snapshot) == 1 and disk_snapshot[0] is not None
    snap = disk_snapshot[0]
    assert (
        snap.status,
        snap.chunks[0].status,
        snap.chunks[0].telegram_message_id,
        snap.chunks[1].status,
    ) == ("partially_sent", "sent", 1001, "pending")
    assert first.delivered is False
    assert (first.record.status, first.sent_chunks, first.failed_chunks, len(sent_r1)) == (
        "partially_sent",
        1,
        1,
        2,
    )
    assert [c.status for c in first.record.chunks[:3]] == ["sent", "failed", "pending"]
    jobs_partial = _read_json(ledger_path)["jobs"]
    assert all(
        jobs_partial[u]["status"] == "pending_delivery" and jobs_partial[u]["reported_at"] is None
        for u in urls
    )

    # Recover on retry: chunk 0 must NOT be re-sent.
    sent_r2: list[str] = []
    ch2 = _tg_channel(
        _recording_ok(sent_r2, 2000),
        bot_token="222:token",
        chat_id="99",
        max_retries=0,
        now_fn=lambda: t1,
    )
    retry_results = store.retry_pending(ch2, ledger_path=ledger_path, now=t1)
    assert len(retry_results) == 1
    final = retry_results[0]
    assert (
        final.delivered is True
        and final.record.status == "delivered"
        and is_record_fully_delivered(final.record) is True
    )
    assert len(sent_r2) == len(record.chunks) - 1 and record.chunks[0].text not in sent_r2
    assert (final.record.chunks[0].telegram_message_id, final.record.chunks[0].attempts) == (
        1001,
        1,
    )
    assert (
        final.record.chunks[1].attempts,
        final.record.chunks[1].telegram_message_id,
        final.record.chunks[1].last_error,
    ) == (2, 2001, None)
    assert (
        all(c.status == "sent" for c in final.record.chunks)
        and store.list_pending(channel="telegram") == ()
    )

    jobs_after = _read_json(ledger_path)["jobs"]
    assert all(
        (jobs_after[u]["status"], jobs_after[u]["reported_at"])
        == ("reported", "2026-12-05T13:05:00+00:00")
        for u in urls
    )
    assert jobs_after["https://example.com/jobs/rejected"]["status"] == "rejected"
    assert (
        jobs_after["https://example.com/jobs/already-reported"]["reported_at"]
        == "2026-11-01T00:00:00+00:00"
    )
    assert jobs_after["https://example.com/jobs/eligible"]["status"] == "eligible_unreported"
    # Re-delivering a fully delivered record performs zero HTTP calls.
    assert (
        store.deliver_record(
            final.record, _tg_channel(_forbid_send, bot_token="222:token", chat_id="99")
        ).delivered
        is True
    )


def test_delivery_store_retrying_with_original_stale_snapshot_never_resends_and_rejects_conflicts(
    tmp_path: Path,
) -> None:
    digest = _sample_digest(6)
    store = DeliveryStore(tmp_path / "deliveries.json")
    original = store.create_record(
        digest, channel="telegram", delivery_id="del-stale-snap", max_chars=520
    )
    assert len(original.chunks) >= 3 and all(c.status == "pending" for c in original.chunks)
    calls_r1: list[str] = []
    res_r1 = store.deliver_record(
        original,
        _tg_channel(_partial_handler(calls_r1, 3001, 500), bot_token="333:tok", max_retries=0),
    )
    assert res_r1.delivered is False and res_r1.record.chunks[0].status == "sent"
    # Passing ORIGINAL stale snapshot loads saved progress under lock and never re-sends chunk 0.
    calls_r2: list[str] = []
    ch_r2 = _tg_channel(_recording_ok(calls_r2, 4000), bot_token="333:tok", max_retries=0)
    res_r2 = store.deliver_record(original, ch_r2)
    assert (
        res_r2.delivered is True
        and original.chunks[0].text not in calls_r2
        and len(calls_r2) == len(original.chunks) - 1
    )
    assert (res_r2.record.chunks[0].telegram_message_id, res_r2.record.chunks[0].attempts) == (
        3001,
        1,
    )
    with pytest.raises(DeliveryStoreError, match="conflicting"):
        store.deliver_record(
            build_delivery_record(
                "💼 Different digest content", channel="telegram", delivery_id="del-stale-snap"
            ),
            ch_r2,
        )
    with pytest.raises(DeliveryStoreError, match="conflicting channel"):
        store.deliver_record(
            build_delivery_record(digest, channel="terminal", delivery_id="del-stale-snap"),
            TerminalDeliveryChannel(stream=io.StringIO()),
        )


def test_create_record_upsert_and_store_backed_channel_deliver_preserve_sent_progress(
    tmp_path: Path,
) -> None:
    digest = _sample_digest(6)
    store = DeliveryStore(tmp_path / "deliveries.json")
    initial = store.create_record(
        digest, channel="telegram", delivery_id="del-recreate", max_chars=520
    )
    assert len(initial.chunks) >= 3
    r1_calls: list[str] = []
    res1 = _tg_channel(
        _partial_handler(r1_calls, 6001, 500), bot_token="666:tok", max_retries=0, store=store
    ).deliver(initial)
    assert res1.delivered is False and res1.record.chunks[0].status == "sent"
    # Repeated create_record & stale upsert preserve saved progress; conflicting digest raises.
    recreated = store.create_record(
        digest, channel="telegram", delivery_id="del-recreate", max_chars=520
    )
    assert (
        recreated.status,
        recreated.chunks[0].status,
        recreated.chunks[0].telegram_message_id,
    ) == ("partially_sent", "sent", 6001)
    with pytest.raises(DeliveryStoreError, match="conflicting"):
        store.create_record("💼 Different digest", channel="telegram", delivery_id="del-recreate")
    merged = store.upsert(initial)
    assert (merged.chunks[0].status, merged.chunks[0].telegram_message_id) == ("sent", 6001)
    # Store-backed deliver with on_record_update routes through store and invokes callback post-persist.
    r2_calls: list[str] = []
    tg_snaps: list[tuple[str, str | None]] = []

    def tg_cb(updated: DeliveryRecord) -> None:
        persisted = store.get(updated.delivery_id)
        tg_snaps.append((updated.status, persisted.status if persisted else None))

    res2 = _tg_channel(
        _recording_ok(r2_calls, 7000), bot_token="666:tok", max_retries=0, store=store
    ).deliver(initial, on_record_update=tg_cb)
    assert (
        res2.delivered is True
        and initial.chunks[0].text not in r2_calls
        and len(r2_calls) == len(initial.chunks) - 1
    )
    assert (
        res2.record.chunks[0].telegram_message_id == 6001
        and len(tg_snaps) == len(initial.chunks) - 1
    )
    assert all(cb_s == disk_s for cb_s, disk_s in tg_snaps) and tg_snaps[-1] == (
        "delivered",
        "delivered",
    )
    # Same guarantee for store-backed TerminalDeliveryChannel.
    term_initial = store.create_record(
        "💼 Terminal once", channel="terminal", delivery_id="del-term-once"
    )
    buf1, buf2, term_events = io.StringIO(), io.StringIO(), []
    assert (
        TerminalDeliveryChannel(stream=buf1, store=store)
        .deliver(term_initial, on_record_update=lambda r: term_events.append(r.status))
        .delivered
        is True
    )
    assert buf1.getvalue() == "💼 Terminal once" and term_events == ["delivered"]
    assert (
        TerminalDeliveryChannel(stream=buf2, store=store)
        .deliver(term_initial, on_record_update=lambda r: term_events.append(r.status))
        .delivered
        is True
    )
    assert buf2.getvalue() == "" and term_events == ["delivered"]


def test_missing_ledger_retains_pending_promotion_and_dir_fsync_failure_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_dir, ledger_dir = tmp_path / "store_dir", tmp_path / "ledger_dir"
    store_dir.mkdir()
    ledger_dir.mkdir()
    urls, ledger_path = (
        ["https://example.com/jobs/1", "https://example.com/jobs/2"],
        ledger_dir / "jobs.json",
    )
    assert not ledger_path.exists()
    store = DeliveryStore(store_dir / "deliveries.json")
    record = store.create_record(
        _sample_digest(2), channel="telegram", delivery_id="del-missing-ledger"
    )
    sent: list[str] = []
    ch = _tg_channel(_recording_ok(sent, 800), bot_token="777:tok", chat_id="10", max_retries=0)
    assert (
        store.deliver_record(record, ch, ledger_path=ledger_path).delivered is True
        and len(sent) == 1
    )
    assert [r.delivery_id for r in store.list_pending(channel="telegram")] == ["del-missing-ledger"]
    # Restore ledger and fail ONLY ledger_dir's directory fsync after os.replace.
    _write_ledger(ledger_path, urls)
    real_fsync_dir, sync_calls, fail_sync = delivery_store_mod._fsync_directory, 0, True

    def selective_fsync_dir(directory: Path) -> None:
        nonlocal sync_calls
        if directory.resolve() == ledger_dir.resolve():
            sync_calls += 1
            if fail_sync:
                raise OSError("simulated ledger dir fsync failure")
        real_fsync_dir(directory)

    monkeypatch.setattr(delivery_store_mod, "_fsync_directory", selective_fsync_dir)
    forbid_ch = _tg_channel(_forbid_send, bot_token="777:tok", chat_id="10")
    for expected_calls in (1, 2):
        with pytest.raises(OSError, match="simulated ledger dir fsync failure"):
            store.retry_pending(forbid_ch, ledger_path=ledger_path)
        assert (
            sync_calls == expected_calls
            and _read_json(ledger_path)["jobs"][urls[0]]["status"] == "reported"
        )
        assert [r.delivery_id for r in store.list_pending(channel="telegram")] == [
            "del-missing-ledger"
        ]
    fail_sync = False
    recovered = store.retry_pending(
        forbid_ch, ledger_path=ledger_path, now="2026-12-05T17:00:00+00:00"
    )
    assert sync_calls == 3 and len(recovered) == 1 and recovered[0].delivered is True
    assert store.list_pending(channel="telegram") == ()
    assert all(_read_json(ledger_path)["jobs"][u]["status"] == "reported" for u in urls)


def test_delivery_store_recovers_failed_ledger_promotion_on_bulk_retry_with_zero_telegram_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    urls = ["https://example.com/jobs/1", "https://example.com/jobs/2"]
    ledger_path = _write_ledger(tmp_path / "jobs.json", urls)
    store = DeliveryStore(tmp_path / "deliveries.json")
    record = store.create_record(
        _sample_digest(2), channel="telegram", delivery_id="del-promo-crash"
    )
    sent: list[str] = []
    channel = _tg_channel(
        _recording_ok(sent, 700), bot_token="444:tok", chat_id="88", max_retries=0
    )
    real_promote = delivery_store_mod.promote_record_urls
    monkeypatch.setattr(
        delivery_store_mod,
        "promote_record_urls",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            OSError("simulated disk error during ledger promotion")
        ),
    )
    with pytest.raises(OSError, match="simulated disk error"):
        store.deliver_record(record, channel, ledger_path=ledger_path)
    assert len(sent) == len(record.chunks)
    saved = store.get("del-promo-crash")
    assert saved is not None and saved.status == "delivered"
    assert [r.delivery_id for r in store.list_pending(channel="telegram")] == ["del-promo-crash"]
    assert all(_read_json(ledger_path)["jobs"][u]["status"] == "pending_delivery" for u in urls)
    monkeypatch.setattr(delivery_store_mod, "promote_record_urls", real_promote)
    retry_ch = _tg_channel(_forbid_send, bot_token="444:tok", chat_id="88")
    recovered = store.retry_pending(
        retry_ch, ledger_path=ledger_path, now=datetime(2026, 12, 5, 16, 0, tzinfo=_UTC)
    )
    assert len(recovered) == 1 and recovered[0].delivered is True
    jobs_after = _read_json(ledger_path)["jobs"]
    assert all(
        (jobs_after[u]["status"], jobs_after[u]["reported_at"])
        == ("reported", "2026-12-05T16:00:00+00:00")
        for u in urls
    )
    assert (
        store.list_pending(channel="telegram") == ()
        and store.retry_pending(retry_ch, ledger_path=ledger_path) == ()
    )


def test_delivery_store_serializes_interleaved_concurrent_upserts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_path = tmp_path / "deliveries.json"
    store_a, store_b = DeliveryStore(store_path), DeliveryStore(store_path)
    rec_a = build_delivery_record("💼 Run A", channel="terminal", delivery_id="del-run-a")
    rec_b = build_delivery_record("💼 Run B", channel="terminal", delivery_id="del-run-b")
    first_entered, release_first, real_write = (
        threading.Event(),
        threading.Event(),
        delivery_store_mod._atomic_write_json,
    )

    def slowed_write(path: Path, data: Any) -> Path:
        if [item["delivery_id"] for item in data.get("deliveries", [])] == [
            "del-run-a"
        ] and not first_entered.is_set():
            first_entered.set()
            release_first.wait(timeout=2.0)
        return real_write(path, data)

    monkeypatch.setattr(delivery_store_mod, "_atomic_write_json", slowed_write)
    errors: list[BaseException] = []

    def run_safe(fn: Callable[[], None]) -> None:
        try:
            fn()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def writer_b() -> None:
        assert first_entered.wait(timeout=2.0)
        timer = threading.Timer(0.05, release_first.set)
        timer.start()
        try:
            store_b.upsert(rec_b)
        finally:
            timer.join(timeout=2.0)

    threads = [
        threading.Thread(target=run_safe, args=(fn,))
        for fn in (lambda: store_a.upsert(rec_a), writer_b)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert not errors and {rec.delivery_id for rec in store_a.load_all()} == {
        "del-run-a",
        "del-run-b",
    }


def test_cross_process_flock_contention_on_store_ledger_and_same_delivery_id(
    tmp_path: Path,
) -> None:
    store_path, ledger_path = tmp_path / "deliveries.json", tmp_path / "jobs.json"
    url_a, url_b = "https://example.com/jobs/proc-a", "https://example.com/jobs/proc-b"
    _write_ledger(ledger_path, [url_a, url_b])
    lock_probe = (
        "import fcntl, os, sys, threading, time\nfrom pathlib import Path\n"
        "def wait_for(p, t=10.0):\n"
        "    end = time.monotonic() + t\n"
        "    while not p.exists():\n"
        "        if time.monotonic() > end: raise TimeoutError(str(p))\n"
        "        time.sleep(0.01)\n"
        "def assert_locked_then_release(lf, rf):\n"
        "    fd = os.open(lf, os.O_RDWR)\n"
        "    try:\n"
        "        try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "        except BlockingIOError: pass\n"
        "        else: fcntl.flock(fd, fcntl.LOCK_UN); raise AssertionError(f'expected {lf} to be locked')\n"
        "    finally: os.close(fd)\n"
        "    threading.Timer(0.05, lambda: rf.write_text('go')).start()\n"
    )

    def run_pair(script: str, args_a: list[str], args_b: list[str]) -> None:
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", script, *a],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for a in (args_a, args_b)
        ]
        for i, p in enumerate(procs):
            out, err = p.communicate(timeout=15)
            assert p.returncode == 0, f"proc {i} failed: {out} {err}"

    # 1 & 2. Concurrent cross-process DeliveryStore.upsert and promote_delivered_urls
    write_worker = (
        lock_probe
        + "import job_crawler.delivery.store as s\nfrom job_crawler.delivery import DeliveryStore, build_delivery_record, promote_delivered_urls\n"
        "mode, role, target, val, rp, relp, lp = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5]), Path(sys.argv[6]), Path(sys.argv[7])\n"
        "if role == 'holder':\n"
        "    real = s._atomic_write_json\n"
        "    def held(p, d): rp.write_text('ready'); wait_for(relp); return real(p, d)\n"
        "    s._atomic_write_json = held\n"
        "else: wait_for(rp); assert_locked_then_release(lp, relp)\n"
        "if mode == 'upsert': DeliveryStore(target).upsert(build_delivery_record('💼 ' + val, channel='terminal', delivery_id=val))\n"
        "else: promote_delivered_urls(target, [val], now='2026-12-05T18:00:00+00:00')\n"
    )
    for mode, target, v1, v2 in (
        ("upsert", store_path, "del-proc-a", "del-proc-b"),
        ("promote", ledger_path, url_a, url_b),
    ):
        lock_p, ready_p, rel_p = (
            target.parent / f".{target.name}.lock",
            tmp_path / f"{mode}_ready",
            tmp_path / f"{mode}_rel",
        )
        run_pair(
            write_worker,
            [mode, "holder", str(target), v1, str(ready_p), str(rel_p), str(lock_p)],
            [mode, "contender", str(target), v2, str(ready_p), str(rel_p), str(lock_p)],
        )
    assert {r.delivery_id for r in DeliveryStore(store_path).load_all()} == {
        "del-proc-a",
        "del-proc-b",
    }
    jobs = _read_json(ledger_path)["jobs"]
    assert jobs[url_a]["status"] == "reported" and jobs[url_b]["status"] == "reported"
    # 3. Concurrent cross-process deliver_record on the SAME delivery_id -> each chunk sent exact once.
    shared_store = DeliveryStore(tmp_path / "shared_deliveries.json")
    shared_rec = shared_store.create_record(
        _sample_digest(4), channel="telegram", delivery_id="del-same-id-race", max_chars=520
    )
    assert len(shared_rec.chunks) >= 2
    d_lock, send_log, d_ready, d_rel = (
        shared_store._delivery_lock_path("del-same-id-race"),
        tmp_path / "sent_chunks.log",
        tmp_path / "d_ready",
        tmp_path / "d_rel",
    )
    deliver_worker = (
        lock_probe
        + "import json, httpx\nfrom job_crawler.delivery import DeliveryStore, TelegramDeliveryChannel\n"
        "role, sp, did, log_p, rp, relp, lp = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]), Path(sys.argv[7])\n"
        "st = DeliveryStore(sp); rec = st.get(did); counter = [0]\n"
        "def handler(req):\n"
        "    if req.method != 'POST' or str(req.url) != 'https://api.telegram.org/bot999:tok/sendMessage': return httpx.Response(404)\n"
        "    body = json.loads(req.content.decode('utf-8'))\n"
        "    if role == 'holder' and counter[0] == 0: rp.write_text('sending'); wait_for(relp)\n"
        "    counter[0] += 1\n"
        "    with log_p.open('a', encoding='utf-8') as f: f.write(f\"{len(body['text'])}:{body['text'].splitlines()[0]}\\n\")\n"
        "    return httpx.Response(200, json={'ok': True, 'result': {'message_id': 900 + counter[0]}})\n"
        "ch = TelegramDeliveryChannel(bot_token='999:tok', chat_id='1', client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)\n"
        "if role == 'contender': wait_for(rp); assert_locked_then_release(lp, relp)\n"
        "assert st.deliver_record(rec, ch).delivered is True\n"
    )
    common = [
        str(shared_store.path),
        "del-same-id-race",
        str(send_log),
        str(d_ready),
        str(d_rel),
        str(d_lock),
    ]
    run_pair(deliver_worker, ["holder", *common], ["contender", *common])
    logged = [line for line in send_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(logged) == len(shared_rec.chunks) and len(set(logged)) == len(shared_rec.chunks)


def test_atomic_write_unique_temp_files_and_symlink_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_parent, holder = tmp_path / "real_state", tmp_path / "holder"
    real_child = real_parent / "nested"
    real_child.mkdir(parents=True)
    holder.mkdir()
    link = holder / "link_nested"
    link.symlink_to(real_child)
    store, observed_srcs, real_replace = (
        DeliveryStore(link / ".." / "deliveries.json"),
        [],
        os.replace,
    )

    def spy_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        observed_srcs.append(Path(src))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    store.create_record("💼 First", channel="terminal", delivery_id="del-a")
    store.create_record("💼 Second", channel="terminal", delivery_id="del-b")
    assert len(observed_srcs) == 2 and observed_srcs[0] != observed_srcs[1]
    assert all(src.parent == real_parent.resolve() for src in observed_srcs)
    assert (real_parent / "deliveries.json").is_file() and not (holder / "deliveries.json").exists()
    assert list(real_parent.glob("*.tmp")) == []


def test_promote_delivered_urls_matches_alternate_urls_and_guards_incomplete_record(
    tmp_path: Path,
) -> None:
    ledger_path = _write_ledger(tmp_path / "jobs.json", ["https://example.com/jobs/1"])
    partial = DeliveryRecord(
        delivery_id="del-inc",
        created_at="2026-12-05T10:00:00+00:00",
        channel="telegram",
        digest_hash="abc",
        selected_urls=("https://example.com/jobs/1",),
        status="partially_sent",
        chunks=(
            DeliveryChunk(index=0, text="c0", status="sent"),
            DeliveryChunk(index=1, text="c1", status="failed"),
        ),
    )
    assert promote_record_urls(ledger_path, partial) == ()
    assert (
        _read_json(ledger_path)["jobs"]["https://example.com/jobs/1"]["status"]
        == "pending_delivery"
    )
    assert promote_delivered_urls(
        ledger_path, ["https://alt.example.com/jobs/1"], now="2026-12-05T15:30:00+00:00"
    ) == ("https://example.com/jobs/1",)
    job = _read_json(ledger_path)["jobs"]["https://example.com/jobs/1"]
    assert (job["status"], job["reported_at"]) == ("reported", "2026-12-05T15:30:00+00:00")


def test_delivery_store_errors_and_custom_channel_without_callback(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    for path in (
        corrupt,
        write_json(tmp_path / "bad_version.json", {"version": 99, "deliveries": []}),
    ):
        with pytest.raises(DeliveryStoreError):
            DeliveryStore(path).load_all()

    class PlainChannel:
        channel_name = "terminal"

        def deliver(self, record: DeliveryRecord) -> DeliveryResult:
            sent = tuple(
                c.model_copy(update={"status": "sent", "attempts": 1}) for c in record.chunks
            )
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
    assert store.deliver_record(rec, PlainChannel()).delivered is True
    saved = store.get("del-plain")
    assert saved is not None and saved.status == "delivered"


# --- Terminal channel tests ---


def test_terminal_channel_preserves_long_digest_and_nonstandard_whitespace_verbatim(
    tmp_path: Path,
) -> None:
    base_cards = _sample_digest(22, extra_why="Detailed robotics and Bayesian ML work.")
    assert len(base_cards) > TELEGRAM_MAX_MESSAGE_CHARS
    raw_digest = f"  {base_cards.replace('\n\n', '\r\n\n\n', 2)}   \t\n"
    ledger_path = _write_ledger(
        tmp_path / "jobs.json", [f"https://example.com/jobs/{i}" for i in range(1, 23)]
    )
    store = DeliveryStore(tmp_path / "deliveries.json")
    record = store.create_record(raw_digest, channel="terminal", delivery_id="del-term-verbatim")
    assert len(record.chunks) == 1 and record.chunks[0].text == raw_digest
    buf, t = io.StringIO(), datetime(2026, 12, 5, 14, 0, tzinfo=_UTC)
    channel = TerminalDeliveryChannel(stream=buf, now_fn=lambda: t)
    assert isinstance(channel, DeliveryChannel)
    result = store.deliver_record(record, channel, ledger_path=ledger_path, now=t)
    assert (
        result.delivered is True
        and result.record.status == "delivered"
        and all(c.status == "sent" for c in result.record.chunks)
    )
    assert buf.getvalue() == raw_digest and "\x1b[" not in buf.getvalue()
    no_nl = "  💼 JOB RADAR · 5 DEC\nLine 2 with trailing spaces   "
    no_nl_buf, no_nl_rec = io.StringIO(), build_delivery_record(no_nl, channel="terminal")
    assert (
        len(no_nl_rec.chunks) == 1
        and TerminalDeliveryChannel(stream=no_nl_buf).deliver(no_nl_rec).delivered is True
    )
    assert no_nl_buf.getvalue() == no_nl
    jobs = _read_json(ledger_path)["jobs"]
    assert all(jobs[f"https://example.com/jobs/{i}"]["status"] == "reported" for i in range(1, 23))
    rendered: list[str] = []
    assert (
        TerminalDeliveryChannel(render_fn=rendered.append)
        .deliver(build_delivery_record(raw_digest, channel="terminal"))
        .delivered
        is True
    )
    assert rendered == [raw_digest]
    fail = TerminalDeliveryChannel(
        render_fn=lambda _t: (_ for _ in ()).throw(RuntimeError("terminal boom"))
    ).deliver(build_delivery_record("💼 Digest", channel="terminal"))
    assert fail.delivered is False and (fail.record.status, fail.error) == (
        "failed",
        "terminal boom",
    )


# --- Schedule generator tests (cron & macOS launchd) ---


def test_cron_snippet_escaping_validation_and_missing_log_dir_execution(tmp_path: Path) -> None:
    cfg_dir, state_dir = tmp_path / "my config & dir", tmp_path / "state 100% dir"
    missing_log_dir = tmp_path / "missing parent 50%" / "nested"
    log_file, fake_bin_dir = missing_log_dir / "run%log.txt", tmp_path / "my tools"
    fake_bin_dir.mkdir()
    fake_bin = fake_bin_dir / "job-crawler"
    fake_bin.write_text('#!/bin/sh\necho "ran:$*"\n', encoding="utf-8")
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
    assert len(lines) == 1 and lines[0].startswith("30 8 * * 1,4 ")
    assert all(
        tok in lines[0]
        for tok in (
            "mkdir -p",
            "--config-dir",
            "--state-dir",
            "--strict-coverage",
            "100\\%",
            "50\\%",
            "run\\%log.txt",
            ">>",
            "2>&1",
        )
    )
    assert not missing_log_dir.exists()
    completed = subprocess.run(
        ["/bin/sh", "-c", lines[0].split(" ", 5)[5].replace(r"\%", "%")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0 and missing_log_dir.is_dir() and log_file.is_file()
    log_output = log_file.read_text(encoding="utf-8")
    assert "ran:--config-dir" in log_output and "--strict-coverage" in log_output
    assert "*/1 */1 * * *" in generate_cron_snippet(
        paths=AppPaths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "st"),
        binary="/usr/local/bin/job-crawler",
        cron_expression="*/1 */1 * * *",
    )
    for bad_kwargs in (
        *(
            {"cron_expression": e}
            for e in (
                "0 9 * *",
                "60 9 * * 1",
                "0 24 * * 1",
                "0 9 * * 8",
                "0 9 * * 1\n* * * * * rm -rf /",
            )
        ),
        {"binary": "/usr/bin/job-crawler\necho pwned"},
        {"config_dir": "   "},
    ):
        with pytest.raises(ValueError):
            generate_cron_snippet(**({"binary": "/usr/bin/job-crawler"} | bad_kwargs))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        generate_launchd_plist(binary="/usr/bin/job-crawler", log_file="")


def test_launchd_plist_xml_escaping_and_calendar_intervals(tmp_path: Path) -> None:
    cfg_dir, state_dir = tmp_path / "cfg <A&B>", tmp_path / "state 'quoted'"
    log_file, binary = state_dir / "out&err.log", "/Users/pasha/.local/bin/job-crawler"
    plist_xml = generate_launchd_plist(
        config_dir=cfg_dir,
        state_dir=state_dir,
        binary=binary,
        cron_expression="15 9 * * 7",
        log_file=log_file,
        label="com.pashasjobagent.test&demo",
        extra_args=("--terminal",),
    )
    assert "&amp;" in plist_xml and "&lt;A&amp;B&gt;" in plist_xml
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
    assert (parsed["StandardOutPath"], parsed["StandardErrorPath"]) == (
        str(log_file.resolve()),
        str(log_file.resolve()),
    )
    assert parsed["RunAtLoad"] is False
    multi_xml = generate_schedule_snippet(
        "launchd",
        paths=AppPaths(config_dir=tmp_path / "c", state_dir=tmp_path / "s"),
        binary=binary,
        cron_expression="0 9 * * 1,3,5",
    )
    assert plistlib.loads(multi_xml.encode("utf-8"))["StartCalendarInterval"] == [
        {"Weekday": 1, "Hour": 9, "Minute": 0},
        {"Weekday": 3, "Hour": 9, "Minute": 0},
        {"Weekday": 5, "Hour": 9, "Minute": 0},
    ]
    with pytest.raises(ValueError):
        generate_schedule_snippet("systemd")  # type: ignore[arg-type]
    assert resolve_job_crawler_binary("/custom/job-crawler") == "/custom/job-crawler"
    assert Path(resolve_job_crawler_binary("./bin/job-crawler")).is_absolute()


def test_delivery_timestamps_preserve_non_utc_offsets(tmp_path: Path) -> None:
    ts = datetime(2026, 4, 21, 10, 30, tzinfo=timezone(timedelta(hours=2)))
    iso = ts.isoformat()
    term = TerminalDeliveryChannel(stream=io.StringIO(), now_fn=lambda: ts).deliver(
        build_delivery_record(
            "Digest", channel="terminal", selected_urls=("https://example.com/1",), created_at=iso
        )
    )
    assert term.record.chunks[0].sent_at == iso
    tg = _tg_channel(
        lambda _req: _tg_ok(7), bot_token="123:abc", chat_id="99", now_fn=lambda: ts
    ).deliver(
        build_delivery_record(
            "Digest", channel="telegram", selected_urls=("https://example.com/1",), created_at=iso
        )
    )
    assert tg.record.chunks[0].sent_at == iso
    ledger = write_json(
        tmp_path / "jobs.json",
        {
            "jobs": {
                "https://example.com/1": {
                    "url": "https://example.com/1",
                    "title": "Dev",
                    "company": "Co",
                    "status": "pending_delivery",
                    "first_seen": iso,
                    "last_seen": iso,
                }
            }
        },
    )
    assert promote_record_urls(ledger, term.record, now=ts) == ("https://example.com/1",)
    assert _read_json(ledger)["jobs"]["https://example.com/1"]["reported_at"] == iso
