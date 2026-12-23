"""Delivery channel protocol, terminal channel, and Telegram Bot API channel with token redaction."""

from __future__ import annotations

import logging
import math
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol, TextIO, runtime_checkable
from urllib.parse import quote, urlsplit

import httpx
from pydantic import SecretStr

from job_crawler._common import strip_url_userinfo
from job_crawler.config.settings import SecretsConfig
from job_crawler.models.pipeline import (
    DeliveryChannelType,
    DeliveryChunk,
    DeliveryRecord,
    DeliveryResult,
    DeliveryStatus,
)

if TYPE_CHECKING:
    from job_crawler.delivery.store import DeliveryStore

TELEGRAM_MAX_MESSAGE_CHARS = 4096
DEFAULT_TELEGRAM_API_BASE_URL = "https://api.telegram.org"
_BOT_PATH_RE = re.compile(r"(/bot)[^/\s\?\"']+(?=/|$|\s|\?|\"|')")
_HTTP_LOGGERS = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)
RecordUpdateCallback = Callable[[DeliveryRecord], None]
RenderCallback = Callable[[str], None]


class TelegramConfigurationError(ValueError):
    pass


class TelegramDeliveryError(RuntimeError):
    pass


def compute_record_status(chunks: Sequence[DeliveryChunk]) -> DeliveryStatus:
    if not chunks:
        return "delivered"
    sent = sum(1 for c in chunks if c.status == "sent")
    return (
        "delivered"
        if sent == len(chunks)
        else (
            "partially_sent"
            if sent > 0
            else ("failed" if any(c.status == "failed" for c in chunks) else "pending")
        )
    )


def build_delivery_result(record: DeliveryRecord, *, error: str | None = None) -> DeliveryResult:
    total, sent, failed = (
        len(record.chunks),
        sum(1 for c in record.chunks if c.status == "sent"),
        sum(1 for c in record.chunks if c.status == "failed"),
    )
    return DeliveryResult(
        record=record,
        delivered=(record.status == "delivered" and sent == total),
        sent_chunks=sent,
        failed_chunks=failed,
        total_chunks=total,
        error=error,
    )


def update_record_chunks(
    record: DeliveryRecord, chunks: list[DeliveryChunk], on_update: RecordUpdateCallback | None
) -> DeliveryRecord:
    updated = record.model_copy(
        update={"chunks": tuple(chunks), "status": compute_record_status(chunks)}
    )
    if on_update is not None:
        on_update(updated)
    return updated


@runtime_checkable
class DeliveryChannel(Protocol):
    channel_name: DeliveryChannelType

    def deliver(self, record: DeliveryRecord) -> DeliveryResult: ...


class _BaseDeliveryChannel:
    channel_name: DeliveryChannelType
    _now_fn: Callable[[], datetime]
    _store: DeliveryStore | None

    def _now_iso(self) -> str:
        dt = self._now_fn()
        return (dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)).isoformat()

    def _deliver_direct(
        self, record: DeliveryRecord, *, on_record_update: RecordUpdateCallback | None = None
    ) -> DeliveryResult:
        raise NotImplementedError

    def deliver(
        self, record: DeliveryRecord, *, on_record_update: RecordUpdateCallback | None = None
    ) -> DeliveryResult:
        if record.channel != self.channel_name:
            raise ValueError(
                f"channel mismatch: expected {self.channel_name!r}, got {record.channel!r}"
            )
        return (
            self._store.deliver_record(record, self, on_record_update=on_record_update)
            if self._store is not None
            else self._deliver_direct(record, on_record_update=on_record_update)
        )  # type: ignore[arg-type]

    def _run_chunks(
        self,
        record: DeliveryRecord,
        on_update: RecordUpdateCallback | None,
        send_fn: Callable[[int, DeliveryChunk, bool], int | None],
        *,
        sanitize: Callable[[str], str] = lambda s: s,
    ) -> DeliveryResult:
        chunks, cur = list(record.chunks), record
        unsent = [i for i, c in enumerate(chunks) if c.status != "sent"]
        if not unsent:
            return build_delivery_result(
                update_record_chunks(cur, chunks, on_update) if cur.status != "delivered" else cur
            )
        for i in unsent:
            try:
                msg_id = send_fn(i, chunks[i], i == unsent[-1])
            except Exception as exc:
                err = sanitize(str(exc) or exc.__class__.__name__)
                chunks[i] = chunks[i].model_copy(
                    update={
                        "status": "failed",
                        "attempts": chunks[i].attempts + 1,
                        "last_error": err,
                    }
                )
                return build_delivery_result(
                    update_record_chunks(cur, chunks, on_update), error=err
                )
            upd: dict[str, Any] = {
                "status": "sent",
                "attempts": chunks[i].attempts + 1,
                "sent_at": self._now_iso(),
                "last_error": None,
            }
            if msg_id is not None:
                upd["telegram_message_id"] = msg_id
            chunks[i] = chunks[i].model_copy(update=upd)
            cur = update_record_chunks(cur, chunks, on_update)
        return build_delivery_result(cur)


class TerminalDeliveryChannel(_BaseDeliveryChannel):
    channel_name: DeliveryChannelType = "terminal"

    def __init__(
        self,
        *,
        stream: TextIO | None = None,
        render_fn: RenderCallback | None = None,
        now_fn: Callable[[], datetime] | None = None,
        store: DeliveryStore | None = None,
    ) -> None:
        self._stream, self._render_fn, self._store, self._now_fn = (
            stream,
            render_fn,
            store,
            now_fn or (lambda: datetime.now(timezone.utc)),
        )

    def _deliver_direct(
        self, record: DeliveryRecord, *, on_record_update: RecordUpdateCallback | None = None
    ) -> DeliveryResult:
        if self._render_fn is not None:
            chunks, cur = list(record.chunks), record
            unsent = [i for i, c in enumerate(chunks) if c.status != "sent"]
            if not unsent:
                return build_delivery_result(
                    update_record_chunks(cur, chunks, on_record_update)
                    if cur.status != "delivered"
                    else cur
                )
            try:
                self._render_fn(
                    chunks[unsent[0]].text
                    if len(unsent) == 1
                    else "\n\n".join(chunks[i].text for i in unsent)
                )
            except Exception as exc:
                err = str(exc) or exc.__class__.__name__
                chunks[unsent[0]] = chunks[unsent[0]].model_copy(
                    update={
                        "status": "failed",
                        "attempts": chunks[unsent[0]].attempts + 1,
                        "last_error": err,
                    }
                )
                return build_delivery_result(
                    update_record_chunks(cur, chunks, on_record_update), error=err
                )
            ts = self._now_iso()
            for i in unsent:
                chunks[i] = chunks[i].model_copy(
                    update={
                        "status": "sent",
                        "attempts": chunks[i].attempts + 1,
                        "sent_at": ts,
                        "last_error": None,
                    }
                )
            return build_delivery_result(update_record_chunks(cur, chunks, on_record_update))
        out = sys.stdout if self._stream is None else self._stream
        return self._run_chunks(
            record,
            on_record_update,
            lambda _i, ch, last: (
                out.write(ch.text if last else ch.text + "\n\n"),
                out.flush() if hasattr(out, "flush") else None,
                None,
            )[2],
        )


_TOKENS_LOCK, _ACTIVE_TOKENS = threading.Lock(), {}


def redact_bot_paths(text: str) -> str:
    return _BOT_PATH_RE.sub(r"\1[REDACTED]", text)


_redact_bot_paths_str = redact_bot_paths


def _token_pat(token: str) -> re.Pattern[str]:
    return re.compile(
        "|".join(dict.fromkeys([re.escape(token), re.escape(quote(token, safe=""))])), re.IGNORECASE
    )


def _redact(text: str, pats: Sequence[re.Pattern[str]]) -> str:
    for p in pats:
        text = p.sub("[REDACTED]", text)
    return redact_bot_paths(text)


@contextmanager
def _active_token(token: str) -> Iterator[None]:
    pat = _token_pat(token)
    with _TOKENS_LOCK:
        cur = _ACTIVE_TOKENS.get(token)
        _ACTIVE_TOKENS[token] = (cur[0], cur[1] + 1) if cur else (pat, 1)
    try:
        yield
    finally:
        with _TOKENS_LOCK:
            if (cur := _ACTIVE_TOKENS.get(token)) is not None:
                _ACTIVE_TOKENS.pop(token, None) if cur[1] <= 1 else _ACTIVE_TOKENS.__setitem__(
                    token, (cur[0], cur[1] - 1)
                )


class _TokenRedactionFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        with _TOKENS_LOCK:
            pats = tuple(
                p
                for _, (p, _) in sorted(
                    _ACTIVE_TOKENS.items(), key=lambda kv: len(kv[0]), reverse=True
                )
            )
        try:
            msg = record.getMessage()
        except Exception:
            msg = str(record.msg)
        if (red := _redact(msg, pats)) != msg:
            record.msg, record.args = red, ()
        if (
            isinstance(record.exc_text, str)
            and (red_e := _redact(record.exc_text, pats)) != record.exc_text
        ):
            record.exc_text = red_e
        return True


_REDACT_FILTER = _TokenRedactionFilter()


def install_httpx_token_redaction() -> None:
    for name in _HTTP_LOGGERS:
        lg = logging.getLogger(name)
        if not any(isinstance(f, _TokenRedactionFilter) for f in lg.filters):
            lg.addFilter(_REDACT_FILTER)


install_httpx_token_redaction()


def _sanitize_err(msg: str, token: str | None = None) -> str:
    cleaned = " ".join(_redact(msg, (_token_pat(token),) if token else ()).split())
    return (cleaned[:499].rstrip() + "…") if len(cleaned) > 500 else cleaned


def _pos_sec(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val >= 0 else None


class TelegramDeliveryChannel(_BaseDeliveryChannel):
    channel_name: DeliveryChannelType = "telegram"

    def __init__(
        self,
        *,
        secrets: SecretsConfig | None = None,
        bot_token: SecretStr | str | None = None,
        chat_id: str | None = None,
        client: httpx.Client | None = None,
        api_base_url: str = DEFAULT_TELEGRAM_API_BASE_URL,
        timeout: float = 30.0,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
        max_retry_after_seconds: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] | None = None,
        store: DeliveryStore | None = None,
    ) -> None:
        install_httpx_token_redaction()
        self._secrets: SecretsConfig | None = None
        self._bot_token: SecretStr | None = None
        if bot_token is not None:
            if isinstance(bot_token, SecretStr):
                self._bot_token = bot_token
            else:
                if not (cleaned := bot_token.strip()) or any(ch.isspace() for ch in cleaned):
                    raise TelegramConfigurationError(
                        "TELEGRAM_BOT_TOKEN is required and must not contain whitespace"
                    )
                self._bot_token = SecretStr(cleaned)
        elif secrets is not None and secrets.telegram_bot_token is not None:
            self._secrets = secrets
        else:
            raise TelegramConfigurationError(
                "TELEGRAM_BOT_TOKEN is required and must not contain whitespace"
            )

        if not (
            resolved_chat := (
                chat_id
                if chat_id is not None
                else (secrets.telegram_chat_id if secrets else None) or ""
            ).strip()
        ):
            raise TelegramConfigurationError("TELEGRAM_CHAT_ID is required for Telegram delivery")
        cleaned_base = api_base_url.strip().rstrip("/")
        if (p := urlsplit(cleaned_base)).scheme not in {"http", "https"} or not p.hostname:
            raise TelegramConfigurationError(
                "api_base_url must be a valid http:// or https:// URL with a hostname"
            )
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 0
            or timeout <= 0
            or not math.isfinite(timeout)
            or any(
                v < 0 or not math.isfinite(v)
                for v in (base_backoff_seconds, max_backoff_seconds, max_retry_after_seconds)
            )
        ):
            raise TelegramConfigurationError("invalid retry/timeout configuration")

        self._chat_id, self._client = resolved_chat, client
        self._api_base_url, self._display_base_url = cleaned_base, strip_url_userinfo(cleaned_base)
        self._timeout, self._max_retries = float(timeout), max_retries
        self._base_backoff, self._max_backoff, self._max_retry_after = (
            float(base_backoff_seconds),
            float(max_backoff_seconds),
            float(max_retry_after_seconds),
        )
        self._sleep_fn, self._now_fn, self._store = (
            sleep_fn,
            now_fn or (lambda: datetime.now(timezone.utc)),
            store,
        )

    @classmethod
    def from_secrets(cls, secrets: SecretsConfig, **kwargs: Any) -> TelegramDeliveryChannel:
        return cls(secrets=secrets, **kwargs)

    def __repr__(self) -> str:
        return f"TelegramDeliveryChannel(chat_id={self._chat_id!r}, api_base_url={self._display_base_url!r})"

    def _unwrap_token(self) -> str:
        raw = (
            self._bot_token.get_secret_value()
            if self._bot_token
            else (self._secrets.get_telegram_bot_token() if self._secrets else None)
        )
        if not (cleaned := (raw or "").strip()) or any(ch.isspace() for ch in cleaned):
            raise TelegramConfigurationError(
                "TELEGRAM_BOT_TOKEN is required and must not contain whitespace"
            )
        return cleaned

    def send_chunk(self, chunk: DeliveryChunk, *, client: httpx.Client | None = None) -> int:
        if not chunk.text or not chunk.text.strip():
            raise TelegramDeliveryError("cannot send empty Telegram message chunk")
        if len(chunk.text) > TELEGRAM_MAX_MESSAGE_CHARS:
            raise TelegramDeliveryError(
                f"chunk {chunk.index} exceeds Telegram's {TELEGRAM_MAX_MESSAGE_CHARS}-character limit ({len(chunk.text)} chars)"
            )
        install_httpx_token_redaction()
        token = self._unwrap_token()
        endpoint = f"{self._api_base_url}/bot{token}/sendMessage"
        body = {"chat_id": self._chat_id, "text": chunk.text, "disable_web_page_preview": True}
        active = client if client is not None else self._client
        cm = (
            nullcontext(active)
            if active is not None
            else httpx.Client(timeout=self._timeout, follow_redirects=False)
        )
        backoff = lambda a: min(self._base_backoff * (2**a), self._max_backoff)

        with _active_token(token), cm as http:
            for attempt in range(self._max_retries + 1):
                try:
                    resp = http.post(endpoint, json=body)
                except httpx.HTTPError as exc:
                    if attempt < self._max_retries:
                        self._sleep_fn(backoff(attempt))
                        continue
                    raise TelegramDeliveryError(
                        f"Telegram network error: {_sanitize_err(str(exc), token) or exc.__class__.__name__}"
                    ) from None
                try:
                    payload = d if isinstance(d := resp.json(), dict) else None
                except ValueError:
                    payload = None
                err_code = payload.get("error_code") if payload else None
                desc = _sanitize_err(
                    str(payload["description"])
                    if payload and payload.get("description")
                    else (resp.reason_phrase or f"HTTP {resp.status_code}"),
                    token,
                )
                is_5xx = (500 <= resp.status_code < 600) or (
                    isinstance(err_code, int)
                    and not isinstance(err_code, bool)
                    and 500 <= err_code < 600
                )
                if resp.status_code == 429 or err_code == 429 or is_5xx:
                    if attempt < self._max_retries:
                        raw_ra = (
                            payload["parameters"].get("retry_after")
                            if (resp.status_code == 429 or err_code == 429)
                            and payload
                            and isinstance(payload.get("parameters"), dict)
                            else None
                        )
                        ra = _pos_sec(
                            raw_ra
                            if raw_ra is not None
                            else (
                                resp.headers.get("Retry-After")
                                if resp.status_code == 429 or err_code == 429
                                else None
                            )
                        )
                        self._sleep_fn(
                            min(ra, self._max_retry_after) if ra is not None else backoff(attempt)
                        )
                        continue
                    raise TelegramDeliveryError(
                        f"Telegram {'rate limit (429)' if (resp.status_code == 429 or err_code == 429) else f'server error ({resp.status_code})'}: {desc}"
                    )
                if resp.status_code != 200 or payload is None or payload.get("ok") is not True:
                    raise TelegramDeliveryError(
                        f"Telegram API error ({resp.status_code}): {desc}"
                        if resp.status_code != 200
                        else (
                            "Telegram API returned a non-JSON response"
                            if payload is None
                            else f"Telegram API rejected message: {desc}"
                        )
                    )
                msg_id = (
                    payload["result"].get("message_id")
                    if isinstance(payload.get("result"), dict)
                    else None
                )
                if not isinstance(msg_id, int) or isinstance(msg_id, bool):
                    raise TelegramDeliveryError(
                        "Telegram API response missing integer result.message_id"
                    )
                return msg_id
        raise TelegramDeliveryError("Telegram send exhausted retries")

    def _deliver_direct(
        self, record: DeliveryRecord, *, on_record_update: RecordUpdateCallback | None = None
    ) -> DeliveryResult:
        cm = (
            nullcontext(self._client)
            if self._client is not None
            else httpx.Client(timeout=self._timeout, follow_redirects=False)
        )
        with cm as http:
            return self._run_chunks(
                record,
                on_record_update,
                lambda _i, ch, _last: self.send_chunk(ch, client=http),
                sanitize=_sanitize_err,
            )
