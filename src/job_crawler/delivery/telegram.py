"""Telegram Bot API delivery channel with bounded retries and token redaction."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import SecretStr

from job_crawler.config.secrets import SecretsConfig
from job_crawler.delivery.base import (
    RecordUpdateCallback,
    _BaseDeliveryChannel,
    build_delivery_result,
    update_record_chunks,
)
from job_crawler.delivery.splitter import TELEGRAM_MAX_MESSAGE_CHARS
from job_crawler.models.delivery import DeliveryChannelType, DeliveryChunk, DeliveryRecord, DeliveryResult

if TYPE_CHECKING:
    from job_crawler.delivery.store import DeliveryStore

DEFAULT_TELEGRAM_API_BASE_URL = "https://api.telegram.org"
_BOT_PATH_RE = re.compile(r"(/bot)[^/\s\?\"']+(?=/|$|\s|\?|\"|')")
_MAX_ERROR_LENGTH = 500
_HTTP_LOGGER_NAMES = ("httpx", "httpcore", "httpcore.connection", "httpcore.http11", "httpcore.http2", "httpcore.proxy", "httpcore.socks")


class TelegramConfigurationError(ValueError):
    """Raised when Telegram credentials or channel configuration are invalid."""


class TelegramDeliveryError(RuntimeError):
    """Raised when sending a Telegram message fails after bounded retries."""


_ACTIVE_TOKENS_LOCK = threading.Lock()
_ACTIVE_TOKEN_PATTERNS: dict[str, tuple[re.Pattern[str], int]] = {}


def _build_token_pattern(token: str) -> re.Pattern[str]:
    def nib(n: int) -> str:
        c = f"{n:X}"
        return f"[{c}{c.lower()}]" if c.isalpha() else c
    parts = []
    for ch in token:
        pct = "".join(f"%{nib(b >> 4)}{nib(b & 0xF)}" for b in ch.encode("utf-8"))
        opts = [re.escape(ch), pct, *(("\\+",) if ch == " " else ())]
        parts.append(f"(?:{'|'.join(opts)})")
    return re.compile("".join(parts))


@contextmanager
def _register_active_token(token: str) -> Iterator[None]:
    pat = _build_token_pattern(token)
    with _ACTIVE_TOKENS_LOCK:
        cur = _ACTIVE_TOKEN_PATTERNS.get(token)
        _ACTIVE_TOKEN_PATTERNS[token] = (cur[0], cur[1] + 1) if cur else (pat, 1)
    try:
        yield
    finally:
        with _ACTIVE_TOKENS_LOCK:
            if (cur := _ACTIVE_TOKEN_PATTERNS.get(token)) is not None:
                if cur[1] <= 1:
                    _ACTIVE_TOKEN_PATTERNS.pop(token, None)
                else:
                    _ACTIVE_TOKEN_PATTERNS[token] = (cur[0], cur[1] - 1)


def _redact_bot_paths_str(text: str) -> str:
    return _BOT_PATH_RE.sub(r"\1[REDACTED]", text)


def _redact_text(text: str, patterns: tuple[re.Pattern[str], ...]) -> str:
    for p in patterns:
        text = p.sub("[REDACTED]", text)
    return _redact_bot_paths_str(text)


class _TelegramTokenRedactionFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        with _ACTIVE_TOKENS_LOCK:
            pats = tuple(p for _, (p, _) in sorted(_ACTIVE_TOKEN_PATTERNS.items(), key=lambda i: len(i[0]), reverse=True))
        try:
            formatted = record.getMessage()
        except Exception:
            formatted = str(record.msg)
        if (redacted := _redact_text(formatted, pats)) != formatted:
            record.msg, record.args = redacted, ()
        if isinstance(record.exc_text, str):
            if (red_exc := _redact_text(record.exc_text, pats)) != record.exc_text:
                record.exc_text = red_exc
        return True


_REDACTION_FILTER = _TelegramTokenRedactionFilter()


def install_httpx_token_redaction() -> None:
    for name in _HTTP_LOGGER_NAMES:
        lg = logging.getLogger(name)
        if not any(isinstance(f, _TelegramTokenRedactionFilter) for f in lg.filters):
            lg.addFilter(_REDACTION_FILTER)


install_httpx_token_redaction()


def _strip_url_userinfo(url: str) -> str:
    p = urlsplit(url)
    if not p.username and not p.password:
        return url
    host = f"[{p.hostname}]" if (p.hostname and ":" in p.hostname and not p.hostname.startswith("[")) else (p.hostname or "")
    return urlunsplit((p.scheme, f"{host}:{p.port}" if p.port is not None else host, p.path, p.query, p.fragment))


def _sanitize_error(message: str, token: str | None = None) -> str:
    cleaned = " ".join(_redact_text(message, (_build_token_pattern(token),) if token else ()).split())
    return (cleaned[: _MAX_ERROR_LENGTH - 1].rstrip() + "…") if len(cleaned) > _MAX_ERROR_LENGTH else cleaned


def _parse_positive_seconds(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val >= 0 else None


class TelegramDeliveryChannel(_BaseDeliveryChannel):
    """DeliveryChannel sending plain Unicode chunks via Telegram Bot API."""

    channel_name: DeliveryChannelType = "telegram"

    def __init__(
        self, *, secrets: SecretsConfig | None = None, bot_token: SecretStr | str | None = None,
        chat_id: str | None = None, client: httpx.Client | None = None,
        api_base_url: str = DEFAULT_TELEGRAM_API_BASE_URL, timeout: float = 30.0,
        max_retries: int = 3, base_backoff_seconds: float = 1.0, max_backoff_seconds: float = 30.0,
        max_retry_after_seconds: float = 60.0, sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] | None = None, store: DeliveryStore | None = None,
    ) -> None:
        install_httpx_token_redaction()
        self._secrets: SecretsConfig | None = None
        self._bot_token: SecretStr | None = None
        if bot_token is not None:
            if isinstance(bot_token, SecretStr):
                self._bot_token = bot_token
            else:
                cleaned = bot_token.strip()
                if not cleaned or any(ch.isspace() for ch in cleaned):
                    raise TelegramConfigurationError("TELEGRAM_BOT_TOKEN is required and must not contain whitespace")
                self._bot_token = SecretStr(cleaned)
        elif secrets is not None and secrets.telegram_bot_token is not None:
            self._secrets = secrets
        else:
            raise TelegramConfigurationError("TELEGRAM_BOT_TOKEN is required and must not contain whitespace")

        resolved_chat = (chat_id if chat_id is not None else (secrets.telegram_chat_id if secrets else None) or "").strip()
        if not resolved_chat:
            raise TelegramConfigurationError("TELEGRAM_CHAT_ID is required for Telegram delivery")

        cleaned_base = api_base_url.strip().rstrip("/")
        parsed = urlsplit(cleaned_base)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise TelegramConfigurationError("api_base_url must be a valid http:// or https:// URL with a hostname")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise TelegramConfigurationError("max_retries must be a non-negative integer")
        if timeout <= 0 or not math.isfinite(timeout):
            raise TelegramConfigurationError("timeout must be a positive finite number")
        for name, val in (("base_backoff_seconds", base_backoff_seconds), ("max_backoff_seconds", max_backoff_seconds), ("max_retry_after_seconds", max_retry_after_seconds)):
            if val < 0 or not math.isfinite(val):
                raise TelegramConfigurationError(f"{name} must be non-negative")

        self._chat_id, self._client = resolved_chat, client
        self._api_base_url, self._display_base_url = cleaned_base, _strip_url_userinfo(cleaned_base)
        self._timeout, self._max_retries = float(timeout), max_retries
        self._base_backoff_seconds, self._max_backoff_seconds = float(base_backoff_seconds), float(max_backoff_seconds)
        self._max_retry_after_seconds = float(max_retry_after_seconds)
        self._sleep_fn = sleep_fn
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._store = store

    @classmethod
    def from_secrets(cls, secrets: SecretsConfig, **kwargs: Any) -> TelegramDeliveryChannel:
        return cls(secrets=secrets, **kwargs)

    def __repr__(self) -> str:
        return f"TelegramDeliveryChannel(chat_id={self._chat_id!r}, api_base_url={self._display_base_url!r})"

    def _unwrap_bot_token(self) -> str:
        raw = self._bot_token.get_secret_value() if self._bot_token else (self._secrets.get_telegram_bot_token() if self._secrets else None)
        cleaned = (raw or "").strip()
        if not cleaned or any(ch.isspace() for ch in cleaned):
            raise TelegramConfigurationError("TELEGRAM_BOT_TOKEN is required and must not contain whitespace")
        return cleaned

    def _backoff(self, attempt: int) -> float:
        return min(self._base_backoff_seconds * (2**attempt), self._max_backoff_seconds)

    def _retry_after(self, response: httpx.Response, payload: dict[str, Any] | None) -> float | None:
        raw = payload["parameters"].get("retry_after") if isinstance(payload, dict) and isinstance(payload.get("parameters"), dict) else None
        secs = _parse_positive_seconds(raw if raw is not None else response.headers.get("Retry-After"))
        return min(secs, self._max_retry_after_seconds) if secs is not None else None

    def send_chunk(self, chunk: DeliveryChunk, *, client: httpx.Client | None = None) -> int:
        if not chunk.text or not chunk.text.strip():
            raise TelegramDeliveryError("cannot send empty Telegram message chunk")
        if len(chunk.text) > TELEGRAM_MAX_MESSAGE_CHARS:
            raise TelegramDeliveryError(f"chunk {chunk.index} exceeds Telegram's {TELEGRAM_MAX_MESSAGE_CHARS}-character limit ({len(chunk.text)} chars)")

        install_httpx_token_redaction()
        token = self._unwrap_bot_token()
        endpoint = f"{self._api_base_url}/bot{token}/sendMessage"
        body = {"chat_id": self._chat_id, "text": chunk.text, "disable_web_page_preview": True}
        active = client if client is not None else self._client
        client_cm = nullcontext(active) if active is not None else httpx.Client(timeout=self._timeout, follow_redirects=False)

        with _register_active_token(token), client_cm as http_client:
            for attempt in range(self._max_retries + 1):
                try:
                    resp = http_client.post(endpoint, json=body)
                except httpx.HTTPError as exc:
                    if attempt < self._max_retries:
                        self._sleep_fn(self._backoff(attempt))
                        continue
                    raise TelegramDeliveryError(f"Telegram network error: {_sanitize_error(str(exc), token) or exc.__class__.__name__}") from None

                try:
                    decoded = resp.json()
                    payload = decoded if isinstance(decoded, dict) else None
                except ValueError:
                    payload = None

                err_code = payload.get("error_code") if payload else None
                raw_desc = str(payload["description"]) if payload and payload.get("description") else (resp.reason_phrase or f"HTTP {resp.status_code}")
                desc = _sanitize_error(raw_desc, token)

                if resp.status_code == 429 or err_code == 429:
                    if attempt < self._max_retries:
                        ra = self._retry_after(resp, payload)
                        self._sleep_fn(ra if ra is not None else self._backoff(attempt))
                        continue
                    raise TelegramDeliveryError(f"Telegram rate limit (429): {desc}")

                if (500 <= resp.status_code < 600) or (isinstance(err_code, int) and not isinstance(err_code, bool) and 500 <= err_code < 600):
                    if attempt < self._max_retries:
                        self._sleep_fn(self._backoff(attempt))
                        continue
                    raise TelegramDeliveryError(f"Telegram server error ({resp.status_code}): {desc}")

                if resp.status_code != 200:
                    raise TelegramDeliveryError(f"Telegram API error ({resp.status_code}): {desc}")
                if payload is None:
                    raise TelegramDeliveryError("Telegram API returned a non-JSON response")
                if payload.get("ok") is not True:
                    raise TelegramDeliveryError(f"Telegram API rejected message: {desc}")
                result = payload.get("result")
                msg_id = result.get("message_id") if isinstance(result, dict) else None
                if not isinstance(msg_id, int) or isinstance(msg_id, bool):
                    raise TelegramDeliveryError("Telegram API response missing integer result.message_id")
                return msg_id
        raise TelegramDeliveryError("Telegram send exhausted retries")

    def _deliver_direct(self, record: DeliveryRecord, *, on_record_update: RecordUpdateCallback | None = None) -> DeliveryResult:
        chunks = list(record.chunks)
        cur = record
        if all(c.status == "sent" for c in chunks):
            if cur.status != "delivered":
                cur = update_record_chunks(cur, chunks, on_record_update)
            return build_delivery_result(cur)

        client_cm = nullcontext(self._client) if self._client is not None else httpx.Client(timeout=self._timeout, follow_redirects=False)
        with client_cm as http_client:
            for i, chunk in enumerate(chunks):
                if chunk.status == "sent":
                    continue
                try:
                    msg_id = self.send_chunk(chunk, client=http_client)
                except TelegramDeliveryError as exc:
                    err = _sanitize_error(str(exc))
                    chunks[i] = chunk.model_copy(update={"status": "failed", "attempts": chunk.attempts + 1, "last_error": err})
                    return build_delivery_result(update_record_chunks(cur, chunks, on_record_update), error=err)
                chunks[i] = chunk.model_copy(update={
                    "status": "sent", "attempts": chunk.attempts + 1, "sent_at": self._now_iso(),
                    "telegram_message_id": msg_id, "last_error": None,
                })
                cur = update_record_chunks(cur, chunks, on_record_update)
        return build_delivery_result(cur)
