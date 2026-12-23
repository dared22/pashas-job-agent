"""OpenAI-compatible LLM client with JSON parsing, validation, and bounded retries."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from typing import Any, TypeVar
from urllib.parse import unquote, urlsplit, urlunsplit

import httpx
import openai
from pydantic import BaseModel, SecretStr, ValidationError

from job_crawler.config.secrets import DEFAULT_OPENAI_MODEL, SecretsConfig

T = TypeVar("T", bound=BaseModel)
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"

_FENCE_OPEN_RE = re.compile(r"^[ \t]*```[ \t]*(?:json)?[ \t]*$", re.IGNORECASE)
_FENCE_CLOSE_RE = re.compile(r"^[ \t]*```[ \t]*$")
_LINE_BREAK_RE = re.compile(r"\r\n|\n|\r")
_INVALID_PCT_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_CTL_SPACE_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_RECOGNIZED_CODES = frozenset(
    "invalid_api_key authentication_error permission_error insufficient_quota "
    "rate_limit_exceeded model_not_found context_length_exceeded "
    "invalid_request_error server_error timeout".split()
)


class LLMError(RuntimeError):
    """Base error raised for LLM configuration, API, or output failures."""


class LLMAuthenticationError(LLMError):
    """Raised when the LLM API key is missing, invalid, or lacks permission."""


class LLMResponseError(LLMError):
    """Raised when the LLM returns empty, non-JSON, or schema-invalid output."""


def _parse_strict_float(raw: str) -> float:
    if not math.isfinite(val := float(raw)):
        raise ValueError("non-finite JSON float is not allowed")
    return val


_STRICT_JSON_DECODER = json.JSONDecoder(
    parse_float=_parse_strict_float,
    parse_constant=lambda _t: (_ for _ in ()).throw(ValueError("non-standard JSON constant is not allowed")),
)


def _format_hostport(host: str, port: int | None) -> str:
    h = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"{h}:{port}" if port is not None else h


def strip_url_userinfo(url: str) -> str:
    try:
        p = urlsplit(url)
    except ValueError:
        return "[REDACTED_URL]" if "@" in url else url
    if "@" in url and (not p.netloc or not p.hostname):
        return "[REDACTED_URL]"
    if p.username is None and p.password is None and "@" not in p.netloc and not p.query and not p.fragment:
        return url
    try:
        port = p.port
    except ValueError:
        return "[REDACTED_URL]"
    return urlunsplit((p.scheme, _format_hostport(p.hostname or "", port), p.path, "", ""))


def _validate_and_split_base_url(url: str) -> tuple[str, tuple[str, str] | None]:
    err = "Invalid OPENAI_BASE_URL: expected an http(s) URL with a valid host, optional port, and no query string or fragment."
    if not url or _CTL_SPACE_RE.search(url) or any(c in url for c in "?#\\"):
        raise LLMError(err)
    try:
        p = urlsplit(url)
    except ValueError:
        raise LLMError(err) from None
    if p.scheme.lower() not in ("http", "https") or not p.netloc or not p.hostname or p.query or p.fragment or p.netloc.count("@") > 1:
        raise LLMError(err)
    has_ui = "@" in p.netloc
    if has_ui:
        raw_ui, hostport = p.netloc.split("@", 1)
        if _INVALID_PCT_RE.search(raw_ui):
            raise LLMError(err)
    else:
        hostport = p.netloc
    if not hostport or hostport.endswith(":"):
        raise LLMError(err)
    if hostport.startswith("["):
        ci = hostport.find("]")
        tail = hostport[ci + 1 :] if ci != -1 else ""
        if ci == -1 or (tail and (not tail.startswith(":") or not tail[1:].isdigit())):
            raise LLMError(err)
    elif "[" in hostport or "]" in hostport or (":" in hostport and not hostport.rsplit(":", 1)[1].isdigit()):
        raise LLMError(err)
    try:
        port = p.port
    except ValueError:
        raise LLMError(err) from None
    if port is not None and not (1 <= port <= 65535):
        raise LLMError(err)
    try:
        parsed_httpx = httpx.URL(urlunsplit((p.scheme.lower(), hostport, p.path, "", "")))
    except (httpx.InvalidURL, ValueError):
        raise LLMError(err) from None
    if parsed_httpx.query or parsed_httpx.fragment or not parsed_httpx.host:
        raise LLMError(err)
    clean_url = urlunsplit((p.scheme.lower(), _format_hostport(p.hostname, port), p.path, "", ""))
    creds = (unquote(p.username or ""), unquote(p.password or "")) if (has_ui or p.username is not None or p.password is not None) else None
    return clean_url, creds


def _code_suffix(exc: Exception) -> str:
    cands: list[Any] = [getattr(exc, "code", None), getattr(exc, "type", None)]
    if isinstance(body := getattr(exc, "body", None), dict):
        cands.extend((body.get("code"), body.get("type")))
        if isinstance(nested := body.get("error"), dict):
            cands.extend((nested.get("code"), nested.get("type")))
    return next((f" (code: {r})" for r in cands if isinstance(r, str) and r in _RECOGNIZED_CODES), "")


def _unwrap_api_key(api_key: str | SecretStr | None) -> str | None:
    if api_key is None:
        return None
    return (api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key).strip() or None


def _resolve_effective_base_url(base_url: str | None) -> str:
    return (base_url.strip() if base_url and base_url.strip() else None) or (os.environ.get("OPENAI_BASE_URL") or "").strip() or DEFAULT_OPENAI_BASE_URL


def _validate_retry_params(timeout: float, max_retries: int, backoff_base: float, backoff_cap: float) -> None:
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer")
    if any(isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in (backoff_base, backoff_cap)):
        raise ValueError("backoff parameters must be finite non-negative numbers")


def _compute_backoff(attempt: int, base: float, cap: float, retry_after: float | None = None) -> float:
    exp = min(cap, base * (2**attempt))
    return min(cap, max(exp, retry_after)) if retry_after is not None else exp


def _parse_retry_after(headers: Mapping[str, Any] | None) -> float | None:
    if not headers or (raw := headers.get("retry-after") or headers.get("Retry-After")) is None:
        return None
    try:
        val = float(str(raw).strip())
    except ValueError:
        return None
    return val if math.isfinite(val) and val >= 0 else None


_SUPPRESSED_LOG_RULES: ContextVar[tuple[tuple[tuple[str, ...], int], ...]] = ContextVar("_suppressed_log_rules", default=())
_LOG_FILTER_LOCK = threading.Lock()


class _ContextLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not any(
            record.levelno <= lvl and any(record.name == p or record.name.startswith(f"{p}.") for p in prefixes)
            for prefixes, lvl in _SUPPRESSED_LOG_RULES.get()
        )


_CONTEXT_LOG_FILTER = _ContextLogFilter()


@contextlib.contextmanager
def _suppress_sdk_logs(prefixes: tuple[str, ...], max_level: int) -> Iterator[None]:
    with _LOG_FILTER_LOCK:
        dots = tuple(f"{p}." for p in prefixes)
        loggers = [logging.getLogger(), *(logging.getLogger(p) for p in prefixes)]
        loggers.extend(obj for name, obj in list(logging.Logger.manager.loggerDict.items()) if isinstance(obj, logging.Logger) and name.startswith(dots))
        for lg in loggers:
            if (lg.name in prefixes or lg.name.startswith(dots)) and _CONTEXT_LOG_FILTER not in lg.filters:
                lg.addFilter(_CONTEXT_LOG_FILTER)
            for h in list(lg.handlers):
                if _CONTEXT_LOG_FILTER not in h.filters:
                    h.addFilter(_CONTEXT_LOG_FILTER)
    token = _SUPPRESSED_LOG_RULES.set((*_SUPPRESSED_LOG_RULES.get(), (prefixes, max_level)))
    try:
        yield
    finally:
        _SUPPRESSED_LOG_RULES.reset(token)


def _extract_message_text(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if not isinstance(choices, (list, tuple)) or not choices:
        raise LLMResponseError("LLM returned no completion choices.")
    content = getattr(getattr(choices[0], "message", None), "content", None)
    if content is None:
        raise LLMResponseError("LLM returned an empty completion message.")
    if isinstance(content, str):
        if text := content.strip():
            return text
        raise LLMResponseError("LLM returned blank completion text.")
    if isinstance(content, list):
        parts = [
            it if isinstance(it, str) else it["text"] if isinstance(it, dict) and isinstance(it.get("text"), str)
            else t if isinstance(t := getattr(it, "text", None), str) else "" for it in content
        ]
        if joined := "\n".join(p for p in parts if p).strip():
            return joined
    raise LLMResponseError("LLM returned unsupported or empty message content.")


def _decode_strict_json_object(candidate: str) -> dict[str, Any]:
    try:
        parsed = _STRICT_JSON_DECODER.decode(candidate)
    except json.JSONDecodeError as exc:
        raise LLMResponseError("LLM returned invalid JSON syntax.") from exc
    except (ValueError, RecursionError) as exc:
        raise LLMResponseError("LLM returned an unparseable or non-standard JSON value.") from exc
    if not isinstance(parsed, dict):
        raise LLMResponseError(f"LLM returned a JSON {type(parsed).__name__} at the root; expected a JSON object.")
    return parsed


def _skip_quoted(text: str, idx: int, depth: int, *, scan_unterminated: bool = False) -> int:
    try:
        _, end = _STRICT_JSON_DECODER.raw_decode(text, idx)
    except (json.JSONDecodeError, ValueError, RecursionError):
        if scan_unterminated and depth > 0:
            idx += 1
            while idx < len(text):
                if text[idx] == "\\":
                    idx += 2
                elif text[idx] == '"':
                    return idx + 1
                else:
                    idx += 1
            return idx
        return idx + 1
    return end if (depth > 0 or end == len(text) or not text[end].isalnum()) else idx + 1


def _extract_top_level_fenced_blocks(text: str) -> list[str]:
    blocks, in_fence, cur, depth = [], False, [], 0
    for line in _LINE_BREAK_RE.split(text):
        if not in_fence:
            if depth == 0 and _FENCE_OPEN_RE.fullmatch(line):
                in_fence, cur = True, []
            else:
                i = 0
                while i < len(line):
                    if line[i] == '"':
                        i = _skip_quoted(line, i, depth)
                    else:
                        depth += 1 if line[i] in "{[" else (-1 if line[i] in "}]" and depth > 0 else 0)
                        i += 1
        elif _FENCE_CLOSE_RE.fullmatch(line):
            if blk := "\n".join(cur).strip():
                blocks.append(blk)
            in_fence, cur = False, []
        else:
            cur.append(line)
    return blocks


def _scan_standalone_json_object(text: str) -> dict[str, Any] | None:
    depth = i = 0
    while i < len(text):
        ch = text[i]
        if ch == '"':
            i = _skip_quoted(text, i, depth, scan_unterminated=True)
            continue
        if ch == "{" and depth == 0:
            try:
                parsed, _ = _STRICT_JSON_DECODER.raw_decode(text, i)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
            except (ValueError, RecursionError) as exc:
                raise LLMResponseError("LLM returned an unparseable or non-standard JSON value.") from exc
        depth += 1 if ch in "{[" else (-1 if ch in "}]" and depth > 0 else 0)
        i += 1
    return None


def extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if not text:
        raise LLMResponseError("LLM returned empty text where a JSON object was expected.")
    try:
        parsed = _STRICT_JSON_DECODER.decode(text)
    except json.JSONDecodeError:
        pass
    except (ValueError, RecursionError) as exc:
        raise LLMResponseError("LLM returned an unparseable or non-standard JSON value.") from exc
    else:
        if isinstance(parsed, dict):
            return parsed
        raise LLMResponseError(f"LLM returned a JSON {type(parsed).__name__} at the root; expected a JSON object.")
    if text[0] in "{[":
        return _decode_strict_json_object(text)
    if blocks := _extract_top_level_fenced_blocks(text):
        last_err: LLMResponseError | None = None
        for blk in blocks:
            try:
                return _decode_strict_json_object(blk)
            except LLMResponseError as exc:
                last_err = exc
        if last_err is not None:
            raise last_err
    if (standalone := _scan_standalone_json_object(text)) is not None:
        return standalone
    raise LLMResponseError(f"LLM output did not contain a valid JSON object ({len(text)} chars).")


def _format_validation_error_safely(exc: ValidationError, response_model: type[BaseModel]) -> str:
    fields = frozenset(response_model.model_fields)
    parts = [
        f"{loc[0] if (loc := e.get('loc', ())) and isinstance(loc[0], str) and loc[0] in fields else 'schema'}: {e.get('type', 'validation_error')}"
        for e in exc.errors(include_url=False, include_context=False, include_input=False)[:8]
    ]
    return "; ".join(parts) or "schema validation failed"


class OpenAICompatClient:
    """OpenAI-compatible structured JSON client implementing ``LLMClient``."""

    def __init__(
        self, *, api_key: str | SecretStr | None = None, base_url: str | None = None,
        model: str = DEFAULT_OPENAI_MODEL, timeout: float = 60.0, max_retries: int = 3,
        backoff_base: float = 0.5, backoff_cap: float = 8.0, temperature: float | None = None,
        transport: httpx.BaseTransport | None = None, sleep_fn: Callable[[float], None] = time.sleep,
        max_completion_tokens: int | None = None, reasoning_effort: str | None = None,
    ) -> None:
        if not (cleaned_model := model.strip()):
            raise LLMError("OpenAI model name must be a non-empty string.")
        _validate_retry_params(timeout, max_retries, backoff_base, backoff_cap)
        clean_base_url, basic_auth = _validate_and_split_base_url(_resolve_effective_base_url(base_url))
        if (raw_key := _unwrap_api_key(api_key)) is None:
            raise LLMAuthenticationError("OPENAI_API_KEY is missing. Set OPENAI_API_KEY in your environment or in ~/.config/job-crawler/.env before running LLM-powered commands.")

        self._api_key, self._display_base_url, self._model = SecretStr(raw_key), clean_base_url, cleaned_model
        self._timeout, self._max_retries, self._backoff_base, self._backoff_cap = timeout, max_retries, backoff_base, backoff_cap
        self._temperature, self._sleep_fn = temperature, sleep_fn
        self._max_completion_tokens = max_completion_tokens
        self._reasoning_effort = reasoning_effort
        http_kw: dict[str, Any] = {"timeout": timeout, "follow_redirects": False}
        if basic_auth is not None:
            http_kw["auth"] = httpx.BasicAuth(*basic_auth)
        if transport is not None:
            http_kw["transport"] = transport
        self._owned_http_client = httpx.Client(**http_kw)
        self._client: Any = openai.OpenAI(api_key=raw_key, base_url=clean_base_url, timeout=timeout, max_retries=0, http_client=self._owned_http_client)

    @classmethod
    def from_secrets(
        cls, secrets: SecretsConfig, *, timeout: float = 60.0, max_retries: int = 3,
        backoff_base: float = 0.5, backoff_cap: float = 8.0, temperature: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> OpenAICompatClient:
        return cls(
            api_key=secrets.effective_llm_api_key(), base_url=secrets.effective_llm_base_url() or DEFAULT_OPENAI_BASE_URL,
            model=secrets.openai_model, timeout=timeout, max_retries=max_retries, backoff_base=backoff_base,
            backoff_cap=backoff_cap, temperature=temperature, transport=transport,
        )

    def close(self) -> None: self._owned_http_client.close()
    def __enter__(self) -> OpenAICompatClient: return self
    def __exit__(self, *args: object) -> None: self.close()
    @property
    def model(self) -> str: return self._model
    @property
    def base_url(self) -> str | None: return self._display_base_url
    @property
    def endpoint(self) -> str: return self._display_base_url
    def __repr__(self) -> str:
        return f"OpenAICompatClient(model={self._model!r}, base_url={self._display_base_url!r}, timeout={self._timeout!r}, max_retries={self._max_retries!r})"

    def _request_completion(self, messages: list[dict[str, str]], *, use_json_mode: bool) -> Any:
        kw: dict[str, Any] = {"model": self._model, "messages": messages}
        if self._max_completion_tokens is not None:
            is_router = urlsplit(self._display_base_url).hostname == "openrouter.ai"
            kw["max_tokens" if is_router else "max_completion_tokens"] = self._max_completion_tokens
        if self._reasoning_effort:
            kw["reasoning_effort"] = self._reasoning_effort
        if use_json_mode:
            kw["response_format"] = {"type": "json_object"}
        if self._temperature is not None:
            kw["temperature"] = self._temperature
        with _suppress_sdk_logs(("openai",), logging.DEBUG):
            return self._client.chat.completions.create(**kw)

    def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
        if not (isinstance(response_model, type) and issubclass(response_model, BaseModel)):
            raise TypeError("response_model must be a Pydantic BaseModel subclass.")
        base_msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        msgs, use_json, total, attempt = list(base_msgs), True, self._max_retries + 1, 0

        def _retry(ra: float | None = None) -> bool:
            nonlocal attempt
            if attempt >= self._max_retries:
                return False
            if (d := _compute_backoff(attempt, self._backoff_base, self._backoff_cap, ra)) > 0:
                self._sleep_fn(d)
            attempt += 1
            return True

        while attempt < total:
            try:
                resp = self._request_completion(msgs, use_json_mode=use_json)
            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                raise LLMAuthenticationError(f"LLM API rejected the configured credentials. Verify OPENAI_API_KEY and OPENAI_BASE_URL={self.endpoint!r} are valid{_code_suffix(exc)}.") from None
            except openai.BadRequestError as exc:
                if use_json and any(t in str(exc).lower() for t in ("response_format", "json_object")):
                    use_json = False
                    continue
                raise LLMError(f"LLM rejected the request for model {self._model!r} (HTTP 400){_code_suffix(exc)}.") from None
            except openai.NotFoundError as exc:
                raise LLMError(f"LLM model {self._model!r} or endpoint {self.endpoint!r} was not found. Check OPENAI_MODEL and OPENAI_BASE_URL{_code_suffix(exc)}.") from None
            except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError, httpx.TimeoutException, httpx.NetworkError, TimeoutError, ConnectionError) as exc:
                if _retry(_parse_retry_after(getattr(getattr(exc, "response", None), "headers", None))):
                    continue
                raise LLMError(f"LLM request failed after {total} attempt(s) ({type(exc).__name__}{_code_suffix(exc)}).") from None
            except openai.APIStatusError as exc:
                code = getattr(exc, "status_code", None)
                if code in (401, 403):
                    raise LLMAuthenticationError(f"LLM API rejected the configured credentials. Verify OPENAI_API_KEY and OPENAI_BASE_URL={self.endpoint!r} are valid{_code_suffix(exc)}.") from None
                if isinstance(code, int) and 300 <= code < 400:
                    raise LLMError(f"LLM endpoint {self.endpoint!r} returned an HTTP {code} redirect, which is blocked so request data is not forwarded to an undisclosed origin.") from None
                if code in (408, 409, 429) or (isinstance(code, int) and code >= 500):
                    if _retry(_parse_retry_after(getattr(getattr(exc, "response", None), "headers", None))):
                        continue
                    raise LLMError(f"LLM request failed after {total} attempt(s) (HTTP {code}{_code_suffix(exc)}).") from None
                raise LLMError(f"LLM API returned HTTP {code}{_code_suffix(exc)}.") from None
            except (json.JSONDecodeError, ValueError, RecursionError):
                if _retry():
                    continue
                raise LLMResponseError(f"LLM failed to return valid {response_model.__name__} JSON after {total} attempt(s): LLM API returned a malformed JSON HTTP response.") from None
            except openai.OpenAIError as exc:
                raise LLMError(f"LLM API error ({type(exc).__name__}{_code_suffix(exc)}).") from None

            try:
                return response_model.model_validate(extract_json_object(_extract_message_text(resp)))
            except (LLMResponseError, ValidationError) as exc:
                detail = _format_validation_error_safely(exc, response_model) if isinstance(exc, ValidationError) else str(exc)
                if _retry():
                    msgs = [*base_msgs, {"role": "user", "content": f"Your previous response could not be parsed or failed schema validation ({detail[:400]}). Return ONLY a single valid JSON object matching the requested schema with no surrounding prose."}]
                    continue
                raise LLMResponseError(f"LLM failed to return valid {response_model.__name__} JSON after {total} attempt(s): {detail}") from None
        raise LLMError("LLM completion failed unexpectedly.")
