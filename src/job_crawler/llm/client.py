"""Pure-httpx OpenAI-compatible LLM client with strict JSON parsing, validation, and shared retry transport."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from typing import Any, TypeVar
from urllib.parse import unquote, urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from job_crawler._common import format_hostport, strip_url_userinfo, suppress_sdk_logs
from job_crawler.config.settings import DEFAULT_OPENAI_MODEL, SecretsConfig

T = TypeVar("T", bound=BaseModel)
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_FENCE_OPEN_RE = re.compile(r"^[ \t]*```[ \t]*(?:json)?[ \t]*$", re.IGNORECASE)
_FENCE_CLOSE_RE = re.compile(r"^[ \t]*```[ \t]*$")
_LINE_BREAK_RE = re.compile(r"\r\n|\n|\r")
_INVALID_PCT_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_CTL_SPACE_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_RECOGNIZED_CODES = frozenset(
    "invalid_api_key authentication_error permission_error insufficient_quota rate_limit_exceeded model_not_found context_length_exceeded invalid_request_error server_error timeout".split()
)


class LLMError(RuntimeError):
    pass


class LLMAuthenticationError(LLMError):
    pass


class LLMResponseError(LLMError):
    pass


def _strict_float(raw: str) -> float:
    if not math.isfinite(val := float(raw)):
        raise ValueError("non-finite JSON float is not allowed")
    return val


_STRICT_JSON_DECODER = json.JSONDecoder(
    parse_float=_strict_float,
    parse_constant=lambda _t: (_ for _ in ()).throw(
        ValueError("non-standard JSON constant is not allowed")
    ),
)


def validate_and_split_base_url(url: str) -> tuple[str, tuple[str, str] | None]:
    err = "Invalid OPENAI_BASE_URL: expected an http(s) URL with a valid host, optional port, and no query string or fragment."
    if not url or _CTL_SPACE_RE.search(url) or any(c in url for c in "?#\\"):
        raise LLMError(err)
    try:
        p = urlsplit(url)
        port = p.port
    except ValueError:
        raise LLMError(err) from None
    if (
        p.scheme.lower() not in ("http", "https")
        or not p.netloc
        or not p.hostname
        or p.query
        or p.fragment
        or p.netloc.count("@") > 1
    ):
        raise LLMError(err)
    has_ui = "@" in p.netloc
    raw_ui, hostport = p.netloc.split("@", 1) if has_ui else ("", p.netloc)
    if (has_ui and _INVALID_PCT_RE.search(raw_ui)) or not hostport or hostport.endswith(":"):
        raise LLMError(err)
    if hostport.startswith("["):
        ci = hostport.find("]")
        tail = hostport[ci + 1 :] if ci != -1 else ""
        if ci == -1 or (tail and (not tail.startswith(":") or not tail[1:].isdigit())):
            raise LLMError(err)
    elif (
        "[" in hostport
        or "]" in hostport
        or (":" in hostport and not hostport.rsplit(":", 1)[1].isdigit())
    ):
        raise LLMError(err)
    if port is not None and not (1 <= port <= 65535):
        raise LLMError(err)
    try:
        u = httpx.URL(urlunsplit((p.scheme.lower(), hostport, p.path, "", "")))
    except (httpx.InvalidURL, ValueError):
        raise LLMError(err) from None
    if u.query or u.fragment or not u.host:
        raise LLMError(err)
    creds = (
        (unquote(p.username or ""), unquote(p.password or ""))
        if (has_ui or p.username is not None or p.password is not None)
        else None
    )
    return urlunsplit((p.scheme.lower(), format_hostport(p.hostname, port), p.path, "", "")), creds


def resolve_effective_base_url(base_url: str | None) -> str:
    return (
        (base_url.strip() if base_url and base_url.strip() else None)
        or (os.environ.get("OPENAI_BASE_URL") or "").strip()
        or DEFAULT_OPENAI_BASE_URL
    )


def unwrap_api_key(api_key: str | SecretStr | None) -> str | None:
    return (
        None
        if api_key is None
        else (
            (api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key).strip()
            or None
        )
    )


def validate_retry_params(
    timeout: float, max_retries: int, backoff_base: float, backoff_cap: float
) -> None:
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer")
    if any(
        isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in (backoff_base, backoff_cap)
    ):
        raise ValueError("backoff parameters must be finite non-negative numbers")


def compute_backoff(
    attempt: int, base: float, cap: float, retry_after: float | None = None
) -> float:
    exp = min(cap, base * (2**attempt))
    return min(cap, max(exp, retry_after)) if retry_after is not None else exp


def parse_retry_after(headers: Mapping[str, Any] | None) -> float | None:
    if not headers or (raw := headers.get("retry-after") or headers.get("Retry-After")) is None:
        return None
    try:
        val = float(str(raw).strip())
    except ValueError:
        return None
    return val if math.isfinite(val) and val >= 0 else None


def _error_code_suffix(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except Exception:
        return ""
    if not isinstance(body, dict):
        return ""
    nested = body.get("error") if isinstance(body.get("error"), dict) else {}
    cands = (body.get("code"), body.get("type"), nested.get("code"), nested.get("type"))
    return next(
        (f" (code: {r})" for r in cands if isinstance(r, str) and r in _RECOGNIZED_CODES), ""
    )


def _extract_message_text(response: Any) -> str:
    choices = (
        response.get("choices")
        if isinstance(response, dict)
        else getattr(response, "choices", None)
    )
    if not isinstance(choices, (list, tuple)) or not choices:
        raise LLMResponseError("LLM returned no completion choices.")
    msg = (
        choices[0].get("message")
        if isinstance(choices[0], dict)
        else getattr(choices[0], "message", None)
    )
    content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
    if isinstance(content, str):
        if text := content.strip():
            return text
        raise LLMResponseError("LLM returned blank completion text.")
    if isinstance(content, list):
        parts = [
            it
            if isinstance(it, str)
            else it["text"]
            if isinstance(it, dict) and isinstance(it.get("text"), str)
            else t
            if isinstance(t := getattr(it, "text", None), str)
            else ""
            for it in content
        ]
        if joined := "\n".join(p for p in parts if p).strip():
            return joined
    raise LLMResponseError("LLM returned empty or unsupported message content.")


def _decode_strict_obj(candidate: str) -> dict[str, Any]:
    try:
        parsed = _STRICT_JSON_DECODER.decode(candidate)
    except json.JSONDecodeError as exc:
        raise LLMResponseError("LLM returned invalid JSON syntax.") from exc
    except (ValueError, RecursionError) as exc:
        raise LLMResponseError("LLM returned an unparseable or non-standard JSON value.") from exc
    if not isinstance(parsed, dict):
        raise LLMResponseError(
            f"LLM returned a JSON {type(parsed).__name__} at the root; expected a JSON object."
        )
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


def extract_json_object(raw_text: str) -> dict[str, Any]:
    if not (text := raw_text.strip()):
        raise LLMResponseError("LLM returned empty text where a JSON object was expected.")
    try:
        return _decode_strict_obj(text)
    except LLMResponseError as first_err:
        if text[0] in "{[" or "at the root" in str(first_err) or "non-standard" in str(first_err):
            raise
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
                        depth += (
                            1 if line[i] in "{[" else (-1 if line[i] in "}]" and depth > 0 else 0)
                        )
                        i += 1
        elif _FENCE_CLOSE_RE.fullmatch(line):
            if blk := "\n".join(cur).strip():
                blocks.append(blk)
            in_fence, cur = False, []
        else:
            cur.append(line)
    last_err: LLMResponseError | None = None
    for blk in blocks:
        try:
            return _decode_strict_obj(blk)
        except LLMResponseError as exc:
            last_err = exc
    if last_err is not None:
        raise last_err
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
                raise LLMResponseError(
                    "LLM returned an unparseable or non-standard JSON value."
                ) from exc
        depth += 1 if ch in "{[" else (-1 if ch in "}]" and depth > 0 else 0)
        i += 1
    raise LLMResponseError(f"LLM output did not contain a valid JSON object ({len(text)} chars).")


def post_json_once(
    http: httpx.Client,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float,
    log_prefixes: tuple[str, ...],
    log_level: int,
    err_cls: type[LLMError] = LLMError,
    auth_cls: type[LLMAuthenticationError] = LLMAuthenticationError,
    display_endpoint: str = "",
    label: str = "LLM",
    auth_hint: str = "Verify OPENAI_API_KEY and OPENAI_BASE_URL",
    auth: Any = httpx.USE_CLIENT_DEFAULT,
) -> tuple[httpx.Response | None, float | None, LLMError | None]:
    try:
        with suppress_sdk_logs(log_prefixes, log_level):
            resp = http.post(
                url,
                json=payload,
                headers=headers,
                follow_redirects=False,
                timeout=timeout,
                auth=auth,
            )
    except (
        httpx.TimeoutException,
        httpx.NetworkError,
        httpx.RemoteProtocolError,
        TimeoutError,
        ConnectionError,
    ) as exc:
        return None, None, err_cls(f"{label} request failed ({type(exc).__name__}).")
    except httpx.HTTPError as exc:
        raise err_cls(
            f"{label} request failed due to HTTP client error ({type(exc).__name__})."
        ) from None
    st, suffix = resp.status_code, _error_code_suffix(resp)
    if st in (401, 403):
        raise auth_cls(
            f"{label} API rejected credentials (HTTP {st}) at {display_endpoint!r}. {auth_hint}{suffix}."
        )
    if 300 <= st < 400:
        raise err_cls(
            f"{label} endpoint {display_endpoint!r} returned an HTTP {st} redirect, which is blocked so request data is not forwarded to an undisclosed origin."
        )
    if st in (408, 409, 429) or st >= 500:
        return (
            None,
            parse_retry_after(resp.headers),
            err_cls(f"{label} request failed (HTTP {st}{suffix})."),
        )
    return resp, None, None


class OpenAICompatClient:
    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        model: str = DEFAULT_OPENAI_MODEL,
        timeout: float = 60.0,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_cap: float = 8.0,
        temperature: float | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_completion_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        if not (cleaned_model := model.strip()):
            raise LLMError("OpenAI model name must be a non-empty string.")
        validate_retry_params(timeout, max_retries, backoff_base, backoff_cap)
        clean_base_url, basic_auth = validate_and_split_base_url(
            resolve_effective_base_url(base_url)
        )
        if (raw_key := unwrap_api_key(api_key)) is None:
            raise LLMAuthenticationError(
                "OPENAI_API_KEY is missing. Set OPENAI_API_KEY in your environment or ~/.config/job-crawler/.env."
            )
        self._api_key, self._display_base_url, self._model = (
            SecretStr(raw_key),
            clean_base_url,
            cleaned_model,
        )
        self._timeout, self._max_retries, self._backoff_base, self._backoff_cap = (
            timeout,
            max_retries,
            backoff_base,
            backoff_cap,
        )
        self._temperature, self._sleep_fn, self._max_completion_tokens, self._reasoning_effort = (
            temperature,
            sleep_fn,
            max_completion_tokens,
            reasoning_effort,
        )
        kw: dict[str, Any] = {"timeout": timeout, "follow_redirects": False}
        if basic_auth is not None:
            kw["auth"] = httpx.BasicAuth(*basic_auth)
        if transport is not None:
            kw["transport"] = transport
        self._owned_http_client = httpx.Client(**kw)

    @classmethod
    def from_secrets(cls, secrets: SecretsConfig, **kwargs: Any) -> OpenAICompatClient:
        return cls(
            api_key=secrets.effective_llm_api_key(),
            base_url=secrets.effective_llm_base_url() or DEFAULT_OPENAI_BASE_URL,
            model=secrets.openai_model,
            **kwargs,
        )

    def close(self) -> None:
        self._owned_http_client.close()

    def __enter__(self) -> OpenAICompatClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str | None:
        return self._display_base_url

    @property
    def endpoint(self) -> str:
        return self._display_base_url

    def __repr__(self) -> str:
        return f"OpenAICompatClient(model={self._model!r}, base_url={self._display_base_url!r}, timeout={self._timeout!r}, max_retries={self._max_retries!r})"

    def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
        if not (isinstance(response_model, type) and issubclass(response_model, BaseModel)):
            raise TypeError("response_model must be a Pydantic BaseModel subclass.")
        base_msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        msgs, use_json, total, attempt = list(base_msgs), True, self._max_retries + 1, 0
        url = f"{self._display_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        def _retry(ra: float | None = None) -> bool:
            nonlocal attempt
            if attempt >= self._max_retries:
                return False
            if (d := compute_backoff(attempt, self._backoff_base, self._backoff_cap, ra)) > 0:
                self._sleep_fn(d)
            attempt += 1
            return True

        while attempt < total:
            body: dict[str, Any] = {"model": self._model, "messages": msgs}
            if self._max_completion_tokens is not None:
                body[
                    "max_tokens"
                    if urlsplit(self._display_base_url).hostname == "openrouter.ai"
                    else "max_completion_tokens"
                ] = self._max_completion_tokens
            if self._reasoning_effort:
                body["reasoning_effort"] = self._reasoning_effort
            if use_json:
                body["response_format"] = {"type": "json_object"}
            if self._temperature is not None:
                body["temperature"] = self._temperature

            resp, ra, retry_err = post_json_once(
                self._owned_http_client,
                url,
                body,
                headers,
                timeout=self._timeout,
                log_prefixes=("openai", "httpx", "httpcore"),
                log_level=logging.DEBUG,
                display_endpoint=self.endpoint,
                label="LLM",
            )
            if retry_err is not None:
                if _retry(ra):
                    continue
                raise LLMError(f"{retry_err} (after {total} attempt(s))") from None
            assert resp is not None
            st, suffix = resp.status_code, _error_code_suffix(resp)
            if (
                st == 400
                and use_json
                and any(t in resp.text.lower() for t in ("response_format", "json_object"))
            ):
                use_json = False
                continue
            if st != 200:
                raise LLMError(
                    f"LLM model {self._model!r} or endpoint {self.endpoint!r} was not found. Check OPENAI_MODEL and OPENAI_BASE_URL{suffix}."
                    if st == 404
                    else f"LLM API returned HTTP {st} for model {self._model!r}{suffix}."
                )
            try:
                decoded = _STRICT_JSON_DECODER.decode(resp.text)
            except (json.JSONDecodeError, ValueError, RecursionError):
                if _retry():
                    continue
                raise LLMResponseError(
                    f"LLM failed to return valid {response_model.__name__} JSON after {total} attempt(s): malformed JSON HTTP response."
                ) from None
            try:
                return response_model.model_validate(
                    extract_json_object(_extract_message_text(decoded))
                )
            except (LLMResponseError, ValidationError) as exc:
                if isinstance(exc, ValidationError):
                    fields = frozenset(response_model.model_fields)
                    detail = (
                        "; ".join(
                            f"{loc[0] if (loc := e.get('loc', ())) and isinstance(loc[0], str) and loc[0] in fields else 'schema'}: {e.get('type', 'validation_error')}"
                            for e in exc.errors(
                                include_url=False, include_context=False, include_input=False
                            )[:8]
                        )
                        or "schema validation failed"
                    )
                else:
                    detail = str(exc)
                if _retry():
                    msgs = [
                        *base_msgs,
                        {
                            "role": "user",
                            "content": f"Your previous response could not be parsed or failed schema validation ({detail[:400]}). Return ONLY a single valid JSON object matching the requested schema with no surrounding prose.",
                        },
                    ]
                    continue
                raise LLMResponseError(
                    f"LLM failed to return valid {response_model.__name__} JSON after {total} attempt(s): {detail}"
                ) from None
        raise LLMError("LLM completion failed unexpectedly.")
