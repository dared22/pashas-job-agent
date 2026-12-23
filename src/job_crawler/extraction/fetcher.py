"""Stage B HTTP posting fetcher with SSRF guards, shared deadlines, and bounded streaming."""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import threading
import time
import unicodedata
import zlib
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpcore
import httpx

from job_crawler.models import _FrozenModel
from job_crawler.sources._utils import (
    _BLOCK_TAGS,
    _SKIP_CONTENT_TAGS,
    DEFAULT_HTTP_TIMEOUT,
    DEFAULT_USER_AGENT,
    strip_html,
)

DEFAULT_MAX_PAGE_CHARS = 20_000
DEFAULT_MAX_RESPONSE_BYTES = 512_000
MAX_REDIRECTS = 5
DNSResolver = Callable[[str, int], Sequence[str]]

_FETCH_DEADLINE: ContextVar[float | None] = ContextVar("_FETCH_DEADLINE", default=None)
_FETCH_CLOCK: ContextVar[Callable[[], float]] = ContextVar("_FETCH_CLOCK", default=time.monotonic)

CLOSED_POSTING_PHRASES = (
    "no longer accepting applications",
    "position has been filled",
    "this position is closed",
    "position is closed",
    "position closed",
    "this job is closed",
    "job is closed",
    "job closed",
    "vacancy has closed",
    "vacancy closed",
    "role has been filled",
    "this role has been filled",
    "this job is no longer available",
    "job is no longer available",
    "this posting is no longer available",
    "posting is no longer available",
    "this position is no longer available",
    "this position is no longer open",
    "application deadline has passed",
    "applications are now closed",
    "applications are closed",
    "we are no longer hiring for this role",
    "sorry, this job is closed",
    "posting has expired",
    "this job has expired",
    "job has expired",
)
_NORWEGIAN_CLOSED_RE = re.compile(
    r"(?:^|[.!?:;\n]\s*)(?:beklager,\s*|obs:\s*)?(?:denne\s+)?"
    r"(annonsen er utløpt|stillingsannonsen er utløpt|søknadsfristen er utløpt|"
    r"fristen er utløpt|stillingen er besatt|denne annonsen er inaktiv)"
    r"(?=$|[.!?:;,\n]|\s+(?:og\s+kan\s+ikke|for\s+denne))",
    re.IGNORECASE,
)
AUTH_WALL_PHRASES = (
    "sign in to continue",
    "sign in to view",
    "sign in to apply",
    "log in to continue",
    "log in to view",
    "log in to your account",
    "please sign in",
    "please log in",
    "join linkedin",
    "create an account to view",
    "authentication required",
)
_AUTH_PATH_SEGMENTS = frozenset(
    {"login", "signin", "sign-in", "log-in", "auth", "sso", "oauth", "account"}
)
_GENERIC_INDEX_PATHS = frozenset(
    {
        "/",
        "/careers",
        "/career",
        "/jobs",
        "/open-positions",
        "/open-roles",
        "/positions",
        "/vacancies",
        "/search",
        "/404",
        "/not-found",
    }
)
_INDEX_LISTING_MARKERS = (
    "open positions",
    "open roles",
    "browse jobs",
    "filter by department",
    "filter by location",
    "view all jobs",
    "view all roles",
    "view all positions",
    "all open roles",
    "search jobs",
    "explore our culture",
)
_INDIVIDUAL_DESCRIPTION_CUES = (
    "responsibilities",
    "what you'll do",
    "what you will do",
    "qualifications",
    "requirements",
    "about the role",
    "about this role",
    "who you are",
    "your profile",
    "we are looking for",
    "apply for this job",
    "apply for this role",
    "about you",
    "you will",
    "join our",
    "salary",
    "compensation",
    "experience with",
    "working with",
    "building ",
    "build ",
    "develop ",
    "research ",
    "location:",
)
_ALLOWED_CONTENT_TYPES = frozenset(
    {"text/html", "application/xhtml+xml", "text/plain", "application/xml", "text/xml"}
)
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".localdomain")
_TITLE_STOPWORDS = frozenset(
    "the and for with from that this your our job jobs role position opening opportunity apply remote hybrid full time part".split()
)
_SHORT_DOMAIN_TOKENS = frozenset({"ai", "ml", "dl", "cv", "rl", "qa", "go", "js", "ts", "c#", "r"})
_JSON_LD_SCRIPT_RE = re.compile(
    r"""<script\b[^>]*type\s*=\s*["']application/ld\+json["'][^>]*>(.*?)</script>""",
    re.IGNORECASE | re.DOTALL,
)
_SITE_CHROME_TAGS = frozenset({"nav", "header", "footer"})
_CONTENT_SCOPE_TAGS = frozenset({"main", "article"})
_REQ_ID_RE = re.compile(
    r"(?:^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$|(?<!\d)\d{2,}(?!\d))",
    re.IGNORECASE,
)
_CLOSURE_PATH_SEGMENTS = frozenset(
    {
        "closed",
        "expired",
        "filled",
        "job-closed",
        "no-longer-available",
        "not-found",
        "unavailable",
        "error",
        "404",
    }
)
_GENERIC_SLUG_SEGMENTS = frozenset(
    {
        "",
        "job",
        "jobs",
        "career",
        "careers",
        "position",
        "positions",
        "role",
        "roles",
        "apply",
        "view",
        "detail",
        "details",
        "posting",
        "postings",
    }
)
_JOB_POSTING_TYPES = frozenset(
    {
        "jobposting",
        "schema:jobposting",
        "http://schema.org/jobposting",
        "https://schema.org/jobposting",
    }
)
_REQ_ID_KEYS = frozenset(
    {"id", "jobid", "job_id", "gh_jid", "currentjobid", "req", "reqid", "finnkode"}
)


class FetchedPage(_FrozenModel):
    url: str
    final_url: str | None = None
    status_code: int | None = None
    ok: bool = False
    text: str = ""
    truncated: bool = False
    is_closed: bool = False
    closed_phrase: str | None = None
    is_auth_wall: bool = False
    auth_wall_reason: str | None = None
    has_job_posting_schema: bool = False
    job_posting_count: int = 0
    structured_title: str | None = None
    structured_location: str | None = None
    structured_country: str | None = None
    structured_url: str | None = None
    main_text: str = ""
    main_block_text: str = ""
    block_text: str = ""
    error: str | None = None


def is_public_ip(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not any(
        (
            ip.is_private,
            ip.is_loopback,
            ip.is_link_local,
            ip.is_multicast,
            ip.is_reserved,
            ip.is_unspecified,
        )
    )


def _default_dns_resolver(hostname: str, port: int) -> list[str]:
    return list(
        dict.fromkeys(
            str(info[4][0])
            for info in socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
            if info[4]
        )
    )


def _resolve_with_deadline(
    resolve_fn: DNSResolver, hostname: str, port: int, *, timeout: float | None
) -> list[str]:
    if timeout is None:
        return list(resolve_fn(hostname, port))
    if timeout <= 0:
        raise TimeoutError(f"Fetch time budget exceeded before resolving {hostname!r}")
    out, err, done = [], [], threading.Event()

    def _worker() -> None:
        try:
            out.append(list(resolve_fn(hostname, port)))
        except BaseException as exc:  # pragma: no cover
            err.append(exc)
        finally:
            done.set()

    threading.Thread(target=_worker, daemon=True).start()
    if not done.wait(timeout=timeout):
        raise TimeoutError(f"DNS resolution timed out for {hostname!r}")
    if err:
        raise err[0]
    return out[0] if out else []


def verify_public_host(
    hostname: str, port: int, *, resolver: DNSResolver | None = None, timeout: float | None = None
) -> list[str]:
    if not (cleaned := hostname.rstrip(".").lower()):
        raise ValueError("Hostname must be non-empty")
    try:
        ipaddress.ip_address(cleaned)
    except ValueError:
        pass
    else:
        if not is_public_ip(cleaned):
            raise ValueError(f"Blocked non-public destination IP: {cleaned}")
        return [cleaned]
    try:
        raw_ips = _resolve_with_deadline(
            resolver or _default_dns_resolver, cleaned, port, timeout=timeout
        )
    except (TimeoutError, OSError) as exc:
        raise ValueError(
            str(exc)
            if isinstance(exc, TimeoutError)
            else f"DNS resolution failed for {cleaned!r}: {exc}"
        ) from exc
    if not raw_ips:
        raise ValueError(f"DNS resolution returned no addresses for {cleaned!r}")
    validated: list[str] = []
    for raw in raw_ips:
        ip_str = str(raw).strip()
        if not is_public_ip(ip_str):
            raise ValueError(f"Blocked non-public resolved IP {ip_str!r} for host {cleaned!r}")
        if ip_str not in validated:
            validated.append(ip_str)
    return validated


def _remaining_timeout(
    deadline: float | None,
    clock: Callable[[], float],
    timeout: float | None,
    err_cls: type[httpcore.TimeoutException],
) -> float | None:
    if deadline is None:
        return timeout
    if (rem := deadline - clock()) <= 0:
        raise err_cls("Fetch time budget exceeded")
    return min(timeout, rem) if timeout is not None else rem


class _DeadlineNetworkStream(httpcore.NetworkStream):
    def __init__(self, inner: httpcore.NetworkStream) -> None:
        self._inner = inner

    def _to(self, timeout: float | None, err_cls: type[httpcore.TimeoutException]) -> float | None:
        return _remaining_timeout(_FETCH_DEADLINE.get(), _FETCH_CLOCK.get(), timeout, err_cls)

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self._inner.read(max_bytes, timeout=self._to(timeout, httpcore.ReadTimeout))

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self._inner.write(buffer, timeout=self._to(timeout, httpcore.WriteTimeout))

    def close(self) -> None:
        self._inner.close()

    def start_tls(
        self, ssl_context: Any, server_hostname: str | None = None, timeout: float | None = None
    ) -> httpcore.NetworkStream:
        return _DeadlineNetworkStream(
            self._inner.start_tls(
                ssl_context,
                server_hostname=server_hostname,
                timeout=self._to(timeout, httpcore.ConnectTimeout),
            )
        )

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _PublicOnlyNetworkBackend(httpcore.SyncBackend):
    def __init__(self, *, resolver: DNSResolver | None = None) -> None:
        super().__init__()
        self._resolver = resolver

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: object = None,
    ) -> httpcore.NetworkStream:
        clock, deadline = _FETCH_CLOCK.get(), _FETCH_DEADLINE.get()
        if deadline is None and timeout is not None:
            deadline = clock() + max(0.001, float(timeout))
        try:
            ips = verify_public_host(
                host,
                port,
                resolver=self._resolver,
                timeout=_remaining_timeout(deadline, clock, timeout, httpcore.ConnectTimeout),
            )
        except httpcore.ConnectTimeout:
            raise
        except ValueError as exc:
            err_cls = (
                httpcore.ConnectTimeout
                if ("timed out" in str(exc).lower() or "budget exceeded" in str(exc).lower())
                else httpcore.ConnectError
            )
            raise err_cls(str(exc)) from exc
        last_exc: Exception | None = None
        for ip in ips:
            try:
                return _DeadlineNetworkStream(
                    super().connect_tcp(
                        ip,
                        port,
                        timeout=_remaining_timeout(
                            deadline, clock, timeout, httpcore.ConnectTimeout
                        ),
                        local_address=local_address,
                        socket_options=socket_options,
                    )
                )  # type: ignore[arg-type]
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc


class PublicOnlyHTTPTransport(httpx.HTTPTransport):
    def __init__(self, *, resolver: DNSResolver | None = None, verify: bool = True) -> None:
        super().__init__(verify=verify, trust_env=False)
        self._pool = httpcore.ConnectionPool(
            ssl_context=httpx.create_ssl_context(verify=verify, trust_env=False),
            network_backend=_PublicOnlyNetworkBackend(resolver=resolver),
        )


def build_safe_fetch_client(
    *, timeout: float = DEFAULT_HTTP_TIMEOUT, dns_resolver: DNSResolver | None = None
) -> httpx.Client:
    return httpx.Client(
        timeout=timeout,
        headers={"User-Agent": DEFAULT_USER_AGENT, "Accept-Encoding": "identity"},
        follow_redirects=False,
        trust_env=False,
        transport=PublicOnlyHTTPTransport(resolver=dns_resolver),
    )


def validate_fetch_url(url: str) -> str:
    if not isinstance(url, str):
        raise ValueError("URL must be a string")
    if not (stripped := url.strip()) or any(ch.isspace() or ord(ch) < 32 for ch in stripped):
        raise ValueError(f"Invalid URL: {url!r}")
    try:
        parts = urlsplit(stripped)
        _ = parts.port
        httpx.URL(stripped)
    except (ValueError, httpx.InvalidURL) as exc:
        raise ValueError(f"Malformed URL: {url!r}") from exc
    if parts.scheme.lower() not in {"http", "https"}:
        raise ValueError(
            f"Unsupported URL scheme {parts.scheme!r}: only http and https are allowed"
        )
    if parts.username is not None or parts.password is not None:
        raise ValueError("URLs with embedded credentials are not allowed")
    if not (host := (parts.hostname or "").rstrip(".").lower()):
        raise ValueError(f"URL is missing a hostname: {url!r}")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if (
            host == "localhost"
            or any(host.endswith(s) for s in _BLOCKED_HOST_SUFFIXES)
            or "." not in host
        ):
            raise ValueError(f"Blocked non-public or local hostname: {host!r}") from None
    else:
        if not is_public_ip(host):
            raise ValueError(f"Blocked non-public IP address: {host!r}")
    return stripped


class _SinglePassHTMLParser(HTMLParser):
    """Collect flat text, full block text, chrome-stripped block text, and closure text in one pass."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._flat_skip = self._content_depth = self._pre_depth = 0
        self._skip: list[str] = []
        self._chrome: list[str] = []
        self._flat: list[str] = []
        self._all: list[str] = []
        self._main: list[str] = []
        self._closure: list[str] = []

    def _emit_break(self, tag: str) -> None:
        if tag in _BLOCK_TAGS:
            self._all.append("\n")
            if not self._chrome:
                self._main.append("\n")
                self._closure.append(" " if tag == "br" else "\n")

    def _handle_tag(self, tag: str, *, is_end: bool) -> None:
        t = tag.lower()
        if t in _SKIP_CONTENT_TAGS:
            self._flat_skip = max(0, self._flat_skip - 1) if is_end else self._flat_skip + 1
            if not is_end:
                self._skip.append(t)
                return
        elif self._flat_skip == 0 and t in _BLOCK_TAGS:
            self._flat.append(" ")
        if self._skip:
            if t == self._skip[-1]:
                self._skip.pop() if is_end else self._skip.append(t)
            return
        if self._chrome or (not is_end and t in _SITE_CHROME_TAGS and self._content_depth == 0):
            if is_end:
                if t == self._chrome[-1]:
                    self._chrome.pop()
            elif not self._chrome or t == self._chrome[-1]:
                self._chrome.append(t)
            if t in _BLOCK_TAGS:
                self._all.append("\n")
            return
        delta = -1 if is_end else 1
        self._content_depth = max(0, self._content_depth + delta * int(t in _CONTENT_SCOPE_TAGS))
        self._pre_depth = max(0, self._pre_depth + delta * int(t == "pre"))
        self._emit_break(t)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._handle_tag(tag, is_end=False)

    def handle_endtag(self, tag: str) -> None:
        self._handle_tag(tag, is_end=True)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if self._flat_skip == 0 and t in _BLOCK_TAGS:
            self._flat.append(" ")
        if not self._skip:
            self._emit_break(t)

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._flat_skip == 0:
            self._flat.append(data)
        if not self._skip:
            self._all.append(data)
            if not self._chrome:
                self._main.append(data)
                self._closure.append(
                    re.sub(r"[\r\n]+", " ", data) if self._pre_depth == 0 else data
                )

    def results(self) -> tuple[str, str, str, str]:
        fmt = lambda parts: "\n".join(
            c for ln in "".join(parts).splitlines() if (c := re.sub(r"\s+", " ", ln).strip())
        )
        return (
            re.sub(r"\s+", " ", "".join(self._flat)).strip(),
            fmt(self._all),
            fmt(self._main),
            fmt(self._closure),
        )


def _parse_html_single_pass(raw_html: str) -> tuple[str, str, str, str]:
    parser = _SinglePassHTMLParser()
    parser.feed(raw_html)
    parser.close()
    return parser.results()


html_to_text = strip_html


def detect_closed_posting(text: str) -> str | None:
    if not text:
        return None
    lowered = re.sub(r"\s+", " ", text).lower()
    if match := next((p for p in CLOSED_POSTING_PHRASES if p in lowered), None):
        return match
    lines = "\n".join(re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()).strip()
    return m.group(1).lower() if (m := _NORWEGIAN_CLOSED_RE.search(lines)) else None


def detect_auth_wall(text: str, *, final_url: str | None = None) -> str | None:
    if final_url:
        try:
            if {s.lower() for s in urlsplit(final_url).path.split("/") if s} & _AUTH_PATH_SEGMENTS:
                return f"redirected to authentication path: {final_url}"
        except ValueError:
            pass
    if text and (
        phrase := next(
            (p for p in AUTH_WALL_PHRASES if p in re.sub(r"\s+", " ", text).lower()), None
        )
    ):
        return f"authentication wall phrase: {phrase}"
    return None


def _extract_location_from_jsonld(raw_loc: Any) -> tuple[str | None, str | None]:
    if isinstance(raw_loc, str) and raw_loc.strip():
        return raw_loc.strip(), None
    if isinstance(raw_loc, list):
        pairs = [_extract_location_from_jsonld(item) for item in raw_loc]
        locs, countries = [l for l, _ in pairs if l], list(dict.fromkeys(c for _, c in pairs if c))
        return ("; ".join(locs) or None), (countries[0] if len(countries) == 1 else None)
    if isinstance(raw_loc, dict):
        if isinstance(addr := raw_loc.get("address"), dict):
            rc = addr.get("addressCountry")
            ctry = (
                rc.strip()
                if isinstance(rc, str)
                else rc.get("name", "").strip()
                if isinstance(rc, dict) and isinstance(rc.get("name"), str)
                else ""
            ) or None
            fields = [
                str(addr[k]).strip()
                for k in ("addressLocality", "addressRegion")
                if isinstance(addr.get(k), str) and addr[k].strip()
            ] + ([ctry] if ctry else [])
            return (", ".join(fields) or None), ctry
        if isinstance(addr, str) and addr.strip():
            return addr.strip(), None
        if isinstance(name := raw_loc.get("name"), str) and name.strip():
            return name.strip(), None
    return None, None


def _extract_job_posting_schema(
    raw_html: str,
) -> tuple[int, str | None, str | None, str | None, str | None]:
    def _walk(node: Any, depth: int = 0) -> list[dict[str, Any]]:
        if depth > 16:
            return []
        if isinstance(node, dict):
            return [
                node,
                *(
                    o
                    for v in node.values()
                    if isinstance(v, (dict, list))
                    for o in _walk(v, depth + 1)
                ),
            ]
        return (
            [o for item in node if isinstance(item, (dict, list)) for o in _walk(item, depth + 1)]
            if isinstance(node, list)
            else []
        )

    postings: list[dict[str, Any]] = []
    for match in _JSON_LD_SCRIPT_RE.finditer(raw_html):
        if not (block := match.group(1).strip()):
            continue
        try:
            parsed = json.loads(block)
        except ValueError:
            continue
        for obj in _walk(parsed):
            rt = obj.get("@type")
            types = (
                [rt]
                if isinstance(rt, str)
                else ([t for t in rt if isinstance(t, str)] if isinstance(rt, list) else [])
            )
            if any(t.strip().lower().rstrip("/") in _JOB_POSTING_TYPES for t in types):
                postings.append(obj)
    if len(postings) != 1:
        return len(postings), None, None, None, None
    obj = postings[0]
    title = (
        rt.strip()
        if isinstance(rt := obj.get("title") or obj.get("name"), str) and rt.strip()
        else None
    )
    loc, ctry = _extract_location_from_jsonld(obj.get("jobLocation"))
    return (
        1,
        title,
        loc,
        ctry,
        (ru.strip() if isinstance(ru := obj.get("url"), str) and ru.strip() else None),
    )


def _meaningful_title_tokens(title: str) -> list[str]:
    norm = unicodedata.normalize("NFC", title or "").lower()
    return list(
        dict.fromkeys(
            tok
            for tok in re.findall(r"(?:[^\W_]|[+#-])+", norm)
            if tok not in _TITLE_STOPWORDS
            and any(ch.isalnum() for ch in tok)
            and (len(tok) >= 3 or tok in _SHORT_DOMAIN_TOKENS)
        )
    )


def _count_token_matches(tokens: list[str], lowered_text: str) -> int:
    norm = unicodedata.normalize("NFC", lowered_text)
    return sum(
        bool(
            re.search(
                f"{r'(?<!\w)' if tok[0].isalnum() else ''}{re.escape(tok)}{r'(?!\w)' if tok[-1].isalnum() else ''}",
                norm,
            )
        )
        for tok in tokens
    )


def _normalized_host_path(raw_url: str | None) -> tuple[str, str] | None:
    if not raw_url:
        return None
    try:
        parts = urlsplit(raw_url.strip())
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    return (host, re.sub(r"/{2,}", "/", parts.path).rstrip("/") or "/") if host else None


def _extract_requisition_ids(raw_url: str) -> set[str]:
    try:
        parts = urlsplit(raw_url.strip())
    except ValueError:
        return set()
    ids = {
        m.group(0).lower()
        for seg in parts.path.split("/")
        if seg.strip()
        for m in _REQ_ID_RE.finditer(seg.strip())
    }
    for pair in parts.query.split("&") if parts.query else ():
        k, sep, v = pair.partition("=")
        if sep and k.lower() in _REQ_ID_KEYS and v.strip():
            ids.add(v.strip().lower())
    return ids


def is_same_posting_redirect(
    initial_url: str, final_url: str | None, *, structured_url: str | None = None
) -> bool:
    if not final_url:
        return True
    init_hp, final_hp = _normalized_host_path(initial_url), _normalized_host_path(final_url)
    if init_hp is None or final_hp is None:
        return False
    init_ids, final_ids = _extract_requisition_ids(initial_url), _extract_requisition_ids(final_url)
    if init_ids:
        if not (init_ids & final_ids) or (
            final_ids and not (init_ids >= final_ids or final_ids >= init_ids)
        ):
            return False
    elif final_ids and init_hp == final_hp:
        return False
    if init_hp == final_hp:
        return True
    final_path = final_hp[1].lower()
    final_segs = [s for s in final_path.split("/") if s]
    if final_path in _GENERIC_INDEX_PATHS or (
        set(final_segs) & (_AUTH_PATH_SEGMENTS | _CLOSURE_PATH_SEGMENTS)
    ):
        return False
    if init_ids or (structured_url and _normalized_host_path(structured_url) == final_hp):
        return True
    init_segs = [s for s in init_hp[1].lower().split("/") if s]
    return (
        init_hp[0] == final_hp[0]
        and bool(leaf := (init_segs[-1] if init_segs else ""))
        and leaf not in _GENERIC_SLUG_SEGMENTS
        and leaf in final_segs
    )


def is_index_or_listing_page(
    *,
    main_text: str,
    initial_url: str = "",
    final_url: str | None = None,
    job_posting_count: int = 0,
) -> bool:
    if job_posting_count > 1:
        return True
    if (
        (target := (final_url or initial_url))
        and (hp := _normalized_host_path(target))
        and hp[1].lower() in _GENERIC_INDEX_PATHS
    ):
        return True
    return any(m in re.sub(r"\s+", " ", main_text or "").lower() for m in _INDEX_LISTING_MARKERS)


def is_likely_posting_page(
    text: str,
    *,
    lead_title: str,
    lead_company: str = "",
    initial_url: str = "",
    final_url: str | None = None,
    has_job_posting_schema: bool = False,
    job_posting_count: int = 0,
    structured_title: str | None = None,
    structured_url: str | None = None,
    main_text: str | None = None,
) -> bool:
    if not (cleaned := text.strip()):
        return False
    idx_text = main_text if main_text is not None else cleaned
    if detect_auth_wall(idx_text, final_url=final_url) or is_index_or_listing_page(
        main_text=idx_text,
        initial_url=initial_url,
        final_url=final_url,
        job_posting_count=job_posting_count,
    ):
        return False
    if not (tokens := _meaningful_title_tokens(lead_title)):
        return False
    req = len(tokens) if len(tokens) <= 2 else max(2, (len(tokens) + 1) // 2)
    if has_job_posting_schema and job_posting_count == 1:
        if not structured_title or _count_token_matches(tokens, structured_title.lower()) < req:
            return False
        if structured_url and (sid := _normalized_host_path(structured_url)):
            pids = {
                p
                for p in (_normalized_host_path(final_url), _normalized_host_path(initial_url))
                if p
            }
            if pids and sid not in pids:
                return False
        return True
    lowered = re.sub(r"\s+", " ", idx_text).lower()
    return _count_token_matches(tokens, lowered) >= req and any(
        cue in lowered for cue in _INDIVIDUAL_DESCRIPTION_CUES
    )


def _stream_bounded_body(
    response: httpx.Response, *, byte_limit: int, deadline: float, clock: Callable[[], float]
) -> tuple[bytes, bool, str | None]:
    new_dec = lambda e: zlib.decompressobj(16 + zlib.MAX_WBITS if e == "gzip" else zlib.MAX_WBITS)
    enc = (response.headers.get("content-encoding") or "").strip().lower()
    if enc and enc not in {"identity", "gzip", "deflate"}:
        return b"", False, f"Unsupported compressed content-encoding: {enc}"
    dec = new_dec(enc) if enc in {"gzip", "deflate"} else None
    budget_msg = "Fetch time budget exceeded while streaming body"
    if response.is_stream_consumed:
        if clock() >= deadline:
            return b"", False, budget_msg
        data = response.content
        return (data[:byte_limit], True, None) if len(data) > byte_limit else (data, False, None)

    buf, truncated, raw_iter = bytearray(), False, response.iter_raw()
    while not truncated:
        if clock() >= deadline:
            return b"", False, budget_msg
        if (chunk := next(raw_iter, None)) is None:
            break
        if clock() >= deadline:
            return b"", False, budget_msg
        if not chunk:
            continue
        if dec is None:
            room = byte_limit - len(buf)
            truncated = len(chunk) > room
            buf.extend(chunk[: max(0, room)] if truncated else chunk)
        else:
            pending = chunk
            try:
                while pending and not truncated:
                    if clock() >= deadline:
                        return b"", False, budget_msg
                    room = byte_limit - len(buf)
                    out = dec.decompress(pending, max(1, room))
                    if room <= 0:
                        truncated = bool(out or dec.unconsumed_tail)
                    else:
                        buf.extend(out)
                        truncated = bool(dec.unconsumed_tail)
                    pending, dec = (
                        (dec.unused_data, new_dec(enc))
                        if (not truncated and dec.eof and dec.unused_data)
                        else (b"", dec)
                    )
            except zlib.error as exc:
                return b"", False, f"Invalid compressed response body: {exc}"

    if dec is not None and not truncated:
        if clock() >= deadline:
            return b"", False, "Fetch time budget exceeded while finishing body"
        if not dec.eof:
            return b"", False, "Incomplete compressed response stream (missing end marker)"
        try:
            room = byte_limit - len(buf)
            flushed = dec.flush(max(1, room))
            truncated = (
                bool(flushed)
                if room <= 0
                else (buf.extend(flushed) or (len(buf) >= byte_limit and bool(dec.unconsumed_tail)))
            )
        except zlib.error as exc:
            return b"", False, f"Invalid compressed response tail: {exc}"
    return bytes(buf), truncated, None


def _has_unmounted_transport(client: httpx.Client | None, transport_cls: type) -> bool:
    return (
        client is not None
        and isinstance(getattr(client, "_transport", None), transport_cls)
        and not getattr(client, "_mounts", None)
    )


def fetch_posting_page(
    url: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    max_chars: int = DEFAULT_MAX_PAGE_CHARS,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_redirects: int = MAX_REDIRECTS,
    dns_resolver: DNSResolver | None = None,
    time_fn: Callable[[], float] | None = None,
) -> FetchedPage:
    """Fetch a job posting URL with SSRF protection, shared deadline, and bounded streaming."""
    try:
        current_url = validate_fetch_url(url)
    except ValueError as exc:
        return FetchedPage(url=str(url), ok=False, error=str(exc))
    fail = lambda error, *, status_code=None, is_closed=False: FetchedPage(
        url=url,
        final_url=current_url,
        status_code=status_code,
        ok=False,
        is_closed=is_closed,
        error=error,
    )
    clock = time_fn or time.monotonic
    deadline, byte_limit = clock() + max(0.001, float(timeout)), max(1, int(max_bytes))
    is_mock = _has_unmounted_transport(client, httpx.MockTransport)
    use_supplied = is_mock or (
        _has_unmounted_transport(client, PublicOnlyHTTPTransport) and dns_resolver is None
    )
    client_cm = (
        nullcontext(client)
        if (use_supplied and client is not None)
        else build_safe_fetch_client(timeout=timeout, dns_resolver=dns_resolver)
    )

    body_bytes, body_truncated, content_type, resp_enc = b"", False, "", None
    dl_tok, clk_tok = _FETCH_DEADLINE.set(deadline), _FETCH_CLOCK.set(clock)
    try:
        with client_cm as http_client:
            for hop in range(max_redirects + 1):
                if (rem := deadline - clock()) <= 0:
                    return fail("Fetch time budget exceeded")
                if is_mock and dns_resolver is not None:
                    p = urlsplit(current_url)
                    try:
                        verify_public_host(
                            p.hostname or "",
                            p.port or (443 if p.scheme.lower() == "https" else 80),
                            resolver=dns_resolver,
                            timeout=rem,
                        )
                    except ValueError as exc:
                        return fail(str(exc))
                hop_to = httpx.Timeout(rem, connect=rem, read=rem, write=rem, pool=rem)
                try:
                    with http_client.stream(
                        "GET",
                        current_url,
                        headers={"Accept-Encoding": "identity"},
                        follow_redirects=False,
                        timeout=hop_to,
                    ) as resp:
                        if clock() >= deadline:
                            return fail("Fetch time budget exceeded waiting for headers")
                        if (
                            stream := resp.extensions.get("network_stream")
                        ) is not None and hasattr(stream, "get_extra_info"):
                            addr = stream.get_extra_info("server_addr")
                            if isinstance(addr, tuple) and addr and not is_public_ip(str(addr[0])):
                                return fail(
                                    f"Blocked non-public connected peer IP: {addr[0]}",
                                    status_code=resp.status_code,
                                )
                        if resp.status_code in {301, 302, 303, 307, 308}:
                            if not (loc := resp.headers.get("location")):
                                return fail(
                                    f"Redirect HTTP {resp.status_code} missing Location header",
                                    status_code=resp.status_code,
                                )
                            if hop >= max_redirects:
                                return fail(
                                    f"Too many redirects (>{max_redirects})",
                                    status_code=resp.status_code,
                                )
                            try:
                                current_url = validate_fetch_url(urljoin(current_url, loc.strip()))
                            except (ValueError, httpx.InvalidURL) as exc:
                                return fail(
                                    f"Unsafe redirect target: {exc}", status_code=resp.status_code
                                )
                            continue
                        if resp.status_code != 200:
                            return fail(
                                f"Non-200 HTTP status: {resp.status_code}",
                                status_code=resp.status_code,
                                is_closed=resp.status_code in {404, 410},
                            )
                        content_type = resp.headers.get("content-type", "")
                        if (
                            mime := content_type.split(";", 1)[0].strip().lower()
                        ) and mime not in _ALLOWED_CONTENT_TYPES:
                            return fail(
                                f"Unsupported content-type: {content_type}", status_code=200
                            )
                        resp_enc = resp.encoding
                        body_bytes, body_truncated, stream_err = _stream_bounded_body(
                            resp, byte_limit=byte_limit, deadline=deadline, clock=clock
                        )
                        if stream_err is not None:
                            return fail(stream_err, status_code=200)
                        break
                except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
                    return fail(f"HTTP fetch error: {exc}")
    finally:
        _FETCH_DEADLINE.reset(dl_tok)
        _FETCH_CLOCK.reset(clk_tok)

    mime = content_type.split(";", 1)[0].strip().lower()
    jp_count, s_title, s_loc, s_ctry, s_url = 0, None, None, None, None
    try:
        try:
            raw_body = body_bytes.decode(resp_enc or "utf-8", errors="replace")
        except (LookupError, UnicodeError):
            raw_body = body_bytes.decode("utf-8", errors="replace")
        if mime == "text/plain":
            cleaned = main_text = re.sub(r"\s+", " ", raw_body).strip()
            block_text = main_block = closure_block = "\n".join(
                re.sub(r"\s+", " ", ln).strip() for ln in raw_body.splitlines() if ln.strip()
            )
        else:
            jp_count, s_title, s_loc, s_ctry, s_url = _extract_job_posting_schema(raw_body)
            cleaned, block_text, main_block, closure_block = _parse_html_single_pass(raw_body)
            main_text = re.sub(r"\s+", " ", main_block).strip()
    except Exception as exc:
        return fail(f"HTML decode/parse failed: {exc}", status_code=200)

    clip = lambda s: s[:max_chars].rstrip() if max_chars > 0 and len(s) > max_chars else s
    char_trunc = max_chars > 0 and len(cleaned) > max_chars
    cleaned, block_text, main_block, closure_block, main_text = map(
        clip, (cleaned, block_text, main_block, closure_block, main_text)
    )
    closed_phrase, auth_reason = (
        detect_closed_posting(closure_block),
        detect_auth_wall(main_text, final_url=current_url),
    )
    return FetchedPage(
        url=url,
        final_url=current_url,
        status_code=200,
        ok=True,
        text=cleaned,
        truncated=body_truncated or char_trunc,
        is_closed=closed_phrase is not None,
        closed_phrase=closed_phrase,
        is_auth_wall=auth_reason is not None,
        auth_wall_reason=auth_reason,
        has_job_posting_schema=(jp_count == 1),
        job_posting_count=jp_count,
        structured_title=s_title,
        structured_location=s_loc,
        structured_country=s_ctry,
        structured_url=s_url,
        main_text=main_text,
        main_block_text=main_block,
        block_text=block_text,
    )
