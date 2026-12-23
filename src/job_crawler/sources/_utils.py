"""Shared helpers for discovery source adapters: HTML stripping, geo inference, URL/date parsing, and JSON fetch."""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime, timezone
from html.parser import HTMLParser
from importlib import resources
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from job_crawler.models._types import VALID_COUNTRY_CODES, normalize_country_code
from job_crawler.models.config import CandidateProfile, SourceStatus

DEFAULT_HTTP_TIMEOUT = 20.0
DEFAULT_USER_AGENT = "job-crawler/0.1 (+https://github.com/job-crawler)"
BLOCKED_HTTP_STATUSES = frozenset({401, 403, 429})
TRACKING_QUERY_PARAMS = frozenset(
    "fbclid gclid gh_src ref referrer source trk trackingid utm_campaign utm_content utm_medium utm_source utm_term".split()
)
_SKIP_CONTENT_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
_BLOCK_TAGS = frozenset(
    "address article aside blockquote br dd div dl dt figcaption figure footer h1 h2 h3 h4 h5 h6 header hr li main nav ol p pre section table td th tr ul".split()
)
_BOARD_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SEGMENT_SPLIT_RE = re.compile(r"[,;/|()]+")

_GEO = json.loads(
    resources.files("job_crawler.config.data")
    .joinpath("geo_lookup.json")
    .read_text(encoding="utf-8")
)
_compile_geo = lambda mapping: tuple(
    (re.compile(rf"(?<!\w){re.escape(p)}(?!\w)", re.IGNORECASE), c)
    for p, c in sorted(((p, c) for c, ps in mapping.items() for p in ps), key=lambda x: -len(x[0]))
)
_COUNTRY_PATTERNS = _compile_geo(_GEO["country_phrases"])
_CITY_PATTERNS = _compile_geo(_GEO["cities"])
_US_ONLY_STATES = frozenset(_GEO["us_only_states"])
_AMBIGUOUS_STATES = frozenset(_GEO["ambiguous_states"])
_ISO3_CODES: dict[str, str] = _GEO["iso3"]
COUNTRY_NAMES: dict[str, str] = _GEO["country_names"]


class _TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if (t := tag.lower()) in _SKIP_CONTENT_TAGS:
            self._skip += 1
        elif self._skip == 0 and t in _BLOCK_TAGS:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if (t := tag.lower()) in _SKIP_CONTENT_TAGS:
            self._skip = max(0, self._skip - 1)
        elif self._skip == 0 and t in _BLOCK_TAGS:
            self._parts.append(" ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip == 0 and tag.lower() in _BLOCK_TAGS:
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", "".join(self._parts)).strip()


def strip_html(raw: str | None, *, unescape_first: bool = False) -> str:
    if not raw:
        return ""
    parser = _TextHTMLParser()
    parser.feed(html.unescape(raw) if unescape_first else raw)
    parser.close()
    return parser.get_text()


def clean_text(value: object) -> str:
    return "" if value is None else re.sub(r"\s+", " ", str(value)).strip()


def is_safe_http_url(url: str | None) -> bool:
    if (
        not isinstance(url, str)
        or not (s := url.strip())
        or any(ch.isspace() or ord(ch) < 32 for ch in s)
    ):
        return False
    try:
        p = urlsplit(s)
    except ValueError:
        return False
    return p.scheme.lower() in {"http", "https"} and bool(p.hostname)


def strip_tracking_params(url: str) -> str:
    p = urlsplit(url.strip())
    pairs = sorted(
        (k, v)
        for k, v in parse_qsl(p.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_PARAMS and not k.lower().startswith("utm_")
    )
    return urlunsplit((p.scheme.lower(), p.netloc, p.path, urlencode(pairs), ""))


def is_safe_board_slug(slug: str) -> bool:
    return bool(slug) and ".." not in slug and bool(_BOARD_SLUG_RE.fullmatch(slug))


def http_client_cm(
    client: httpx.Client | None, timeout: float = DEFAULT_HTTP_TIMEOUT
) -> AbstractContextManager[httpx.Client]:
    return (
        nullcontext(client)
        if client is not None
        else httpx.Client(
            timeout=timeout, headers={"User-Agent": DEFAULT_USER_AGENT}, follow_redirects=True
        )
    )


def classify_http_status(status_code: int) -> SourceStatus:
    return "blocked" if status_code in BLOCKED_HTTP_STATUSES else "error"


def fetch_json(
    client: httpx.Client,
    url: str,
    *,
    label: str,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    follow_redirects: bool | None = None,
) -> tuple[Any, SourceStatus | None, str | None, int | None]:
    kw = {
        k: v
        for k, v in (
            ("params", params),
            ("headers", headers),
            ("follow_redirects", follow_redirects),
        )
        if v is not None
    }
    try:
        resp = client.get(url, **kw)
    except httpx.HTTPError as exc:
        return None, "error", f"{label} request failed: {exc}", None
    if resp.status_code != 200:
        return (
            None,
            classify_http_status(resp.status_code),
            f"{label} returned HTTP {resp.status_code}",
            resp.status_code,
        )
    try:
        return resp.json(), None, None, 200
    except ValueError as exc:
        return None, "error", f"Invalid JSON from {label}: {exc}", 200


def parse_iso_datetime(value: object) -> datetime | None:
    if not value or not (text := str(value).strip()):
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = datetime.strptime(text, "%Y-%m-%d")
        except ValueError:
            return None
    try:
        return (
            parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
        ).astimezone(timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def parse_epoch_timestamp(
    value: object, *, ms_threshold: float = 1e10, inclusive: bool = False
) -> datetime | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        num = float(value)
        if not math.isfinite(num) or num <= 0:
            return None
        is_ms = (abs(num) >= ms_threshold) if inclusive else (num > ms_threshold)
        return datetime.fromtimestamp(num / 1000.0 if is_ms else num, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def try_normalize_country(value: object) -> str | None:
    if not isinstance(value, str) or not (cleaned := value.strip()):
        return None
    try:
        return normalize_country_code(cleaned, strict=True)
    except ValueError:
        return None


def infer_country(
    location: str | None,
    *,
    default_country: str | None = None,
    preferred_countries: Sequence[str] = (),
) -> str | None:
    default_code = try_normalize_country(default_country)
    if not location or not (text := location.strip()):
        return default_code
    if (exact := try_normalize_country(text)) is not None:
        return exact
    country_m = [(m.start(), c) for p, c in _COUNTRY_PATTERNS if (m := p.search(text))]
    city_m = [(m.start(), c) for p, c in _CITY_PATTERNS if (m := p.search(text))]
    unambig_m: list[tuple[int, str]] = []
    ambig_m: list[tuple[int, str]] = []
    pos = 0
    for seg in _SEGMENT_SPLIT_RE.split(text):
        tok = seg.strip()
        if tok.startswith("US-") and len(tok) >= 4:
            unambig_m.append((pos, "US"))
        elif len(tok) == 3 and tok.isascii() and tok.isupper() and (iso3 := _ISO3_CODES.get(tok)):
            unambig_m.append((pos, iso3))
        elif len(tok) == 2 and tok.isascii() and tok.isupper() and tok.isalpha():
            if tok in _US_ONLY_STATES:
                unambig_m.append((pos, "US"))
            elif tok == "GB":
                unambig_m.append((pos, "UK"))
            elif tok in _AMBIGUOUS_STATES:
                ambig_m.append((pos, tok))
            elif tok in VALID_COUNTRY_CODES:
                unambig_m.append((pos, tok))
        pos += len(seg) + 1
    multi_office = any(sep in text for sep in ";/|")
    ordered: list[str] = []
    for bucket in (country_m, unambig_m, city_m, ambig_m):
        if bucket and (not ordered or multi_office):
            for _, code in sorted(bucket, key=lambda x: x[0]):
                if code not in ordered:
                    ordered.append(code)
    if ordered:
        pref = {n for raw in preferred_countries if (n := try_normalize_country(raw))}
        return next((c for c in ordered if c in pref), ordered[0])
    return default_code


def fallback_attempt_country(profile: CandidateProfile, explicit: str | None = None) -> str:
    if explicit and (norm := try_normalize_country(explicit)):
        return norm
    return (
        profile.geography.primary_countries or profile.geography.secondary_countries or ("EU",)
    )[0]


def country_display_name(code: str) -> str:
    norm = try_normalize_country(code) or code.upper()
    return COUNTRY_NAMES.get(norm, norm)
