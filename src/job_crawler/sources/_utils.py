"""Shared internal helpers for discovery source adapters."""

from __future__ import annotations

import html
import math
import re
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from job_crawler.models.profile import VALID_COUNTRY_CODES, CandidateProfile, normalize_country_code
from job_crawler.models.source import ATSBoardsConfig, BoardTarget, RawLead, SourceAttempt, SourceStatus

DEFAULT_HTTP_TIMEOUT = 20.0
DEFAULT_USER_AGENT = "job-crawler/0.1 (+https://github.com/job-crawler)"
BLOCKED_HTTP_STATUSES = frozenset({401, 403, 429})
TRACKING_QUERY_PARAMS = frozenset({
    "fbclid", "gclid", "gh_src", "ref", "referrer", "source", "trk", "trackingid",
    "utm_campaign", "utm_content", "utm_medium", "utm_source", "utm_term",
})
_SKIP_CONTENT_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
_BLOCK_TAGS = frozenset(
    "address article aside blockquote br dd div dl dt figcaption figure footer "
    "h1 h2 h3 h4 h5 h6 header hr li main nav ol p pre section table td th tr ul".split()
)
_BOARD_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SEGMENT_SPLIT_RE = re.compile(r"[,;/|()]+")

_COUNTRY_NAME_PHRASES: tuple[tuple[str, str], ...] = (
    ("northern ireland", "UK"), ("united kingdom", "UK"), ("great britain", "UK"),
    ("the netherlands", "NL"), ("united states", "US"), ("united arab emirates", "AE"),
    ("remote - europe", "EU"), ("remote (europe)", "EU"), ("europe remote", "EU"), ("eu remote", "EU"),
    ("remote in the us", "US"), ("remote - us", "US"), ("us - remote", "US"), ("us-remote", "US"),
    ("us remote", "US"), ("remote us", "US"), ("remote (us)", "US"), ("us-rem", "US"),
    ("czech republic", "CZ"), ("czechia", "CZ"), ("new zealand", "NZ"), ("south korea", "KR"),
    ("south africa", "ZA"), ("hong kong", "HK"), ("north carolina", "US"), ("new jersey", "US"),
    ("british columbia", "CA"),
    ("norway", "NO"), ("norge", "NO"), ("netherlands", "NL"), ("holland", "NL"), ("nederland", "NL"),
    ("switzerland", "CH"), ("schweiz", "CH"), ("suisse", "CH"), ("svizzera", "CH"),
    ("ireland", "IE"), ("éire", "IE"), ("eire", "IE"),
    ("england", "UK"), ("scotland", "UK"), ("wales", "UK"), ("u.k.", "UK"),
    ("germany", "DE"), ("deutschland", "DE"), ("france", "FR"),
    ("sweden", "SE"), ("sverige", "SE"), ("denmark", "DK"), ("danmark", "DK"),
    ("finland", "FI"), ("suomi", "FI"), ("belgium", "BE"), ("austria", "AT"), ("österreich", "AT"),
    ("spain", "ES"), ("españa", "ES"), ("italy", "IT"), ("italia", "IT"),
    ("poland", "PL"), ("polska", "PL"), ("portugal", "PT"), ("luxembourg", "LU"),
    ("romania", "RO"), ("hungary", "HU"), ("greece", "GR"), ("bulgaria", "BG"), ("croatia", "HR"),
    ("slovakia", "SK"), ("slovenia", "SI"), ("estonia", "EE"), ("latvia", "LV"), ("lithuania", "LT"),
    ("iceland", "IS"), ("cyprus", "CY"), ("malta", "MT"),
    ("u.s.a.", "US"), ("u.s.", "US"), ("usa", "US"), ("americas", "US"), ("amer", "US"),
    ("texas", "US"), ("massachusetts", "US"), ("illinois", "US"), ("colorado", "US"), ("virginia", "US"),
    ("florida", "US"), ("pennsylvania", "US"), ("ohio", "US"), ("michigan", "US"), ("minnesota", "US"),
    ("oregon", "US"), ("utah", "US"), ("arizona", "US"),
    ("canada", "CA"), ("ontario", "CA"), ("quebec", "CA"), ("alberta", "CA"),
    ("india", "IN"), ("china", "CN"), ("japan", "JP"), ("korea", "KR"),
    ("mexico", "MX"), ("méxico", "MX"), ("brazil", "BR"), ("brasil", "BR"),
    ("taiwan", "TW"), ("malaysia", "MY"), ("israel", "IL"), ("argentina", "AR"),
    ("colombia", "CO"), ("chile", "CL"), ("philippines", "PH"), ("indonesia", "ID"),
    ("thailand", "TH"), ("vietnam", "VN"), ("turkey", "TR"), ("türkiye", "TR"),
    ("singapore", "SG"), ("australia", "AU"), ("europe", "EU"), ("emea", "EU"),
)

_CITY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("NL", ("the hague", "den haag")),
    ("US", ("new york", "san francisco", "los angeles", "mountain view", "menlo park", "palo alto", "washington, dc", "washington dc", "san jose", "santa clara", "san diego", "salt lake city")),
    ("CH", ("st. gallen", "st gallen")), ("FR", ("sophia antipolis",)),
    ("IN", ("new delhi",)), ("MX", ("mexico city", "ciudad de méxico")),
    ("BR", ("sao paulo", "são paulo", "rio de janeiro")), ("MY", ("kuala lumpur",)),
    ("IL", ("tel aviv",)), ("AE", ("abu dhabi",)),
    ("NO", ("oslo", "bergen", "trondheim", "stavanger", "tromsø", "tromso", "lysaker", "fornebu", "drammen", "sandvika", "kristiansand", "ålesund", "alesund")),
    ("NL", ("amsterdam", "rotterdam", "utrecht", "eindhoven", "delft", "groningen", "leiden", "haarlem")),
    ("CH", ("zurich", "zürich", "geneva", "genève", "genf", "basel", "bern", "lausanne", "zug", "winterthur")),
    ("IE", ("dublin", "cork", "galway", "limerick")),
    ("UK", ("london", "edinburgh", "manchester", "cambridge", "oxford", "bristol", "belfast", "glasgow", "birmingham", "leeds")),
    ("DE", ("berlin", "munich", "münchen", "frankfurt", "hamburg", "stuttgart", "cologne", "köln", "düsseldorf", "dusseldorf")),
    ("FR", ("paris", "lyon", "toulouse", "marseille", "grenoble")),
    ("SE", ("stockholm", "gothenburg", "göteborg", "malmö", "malmo", "uppsala", "lund")),
    ("DK", ("copenhagen", "københavn", "aarhus", "odense")),
    ("FI", ("helsinki", "espoo", "tampere", "turku")),
    ("BE", ("brussels", "bruxelles", "antwerp", "ghent", "leuven")),
    ("AT", ("vienna", "wien", "graz", "linz")),
    ("ES", ("madrid", "barcelona", "valencia", "seville")),
    ("IT", ("milan", "milano", "rome", "roma", "turin", "torino", "bologna")),
    ("PL", ("warsaw", "warszawa", "krakow", "kraków", "wroclaw", "wrocław", "gdansk")),
    ("PT", ("lisbon", "lisboa", "porto")),
    ("RO", ("bucharest", "bucurești", "cluj")),
    ("CZ", ("prague", "praha", "brno")),
    ("HU", ("budapest",)),
    ("GR", ("athens",)),
    ("US", ("seattle", "boston", "austin", "chicago", "california", "nyc", "sf", "sunnyvale", "redmond", "bellevue", "denver", "atlanta", "dallas", "houston", "miami", "philadelphia", "pittsburgh", "portland", "minneapolis", "brooklyn", "manhattan", "arlington", "lubbock")),
    ("CA", ("toronto", "vancouver", "montreal", "montréal", "ottawa", "waterloo", "calgary", "edmonton")),
    ("AU", ("sydney", "melbourne", "brisbane")),
    ("IN", ("bangalore", "bengaluru", "mumbai", "hyderabad", "pune", "delhi", "gurgaon", "gurugram", "noida", "chennai")),
    ("CN", ("shanghai", "beijing", "shenzhen", "guangzhou", "hangzhou", "chengdu")),
    ("JP", ("tokyo", "osaka", "kyoto")),
    ("KR", ("seoul", "busan")),
    ("MX", ("guadalajara", "monterrey")),
    ("TW", ("taipei",)),
    ("NZ", ("auckland", "wellington")),
    ("IL", ("jerusalem", "haifa")),
    ("AE", ("dubai",)),
)

_COUNTRY_PATTERNS = tuple((re.compile(rf"(?<!\w){re.escape(p)}(?!\w)", re.IGNORECASE), c) for p, c in _COUNTRY_NAME_PHRASES)
_CITY_PATTERNS = tuple(
    (re.compile(rf"(?<!\w){re.escape(city)}(?!\w)", re.IGNORECASE), code)
    for code, cities in _CITY_GROUPS for city in cities
)
_US_ONLY_STATE_CODES = frozenset("AK AZ CT DC FL HI IA KS KY MI MN MS NC ND NH NJ NM NV NY OH OK OR RI SD TN TX UT VT WA WI WV WY".split())
_AMBIGUOUS_STATE_COUNTRY_CODES = frozenset("AL AR CA CO DE GA ID IL IN LA MA MD ME MO MT NE PA SC SD VA".split())
_ISO3_COUNTRY_CODES = {
    "USA": "US", "CAN": "CA", "GBR": "UK", "AUS": "AU", "IND": "IN", "JPN": "JP", "CHN": "CN",
    "MEX": "MX", "BRA": "BR", "KOR": "KR", "NZL": "NZ", "SGP": "SG", "DEU": "DE", "FRA": "FR",
    "NLD": "NL", "CHE": "CH", "IRL": "IE", "NOR": "NO",
}
COUNTRY_NAMES = {
    "NO": "Norway", "NL": "Netherlands", "CH": "Switzerland", "IE": "Ireland", "UK": "United Kingdom",
    "GB": "United Kingdom", "DE": "Germany", "FR": "France", "SE": "Sweden", "DK": "Denmark",
    "FI": "Finland", "BE": "Belgium", "AT": "Austria", "ES": "Spain", "IT": "Italy", "PL": "Poland",
    "PT": "Portugal", "LU": "Luxembourg", "US": "United States", "CA": "Canada",
    "SG": "Singapore", "AU": "Australia", "EU": "Europe",
}


class _TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _SKIP_CONTENT_TAGS:
            self._skip += 1
        elif self._skip == 0 and t in _BLOCK_TAGS:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_CONTENT_TAGS:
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
    """Strip HTML tags and script/style blocks into clean single-spaced plain text."""
    if not raw:
        return ""
    parser = _TextHTMLParser()
    parser.feed(html.unescape(raw) if unescape_first else raw)
    parser.close()
    return parser.get_text()


def clean_text(value: object) -> str:
    return "" if value is None else re.sub(r"\s+", " ", str(value)).strip()


def is_safe_http_url(url: str | None) -> bool:
    if not isinstance(url, str):
        return False
    stripped = url.strip()
    if not stripped or any(ch.isspace() or ord(ch) < 32 for ch in stripped):
        return False
    try:
        parts = urlsplit(stripped)
    except ValueError:
        return False
    return parts.scheme.lower() in {"http", "https"} and bool(parts.hostname)


def strip_tracking_params(url: str) -> str:
    parts = urlsplit(url.strip())
    pairs = sorted(
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_PARAMS and not k.lower().startswith("utm_")
    )
    return urlunsplit((parts.scheme.lower(), parts.netloc, parts.path, urlencode(pairs), ""))


def is_safe_board_slug(slug: str) -> bool:
    return bool(slug) and ".." not in slug and bool(_BOARD_SLUG_RE.fullmatch(slug))


def build_http_client(timeout: float = DEFAULT_HTTP_TIMEOUT) -> httpx.Client:
    return httpx.Client(timeout=timeout, headers={"User-Agent": DEFAULT_USER_AGENT}, follow_redirects=True)


def http_client_cm(client: httpx.Client | None, timeout: float = DEFAULT_HTTP_TIMEOUT) -> AbstractContextManager[httpx.Client]:
    return nullcontext(client) if client is not None else build_http_client(timeout=timeout)


def classify_http_status(status_code: int) -> SourceStatus:
    return "blocked" if status_code in BLOCKED_HTTP_STATUSES else "error"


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
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    try:
        return parsed.astimezone(timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def parse_epoch_timestamp(value: object, *, ms_threshold: float = 1e10, inclusive: bool = False) -> datetime | None:
    """Parse epoch seconds/milliseconds into a UTC datetime."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        num = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0:
        return None
    is_ms = (abs(num) >= ms_threshold) if inclusive else (num > ms_threshold)
    try:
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
    """Infer and normalize an ISO-2 country code from a free-text location string."""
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
        elif len(tok) == 3 and tok.isascii() and tok.isupper() and (iso3 := _ISO3_COUNTRY_CODES.get(tok)):
            unambig_m.append((pos, iso3))
        elif len(tok) == 2 and tok.isascii() and tok.isupper() and tok.isalpha():
            if tok in _US_ONLY_STATE_CODES:
                unambig_m.append((pos, "US"))
            elif tok == "GB":
                unambig_m.append((pos, "UK"))
            elif tok in _AMBIGUOUS_STATE_COUNTRY_CODES:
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
    return (profile.geography.primary_countries or profile.geography.secondary_countries or ("EU",))[0]


def country_display_name(code: str) -> str:
    norm = try_normalize_country(code) or code.upper()
    return COUNTRY_NAMES.get(norm, norm)


class BaseATSBoardsAdapter:
    """Shared failure-isolated board-fetching base for Greenhouse and Lever."""

    source_id: str = ""
    provider_label: str = ""
    api_url_tmpl: str = ""

    def __init__(self, config: ATSBoardsConfig, *, client: httpx.Client | None = None, timeout: float = DEFAULT_HTTP_TIMEOUT) -> None:
        self.config = config
        self._client = client
        self._timeout = timeout

    def _extract_items(self, payload: Any) -> list[Any] | None:
        raise NotImplementedError

    def _parse_item(self, item: dict[str, Any], board: BoardTarget, profile: CandidateProfile) -> RawLead | None:
        raise NotImplementedError

    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
        if not self.config.enabled:
            return [], []
        leads: list[RawLead] = []
        attempts: list[SourceAttempt] = []
        with http_client_cm(self._client, self._timeout) as client:
            for board in self.config.boards:
                if board.enabled:
                    b_leads, attempt = self._fetch_board(client, board, profile)
                    leads.extend(b_leads)
                    attempts.append(attempt)
        return leads, attempts

    def _fetch_board(self, client: httpx.Client, board: BoardTarget, profile: CandidateProfile) -> tuple[list[RawLead], SourceAttempt]:
        aid = f"{self.source_id}:{board.slug}"
        country = fallback_attempt_country(profile, board.default_country)
        def fail(status: SourceStatus, warning: str) -> tuple[list[RawLead], SourceAttempt]:
            return [], SourceAttempt(id=aid, country=country, status=status, warning=warning)

        if not is_safe_board_slug(board.slug):
            return fail("error", f"Invalid {self.provider_label} board slug: {board.slug!r}")
        try:
            resp = client.get(self.api_url_tmpl.format(slug=board.slug))
        except httpx.HTTPError as exc:
            return fail("error", f"{self.provider_label} request failed for {board.slug}: {exc}")
        if resp.status_code != 200:
            return fail(classify_http_status(resp.status_code), f"{self.provider_label} returned HTTP {resp.status_code} for {board.slug}")
        try:
            payload = resp.json()
        except ValueError as exc:
            return fail("error", f"Invalid JSON from {self.provider_label} board {board.slug}: {exc}")
        if (items := self._extract_items(payload)) is None:
            return fail("error", f"Unexpected {self.provider_label} response shape for {board.slug}")

        b_leads = [
            lead for item in items if isinstance(item, dict)
            and (lead := self._parse_item(item, board, profile)) is not None
        ]
        return b_leads, SourceAttempt(
            id=aid, country=country, status="ok" if b_leads else "nothing_new",
            fetched_count=len(items), new_count=len(b_leads),
        )
