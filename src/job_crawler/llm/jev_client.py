"""OpenRouter Decisions API client for TypeSafe Jev System One triage."""

from __future__ import annotations

import contextlib
import ipaddress
import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import SecretStr

from job_crawler.config.secrets import (
    DEFAULT_JEV_MODEL,
    OPENROUTER_DECISIONS_URL,
    SecretsConfig,
)
from job_crawler.llm.openai_client import (
    _STRICT_JSON_DECODER,
    LLMAuthenticationError,
    LLMError,
    LLMResponseError,
    _unwrap_api_key,
    _validate_and_split_base_url,
)
from job_crawler.models.llm import FullTextTriageResult, MetadataTriageResult
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import RawLead

DEFAULT_JEV_TIMEOUT = 20.0
DEFAULT_JEV_MAX_TEXT_CHARS = 16_000
DEFAULT_JEV_MAX_SNIPPET_CHARS = 1_200

# Leading/trailing underscores cannot appear in a validated TrackConfig.id (which strips them),
# guaranteeing this Decisions API choice key never collides with any configured track ID.
NO_TRACK_MATCH = "__no_track_match__"

_FIT_RUBRIC_LABELS: tuple[str, ...] = (
    "Unrelated: completely outside the candidate's target tracks or background",
    "Weak match: minimal overlap with target tracks or clearly wrong focus",
    "Plausible fit: partial overlap and worth reviewing further",
    "Strong fit: clear alignment with the candidate's target tracks and skills",
    "Ideal match: standout early-career fit directly matching candidate summary and tracks",
)

_SENIORITY_CRITERIA: dict[str, str] = {
    "internship": "Internship, summer intern, working student, or student placement.",
    "graduate": "Graduate program, new grad, trainee, or entry-level university graduate role.",
    "junior": "Junior or early-career role typically requiring 0-3 years of experience.",
    "mid": "Mid-level individual contributor role typically requiring 3-5 years of experience.",
    "senior_plus": "Senior, staff, principal, lead, manager, director, VP, or executive role.",
    "unclear": "Seniority level is not stated or cannot be determined from the text.",
}

_VALID_SENIORITY_KEYS: frozenset[str] = frozenset(_SENIORITY_CRITERIA.keys())

_NON_ENGLISH_DIACRITICS_RE = re.compile(r"[æøåÆØÅäöüßÄÖÜ]")
_NON_ENGLISH_JOB_WORDS_RE = re.compile(
    r"\b(?:stilling(?:en|sbeskrivelse)?|søknadsfrist|arbeidsoppgaver|kvalifikasjoner|"
    r"erfaring|utdanning|arbeidssted|sommerjobb|nyutdannet|utvikler|rådgiver|"
    r"stillingsprosent|fast\s+stilling|vi\s+søker|om\s+oss|hos\s+oss|"
    r"vacature|werkzaamheden|functie-eisen|stellenanzeige|aufgaben|anforderungen|"
    r"berufserfahrung|wir\s+suchen)\b",
    re.IGNORECASE,
)

_SUPPRESS_JEV_HTTP_DEBUG: ContextVar[bool] = ContextVar(
    "_suppress_jev_http_debug", default=False
)
_HTTP_LOG_FILTER_LOCK = threading.Lock()


class _ContextLocalHttpDebugFilter(logging.Filter):
    """Drop httpx/httpcore DEBUG/INFO logs only for the active Jev request context.

    HTTPX logs full request URLs at INFO level, so suppressing up to INFO prevents
    path-based credentials or custom endpoints from leaking into application logs
    while leaving unrelated HTTPX traffic and WARN/ERROR records unaffected.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if not _SUPPRESS_JEV_HTTP_DEBUG.get():
            return True
        if record.levelno <= logging.INFO and (
            record.name in {"httpx", "httpcore"}
            or record.name.startswith(("httpx.", "httpcore."))
        ):
            return False
        return True


_HTTP_DEBUG_FILTER = _ContextLocalHttpDebugFilter()


def _ensure_http_debug_filter_installed() -> None:
    """Attach the request-local filter idempotently to HTTP loggers and active handlers.

    Never mutates logger levels and never removes filters, so concurrent requests
    and unrelated traffic keep their own logging behavior while child logger records
    (e.g. ``httpcore.http11``, ``httpcore.http2``) are filtered at every handler.
    """
    with _HTTP_LOG_FILTER_LOCK:
        target_loggers: list[logging.Logger] = [
            logging.getLogger(),
            logging.getLogger("httpx"),
            logging.getLogger("httpcore"),
        ]
        for name, obj in list(logging.Logger.manager.loggerDict.items()):
            if isinstance(obj, logging.Logger) and (
                name.startswith("httpx.") or name.startswith("httpcore.")
            ):
                target_loggers.append(obj)
        for logger in target_loggers:
            if logger.name in {"httpx", "httpcore"} or logger.name.startswith(
                ("httpx.", "httpcore.")
            ):
                if _HTTP_DEBUG_FILTER not in logger.filters:
                    logger.addFilter(_HTTP_DEBUG_FILTER)
            for handler in list(logger.handlers):
                if _HTTP_DEBUG_FILTER not in handler.filters:
                    handler.addFilter(_HTTP_DEBUG_FILTER)


@contextlib.contextmanager
def _suppress_http_debug_logs() -> Iterator[None]:
    """Suppress httpx/httpcore DEBUG logs for this execution context without mutating levels."""
    _ensure_http_debug_filter_installed()
    token = _SUPPRESS_JEV_HTTP_DEBUG.set(True)
    try:
        yield
    finally:
        _SUPPRESS_JEV_HTTP_DEBUG.reset(token)


class JevError(LLMError):
    """Raised for OpenRouter Jev Decisions API configuration, transport, or parse errors."""


class JevAuthenticationError(LLMAuthenticationError, JevError):
    """Raised when the OpenRouter API key for Jev is missing or rejected."""


def looks_non_english(text: str) -> bool:
    """Heuristically detect Norwegian or other European non-English job posting text.

    Used to apply stricter conservative rejection thresholds where Jev's non-English
    calibration may be weaker than English.
    """
    if not text or not text.strip():
        return False
    job_word_hits = len(_NON_ENGLISH_JOB_WORDS_RE.findall(text))
    if job_word_hits >= 2:
        return True
    diacritic_hits = len(_NON_ENGLISH_DIACRITICS_RE.findall(text))
    if diacritic_hits >= 3 and job_word_hits >= 1:
        return True
    if diacritic_hits >= 6:
        return True
    return False


def _is_loopback_host(hostname: str) -> bool:
    cleaned = hostname.rstrip(".").lower()
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _validate_jev_api_url(url: str) -> str:
    """Validate Jev Decisions endpoint: HTTPS required remotely, no embedded userinfo."""
    try:
        clean_url, basic_auth_creds = _validate_and_split_base_url(url)
    except LLMError as exc:
        raise JevError(
            "Invalid JEV_API_URL: expected an https URL with a valid host, "
            "optional port, and no query string or fragment."
        ) from exc

    if basic_auth_creds is not None:
        raise JevError(
            "Invalid JEV_API_URL: embedded URL credentials (userinfo) are not allowed."
        )

    parts = urlsplit(clean_url)
    host = parts.hostname or ""
    if parts.scheme.lower() != "https" and not _is_loopback_host(host):
        raise JevError(
            "Invalid JEV_API_URL: HTTPS is required for remote Jev endpoints."
        )
    return clean_url


def _extract_retry_after_seconds(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after") or response.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        value = float(str(raw).strip())
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _track_criteria(profile: CandidateProfile) -> dict[str, str]:
    criteria: dict[str, str] = {}
    for track in profile.tracks:
        desc = track.description.strip()
        keywords = ", ".join(track.title_keywords[:6])
        if desc and keywords:
            criteria[track.id] = f"{track.name}: {desc} (examples: {keywords})"
        elif desc:
            criteria[track.id] = f"{track.name}: {desc}"
        elif keywords:
            criteria[track.id] = f"{track.name} (examples: {keywords})"
        else:
            criteria[track.id] = track.name
    criteria[NO_TRACK_MATCH] = "Does not match any of the candidate's configured career tracks."
    return criteria


def build_metadata_questions(profile: CandidateProfile) -> dict[str, dict[str, Any]]:
    """Build Pass 1 Decisions API questions for snippet/metadata-only pre-fetch triage."""
    seniority_str = ", ".join(profile.seniority_targets) or "early-career"
    return {
        "is_plausible_match": {
            "type": "noul",
            "instructions": (
                "Based on this job title, company, location, and short snippet, could this "
                f"plausibly be a relevant {seniority_str} role for one of the candidate's target "
                "tracks (even if phrased in Norwegian or using synonym job titles)?"
            ),
            "criteria": {
                "true": "Plausibly relevant to the candidate's domain/tracks or ambiguous enough to inspect the full page.",
                "false": "Clearly unrelated industry/profession (e.g. nurse, truck driver, retail, chef, HR, accounting).",
            },
        },
        "is_senior_or_irrelevant": {
            "type": "noul",
            "instructions": (
                "Is this listing clearly an executive/senior/managerial role (e.g. Senior, Staff, "
                "Principal, Director, VP, Lead, Erfaren/Fagansvarlig requiring many years) or "
                "obviously outside the candidate's target seniority and technical tracks?"
            ),
            "criteria": {
                "true": "Explicitly senior/managerial or clearly outside technical tracks.",
                "false": "Early-career, junior, intern, graduate, or seniority is unclear from metadata alone.",
            },
        },
        "coarse_track": {
            "type": "choice",
            "instructions": "Which configured career track best matches this job lead metadata?",
            "criteria": _track_criteria(profile),
        },
    }


def build_full_text_questions(profile: CandidateProfile) -> dict[str, dict[str, Any]]:
    """Build Pass 2 Decisions API questions for full-text verification, gating, and fit scoring."""
    max_years = profile.hard_gates.max_years_required
    if max_years == 0:
        years_instructions = (
            "Does the posting explicitly REQUIRE any prior professional work experience "
            "(> 0 years, including requirements expressed in months such as 6 months) from the "
            "applicant? Ignore company history statements like '10+ years in business' or merely "
            "preferred experience."
        )
        years_true = (
            "Applicant is explicitly required to have any positive prior professional experience "
            "(> 0 years, including requirements stated in months)."
        )
        years_false = (
            "No prior work experience is required, 0 years accepted, or experience is only "
            "listed as preferred/company history."
        )
    else:
        years_instructions = (
            f"Does the posting explicitly REQUIRE {max_years} or more years of professional work "
            "experience from the applicant? Ignore company history statements like '10+ years in "
            "business' or merely preferred experience."
        )
        years_true = (
            f"Applicant is explicitly required to have at least {max_years} years of experience."
        )
        years_false = (
            f"Requires fewer than {max_years} years, no minimum years stated, or years are only "
            "listed as preferred/company history."
        )

    return {
        "is_valid_single_posting": {
            "type": "noul",
            "instructions": (
                "Is posting_text an individual job posting for a specific role (rather than a "
                "multi-job careers index/listing page, login/auth wall, cookie wall, or 404 error)?"
            ),
            "criteria": {
                "true": "Describes a single specific open or closed job vacancy.",
                "false": "Careers homepage, search listing with multiple jobs, login prompt, or error page.",
            },
        },
        "is_open": {
            "type": "noul",
            "instructions": (
                "Is this job posting currently open and accepting applications (not closed, filled, "
                "expired, or inactive)?"
            ),
            "criteria": {
                "true": "Active posting accepting applications or no closure notice present.",
                "false": "Explicitly states the role is closed, filled, expired, or no longer accepting applications.",
            },
        },
        "is_rolling": {
            "type": "noul",
            "instructions": (
                "Does the posting state that applications are reviewed on a rolling/ongoing basis "
                "(e.g. 'rolling basis', 'fortløpende', 'løpende vurdering')?"
            ),
        },
        "phd_required": {
            "type": "noul",
            "instructions": (
                "Does the posting explicitly REQUIRE a PhD / doctorate degree as mandatory "
                "(NOT merely 'PhD preferred', 'PhD is a plus', or 'MSc or PhD')?"
            ),
            "criteria": {
                "true": "PhD/doctorate is strictly required.",
                "false": "No PhD requirement, or PhD is optional/preferred/equivalent to MSc.",
            },
        },
        "security_clearance": {
            "type": "noul",
            "instructions": (
                "Does the posting explicitly require government/military security clearance "
                "(e.g. 'security clearance required', 'sikkerhetsklarering')?"
            ),
        },
        "exceeds_max_years": {
            "type": "noul",
            "instructions": years_instructions,
            "criteria": {
                "true": years_true,
                "false": years_false,
            },
        },
        "pure_frontend": {
            "type": "noul",
            "instructions": (
                "Is this primarily a pure frontend / UI / web design engineering role "
                "(React/CSS/HTML/Figma focused with no backend, ML, data, or quantitative scope)?"
            ),
        },
        "nontechnical_pm": {
            "type": "noul",
            "instructions": (
                "Is this primarily a non-technical product manager, project manager, scrum master, "
                "or business/commercial management role rather than a hands-on engineering/science/quant role?"
            ),
        },
        "track": {
            "type": "choice",
            "instructions": "Which configured career track best matches this full job posting?",
            "criteria": _track_criteria(profile),
        },
        "seniority": {
            "type": "choice",
            "instructions": "What seniority tier does this posting actually require?",
            "criteria": dict(_SENIORITY_CRITERIA),
        },
        "profile_fit": {
            "type": "score",
            "instructions": (
                "How strong is the overall fit between this job posting and candidate_summary "
                "and target_tracks?"
            ),
            "criteria": list(_FIT_RUBRIC_LABELS),
        },
    }


def _safe_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return fval


def _parse_prob(value: Any) -> float | None:
    fval = _safe_finite_float(value)
    if fval is None or fval < 0.0 or fval > 1.0:
        return None
    return fval


def _parse_noul_answer(answers: Mapping[str, Any], key: str) -> float | None:
    entry = answers.get(key)
    if not isinstance(entry, Mapping):
        return None
    if entry.get("type") == "refusal":
        return None
    return _parse_prob(entry.get("noul"))


def _parse_choice_answer(
    answers: Mapping[str, Any],
    key: str,
    valid_keys: frozenset[str] | set[str],
) -> tuple[str | None, float | None]:
    entry = answers.get(key)
    if not isinstance(entry, Mapping):
        return None, None
    if entry.get("type") == "refusal":
        return None, None
    raw_choice = entry.get("choice")
    choice = raw_choice.strip().lower() if isinstance(raw_choice, str) and raw_choice.strip() else None
    if choice not in valid_keys:
        return None, None
    confidence = _parse_prob(entry.get("confidence"))
    if confidence is None:
        probs = entry.get("probabilities")
        if isinstance(probs, Mapping):
            confidence = _parse_prob(probs.get(choice))
    return choice, confidence


def _parse_score_answer(
    answers: Mapping[str, Any],
    key: str,
    *,
    num_levels: int = 5,
) -> tuple[float | None, float | None]:
    """Parse an OpenRouter Decisions score answer and normalize to [1.0, 5.0].

    OpenRouter Decisions API scores are 0-indexed ([0, num_levels - 1]) with a
    legend like {"0": ..., "4": ...}. Out-of-range or non-finite values are
    treated as missing (None) rather than clamped to an endpoint.
    """
    entry = answers.get(key)
    if not isinstance(entry, Mapping):
        return None, None
    if entry.get("type") == "refusal":
        return None, None
    score_val = _safe_finite_float(entry.get("score"))
    if score_val is None:
        return None, None

    legend = entry.get("legend")
    effective_levels = max(2, num_levels)
    zero_based = True
    if legend is not None:
        if not isinstance(legend, Mapping) or not legend:
            return None, None
        str_keys = {str(k) for k in legend}
        expected_zero = {str(i) for i in range(effective_levels)}
        expected_one = {str(i) for i in range(1, effective_levels + 1)}
        if str_keys == expected_zero:
            zero_based = True
        elif str_keys == expected_one:
            zero_based = False
        else:
            return None, None

    lower = 0.0 if zero_based else 1.0
    upper = float(effective_levels - 1) if zero_based else float(effective_levels)
    if score_val < lower or score_val > upper:
        return None, None

    fraction = (score_val - lower) / float(effective_levels - 1)
    normalized = 1.0 + fraction * 4.0
    confidence = _parse_prob(entry.get("confidence"))
    return round(normalized, 4), confidence


class OpenRouterJevClient:
    """Pure-httpx client for TypeSafe Jev via OpenRouter's Decisions API."""

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        api_url: str | None = None,
        model: str = DEFAULT_JEV_MODEL,
        timeout: float = DEFAULT_JEV_TIMEOUT,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        backoff_cap: float = 6.0,
        max_text_chars: int = DEFAULT_JEV_MAX_TEXT_CHARS,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        cleaned_model = model.strip()
        if not cleaned_model:
            raise JevError("Jev model name must be a non-empty string.")
        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if (
            isinstance(backoff_base, bool)
            or isinstance(backoff_cap, bool)
            or not math.isfinite(backoff_base)
            or not math.isfinite(backoff_cap)
            or backoff_base < 0
            or backoff_cap < 0
        ):
            raise ValueError("backoff parameters must be finite non-negative numbers")

        raw_key = _unwrap_api_key(api_key)
        if raw_key is None:
            raise JevAuthenticationError(
                "OPENROUTER_API_KEY is missing. Set OPENROUTER_API_KEY in your environment "
                "or ~/.config/job-crawler/.env to use OpenRouter Jev triage."
            )

        effective_url = (api_url or "").strip() or OPENROUTER_DECISIONS_URL
        clean_url = _validate_jev_api_url(effective_url)

        self._api_key = SecretStr(raw_key)
        self._endpoint = clean_url
        parsed_ep = urlsplit(clean_url)
        self._display_endpoint = f"{parsed_ep.scheme}://{parsed_ep.netloc}"
        self._model = cleaned_model
        self._timeout = timeout
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap
        self._max_text_chars = max(500, int(max_text_chars))
        self._sleep_fn = sleep_fn

        client_kwargs: dict[str, Any] = {
            "timeout": timeout,
            "follow_redirects": False,
            # Never inherit HTTP_PROXY/ALL_PROXY for plaintext loopback endpoints so
            # credentials and payloads cannot be routed over plaintext HTTP to a proxy.
            "trust_env": urlsplit(clean_url).scheme.lower() == "https",
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        self._http_client = httpx.Client(**client_kwargs)

    @classmethod
    def from_secrets(
        cls,
        secrets: SecretsConfig,
        *,
        profile_model: str | None = None,
        timeout: float = DEFAULT_JEV_TIMEOUT,
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> OpenRouterJevClient:
        """Construct an OpenRouterJevClient from SecretsConfig and optional profile model."""
        return cls(
            api_key=secrets.effective_jev_api_key(),
            api_url=secrets.effective_jev_api_url(),
            model=secrets.effective_jev_model(profile_model),
            timeout=timeout,
            max_retries=max_retries,
            transport=transport,
        )

    def close(self) -> None:
        self._http_client.close()

    def __enter__(self) -> OpenRouterJevClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def model(self) -> str:
        return self._model

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def __repr__(self) -> str:
        return (
            f"OpenRouterJevClient(model={self._model!r}, "
            f"endpoint={self._display_endpoint!r}, timeout={self._timeout!r})"
        )

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        exponential = min(self._backoff_cap, self._backoff_base * (2**attempt))
        if retry_after is not None:
            return min(self._backoff_cap, max(exponential, retry_after))
        return exponential

    def decide(
        self,
        *,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        """POST a single Decisions API request and return the validated ``answers`` map."""
        payload = {
            "model": self._model,
            "state": state,
            "questions": questions,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "HTTP-Referer": "https://github.com/pashatheboss2/job-crawler",
            "X-Title": "PashasJobAgent",
        }

        total_attempts = self._max_retries + 1
        attempt = 0
        while attempt < total_attempts:
            try:
                with _suppress_http_debug_logs():
                    response = self._http_client.post(
                        self._endpoint,
                        json=payload,
                        headers=headers,
                        follow_redirects=False,
                        auth=None,
                        timeout=self._timeout,
                    )
            except (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
                TimeoutError,
                ConnectionError,
            ) as exc:
                err_name = type(exc).__name__
                if attempt < self._max_retries:
                    delay = self._compute_backoff(attempt)
                    if delay > 0:
                        self._sleep_fn(delay)
                    attempt += 1
                    continue
                raise JevError(
                    f"Jev Decisions request failed after {total_attempts} attempt(s) ({err_name})."
                ) from None
            except httpx.HTTPError as exc:
                err_name = type(exc).__name__
                raise JevError(
                    f"Jev Decisions request failed due to HTTP client error ({err_name})."
                ) from None

            status = response.status_code
            if status in (401, 403):
                raise JevAuthenticationError(
                    "OpenRouter rejected credentials for Jev Decisions API "
                    f"(HTTP {status}) at {self._display_endpoint!r}."
                )
            if 300 <= status < 400:
                raise JevError(
                    f"Jev endpoint {self._display_endpoint!r} returned an HTTP {status} redirect, "
                    "which is blocked so request data is not forwarded to an undisclosed origin."
                )
            if status in (408, 409, 429) or status >= 500:
                if attempt < self._max_retries:
                    delay = self._compute_backoff(attempt, _extract_retry_after_seconds(response))
                    if delay > 0:
                        self._sleep_fn(delay)
                    attempt += 1
                    continue
                raise JevError(
                    f"Jev Decisions request failed after {total_attempts} attempt(s) (HTTP {status})."
                )
            if status != 200:
                raise JevError(
                    f"Jev Decisions API rejected request for model {self._model!r} (HTTP {status})."
                )

            try:
                decoded = _STRICT_JSON_DECODER.decode(response.text)
            except (json.JSONDecodeError, ValueError, RecursionError):
                raise LLMResponseError("Jev Decisions API returned invalid JSON.") from None

            if not isinstance(decoded, dict) or not isinstance(decoded.get("answers"), dict):
                raise LLMResponseError(
                    "Jev Decisions API response missing required 'answers' object."
                )
            return decoded["answers"]

        raise JevError("Jev Decisions request failed unexpectedly.")

    def triage_metadata(
        self,
        lead: RawLead,
        profile: CandidateProfile,
    ) -> MetadataTriageResult:
        """Run Pass 1 Jev triage on lead title/company/location/snippet."""
        snippet = (lead.description or "").strip()[:DEFAULT_JEV_MAX_SNIPPET_CHARS]
        combined_probe = f"{lead.title} {snippet}".strip()
        non_english = looks_non_english(combined_probe)

        state = {
            "candidate_summary": profile.candidate.summary or "Not provided",
            "target_seniority": list(profile.seniority_targets),
            "title": lead.title,
            "company": lead.company or "Unknown",
            "location": lead.location or "Unknown",
            "country": lead.country or "Unknown",
            "snippet": snippet,
        }
        questions = build_metadata_questions(profile)
        answers = self.decide(state=state, questions=questions)

        valid_tracks = set(profile.track_map()) | {NO_TRACK_MATCH}
        coarse_track, coarse_conf = _parse_choice_answer(answers, "coarse_track", valid_tracks)
        return MetadataTriageResult(
            is_plausible_match_prob=_parse_noul_answer(answers, "is_plausible_match"),
            is_senior_or_irrelevant_prob=_parse_noul_answer(answers, "is_senior_or_irrelevant"),
            coarse_track=coarse_track,
            coarse_track_confidence=coarse_conf,
            detected_non_english=non_english,
        )

    def triage_full_text(
        self,
        lead: RawLead,
        posting_text: str,
        profile: CandidateProfile,
    ) -> FullTextTriageResult:
        """Run Pass 2 Jev triage on full posting text for verification, gating, and fit."""
        bounded_text = (posting_text or "").strip()[: self._max_text_chars]
        non_english = looks_non_english(f"{lead.title}\n{bounded_text[:4000]}")

        state = {
            "candidate_summary": profile.candidate.summary or "Not provided",
            "target_seniority": list(profile.seniority_targets),
            "target_tracks": [
                {"id": t.id, "name": t.name, "description": t.description}
                for t in profile.tracks
            ],
            "max_years_required": profile.hard_gates.max_years_required,
            "title": lead.title,
            "company": lead.company or "Unknown",
            "location": lead.location or "Unknown",
            "country": lead.country or "Unknown",
            "posting_text": bounded_text,
        }
        questions = build_full_text_questions(profile)
        answers = self.decide(state=state, questions=questions)

        valid_tracks = set(profile.track_map()) | {NO_TRACK_MATCH}
        track, track_conf = _parse_choice_answer(answers, "track", valid_tracks)
        seniority, seniority_conf = _parse_choice_answer(
            answers, "seniority", _VALID_SENIORITY_KEYS
        )
        fit_score, fit_conf = _parse_score_answer(
            answers, "profile_fit", num_levels=len(_FIT_RUBRIC_LABELS)
        )

        return FullTextTriageResult(
            is_valid_single_posting_prob=_parse_noul_answer(answers, "is_valid_single_posting"),
            is_open_prob=_parse_noul_answer(answers, "is_open"),
            is_rolling_prob=_parse_noul_answer(answers, "is_rolling"),
            phd_required_prob=_parse_noul_answer(answers, "phd_required"),
            security_clearance_prob=_parse_noul_answer(answers, "security_clearance"),
            exceeds_max_years_prob=_parse_noul_answer(answers, "exceeds_max_years"),
            pure_frontend_prob=_parse_noul_answer(answers, "pure_frontend"),
            nontechnical_pm_prob=_parse_noul_answer(answers, "nontechnical_pm"),
            track=track,
            track_confidence=track_conf,
            seniority=seniority,
            seniority_confidence=seniority_conf,
            profile_fit_score=fit_score,
            profile_fit_confidence=fit_conf,
            detected_non_english=non_english,
        )


__all__ = [
    "DEFAULT_JEV_MAX_SNIPPET_CHARS",
    "DEFAULT_JEV_MAX_TEXT_CHARS",
    "DEFAULT_JEV_TIMEOUT",
    "JevAuthenticationError",
    "JevError",
    "NO_TRACK_MATCH",
    "OpenRouterJevClient",
    "build_full_text_questions",
    "build_metadata_questions",
    "looks_non_english",
]
