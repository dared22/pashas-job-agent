"""OpenRouter Decisions API client for TypeSafe Jev System One triage."""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import re
import time
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import SecretStr

from job_crawler.config.secrets import DEFAULT_JEV_MODEL, OPENROUTER_DECISIONS_URL, SecretsConfig
from job_crawler.llm.openai_client import (
    _STRICT_JSON_DECODER, LLMAuthenticationError, LLMError, LLMResponseError,
    _compute_backoff, _parse_retry_after, _suppress_sdk_logs,
    _unwrap_api_key, _validate_and_split_base_url, _validate_retry_params,
)
from job_crawler.models.llm import FullTextTriageResult, MetadataTriageResult
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import RawLead

DEFAULT_JEV_TIMEOUT = 20.0
DEFAULT_JEV_MAX_TEXT_CHARS = 16_000
DEFAULT_JEV_MAX_SNIPPET_CHARS = 1_200
NO_TRACK_MATCH = "__no_track_match__"

_FIT_RUBRIC_LABELS = (
    "Unrelated: completely outside the candidate's target tracks or background",
    "Weak match: minimal overlap with target tracks or clearly wrong focus",
    "Plausible fit: partial overlap and worth reviewing further",
    "Strong fit: clear alignment with the candidate's target tracks and skills",
    "Ideal match: standout early-career fit directly matching candidate summary and tracks",
)
_SENIORITY_CRITERIA = {
    "internship": "Internship, summer intern, working student, or student placement.",
    "graduate": "Graduate program, new grad, trainee, or entry-level university graduate role.",
    "junior": "Junior or early-career role typically requiring 0-3 years of experience.",
    "mid": "Mid-level individual contributor role typically requiring 3-5 years of experience.",
    "senior_plus": "Senior, staff, principal, lead, manager, director, VP, or executive role.",
    "unclear": "Seniority level is not stated or cannot be determined from the text.",
}
_VALID_SENIORITY_KEYS = frozenset(_SENIORITY_CRITERIA)
_NON_ENGLISH_DIACRITICS_RE = re.compile(r"[æøåÆØÅäöüßÄÖÜ]")
_NON_ENGLISH_JOB_WORDS_RE = re.compile(
    r"\b(?:stilling(?:en|sbeskrivelse)?|søknadsfrist|arbeidsoppgaver|kvalifikasjoner|erfaring|utdanning|"
    r"arbeidssted|sommerjobb|nyutdannet|utvikler|rådgiver|stillingsprosent|fast\s+stilling|vi\s+søker|"
    r"om\s+oss|hos\s+oss|vacature|werkzaamheden|functie-eisen|stellenanzeige|aufgaben|anforderungen|"
    r"berufserfahrung|wir\s+suchen)\b", re.IGNORECASE,
)


class JevError(LLMError):
    """Raised for OpenRouter Jev Decisions API configuration, transport, or parse errors."""


class JevAuthenticationError(LLMAuthenticationError, JevError):
    """Raised when the OpenRouter API key for Jev is missing or rejected."""


def looks_non_english(text: str) -> bool:
    if not text or not text.strip():
        return False
    job_hits, diac_hits = len(_NON_ENGLISH_JOB_WORDS_RE.findall(text)), len(_NON_ENGLISH_DIACRITICS_RE.findall(text))
    return job_hits >= 2 or (diac_hits >= 3 and job_hits >= 1) or diac_hits >= 6


def _is_loopback_host(hostname: str) -> bool:
    if (cleaned := hostname.rstrip(".").lower()) == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _validate_jev_api_url(url: str) -> str:
    try:
        clean_url, basic_auth = _validate_and_split_base_url(url)
    except LLMError as exc:
        raise JevError("Invalid JEV_API_URL: expected an https URL with a valid host, optional port, and no query string or fragment.") from exc
    if basic_auth is not None:
        raise JevError("Invalid JEV_API_URL: embedded URL credentials (userinfo) are not allowed.")
    parts = urlsplit(clean_url)
    if parts.scheme.lower() != "https" and not _is_loopback_host(parts.hostname or ""):
        raise JevError("Invalid JEV_API_URL: HTTPS is required for remote Jev endpoints.")
    return clean_url


def _noul(instructions: str, true: str | None = None, false: str | None = None) -> dict[str, Any]:
    return {"type": "noul", "instructions": instructions, **({"criteria": {"true": true, "false": false}} if true and false else {})}


def _track_criteria(profile: CandidateProfile) -> dict[str, str]:
    out = {
        t.id: f"{t.name}: {t.description.strip()}" if t.description.strip() else t.name
        for t in profile.tracks
    }
    for t in profile.tracks:
        if kw := ", ".join(t.title_keywords[:6]):
            out[t.id] += f" (examples: {kw})"
    out[NO_TRACK_MATCH] = "Does not match any of the candidate's configured career tracks."
    return out


def build_metadata_questions(profile: CandidateProfile) -> dict[str, dict[str, Any]]:
    seniority = ", ".join(profile.seniority_targets) or "early-career"
    return {
        "is_plausible_match": _noul(
            f"Based on this job title, company, location, and short snippet, could this plausibly be a relevant {seniority} role for one of the candidate's target tracks (even if phrased in Norwegian or using synonym job titles)?",
            "Plausibly relevant to the candidate's domain/tracks or ambiguous enough to inspect the full page.",
            "Clearly unrelated industry/profession (e.g. nurse, truck driver, retail, chef, HR, accounting).",
        ),
        "is_senior_or_irrelevant": _noul(
            "Is this listing clearly an executive/senior/managerial role (e.g. Senior, Staff, Principal, Director, VP, Lead, Erfaren/Fagansvarlig requiring many years) or obviously outside the candidate's target seniority and technical tracks?",
            "Explicitly senior/managerial or clearly outside technical tracks.",
            "Early-career, junior, intern, graduate, or seniority is unclear from metadata alone.",
        ),
        "coarse_track": {"type": "choice", "instructions": "Which configured career track best matches this job lead metadata?", "criteria": _track_criteria(profile)},
    }


def build_full_text_questions(profile: CandidateProfile) -> dict[str, dict[str, Any]]:
    my = profile.hard_gates.max_years_required
    yr_q = (
        _noul(
            "Does the posting explicitly REQUIRE any prior professional work experience (> 0 years, including requirements expressed in months such as 6 months) from the applicant? Ignore company history statements like '10+ years in business' or merely preferred experience.",
            "Applicant is explicitly required to have any positive prior professional experience (> 0 years, including requirements stated in months).",
            "No prior work experience is required, 0 years accepted, or experience is only listed as preferred/company history.",
        )
        if my == 0 else _noul(
            f"Does the posting explicitly REQUIRE {my} or more years of professional work experience from the applicant? Ignore company history statements like '10+ years in business' or merely preferred experience.",
            f"Applicant is explicitly required to have at least {my} years of experience.",
            f"Requires fewer than {my} years, no minimum years stated, or years are only listed as preferred/company history.",
        )
    )
    return {
        "is_valid_single_posting": _noul("Is posting_text an individual job posting for a specific role (rather than a multi-job careers index/listing page, login/auth wall, cookie wall, or 404 error)?", "Describes a single specific open or closed job vacancy.", "Careers homepage, search listing with multiple jobs, login prompt, or error page."),
        "is_open": _noul("Is this job posting currently open and accepting applications (not closed, filled, expired, or inactive)?", "Active posting accepting applications or no closure notice present.", "Explicitly states the role is closed, filled, expired, or no longer accepting applications."),
        "is_rolling": _noul("Does the posting state that applications are reviewed on a rolling/ongoing basis (e.g. 'rolling basis', 'fortløpende', 'løpende vurdering')?"),
        "phd_required": _noul("Does the posting explicitly REQUIRE a PhD / doctorate degree as mandatory (NOT merely 'PhD preferred', 'PhD is a plus', or 'MSc or PhD')?", "PhD/doctorate is strictly required.", "No PhD requirement, or PhD is optional/preferred/equivalent to MSc."),
        "security_clearance": _noul("Does the posting explicitly require government/military security clearance (e.g. 'security clearance required', 'sikkerhetsklarering')?"),
        "exceeds_max_years": yr_q,
        "pure_frontend": _noul("Is this primarily a pure frontend / UI / web design engineering role (React/CSS/HTML/Figma focused with no backend, ML, data, or quantitative scope)?"),
        "nontechnical_pm": _noul("Is this primarily a non-technical product manager, project manager, scrum master, or business/commercial management role rather than a hands-on engineering/science/quant role?"),
        "track": {"type": "choice", "instructions": "Which configured career track best matches this full job posting?", "criteria": _track_criteria(profile)},
        "seniority": {"type": "choice", "instructions": "What seniority tier does this posting actually require?", "criteria": dict(_SENIORITY_CRITERIA)},
        "profile_fit": {"type": "score", "instructions": "How strong is the overall fit between this job posting and candidate_summary and target_tracks?", "criteria": list(_FIT_RUBRIC_LABELS)},
    }


def _safe_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except (OverflowError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _parse_prob(value: Any) -> float | None:
    return fval if (fval := _safe_finite_float(value)) is not None and 0.0 <= fval <= 1.0 else None


def _get_entry(answers: Mapping[str, Any], key: str) -> Mapping[str, Any] | None:
    return entry if isinstance(entry := answers.get(key), Mapping) and entry.get("type") != "refusal" else None


def _parse_noul_answer(answers: Mapping[str, Any], key: str) -> float | None:
    return _parse_prob(entry.get("noul")) if (entry := _get_entry(answers, key)) else None


def _parse_choice_answer(answers: Mapping[str, Any], key: str, valid_keys: frozenset[str] | set[str]) -> tuple[str | None, float | None]:
    if not (entry := _get_entry(answers, key)):
        return None, None
    raw = entry.get("choice")
    choice = raw.strip().lower() if isinstance(raw, str) and raw.strip() else None
    if choice not in valid_keys:
        return None, None
    conf = _parse_prob(entry.get("confidence"))
    if conf is None and isinstance(probs := entry.get("probabilities"), Mapping):
        conf = _parse_prob(probs.get(choice))
    return choice, conf


def _parse_score_answer(answers: Mapping[str, Any], key: str, *, num_levels: int = 5) -> tuple[float | None, float | None]:
    if not (entry := _get_entry(answers, key)) or (sval := _safe_finite_float(entry.get("score"))) is None:
        return None, None
    levels, zero_based = max(2, num_levels), True
    if (legend := entry.get("legend")) is not None:
        if not isinstance(legend, Mapping) or not legend:
            return None, None
        keys = {str(k) for k in legend}
        if keys == {str(i) for i in range(levels)}:
            zero_based = True
        elif keys == {str(i) for i in range(1, levels + 1)}:
            zero_based = False
        else:
            return None, None
    lo, hi = (0.0, float(levels - 1)) if zero_based else (1.0, float(levels))
    if not (lo <= sval <= hi):
        return None, None
    return round(1.0 + ((sval - lo) / float(levels - 1)) * 4.0, 4), _parse_prob(entry.get("confidence"))


class OpenRouterJevClient:
    """Pure-httpx client for TypeSafe Jev via OpenRouter's Decisions API."""

    def __init__(
        self, *, api_key: str | SecretStr | None = None, api_url: str | None = None,
        model: str = DEFAULT_JEV_MODEL, timeout: float = DEFAULT_JEV_TIMEOUT, max_retries: int = 2,
        backoff_base: float = 0.5, backoff_cap: float = 6.0, max_text_chars: int = DEFAULT_JEV_MAX_TEXT_CHARS,
        transport: httpx.BaseTransport | None = None, sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not (cleaned_model := model.strip()):
            raise JevError("Jev model name must be a non-empty string.")
        _validate_retry_params(timeout, max_retries, backoff_base, backoff_cap)
        if (raw_key := _unwrap_api_key(api_key)) is None:
            raise JevAuthenticationError("OPENROUTER_API_KEY is missing. Set OPENROUTER_API_KEY in your environment or ~/.config/job-crawler/.env to use OpenRouter Jev triage.")
        clean_url = _validate_jev_api_url((api_url or "").strip() or OPENROUTER_DECISIONS_URL)
        parsed = urlsplit(clean_url)
        self._api_key, self._endpoint, self._display_endpoint = SecretStr(raw_key), clean_url, f"{parsed.scheme}://{parsed.netloc}"
        self._model, self._timeout, self._max_retries = cleaned_model, timeout, max_retries
        self._backoff_base, self._backoff_cap, self._max_text_chars, self._sleep_fn = backoff_base, backoff_cap, max(500, int(max_text_chars)), sleep_fn
        kw: dict[str, Any] = {"timeout": timeout, "follow_redirects": False, "trust_env": parsed.scheme.lower() == "https"}
        if transport is not None:
            kw["transport"] = transport
        self._http_client = httpx.Client(**kw)

    @classmethod
    def from_secrets(
        cls, secrets: SecretsConfig, *, profile_model: str | None = None,
        timeout: float = DEFAULT_JEV_TIMEOUT, max_retries: int = 2, transport: httpx.BaseTransport | None = None,
    ) -> OpenRouterJevClient:
        return cls(api_key=secrets.effective_jev_api_key(), api_url=secrets.effective_jev_api_url(), model=secrets.effective_jev_model(profile_model), timeout=timeout, max_retries=max_retries, transport=transport)

    def close(self) -> None: self._http_client.close()
    def __enter__(self) -> OpenRouterJevClient: return self
    def __exit__(self, *args: object) -> None: self.close()
    @property
    def model(self) -> str: return self._model
    @property
    def endpoint(self) -> str: return self._endpoint
    def __repr__(self) -> str:
        return f"OpenRouterJevClient(model={self._model!r}, endpoint={self._display_endpoint!r}, timeout={self._timeout!r})"

    def decide(self, *, state: Mapping[str, Any] | str, questions: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        payload = {"model": self._model, "state": state, "questions": questions}
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json", "Accept": "application/json",
            "HTTP-Referer": "https://github.com/pashatheboss2/job-crawler", "X-Title": "PashasJobAgent",
        }
        total = self._max_retries + 1
        for attempt in range(total):
            try:
                with _suppress_sdk_logs(("httpx", "httpcore"), logging.INFO):
                    resp = self._http_client.post(self._endpoint, json=payload, headers=headers, follow_redirects=False, auth=None, timeout=self._timeout)
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, TimeoutError, ConnectionError) as exc:
                if attempt < self._max_retries:
                    if (d := _compute_backoff(attempt, self._backoff_base, self._backoff_cap)) > 0:
                        self._sleep_fn(d)
                    continue
                raise JevError(f"Jev Decisions request failed after {total} attempt(s) ({type(exc).__name__}).") from None
            except httpx.HTTPError as exc:
                raise JevError(f"Jev Decisions request failed due to HTTP client error ({type(exc).__name__}).") from None

            st = resp.status_code
            if st in (401, 403):
                raise JevAuthenticationError(f"OpenRouter rejected credentials for Jev Decisions API (HTTP {st}) at {self._display_endpoint!r}.")
            if 300 <= st < 400:
                raise JevError(f"Jev endpoint {self._display_endpoint!r} returned an HTTP {st} redirect, which is blocked so request data is not forwarded to an undisclosed origin.")
            if st in (408, 409, 429) or st >= 500:
                if attempt < self._max_retries:
                    if (d := _compute_backoff(attempt, self._backoff_base, self._backoff_cap, _parse_retry_after(resp.headers))) > 0:
                        self._sleep_fn(d)
                    continue
                raise JevError(f"Jev Decisions request failed after {total} attempt(s) (HTTP {st}).")
            if st != 200:
                raise JevError(f"Jev Decisions API rejected request for model {self._model!r} (HTTP {st}).")
            try:
                decoded = _STRICT_JSON_DECODER.decode(resp.text)
            except (json.JSONDecodeError, ValueError, RecursionError):
                raise LLMResponseError("Jev Decisions API returned invalid JSON.") from None
            if not isinstance(decoded, dict) or not isinstance(decoded.get("answers"), dict):
                raise LLMResponseError("Jev Decisions API response missing required 'answers' object.")
            return decoded["answers"]
        raise JevError("Jev Decisions request failed unexpectedly.")

    def _base_state(self, lead: RawLead, profile: CandidateProfile) -> dict[str, Any]:
        return {
            "candidate_summary": profile.candidate.summary or "Not provided", "target_seniority": list(profile.seniority_targets),
            "title": lead.title, "company": lead.company or "Unknown", "location": lead.location or "Unknown", "country": lead.country or "Unknown",
        }

    def triage_metadata(self, lead: RawLead, profile: CandidateProfile) -> MetadataTriageResult:
        snippet = (lead.description or "").strip()[:DEFAULT_JEV_MAX_SNIPPET_CHARS]
        answers = self.decide(state={**self._base_state(lead, profile), "snippet": snippet}, questions=build_metadata_questions(profile))
        ct, cc = _parse_choice_answer(answers, "coarse_track", set(profile.track_map()) | {NO_TRACK_MATCH})
        return MetadataTriageResult(
            is_plausible_match_prob=_parse_noul_answer(answers, "is_plausible_match"),
            is_senior_or_irrelevant_prob=_parse_noul_answer(answers, "is_senior_or_irrelevant"),
            coarse_track=ct, coarse_track_confidence=cc, detected_non_english=looks_non_english(f"{lead.title} {snippet}".strip()),
        )

    def triage_full_text(self, lead: RawLead, posting_text: str, profile: CandidateProfile) -> FullTextTriageResult:
        bounded = (posting_text or "").strip()[: self._max_text_chars]
        state = {
            **self._base_state(lead, profile),
            "target_tracks": [{"id": t.id, "name": t.name, "description": t.description} for t in profile.tracks],
            "max_years_required": profile.hard_gates.max_years_required, "posting_text": bounded,
        }
        answers = self.decide(state=state, questions=build_full_text_questions(profile))
        track, t_conf = _parse_choice_answer(answers, "track", set(profile.track_map()) | {NO_TRACK_MATCH})
        sen, s_conf = _parse_choice_answer(answers, "seniority", _VALID_SENIORITY_KEYS)
        fit, f_conf = _parse_score_answer(answers, "profile_fit", num_levels=len(_FIT_RUBRIC_LABELS))
        nouls = {f"{k}_prob": _parse_noul_answer(answers, k) for k in ("is_valid_single_posting", "is_open", "is_rolling", "phd_required", "security_clearance", "exceeds_max_years", "pure_frontend", "nontechnical_pm")}
        return FullTextTriageResult(
            **nouls, track=track, track_confidence=t_conf, seniority=sen, seniority_confidence=s_conf,
            profile_fit_score=fit, profile_fit_confidence=f_conf, detected_non_english=looks_non_english(f"{lead.title}\n{bounded[:4000]}"),
        )


__all__ = [
    "DEFAULT_JEV_MAX_SNIPPET_CHARS", "DEFAULT_JEV_MAX_TEXT_CHARS", "DEFAULT_JEV_TIMEOUT",
    "JevAuthenticationError", "JevError", "NO_TRACK_MATCH", "OpenRouterJevClient",
    "build_full_text_questions", "build_metadata_questions", "looks_non_english",
]
