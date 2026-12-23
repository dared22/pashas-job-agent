"""OpenRouter Decisions API client for TypeSafe Jev System One triage."""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import re
import time
from collections.abc import Callable, Mapping
from importlib import resources
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import SecretStr

from job_crawler.config.settings import DEFAULT_JEV_MODEL, OPENROUTER_DECISIONS_URL, SecretsConfig
from job_crawler.llm.client import (
    _STRICT_JSON_DECODER,
    LLMAuthenticationError,
    LLMError,
    LLMResponseError,
    compute_backoff,
    post_json_once,
    unwrap_api_key,
    validate_and_split_base_url,
    validate_retry_params,
)
from job_crawler.models.config import CandidateProfile, RawLead
from job_crawler.models.pipeline import FullTextTriageResult, MetadataTriageResult

DEFAULT_JEV_TIMEOUT, DEFAULT_JEV_MAX_TEXT_CHARS, DEFAULT_JEV_MAX_SNIPPET_CHARS = 20.0, 16_000, 1_200
NO_TRACK_MATCH = "__no_track_match__"
_PROMPTS = json.loads(
    resources.files("job_crawler.config.data")
    .joinpath("jev_prompts.json")
    .read_text(encoding="utf-8")
)
_VALID_SENIORITY = frozenset(_PROMPTS["seniority"])
_NON_EN_DIAC_RE = re.compile(r"[æøåÆØÅäöüßÄÖÜ]")
_NON_EN_WORDS_RE = re.compile(
    r"\b(?:stilling(?:en|sbeskrivelse)?|søknadsfrist|arbeidsoppgaver|kvalifikasjoner|erfaring|utdanning|"
    r"arbeidssted|sommerjobb|nyutdannet|utvikler|rådgiver|stillingsprosent|fast\s+stilling|vi\s+søker|"
    r"om\s+oss|hos\s+oss|vacature|werkzaamheden|functie-eisen|stellenanzeige|aufgaben|anforderungen|"
    r"berufserfahrung|wir\s+suchen)\b",
    re.IGNORECASE,
)


class JevError(LLMError):
    pass


class JevAuthenticationError(LLMAuthenticationError, JevError):
    pass


def looks_non_english(text: str) -> bool:
    if not text or not text.strip():
        return False
    jobs, diacs = len(_NON_EN_WORDS_RE.findall(text)), len(_NON_EN_DIAC_RE.findall(text))
    return jobs >= 2 or (diacs >= 3 and jobs >= 1) or diacs >= 6


def validate_jev_api_url(url: str) -> str:
    try:
        clean_url, basic_auth = validate_and_split_base_url(url)
    except LLMError as exc:
        raise JevError(
            "Invalid JEV_API_URL: expected an https URL with a valid host, optional port, and no query string or fragment."
        ) from exc
    if basic_auth is not None:
        raise JevError("Invalid JEV_API_URL: embedded URL credentials (userinfo) are not allowed.")
    parts = urlsplit(clean_url)
    host = (parts.hostname or "").rstrip(".").lower()
    is_loopback = host == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            pass
    if parts.scheme.lower() != "https" and not is_loopback:
        raise JevError("Invalid JEV_API_URL: HTTPS is required for remote Jev endpoints.")
    return clean_url


def _noul(spec: list[str], **fmt: Any) -> dict[str, Any]:
    inst = spec[0].format(**fmt) if fmt else spec[0]
    return {
        "type": "noul",
        "instructions": inst,
        **(
            {
                "criteria": {
                    "true": spec[1].format(**fmt) if fmt else spec[1],
                    "false": spec[2].format(**fmt) if fmt else spec[2],
                }
            }
            if len(spec) == 3
            else {}
        ),
    }


def _track_criteria(profile: CandidateProfile) -> dict[str, str]:
    out = {
        t.id: (f"{t.name}: {t.description.strip()}" if t.description.strip() else t.name)
        + (f" (examples: {', '.join(t.title_keywords[:6])})" if t.title_keywords else "")
        for t in profile.tracks
    }
    out[NO_TRACK_MATCH] = "Does not match any of the candidate's configured career tracks."
    return out


def build_metadata_questions(profile: CandidateProfile) -> dict[str, dict[str, Any]]:
    return {
        "is_plausible_match": _noul(
            _PROMPTS["metadata_nouls"]["is_plausible_match"],
            seniority=", ".join(profile.seniority_targets) or "early-career",
        ),
        "is_senior_or_irrelevant": _noul(_PROMPTS["metadata_nouls"]["is_senior_or_irrelevant"]),
        "coarse_track": {
            "type": "choice",
            "instructions": "Which configured career track best matches this job lead metadata?",
            "criteria": _track_criteria(profile),
        },
    }


def build_full_text_questions(profile: CandidateProfile) -> dict[str, dict[str, Any]]:
    my = profile.hard_gates.max_years_required
    return {
        **{k: _noul(v) for k, v in _PROMPTS["full_text_nouls"].items()},
        "exceeds_max_years": _noul(_PROMPTS["years_zero"])
        if my == 0
        else _noul(_PROMPTS["years_n"], my=my),
        "track": {
            "type": "choice",
            "instructions": "Which configured career track best matches this full job posting?",
            "criteria": _track_criteria(profile),
        },
        "seniority": {
            "type": "choice",
            "instructions": "What seniority tier does this posting actually require?",
            "criteria": dict(_PROMPTS["seniority"]),
        },
        "profile_fit": {
            "type": "score",
            "instructions": "How strong is the overall fit between this job posting and candidate_summary and target_tracks?",
            "criteria": list(_PROMPTS["fit_rubric"]),
        },
    }


def _safe_float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        fv = float(v)
    except (OverflowError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _prob(v: Any) -> float | None:
    return fv if (fv := _safe_float(v)) is not None and 0.0 <= fv <= 1.0 else None


def _entry(answers: Mapping[str, Any], key: str) -> Mapping[str, Any] | None:
    return e if isinstance(e := answers.get(key), Mapping) and e.get("type") != "refusal" else None


def parse_noul_answer(answers: Mapping[str, Any], key: str) -> float | None:
    return _prob(e.get("noul")) if (e := _entry(answers, key)) else None


def _parse_choice(
    answers: Mapping[str, Any], key: str, valid: frozenset[str] | set[str]
) -> tuple[str | None, float | None]:
    if (
        not (e := _entry(answers, key))
        or not isinstance(raw := e.get("choice"), str)
        or (choice := raw.strip().lower()) not in valid
    ):
        return None, None
    conf = _prob(e.get("confidence"))
    if conf is None and isinstance(probs := e.get("probabilities"), Mapping):
        conf = _prob(probs.get(choice))
    return choice, conf


def _parse_score(
    answers: Mapping[str, Any], key: str, *, num_levels: int = 5
) -> tuple[float | None, float | None]:
    if not (e := _entry(answers, key)) or (sval := _safe_float(e.get("score"))) is None:
        return None, None
    levels, zero_based = max(2, num_levels), True
    if (legend := e.get("legend")) is not None:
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
    return (
        (round(1.0 + ((sval - lo) / float(levels - 1)) * 4.0, 4), _prob(e.get("confidence")))
        if lo <= sval <= hi
        else (None, None)
    )


class OpenRouterJevClient:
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
        if not (cleaned_model := model.strip()):
            raise JevError("Jev model name must be a non-empty string.")
        validate_retry_params(timeout, max_retries, backoff_base, backoff_cap)
        if (raw_key := unwrap_api_key(api_key)) is None:
            raise JevAuthenticationError(
                "OPENROUTER_API_KEY is missing. Set OPENROUTER_API_KEY in your environment or ~/.config/job-crawler/.env."
            )
        clean_url = validate_jev_api_url((api_url or "").strip() or OPENROUTER_DECISIONS_URL)
        parsed = urlsplit(clean_url)
        self._api_key, self._endpoint, self._display_endpoint = (
            SecretStr(raw_key),
            clean_url,
            f"{parsed.scheme}://{parsed.netloc}",
        )
        self._model, self._timeout, self._max_retries = cleaned_model, timeout, max_retries
        self._backoff_base, self._backoff_cap, self._max_text_chars, self._sleep_fn = (
            backoff_base,
            backoff_cap,
            max(500, int(max_text_chars)),
            sleep_fn,
        )
        kw: dict[str, Any] = {
            "timeout": timeout,
            "follow_redirects": False,
            "trust_env": parsed.scheme.lower() == "https",
        }
        if transport is not None:
            kw["transport"] = transport
        self._http_client = httpx.Client(**kw)

    @classmethod
    def from_secrets(
        cls, secrets: SecretsConfig, *, profile_model: str | None = None, **kwargs: Any
    ) -> OpenRouterJevClient:
        return cls(
            api_key=secrets.effective_jev_api_key(),
            api_url=secrets.effective_jev_api_url(),
            model=secrets.effective_jev_model(profile_model),
            **kwargs,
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
        return f"OpenRouterJevClient(model={self._model!r}, endpoint={self._display_endpoint!r}, timeout={self._timeout!r})"

    def decide(
        self, *, state: Mapping[str, Any] | str, questions: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, Any]:
        payload = {"model": self._model, "state": state, "questions": questions}
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "HTTP-Referer": "https://github.com/pashatheboss2/job-crawler",
            "X-Title": "PashasJobAgent",
        }
        total = self._max_retries + 1
        for attempt in range(total):
            resp, ra, retry_err = post_json_once(
                self._http_client,
                self._endpoint,
                payload,
                headers,
                timeout=self._timeout,
                log_prefixes=("httpx", "httpcore"),
                log_level=logging.INFO,
                err_cls=JevError,
                auth_cls=JevAuthenticationError,
                display_endpoint=self._display_endpoint,
                label="OpenRouter Jev Decisions",
                auth_hint="Verify OPENROUTER_API_KEY",
                auth=None,
            )
            if retry_err is not None:
                if attempt < self._max_retries:
                    if (
                        d := compute_backoff(attempt, self._backoff_base, self._backoff_cap, ra)
                    ) > 0:
                        self._sleep_fn(d)
                    continue
                raise JevError(f"{retry_err} (after {total} attempt(s))") from None
            assert resp is not None
            if resp.status_code != 200:
                raise JevError(
                    f"Jev Decisions API rejected request for model {self._model!r} (HTTP {resp.status_code})."
                )
            try:
                decoded = _STRICT_JSON_DECODER.decode(resp.text)
            except (json.JSONDecodeError, ValueError, RecursionError):
                raise LLMResponseError("Jev Decisions API returned invalid JSON.") from None
            if not isinstance(decoded, dict) or not isinstance(decoded.get("answers"), dict):
                raise LLMResponseError(
                    "Jev Decisions API response missing required 'answers' object."
                )
            return decoded["answers"]
        raise JevError("Jev Decisions request failed unexpectedly.")

    def _base_state(self, lead: RawLead, profile: CandidateProfile) -> dict[str, Any]:
        return {
            "candidate_summary": profile.candidate.summary or "Not provided",
            "target_seniority": list(profile.seniority_targets),
            "title": lead.title,
            "company": lead.company or "Unknown",
            "location": lead.location or "Unknown",
            "country": lead.country or "Unknown",
        }

    def triage_metadata(self, lead: RawLead, profile: CandidateProfile) -> MetadataTriageResult:
        snippet = (lead.description or "").strip()[:DEFAULT_JEV_MAX_SNIPPET_CHARS]
        answers = self.decide(
            state={**self._base_state(lead, profile), "snippet": snippet},
            questions=build_metadata_questions(profile),
        )
        ct, cc = _parse_choice(answers, "coarse_track", set(profile.track_map()) | {NO_TRACK_MATCH})
        return MetadataTriageResult(
            is_plausible_match_prob=parse_noul_answer(answers, "is_plausible_match"),
            is_senior_or_irrelevant_prob=parse_noul_answer(answers, "is_senior_or_irrelevant"),
            coarse_track=ct,
            coarse_track_confidence=cc,
            detected_non_english=looks_non_english(f"{lead.title} {snippet}".strip()),
        )

    def triage_full_text(
        self, lead: RawLead, posting_text: str, profile: CandidateProfile
    ) -> FullTextTriageResult:
        bounded = (posting_text or "").strip()[: self._max_text_chars]
        answers = self.decide(
            state={
                **self._base_state(lead, profile),
                "target_tracks": [
                    {"id": t.id, "name": t.name, "description": t.description}
                    for t in profile.tracks
                ],
                "max_years_required": profile.hard_gates.max_years_required,
                "posting_text": bounded,
            },
            questions=build_full_text_questions(profile),
        )
        track, t_conf = _parse_choice(answers, "track", set(profile.track_map()) | {NO_TRACK_MATCH})
        sen, s_conf = _parse_choice(answers, "seniority", _VALID_SENIORITY)
        fit, f_conf = _parse_score(answers, "profile_fit", num_levels=len(_PROMPTS["fit_rubric"]))
        nouls = {
            f"{k}_prob": parse_noul_answer(answers, k)
            for k in (
                "is_valid_single_posting",
                "is_open",
                "is_rolling",
                "phd_required",
                "security_clearance",
                "exceeds_max_years",
                "pure_frontend",
                "nontechnical_pm",
            )
        }
        return FullTextTriageResult(
            **nouls,
            track=track,
            track_confidence=t_conf,
            seniority=sen,
            seniority_confidence=s_conf,
            profile_fit_score=fit,
            profile_fit_confidence=f_conf,
            detected_non_english=looks_non_english(f"{lead.title}\n{bounded[:4000]}"),
        )
