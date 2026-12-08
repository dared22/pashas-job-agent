"""LLM client protocol and structured LLM output schemas."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from job_crawler.models.profile import SkillSignal

if TYPE_CHECKING:
    from job_crawler.models.profile import CandidateProfile
    from job_crawler.models.source import RawLead

T = TypeVar("T", bound=BaseModel)


class SuggestedTrack(BaseModel):
    """Career track proposed by the LLM during CV onboarding."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    icon: str = "🎯"
    description: str = ""
    base_points: int = Field(default=24, ge=0, le=100)
    title_keywords: tuple[str, ...] = ()
    body_keywords: tuple[str, ...] = ()
    search_queries: tuple[str, ...] = ()
    require_priority_employer: bool = False


class CVAnalysisResult(BaseModel):
    """Structured CV analysis returned by the LLM during onboarding."""

    model_config = ConfigDict(frozen=True)

    candidate_name: str | None = None
    summary: str = ""
    graduation_year: int | None = None
    inferred_skills: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    suggested_seniority: tuple[str, ...] = ()
    suggested_tracks: tuple[SuggestedTrack, ...] = ()
    suggested_skill_signals: tuple[SkillSignal, ...] = ()


class PostingEvidence(BaseModel):
    """Structured factual evidence extracted from a single verified job posting."""

    model_config = ConfigDict(frozen=True)

    open: bool | None = None
    deadline: str | None = None
    rolling: bool | None = None
    phd_required: bool | None = None
    security_clearance: bool | None = None
    years_required: float | None = None
    seniority: str | None = None
    lane: str | None = None
    skills: tuple[str, ...] | None = None
    language_requirement: str | None = None
    work_authorization: str | None = None
    compensation: str | None = None
    compensation_basis: Literal["employer_disclosed", "estimate"] | None = None
    why: str | None = None


class MetadataTriageResult(BaseModel):
    """Pass 1 Jev decision output evaluated from lead metadata/snippet prior to HTTP fetch."""

    model_config = ConfigDict(frozen=True)

    is_plausible_match_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    is_senior_or_irrelevant_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    coarse_track: str | None = None
    coarse_track_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    detected_non_english: bool = False

    @field_validator(
        "is_plausible_match_prob",
        "is_senior_or_irrelevant_prob",
        "coarse_track_confidence",
    )
    @classmethod
    def _validate_finite_prob(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not math.isfinite(value):
            raise ValueError("probability must be finite")
        return float(value)


class FullTextTriageResult(BaseModel):
    """Pass 2 Jev decision output evaluated over full verified posting text."""

    model_config = ConfigDict(frozen=True)

    is_valid_single_posting_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    is_open_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    is_rolling_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    phd_required_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    security_clearance_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    exceeds_max_years_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    pure_frontend_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    nontechnical_pm_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    track: str | None = None
    track_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    seniority: str | None = None
    seniority_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    profile_fit_score: float | None = Field(default=None, ge=1.0, le=5.0)
    profile_fit_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    detected_non_english: bool = False

    @field_validator(
        "is_valid_single_posting_prob",
        "is_open_prob",
        "is_rolling_prob",
        "phd_required_prob",
        "security_clearance_prob",
        "exceeds_max_years_prob",
        "pure_frontend_prob",
        "nontechnical_pm_prob",
        "track_confidence",
        "seniority_confidence",
        "profile_fit_score",
        "profile_fit_confidence",
    )
    @classmethod
    def _validate_finite_float(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not math.isfinite(value):
            raise ValueError("triage numeric field must be finite")
        return float(value)


@runtime_checkable
class TriageClient(Protocol):
    """Provider-agnostic interface for System One decision triage (e.g. OpenRouter Jev)."""

    @property
    def model(self) -> str: ...

    @property
    def endpoint(self) -> str: ...

    def triage_metadata(
        self,
        lead: RawLead,
        profile: CandidateProfile,
    ) -> MetadataTriageResult: ...

    def triage_full_text(
        self,
        lead: RawLead,
        posting_text: str,
        profile: CandidateProfile,
    ) -> FullTextTriageResult: ...


@runtime_checkable
class LLMClient(Protocol):
    """Provider-agnostic interface for structured JSON completions."""

    @property
    def model(self) -> str: ...

    @property
    def base_url(self) -> str | None: ...

    def complete_json(
        self,
        system: str,
        user: str,
        response_model: type[T],
    ) -> T: ...
