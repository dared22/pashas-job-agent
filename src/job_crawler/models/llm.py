"""LLM client protocol and structured LLM output schemas."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, Field

from job_crawler.models.profile import FitScoreFloat, ProbFloat, SkillSignal, _FrozenModel

if TYPE_CHECKING:
    from job_crawler.models.profile import CandidateProfile
    from job_crawler.models.source import RawLead

T = TypeVar("T", bound=BaseModel)


class SuggestedTrack(_FrozenModel):
    id: str
    name: str
    icon: str = "🎯"
    description: str = ""
    base_points: int = Field(default=24, ge=0, le=100)
    title_keywords: tuple[str, ...] = ()
    body_keywords: tuple[str, ...] = ()
    search_queries: tuple[str, ...] = ()
    require_priority_employer: bool = False


class CVAnalysisResult(_FrozenModel):
    candidate_name: str | None = None
    summary: str = ""
    graduation_year: int | None = None
    inferred_skills: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    suggested_seniority: tuple[str, ...] = ()
    suggested_tracks: tuple[SuggestedTrack, ...] = ()
    suggested_skill_signals: tuple[SkillSignal, ...] = ()


class PostingEvidence(_FrozenModel):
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


class MetadataTriageResult(_FrozenModel):
    is_plausible_match_prob: ProbFloat | None = None
    is_senior_or_irrelevant_prob: ProbFloat | None = None
    coarse_track: str | None = None
    coarse_track_confidence: ProbFloat | None = None
    detected_non_english: bool = False


class FullTextTriageResult(_FrozenModel):
    is_valid_single_posting_prob: ProbFloat | None = None
    is_open_prob: ProbFloat | None = None
    is_rolling_prob: ProbFloat | None = None
    phd_required_prob: ProbFloat | None = None
    security_clearance_prob: ProbFloat | None = None
    exceeds_max_years_prob: ProbFloat | None = None
    pure_frontend_prob: ProbFloat | None = None
    nontechnical_pm_prob: ProbFloat | None = None
    track: str | None = None
    track_confidence: ProbFloat | None = None
    seniority: str | None = None
    seniority_confidence: ProbFloat | None = None
    profile_fit_score: FitScoreFloat | None = None
    profile_fit_confidence: ProbFloat | None = None
    detected_non_english: bool = False


@runtime_checkable
class TriageClient(Protocol):
    @property
    def model(self) -> str: ...
    @property
    def endpoint(self) -> str: ...
    def triage_metadata(self, lead: RawLead, profile: CandidateProfile) -> MetadataTriageResult: ...
    def triage_full_text(self, lead: RawLead, posting_text: str, profile: CandidateProfile) -> FullTextTriageResult: ...


@runtime_checkable
class LLMClient(Protocol):
    @property
    def model(self) -> str: ...
    @property
    def base_url(self) -> str | None: ...
    def complete_json(self, system: str, user: str, response_model: type[T]) -> T: ...
