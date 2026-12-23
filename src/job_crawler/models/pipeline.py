"""Job pipeline, ledger, digest, delivery, and LLM/triage data contracts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, Field

from job_crawler.models._types import CountryCode, FitScoreFloat, FrozenModel, ProbFloat
from job_crawler.models.config import SkillSignal, SourceAttempt, _TrackFields

if TYPE_CHECKING:
    from job_crawler.models.config import CandidateProfile, RawLead

T = TypeVar("T", bound=BaseModel)
LedgerStatus = Literal[
    "reported", "pending_delivery", "eligible_unreported", "rejected", "legacy_seen"
]
CompBasis = Literal["employer_disclosed", "estimate"]
DeliveryChannelType = Literal["terminal", "telegram"]
ChunkStatus = Literal["pending", "sent", "failed"]
DeliveryStatus = Literal["pending", "partially_sent", "delivered", "failed"]


class _JobFields(FrozenModel):
    title: str
    company: str = ""
    location: str = ""
    country: CountryCode = "EU"
    url: str
    alternate_urls: tuple[str, ...] = ()
    source: str | None = None
    lane: str | None = None
    seniority: str | None = None
    posted_at: str | None = None
    deadline: str | None = None
    rolling: bool | None = None
    work_authorization: str | None = None
    language_requirement: str | None = None
    compensation: str | None = None
    compensation_basis: CompBasis | None = None
    why: str | None = None


class VerifiedCandidate(_JobFields):
    description: str = ""
    requirements: str = ""
    skills: tuple[str, ...] | None = None
    open: bool | None = True
    phd_required: bool | None = None
    security_clearance: bool | None = None
    years_required: float | None = None
    fit_reason: str | None = None
    employer_tier: str | None = None
    employer_evidence: str | None = None
    employer_evidence_url: str | None = None
    compensation_source_url: str | None = None
    evidence_verified: bool = False
    manual_score_adjustment: int = 0
    pure_frontend: bool | None = None
    nontechnical_pm: bool | None = None
    ml_quant: bool | None = None
    jev_fit_score: FitScoreFloat | None = None
    jev_exceeds_max_years: bool | None = None
    jev_triage_summary: str | None = None
    score: int | None = None
    signals: tuple[str, ...] = ()
    status: LedgerStatus | None = None
    rejection_reason: str | None = None
    content_hash: str | None = None
    source_content_hash: str | None = None


class SelectedJob(_JobFields):
    lane: str
    seniority: str = "junior"
    score: int
    signals: tuple[str, ...] = ()
    compensation_source_url: str | None = None
    ml_quant: bool | None = None


class LedgerRecord(FrozenModel):
    url: str
    alternate_urls: tuple[str, ...] = ()
    title: str = ""
    company: str = ""
    country: CountryCode | None = None
    lane: str | None = None
    score: int | None = None
    status: LedgerStatus
    rejection_reason: str | None = None
    content_hash: str | None = None
    source_content_hash: str | None = None
    first_seen: str | None = None
    last_seen: str | None = None
    reported_at: str | None = None


class DigestArtifact(FrozenModel):
    generated_at: str
    message: str
    selected_urls: tuple[str, ...] = ()
    selected_jobs: tuple[SelectedJob, ...] = ()
    sources: tuple[SourceAttempt, ...] = ()
    coverage_warnings: tuple[str, ...] = ()
    digest_hash: str = ""


class DeliveryChunk(FrozenModel):
    index: int = Field(ge=0)
    text: str
    job_urls: tuple[str, ...] = ()
    status: ChunkStatus = "pending"
    attempts: int = Field(default=0, ge=0)
    sent_at: str | None = None
    telegram_message_id: int | None = None
    last_error: str | None = None


class DeliveryRecord(FrozenModel):
    delivery_id: str
    created_at: str
    channel: DeliveryChannelType
    digest_hash: str
    selected_urls: tuple[str, ...] = ()
    chunks: tuple[DeliveryChunk, ...] = ()
    status: DeliveryStatus = "pending"


class DeliveryResult(FrozenModel):
    record: DeliveryRecord
    delivered: bool
    sent_chunks: int = Field(default=0, ge=0)
    failed_chunks: int = Field(default=0, ge=0)
    total_chunks: int = Field(default=0, ge=0)
    error: str | None = None


class SuggestedTrack(_TrackFields):
    pass


class CVAnalysisResult(FrozenModel):
    candidate_name: str | None = None
    summary: str = ""
    graduation_year: int | None = None
    inferred_skills: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    suggested_seniority: tuple[str, ...] = ()
    suggested_tracks: tuple[SuggestedTrack, ...] = ()
    suggested_skill_signals: tuple[SkillSignal, ...] = ()


class PostingEvidence(FrozenModel):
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
    compensation_basis: CompBasis | None = None
    why: str | None = None


class MetadataTriageResult(FrozenModel):
    is_plausible_match_prob: ProbFloat | None = None
    is_senior_or_irrelevant_prob: ProbFloat | None = None
    coarse_track: str | None = None
    coarse_track_confidence: ProbFloat | None = None
    detected_non_english: bool = False


class FullTextTriageResult(FrozenModel):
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
    def triage_full_text(
        self, lead: RawLead, posting_text: str, profile: CandidateProfile
    ) -> FullTextTriageResult: ...


@runtime_checkable
class LLMClient(Protocol):
    @property
    def model(self) -> str: ...
    @property
    def base_url(self) -> str | None: ...
    def complete_json(self, system: str, user: str, response_model: type[T]) -> T: ...
