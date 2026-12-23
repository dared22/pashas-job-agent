"""Shared frozen Pydantic data contracts for job-crawler (apply models lazily loaded)."""

from __future__ import annotations

from typing import Any

from job_crawler.models._types import (
    SAFE_JOB_ID_RE as SAFE_JOB_ID_RE,
    VALID_COUNTRY_CODES as VALID_COUNTRY_CODES,
    FrozenModel as FrozenModel,
    _FrozenModel as _FrozenModel,
    normalize_country_code as normalize_country_code,
)
from job_crawler.models.config import (
    ATSBoardsConfig as ATSBoardsConfig,
    BindeleddetSourceConfig as BindeleddetSourceConfig,
    BoardTarget as BoardTarget,
    BraveSearchConfig as BraveSearchConfig,
    CandidateInfo as CandidateInfo,
    CandidateProfile as CandidateProfile,
    CoverageConfig as CoverageConfig,
    CrossBonus as CrossBonus,
    DeliveryConfig as DeliveryConfig,
    EmployerTarget as EmployerTarget,
    FinnSourceConfig as FinnSourceConfig,
    GeographyConfig as GeographyConfig,
    HardGatesConfig as HardGatesConfig,
    JevConfig as JevConfig,
    LimitsConfig as LimitsConfig,
    LinkedInStagingConfig as LinkedInStagingConfig,
    RawLead as RawLead,
    SkillSignal as SkillSignal,
    SourceAttempt as SourceAttempt,
    SourcesConfig as SourcesConfig,
    SourceStatus as SourceStatus,
    TrackConfig as TrackConfig,
)
from job_crawler.models.dossier import (
    CandidateDossier as CandidateDossier,
    EducationEntry as EducationEntry,
    ExperienceEntry as ExperienceEntry,
    IdentityInfo as IdentityInfo,
    ProjectEntry as ProjectEntry,
    PublicationEntry as PublicationEntry,
    QABank as QABank,
    SkillGroup as SkillGroup,
    StyleConfig as StyleConfig,
    VerifiedBullet as VerifiedBullet,
)
from job_crawler.models.pipeline import (
    ChunkStatus as ChunkStatus,
    CompBasis as CompBasis,
    CVAnalysisResult as CVAnalysisResult,
    DeliveryChannelType as DeliveryChannelType,
    DeliveryChunk as DeliveryChunk,
    DeliveryRecord as DeliveryRecord,
    DeliveryResult as DeliveryResult,
    DeliveryStatus as DeliveryStatus,
    DigestArtifact as DigestArtifact,
    FullTextTriageResult as FullTextTriageResult,
    LedgerRecord as LedgerRecord,
    LedgerStatus as LedgerStatus,
    LLMClient as LLMClient,
    MetadataTriageResult as MetadataTriageResult,
    PostingEvidence as PostingEvidence,
    SelectedJob as SelectedJob,
    SuggestedTrack as SuggestedTrack,
    TriageClient as TriageClient,
    VerifiedCandidate as VerifiedCandidate,
)

_APPLY_EXPORTS = frozenset(
    {
        "APPLICATION_STATUSES",
        "ATSPlatform",
        "AdversarialCritique",
        "ApplicationPacketResult",
        "ApplicationRecord",
        "ApplicationStatus",
        "CriticDocument",
        "CriticFlaggedSpan",
        "CriticVerdict",
        "DocumentReview",
        "JobRequirements",
        "MatchBand",
        "MatchReport",
        "PostingSnapshot",
        "QAAnswer",
        "QASource",
        "RequirementMatch",
        "RequirementPriority",
        "StatusTransition",
        "TailorRoundRecord",
        "TailoredBulletEdit",
        "TailoredCVPlan",
        "TailoredCoverLetter",
        "VerificationCategory",
        "VerificationIssue",
        "VerificationReport",
        "VerificationSeverity",
    }
)


def __getattr__(name: str) -> Any:
    if name in _APPLY_EXPORTS:
        from job_crawler.models import apply

        return getattr(apply, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
