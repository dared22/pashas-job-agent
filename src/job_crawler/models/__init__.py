"""Shared frozen Pydantic data contracts for job-crawler (apply models lazily loaded)."""

from __future__ import annotations

from typing import Any

from job_crawler.models._types import (
    SAFE_JOB_ID_RE,
    VALID_COUNTRY_CODES,
    FrozenModel,
    _FrozenModel,
    normalize_country_code,
)
from job_crawler.models.config import (
    ATSBoardsConfig,
    BindeleddetSourceConfig,
    BoardTarget,
    BraveSearchConfig,
    CandidateInfo,
    CandidateProfile,
    CoverageConfig,
    CrossBonus,
    DeliveryConfig,
    EmployerTarget,
    FinnSourceConfig,
    GeographyConfig,
    HardGatesConfig,
    JevConfig,
    LimitsConfig,
    LinkedInStagingConfig,
    RawLead,
    SkillSignal,
    SourceAttempt,
    SourcesConfig,
    SourceStatus,
    TrackConfig,
)
from job_crawler.models.dossier import (
    CandidateDossier,
    EducationEntry,
    ExperienceEntry,
    IdentityInfo,
    ProjectEntry,
    PublicationEntry,
    QABank,
    SkillGroup,
    StyleConfig,
    VerifiedBullet,
)
from job_crawler.models.pipeline import (
    ChunkStatus,
    CompBasis,
    CVAnalysisResult,
    DeliveryChannelType,
    DeliveryChunk,
    DeliveryRecord,
    DeliveryResult,
    DeliveryStatus,
    DigestArtifact,
    FullTextTriageResult,
    LedgerRecord,
    LedgerStatus,
    LLMClient,
    MetadataTriageResult,
    PostingEvidence,
    SelectedJob,
    SuggestedTrack,
    TriageClient,
    VerifiedCandidate,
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
