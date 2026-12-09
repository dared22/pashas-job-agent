"""Shared frozen Pydantic data contracts for job-crawler v1."""

from __future__ import annotations

from job_crawler.models.delivery import (
    ChunkStatus, DeliveryChannelType, DeliveryChunk, DeliveryRecord, DeliveryResult, DeliveryStatus,
)
from job_crawler.models.job import DigestArtifact, LedgerRecord, LedgerStatus, SelectedJob, VerifiedCandidate
from job_crawler.models.llm import (
    CVAnalysisResult, FullTextTriageResult, LLMClient, MetadataTriageResult,
    PostingEvidence, SuggestedTrack, TriageClient,
)
from job_crawler.models.profile import (
    CandidateInfo, CandidateProfile, CoverageConfig, CrossBonus, DeliveryConfig, EmployerTarget,
    GeographyConfig, HardGatesConfig, JevConfig, LimitsConfig, SkillSignal, TrackConfig,
    normalize_country_code,
)
from job_crawler.models.source import (
    ATSBoardsConfig, BindeleddetSourceConfig, BoardTarget, BraveSearchConfig, FinnSourceConfig,
    LinkedInStagingConfig, RawLead, SourceAttempt, SourcesConfig, SourceStatus,
)

__all__ = [
    "ATSBoardsConfig", "BindeleddetSourceConfig", "BoardTarget", "BraveSearchConfig",
    "CVAnalysisResult", "CandidateInfo", "CandidateProfile", "ChunkStatus", "CoverageConfig",
    "CrossBonus", "DeliveryChannelType", "DeliveryChunk", "DeliveryConfig", "DeliveryRecord",
    "DeliveryResult", "DeliveryStatus", "DigestArtifact", "EmployerTarget", "FinnSourceConfig",
    "FullTextTriageResult", "GeographyConfig", "HardGatesConfig", "JevConfig", "LLMClient",
    "LedgerRecord", "LedgerStatus", "LimitsConfig", "LinkedInStagingConfig", "MetadataTriageResult",
    "PostingEvidence", "RawLead", "SelectedJob", "SkillSignal", "SourceAttempt", "SourceStatus",
    "SourcesConfig", "SuggestedTrack", "TrackConfig", "TriageClient", "VerifiedCandidate",
    "normalize_country_code",
]
