"""Frozen Pydantic v2 models for posting snapshots, application tracking, tailoring, and critic review."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, field_validator, model_validator

from job_crawler.documents.models import ATSParseCheck, KeywordCoverageReport, RenderSkillGroup
from job_crawler.models._types import (
    SAFE_JOB_ID_RE,
    CleanStrTuple,
    ConfidenceInt,
    CountryCode,
    FrozenModel,
    JobId,
    OptFiniteFloat,
    OptInt,
    OptStr,
    ParagraphTuple,
    ReqStr,
    RubricScoreFloat,
    ScorePercentFloat,
    StrictPosInt,
    none_to_empty,
)
from job_crawler.models.pipeline import _JobFields

ATSPlatform = Literal["greenhouse", "lever", "ashby", "workday", "finn", "bindeleddet", "custom"]
ApplicationStatus = Literal[
    "queued",
    "packet_ready",
    "approved",
    "submitted",
    "needs_manual_submit",
    "interviewing",
    "offer",
    "rejected",
    "withdrawn",
]
APPLICATION_STATUSES: tuple[ApplicationStatus, ...] = (
    "queued",
    "packet_ready",
    "approved",
    "submitted",
    "needs_manual_submit",
    "interviewing",
    "offer",
    "rejected",
    "withdrawn",
)
RequirementPriority = Literal["must_have", "nice_to_have"]
MatchBand = Literal["direct", "transferable", "adjacent", "weak", "gap"]
QASource = Literal["qa_bank", "generated", "needs_user_input"]
VerificationCategory = Literal[
    "numeric_lock", "skill_lock", "entity_lock", "edit_guard", "ai_slop", "structure"
]
VerificationSeverity = Literal["error", "warning"]
CriticDocument = Literal["cv", "cover_letter"]
CriticVerdict = Literal["pass", "revise"]


class PostingSnapshot(_JobFields):
    job_id: JobId
    url: ReqStr
    title: ReqStr
    alternate_urls: Annotated[tuple[str, ...], BeforeValidator(none_to_empty)] = ()
    apply_url: str | None = None
    ats_platform: ATSPlatform = "custom"
    score: OptInt = None
    description: str = ""
    requirements: str = ""
    skills: Annotated[tuple[str, ...], BeforeValidator(none_to_empty)] = ()
    source_id: str | None = None
    saved_at: ReqStr
    apply_url_explicit: bool = False

    @model_validator(mode="before")
    @classmethod
    def _default_apply_url_explicit(cls, data: object) -> object:
        if (
            isinstance(data, dict)
            and "apply_url_explicit" not in data
            and isinstance(raw := data.get("apply_url"), str)
            and raw.strip()
        ):
            return {**data, "apply_url_explicit": True}
        return data


class StatusTransition(FrozenModel):
    from_status: ApplicationStatus | None = None
    to_status: ApplicationStatus
    at: ReqStr
    note: str = ""


class ApplicationRecord(FrozenModel):
    job_id: JobId
    url: ReqStr
    title: ReqStr
    company: str = ""
    country: CountryCode = "EU"
    lane: str | None = None
    match_score: OptInt = None
    ats_platform: ATSPlatform = "custom"
    status: ApplicationStatus = "queued"
    packet_dir: str | None = None
    cv_pdf_path: str | None = None
    cover_letter_pdf_path: str | None = None
    ats_score_before: OptFiniteFloat = None
    ats_score_after: OptFiniteFloat = None
    critic_score: OptFiniteFloat = None
    ghost_warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    created_at: ReqStr
    updated_at: ReqStr
    submitted_at: str | None = None
    history: tuple[StatusTransition, ...] = ()


class JobRequirements(FrozenModel):
    role_title: ReqStr
    company: OptStr = ""
    must_have_skills: CleanStrTuple = ()
    nice_to_have_skills: CleanStrTuple = ()
    role_themes: CleanStrTuple = ()
    company_specifics: CleanStrTuple = ()
    posting_language: OptStr = "en"
    screening_prompts: CleanStrTuple = ()

    @field_validator("posting_language")
    @classmethod
    def _default_lang(cls, value: str) -> str:
        return value.lower() or "en"


class RequirementMatch(FrozenModel):
    requirement: ReqStr
    priority: RequirementPriority
    confidence: ConfidenceInt
    band: MatchBand
    matched_bullet_ids: CleanStrTuple = ()
    matched_skills: CleanStrTuple = ()
    reframing_strategy: OptStr = ""


class MatchReport(FrozenModel):
    matches: tuple[RequirementMatch, ...] = ()
    overall_fit: ScorePercentFloat
    reframeable_terms: CleanStrTuple = ()
    true_gaps: CleanStrTuple = ()


class TailoredBulletEdit(FrozenModel):
    bullet_id: ReqStr
    text: ReqStr


class TailoredCVPlan(FrozenModel):
    profile_summary: OptStr = ""
    experience_ids: CleanStrTuple = ()
    project_ids: CleanStrTuple = ()
    publication_ids: CleanStrTuple = ()
    bullet_edits: Annotated[tuple[TailoredBulletEdit, ...], BeforeValidator(none_to_empty)] = ()
    skill_groups: Annotated[tuple[RenderSkillGroup, ...], BeforeValidator(none_to_empty)] = ()
    include_additional: bool = True


class TailoredCoverLetter(FrozenModel):
    salutation: OptStr = ""
    paragraphs: ParagraphTuple = ()
    sign_off: OptStr = "Best regards,"

    @field_validator("sign_off")
    @classmethod
    def _default_sign_off(cls, value: str) -> str:
        return value or "Best regards,"


class QAAnswer(FrozenModel):
    question: ReqStr
    answer: OptStr = ""
    source: QASource
    needs_user_input: bool = False


class VerificationIssue(FrozenModel):
    category: VerificationCategory
    location: ReqStr
    detail: ReqStr
    severity: VerificationSeverity = "error"


class VerificationReport(FrozenModel):
    passed: bool
    issues: tuple[VerificationIssue, ...] = ()


class CriticFlaggedSpan(FrozenModel):
    document: CriticDocument
    quoted_text: ReqStr
    tell_category: ReqStr
    fix_instruction: ReqStr


class AdversarialCritique(FrozenModel):
    human_authenticity: RubricScoreFloat
    voice_match: RubricScoreFloat
    keyword_naturalness: RubricScoreFloat
    claim_plausibility: RubricScoreFloat
    specificity: RubricScoreFloat
    overall_score: RubricScoreFloat
    verdict: CriticVerdict
    summary: OptStr = ""
    flagged_spans: Annotated[tuple[CriticFlaggedSpan, ...], BeforeValidator(none_to_empty)] = ()


class DocumentReview(AdversarialCritique):
    cv_score: RubricScoreFloat
    cover_letter_score: RubricScoreFloat


class TailorRoundRecord(FrozenModel):
    round_number: StrictPosInt
    verification: VerificationReport
    ats_parse: ATSParseCheck
    keyword_coverage: KeywordCoverageReport
    critique: AdversarialCritique | None = None
    reviews: dict[str, DocumentReview] = Field(default_factory=dict)


class ApplicationPacketResult(FrozenModel):
    job_id: ReqStr
    packet_dir: Path
    cv_pdf_path: Path
    cover_letter_pdf_path: Path
    qa_answers_path: Path
    ats_report_path: Path
    critic_report_path: Path
    cv_diff_path: Path
    manifest_path: Path
    best_round: StrictPosInt
    rounds: tuple[TailorRoundRecord, ...]
    ats_before: KeywordCoverageReport
    ats_after: KeywordCoverageReport
    critique: AdversarialCritique | None = None


_UNUSED_KEEP = SAFE_JOB_ID_RE
