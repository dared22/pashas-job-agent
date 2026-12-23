"""Frozen Pydantic v2 models for the fact-locked tailoring engine and adversarial GAN loop."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from job_crawler.documents.models import ATSParseCheck, KeywordCoverageReport, RenderSkillGroup


class _TailorFrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True)


def _clean_opt_str(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"expected string, got {type(value).__name__}")
    return value.strip()


def _clean_req_str(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"expected non-empty string, got {type(value).__name__}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("value must be a non-empty string")
    return cleaned


def _coerce_clean_str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("expected a sequence of strings")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"expected string item, got {type(item).__name__}")
        stripped = item.strip()
        if stripped:
            cleaned.append(stripped)
    return tuple(dict.fromkeys(cleaned))


def _coerce_paragraphs_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("expected a sequence of strings")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"expected string item, got {type(item).__name__}")
        stripped = item.strip()
        if stripped:
            cleaned.append(stripped)
    return tuple(cleaned)


def _reject_bool_int(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"expected integer, got {type(value).__name__}")
    return value


def _validate_finite_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected finite number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("numeric field must be finite")
    return result


OptStr = Annotated[str, BeforeValidator(_clean_opt_str)]
ReqStr = Annotated[str, BeforeValidator(_clean_req_str)]
UniqueStrTuple = Annotated[tuple[str, ...], BeforeValidator(_coerce_clean_str_tuple)]
ParagraphTuple = Annotated[tuple[str, ...], BeforeValidator(_coerce_paragraphs_tuple)]
ConfidenceInt = Annotated[int, BeforeValidator(_reject_bool_int), Field(ge=0, le=100)]
ScorePercentFloat = Annotated[float, BeforeValidator(_validate_finite_float), Field(ge=0.0, le=100.0)]
RubricScoreFloat = Annotated[float, BeforeValidator(_validate_finite_float), Field(ge=0.0, le=10.0)]
PositiveInt = Annotated[int, BeforeValidator(_reject_bool_int), Field(ge=1)]

RequirementPriority = Literal["must_have", "nice_to_have"]
MatchBand = Literal["direct", "transferable", "adjacent", "weak", "gap"]
QASource = Literal["qa_bank", "generated", "needs_user_input"]
VerificationCategory = Literal[
    "numeric_lock",
    "skill_lock",
    "entity_lock",
    "edit_guard",
    "ai_slop",
    "structure",
]
VerificationSeverity = Literal["error", "warning"]
CriticDocument = Literal["cv", "cover_letter"]
CriticVerdict = Literal["pass", "revise"]


class JobRequirements(_TailorFrozenModel):
    """Structured requirements extracted strictly from a PostingSnapshot."""

    role_title: ReqStr
    company: OptStr = ""
    must_have_skills: UniqueStrTuple = ()
    nice_to_have_skills: UniqueStrTuple = ()
    role_themes: UniqueStrTuple = ()
    company_specifics: UniqueStrTuple = ()
    posting_language: OptStr = "en"
    screening_prompts: UniqueStrTuple = ()

    @field_validator("posting_language")
    @classmethod
    def _default_posting_language(cls, value: str) -> str:
        return value.lower() or "en"


class RequirementMatch(_TailorFrozenModel):
    """Deterministic match between one job requirement and verified dossier evidence."""

    requirement: ReqStr
    priority: RequirementPriority
    confidence: ConfidenceInt
    band: MatchBand
    matched_bullet_ids: UniqueStrTuple = ()
    matched_skills: UniqueStrTuple = ()
    reframing_strategy: OptStr = ""


class MatchReport(_TailorFrozenModel):
    """Aggregate requirement-to-dossier match report."""

    matches: tuple[RequirementMatch, ...] = ()
    overall_fit: ScorePercentFloat
    reframeable_terms: UniqueStrTuple = ()
    true_gaps: UniqueStrTuple = ()


class TailoredBulletEdit(_TailorFrozenModel):
    """Single surgical edit to an existing verified bullet in CandidateDossier."""

    bullet_id: ReqStr
    text: ReqStr


class TailoredCVPlan(_TailorFrozenModel):
    """Constrained CV tailoring plan referencing verified dossier IDs and bullet edits."""

    profile_summary: OptStr = ""
    experience_ids: UniqueStrTuple = ()
    project_ids: UniqueStrTuple = ()
    publication_ids: UniqueStrTuple = ()
    bullet_edits: tuple[TailoredBulletEdit, ...] = ()
    skill_groups: tuple[RenderSkillGroup, ...] = ()
    include_additional: bool = True

    @field_validator("bullet_edits", "skill_groups", mode="before")
    @classmethod
    def _coerce_none_tuples(cls, value: Any) -> Any:
        return () if value is None else value


class TailoredCoverLetter(_TailorFrozenModel):
    """Structured cover letter body produced by the generator."""

    salutation: OptStr = ""
    paragraphs: ParagraphTuple = ()
    sign_off: OptStr = "Best regards,"

    @field_validator("sign_off")
    @classmethod
    def _default_sign_off(cls, value: str) -> str:
        return value or "Best regards,"


class QAAnswer(_TailorFrozenModel):
    """Single application screening question answer with provenance tracking."""

    question: ReqStr
    answer: OptStr = ""
    source: QASource
    needs_user_input: bool = False


class VerificationIssue(_TailorFrozenModel):
    """Single deterministic truthfulness, structure, or anti-slop finding."""

    category: VerificationCategory
    location: ReqStr
    detail: ReqStr
    severity: VerificationSeverity = "error"


class VerificationReport(_TailorFrozenModel):
    """Result of running the deterministic verifier gate."""

    passed: bool
    issues: tuple[VerificationIssue, ...] = ()


class CriticFlaggedSpan(_TailorFrozenModel):
    """Concrete span flagged by the adversarial critic for targeted revision."""

    document: CriticDocument
    quoted_text: ReqStr
    tell_category: ReqStr
    fix_instruction: ReqStr


class AdversarialCritique(_TailorFrozenModel):
    """5-axis blinded critique of rendered CV and cover letter PDF text."""

    human_authenticity: RubricScoreFloat
    voice_match: RubricScoreFloat
    keyword_naturalness: RubricScoreFloat
    claim_plausibility: RubricScoreFloat
    specificity: RubricScoreFloat
    overall_score: RubricScoreFloat
    verdict: CriticVerdict
    summary: OptStr = ""
    flagged_spans: tuple[CriticFlaggedSpan, ...] = ()

    @field_validator("flagged_spans", mode="before")
    @classmethod
    def _coerce_none_spans(cls, value: Any) -> Any:
        return () if value is None else value


class DocumentReview(AdversarialCritique):
    """Independent grades so an excellent CV cannot conceal a weak letter."""

    cv_score: RubricScoreFloat
    cover_letter_score: RubricScoreFloat


class TailorRoundRecord(_TailorFrozenModel):
    """Audit record for one round of the Generator -> Verifier -> Render -> Critic loop."""

    round_number: PositiveInt
    verification: VerificationReport
    ats_parse: ATSParseCheck
    keyword_coverage: KeywordCoverageReport
    critique: AdversarialCritique | None = None
    reviews: dict[str, DocumentReview] = Field(default_factory=dict)


class ApplicationPacketResult(_TailorFrozenModel):
    """Final output paths, scores, and round history for a generated application packet."""

    job_id: ReqStr
    packet_dir: Path
    cv_pdf_path: Path
    cover_letter_pdf_path: Path
    qa_answers_path: Path
    ats_report_path: Path
    critic_report_path: Path
    cv_diff_path: Path
    manifest_path: Path
    best_round: PositiveInt
    rounds: tuple[TailorRoundRecord, ...]
    ats_before: KeywordCoverageReport
    ats_after: KeywordCoverageReport
    critique: AdversarialCritique | None = None


__all__ = [
    "AdversarialCritique",
    "ApplicationPacketResult",
    "CriticDocument",
    "CriticFlaggedSpan",
    "CriticVerdict",
    "DocumentReview",
    "JobRequirements",
    "MatchBand",
    "MatchReport",
    "QAAnswer",
    "QASource",
    "RequirementMatch",
    "RequirementPriority",
    "TailorRoundRecord",
    "TailoredBulletEdit",
    "TailoredCVPlan",
    "TailoredCoverLetter",
    "VerificationCategory",
    "VerificationIssue",
    "VerificationReport",
    "VerificationSeverity",
]
