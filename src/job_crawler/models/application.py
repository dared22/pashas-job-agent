"""Frozen Pydantic v2 models for job posting snapshots and application tracking."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import ValidationInfo, field_validator, model_validator

from job_crawler.models.job import CompBasis
from job_crawler.models.profile import CountryCode, _FrozenModel

ATSPlatform = Literal[
    "greenhouse",
    "lever",
    "ashby",
    "workday",
    "finn",
    "bindeleddet",
    "custom",
]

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

SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def _validate_job_id(value: str) -> str:
    cleaned = value.strip()
    if not SAFE_JOB_ID_RE.fullmatch(cleaned):
        raise ValueError(f"invalid filesystem-safe job_id: {value!r}")
    return cleaned


def _validate_nonempty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be non-empty")
    return cleaned


def _validate_optional_int(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("integer field must not be a boolean")
    return value


def _validate_optional_finite_float(value: float | None) -> float | None:
    if value is not None and not math.isfinite(value):
        raise ValueError("numeric field must be a finite number")
    return value


def _reject_bool(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("numeric field must not be a boolean")
    return value


class PostingSnapshot(_FrozenModel):
    """Full cached job description snapshot keyed by deterministic URL-derived job_id."""

    job_id: str
    url: str
    alternate_urls: tuple[str, ...] = ()
    apply_url: str | None = None
    ats_platform: ATSPlatform = "custom"
    title: str
    company: str = ""
    location: str = ""
    country: CountryCode = "EU"
    lane: str | None = None
    seniority: str | None = None
    score: int | None = None
    description: str = ""
    requirements: str = ""
    skills: tuple[str, ...] = ()
    posted_at: str | None = None
    deadline: str | None = None
    rolling: bool | None = None
    work_authorization: str | None = None
    language_requirement: str | None = None
    compensation: str | None = None
    compensation_basis: CompBasis | None = None
    why: str | None = None
    source: str | None = None
    source_id: str | None = None
    saved_at: str
    # True when apply_url was supplied explicitly rather than inferred from alternate_urls.
    # Persisted inside the snapshot payload so provenance can never diverge from the payload.
    apply_url_explicit: bool = False

    @model_validator(mode="before")
    @classmethod
    def _default_apply_url_explicit(cls, data: object) -> object:
        if isinstance(data, dict) and "apply_url_explicit" not in data:
            raw_apply = data.get("apply_url")
            if isinstance(raw_apply, str) and raw_apply.strip():
                return {**data, "apply_url_explicit": True}
        return data

    @field_validator("job_id")
    @classmethod
    def _check_job_id(cls, value: str) -> str:
        return _validate_job_id(value)

    @field_validator("url", "title", "saved_at")
    @classmethod
    def _check_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _validate_nonempty(value, info.field_name or "field")

    @field_validator("skills", "alternate_urls", mode="before")
    @classmethod
    def _coerce_none_tuple(cls, value: object) -> object:
        return () if value is None else value

    @field_validator("score", mode="before")
    @classmethod
    def _check_score(cls, value: object) -> object:
        return _validate_optional_int(value)


class StatusTransition(_FrozenModel):
    """Immutable audit entry for an application status transition."""

    from_status: ApplicationStatus | None = None
    to_status: ApplicationStatus
    at: str
    note: str = ""

    @field_validator("at")
    @classmethod
    def _check_at(cls, value: str) -> str:
        return _validate_nonempty(value, "at")


class ApplicationRecord(_FrozenModel):
    """Persistent application lifecycle record tracked per canonical job posting."""

    job_id: str
    url: str
    title: str
    company: str = ""
    country: CountryCode = "EU"
    lane: str | None = None
    match_score: int | None = None
    ats_platform: ATSPlatform = "custom"
    status: ApplicationStatus = "queued"
    packet_dir: str | None = None
    cv_pdf_path: str | None = None
    cover_letter_pdf_path: str | None = None
    ats_score_before: float | None = None
    ats_score_after: float | None = None
    critic_score: float | None = None
    ghost_warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    created_at: str
    updated_at: str
    submitted_at: str | None = None
    history: tuple[StatusTransition, ...] = ()

    @field_validator("job_id")
    @classmethod
    def _check_job_id(cls, value: str) -> str:
        return _validate_job_id(value)

    @field_validator("url", "title", "created_at", "updated_at")
    @classmethod
    def _check_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _validate_nonempty(value, info.field_name or "field")

    @field_validator("match_score", mode="before")
    @classmethod
    def _check_match_score(cls, value: object) -> object:
        return _validate_optional_int(value)

    @field_validator("ats_score_before", "ats_score_after", "critic_score", mode="before")
    @classmethod
    def _reject_bool_floats(cls, value: object) -> object:
        return _reject_bool(value)

    @field_validator("ats_score_before", "ats_score_after", "critic_score")
    @classmethod
    def _check_optional_floats(cls, value: float | None) -> float | None:
        return _validate_optional_finite_float(value)
