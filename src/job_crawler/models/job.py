"""Verified job candidate, ledger record, and digest artifact models."""

from __future__ import annotations

from typing import Literal

from job_crawler.models.profile import CountryCode, FitScoreFloat, _FrozenModel
from job_crawler.models.source import SourceAttempt

LedgerStatus = Literal["reported", "pending_delivery", "eligible_unreported", "rejected", "legacy_seen"]
CompBasis = Literal["employer_disclosed", "estimate"]


class VerifiedCandidate(_FrozenModel):
    title: str
    company: str = ""
    location: str = ""
    country: CountryCode = "EU"
    url: str
    alternate_urls: tuple[str, ...] = ()
    source: str | None = None
    description: str = ""
    requirements: str = ""
    skills: tuple[str, ...] | None = None
    lane: str | None = None
    seniority: str | None = None
    posted_at: str | None = None
    deadline: str | None = None
    rolling: bool | None = None
    open: bool | None = True
    phd_required: bool | None = None
    security_clearance: bool | None = None
    years_required: float | None = None
    language_requirement: str | None = None
    work_authorization: str | None = None
    why: str | None = None
    fit_reason: str | None = None
    employer_tier: str | None = None
    employer_evidence: str | None = None
    employer_evidence_url: str | None = None
    compensation: str | None = None
    compensation_basis: CompBasis | None = None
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


class SelectedJob(_FrozenModel):
    title: str
    company: str = ""
    location: str = ""
    country: CountryCode = "EU"
    url: str
    alternate_urls: tuple[str, ...] = ()
    lane: str
    seniority: str = "junior"
    score: int
    signals: tuple[str, ...] = ()
    why: str | None = None
    posted_at: str | None = None
    deadline: str | None = None
    rolling: bool | None = None
    work_authorization: str | None = None
    language_requirement: str | None = None
    compensation: str | None = None
    compensation_basis: CompBasis | None = None
    compensation_source_url: str | None = None
    source: str | None = None
    ml_quant: bool | None = None


class LedgerRecord(_FrozenModel):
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


class DigestArtifact(_FrozenModel):
    generated_at: str
    message: str
    selected_urls: tuple[str, ...] = ()
    selected_jobs: tuple[SelectedJob, ...] = ()
    sources: tuple[SourceAttempt, ...] = ()
    coverage_warnings: tuple[str, ...] = ()
    digest_hash: str = ""
