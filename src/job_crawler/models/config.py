"""Candidate profile, track, geography, hard-gate, limit, and source configuration models."""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from job_crawler.models._types import (
    BlankableCountryCode,
    CountryCode,
    CountryTuple,
    FitScoreFloat,
    FrozenModel,
    ReqStr,
    ThresholdFloat,
    normalize_country_code,
    normalize_country_tuple,
)

SourceStatus = Literal["ok", "nothing_new", "blocked", "stale", "error", "skipped"]


class CandidateInfo(FrozenModel):
    name: str | None = None
    summary: str = ""
    graduation_year: int | None = None
    languages: tuple[str, ...] = ()
    work_authorization: tuple[str, ...] = ()
    relocation: bool | str = True


class _TrackFields(FrozenModel):
    id: str
    name: str
    icon: str = "🎯"
    description: str = ""
    base_points: int = Field(default=24, ge=0, le=100)
    title_keywords: tuple[str, ...] = ()
    body_keywords: tuple[str, ...] = ()
    search_queries: tuple[str, ...] = ()
    require_priority_employer: bool = False


class TrackConfig(_TrackFields):
    name: ReqStr

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not (slug := re.sub(r"[^a-z0-9_-]+", "_", value.strip().lower()).strip("_")):
            raise ValueError("track id must contain at least one alphanumeric character")
        return slug

    @field_validator("icon")
    @classmethod
    def _validate_icon(cls, value: str) -> str:
        return value.strip() or "🎯"


class SkillSignal(FrozenModel):
    label: str
    terms: tuple[str, ...] = ()
    points: int = Field(default=4, ge=0, le=50)
    only_tracks: tuple[str, ...] = ()


class CrossBonus(FrozenModel):
    label: str
    group_a_terms: tuple[str, ...] = ()
    group_b_terms: tuple[str, ...] = ()
    points: int = Field(default=10, ge=0, le=50)
    flag_name: str | None = None


class GeographyConfig(FrozenModel):
    primary_countries: CountryTuple = ("NO", "IE", "NL", "CH")
    secondary_countries: CountryTuple = ("UK",)
    preferred_cities: tuple[str, ...] = ()
    remote_ok: bool = True


class HardGatesConfig(FrozenModel):
    allow_phd_required: bool = False
    allow_security_clearance: bool = False
    max_years_required: int = Field(default=5, ge=0)
    max_stale_days: int = Field(default=42, ge=1)
    exclude_senior_titles: bool = True
    exclude_pure_frontend: bool = True
    exclude_nontechnical_pm: bool = True


class EmployerTarget(FrozenModel):
    name: str
    aliases: tuple[str, ...] = ()
    markets: CountryTuple = ()
    category: str = "regional_technical_target"
    career_url: str | None = None


class LimitsConfig(FrozenModel):
    max_results: int = Field(default=20, ge=0)
    max_per_country: int = Field(default=6, ge=1)
    max_per_employer: int = Field(default=4, ge=1)
    minimum_score: int = Field(default=55, ge=0, le=100)
    max_digest_chars: int = Field(default=12000, ge=500)
    max_llm_extractions: int = Field(default=50, ge=0)


class CoverageConfig(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    mode: Literal["warn", "error"] = "warn"
    minimum_per_country: MappingProxyType[str, int] = Field(
        default_factory=lambda: MappingProxyType({})
    )

    @field_validator("minimum_per_country", mode="before")
    @classmethod
    def _validate_min(cls, value: Any) -> MappingProxyType[str, int]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise ValueError("minimum_per_country must be a mapping")
        out: dict[str, int] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"country code key must be a string, got {k!r}")
            code = normalize_country_code(k, strict=True)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(
                    f"minimum coverage for {code} must be a non-negative integer, got {v!r}"
                )
            out[code] = v
        return MappingProxyType(out)

    @field_serializer("minimum_per_country")
    def _dump_min(self, value: Mapping[str, int]) -> dict[str, int]:
        return dict(value)


class DeliveryConfig(FrozenModel):
    default_channel: Literal["terminal", "telegram"] = "terminal"


class JevConfig(FrozenModel):
    enabled: bool = False
    model: ReqStr = "typesafe/jev-1.14"
    broad_recall: bool = False
    max_triage_leads: int = Field(default=300, ge=0, le=2000)
    max_page_fetches: int = Field(default=120, ge=0, le=500)
    concurrency: int = Field(default=8, ge=1, le=32)
    reject_threshold: ThresholdFloat = 0.88
    non_english_reject_threshold: ThresholdFloat = 0.95
    min_fit_score_for_stage_b: FitScoreFloat = 2.2
    scoring_bonus_max: int = Field(default=10, ge=0, le=20)
    scoring_penalty_max: int = Field(default=8, ge=0, le=20)


class CandidateProfile(FrozenModel):
    version: int = 1
    candidate: CandidateInfo = Field(default_factory=CandidateInfo)
    tracks: tuple[TrackConfig, ...] = Field(..., min_length=1)
    skill_signals: tuple[SkillSignal, ...] = ()
    cross_bonuses: tuple[CrossBonus, ...] = ()
    geography: GeographyConfig = Field(default_factory=GeographyConfig)
    seniority_targets: tuple[str, ...] = ("internship", "graduate", "junior")
    hard_gates: HardGatesConfig = Field(default_factory=HardGatesConfig)
    priority_employers: tuple[EmployerTarget, ...] = ()
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    coverage: CoverageConfig = Field(default_factory=CoverageConfig)
    delivery: DeliveryConfig = Field(default_factory=DeliveryConfig)
    jev: JevConfig = Field(default_factory=JevConfig)

    @model_validator(mode="after")
    def _validate_unique_tracks(self) -> CandidateProfile:
        seen: set[str] = set()
        for t in self.tracks:
            if t.id in seen:
                raise ValueError(f"duplicate track id: {t.id}")
            seen.add(t.id)
        return self

    def track_map(self) -> dict[str, TrackConfig]:
        return {t.id: t for t in self.tracks}

    def all_target_countries(self) -> tuple[str, ...]:
        return normalize_country_tuple(
            (*self.geography.primary_countries, *self.geography.secondary_countries), strict=True
        )


class BoardTarget(FrozenModel):
    slug: ReqStr
    company: str | None = None
    default_country: BlankableCountryCode = None
    enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def _coerce_slug(cls, value: Any) -> Any:
        return {"slug": value} if isinstance(value, str) else value


class BindeleddetSourceConfig(FrozenModel):
    enabled: bool = True
    country: CountryCode = "NO"


class FinnSourceConfig(FrozenModel):
    enabled: bool = False
    country: CountryCode = "NO"
    queries: tuple[str, ...] = ()
    max_queries_per_run: int = Field(default=6, ge=0, le=50)
    max_pages_per_query: int = Field(default=1, ge=1, le=10)

    @field_validator("queries")
    @classmethod
    def _dedupe_queries(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: dict[str, str] = {}
        for raw in value:
            if text := raw.strip():
                seen.setdefault(text.lower(), text)
        return tuple(seen.values())


class ATSBoardsConfig(FrozenModel):
    enabled: bool = True
    boards: tuple[BoardTarget, ...] = ()


class BraveSearchConfig(FrozenModel):
    enabled: bool = True
    max_queries_per_run: int = Field(default=12, ge=0)
    max_results_per_query: int = Field(default=10, ge=1, le=20)


class LinkedInStagingConfig(FrozenModel):
    enabled: bool = False
    path: str = "state/linkedin_candidates.json"
    max_age_hours: int = Field(default=24, ge=1)


class SourcesConfig(FrozenModel):
    version: int = 1
    bindeleddet: BindeleddetSourceConfig = Field(default_factory=BindeleddetSourceConfig)
    finn: FinnSourceConfig = Field(default_factory=FinnSourceConfig)
    greenhouse: ATSBoardsConfig = Field(default_factory=ATSBoardsConfig)
    lever: ATSBoardsConfig = Field(default_factory=ATSBoardsConfig)
    brave_search: BraveSearchConfig = Field(default_factory=BraveSearchConfig)
    linkedin_staging: LinkedInStagingConfig = Field(default_factory=LinkedInStagingConfig)


class SourceAttempt(FrozenModel):
    id: str
    country: CountryCode
    status: SourceStatus
    fetched_count: int = Field(default=0, ge=0)
    new_count: int = Field(default=0, ge=0)
    warning: str | None = None


class RawLead(FrozenModel):
    title: str
    company: str = ""
    location: str = ""
    country: BlankableCountryCode = None
    url: str
    alternate_urls: tuple[str, ...] = ()
    source_id: str
    description: str | None = None
    posted_at: str | None = None
    deadline: str | None = None
    rolling: bool | None = None
    needs_page_fetch: bool = False
    evidence_verified: bool = False
