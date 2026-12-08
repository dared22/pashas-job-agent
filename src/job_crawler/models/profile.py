"""Candidate profile, track, geography, hard-gate, and limit models."""

from __future__ import annotations

import math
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

# ISO 3166-1 alpha-2 codes plus EU (regional market) and UK (normalized from GB).
VALID_COUNTRY_CODES: frozenset[str] = frozenset(
    {
        "AD", "AE", "AF", "AG", "AI", "AL", "AM", "AO", "AQ", "AR", "AS", "AT",
        "AU", "AW", "AX", "AZ", "BA", "BB", "BD", "BE", "BF", "BG", "BH", "BI",
        "BJ", "BL", "BM", "BN", "BO", "BQ", "BR", "BS", "BT", "BV", "BW", "BY",
        "BZ", "CA", "CC", "CD", "CF", "CG", "CH", "CI", "CK", "CL", "CM", "CN",
        "CO", "CR", "CU", "CV", "CW", "CX", "CY", "CZ", "DE", "DJ", "DK", "DM",
        "DO", "DZ", "EC", "EE", "EG", "EH", "ER", "ES", "ET", "EU", "FI", "FJ",
        "FK", "FM", "FO", "FR", "GA", "GB", "GD", "GE", "GF", "GG", "GH", "GI",
        "GL", "GM", "GN", "GP", "GQ", "GR", "GS", "GT", "GU", "GW", "GY", "HK",
        "HM", "HN", "HR", "HT", "HU", "ID", "IE", "IL", "IM", "IN", "IO", "IQ",
        "IR", "IS", "IT", "JE", "JM", "JO", "JP", "KE", "KG", "KH", "KI", "KM",
        "KN", "KP", "KR", "KW", "KY", "KZ", "LA", "LB", "LC", "LI", "LK", "LR",
        "LS", "LT", "LU", "LV", "LY", "MA", "MC", "MD", "ME", "MF", "MG", "MH",
        "MK", "ML", "MM", "MN", "MO", "MP", "MQ", "MR", "MS", "MT", "MU", "MV",
        "MW", "MX", "MY", "MZ", "NA", "NC", "NE", "NF", "NG", "NI", "NL", "NO",
        "NP", "NR", "NU", "NZ", "OM", "PA", "PE", "PF", "PG", "PH", "PK", "PL",
        "PM", "PN", "PR", "PS", "PT", "PW", "PY", "QA", "RE", "RO", "RS", "RU",
        "RW", "SA", "SB", "SC", "SD", "SE", "SG", "SH", "SI", "SJ", "SK", "SL",
        "SM", "SN", "SO", "SR", "SS", "ST", "SV", "SX", "SY", "SZ", "TC", "TD",
        "TF", "TG", "TH", "TJ", "TK", "TL", "TM", "TN", "TO", "TR", "TT", "TV",
        "TW", "TZ", "UA", "UG", "UK", "UM", "US", "UY", "UZ", "VA", "VC", "VE",
        "VG", "VI", "VN", "VU", "WF", "WS", "YE", "YT", "ZA", "ZM", "ZW",
    }
)


def normalize_country_code(value: str, *, strict: bool = False) -> str:
    """Normalize ISO-2 country codes to uppercase ASCII, mapping GB to UK."""
    trimmed = value.strip()
    if len(trimmed) != 2 or not trimmed.isascii() or not trimmed.isalpha():
        raise ValueError(f"invalid ISO alpha-2 country code: {value!r}")
    code = trimmed.upper()
    if code == "GB":
        code = "UK"
    if strict and code not in VALID_COUNTRY_CODES:
        raise ValueError(f"invalid ISO alpha-2 country code: {value!r}")
    return code


def _normalize_country_tuple(
    values: tuple[str, ...] | list[str],
    *,
    strict: bool = True,
) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        code = normalize_country_code(raw, strict=strict)
        if code and code not in seen:
            seen.add(code)
            result.append(code)
    return tuple(result)


class CandidateInfo(BaseModel):
    """High-level candidate metadata derived from CV onboarding."""

    model_config = ConfigDict(frozen=True)

    name: str | None = None
    summary: str = ""
    graduation_year: int | None = None
    languages: tuple[str, ...] = ()
    work_authorization: tuple[str, ...] = ()
    relocation: bool | str = True


class TrackConfig(BaseModel):
    """Definition of a single target career track."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    icon: str = "🎯"
    description: str = ""
    base_points: int = Field(default=24, ge=0, le=100)
    title_keywords: tuple[str, ...] = ()
    body_keywords: tuple[str, ...] = ()
    search_queries: tuple[str, ...] = ()
    require_priority_employer: bool = False

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        slug = re.sub(r"[^a-z0-9_-]+", "_", value.strip().lower()).strip("_")
        if not slug:
            raise ValueError("track id must contain at least one alphanumeric character")
        return slug

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("track name must be non-empty")
        return cleaned

    @field_validator("icon")
    @classmethod
    def _validate_icon(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned or "🎯"


class SkillSignal(BaseModel):
    """Weighted keyword group used during candidate scoring."""

    model_config = ConfigDict(frozen=True)

    label: str
    terms: tuple[str, ...] = ()
    points: int = Field(default=4, ge=0, le=50)
    only_tracks: tuple[str, ...] = ()


class CrossBonus(BaseModel):
    """Bonus awarded when terms from both keyword groups match."""

    model_config = ConfigDict(frozen=True)

    label: str
    group_a_terms: tuple[str, ...] = ()
    group_b_terms: tuple[str, ...] = ()
    points: int = Field(default=10, ge=0, le=50)
    flag_name: str | None = None


class GeographyConfig(BaseModel):
    """Target countries, preferred cities, and remote preference."""

    model_config = ConfigDict(frozen=True)

    primary_countries: tuple[str, ...] = ("NO", "IE", "NL", "CH")
    secondary_countries: tuple[str, ...] = ("UK",)
    preferred_cities: tuple[str, ...] = ()
    remote_ok: bool = True

    @field_validator("primary_countries", "secondary_countries")
    @classmethod
    def _validate_countries(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_country_tuple(value, strict=True)


class HardGatesConfig(BaseModel):
    """Configurable hard-rejection thresholds and exclusions."""

    model_config = ConfigDict(frozen=True)

    allow_phd_required: bool = False
    allow_security_clearance: bool = False
    max_years_required: int = Field(default=5, ge=0)
    max_stale_days: int = Field(default=42, ge=1)
    exclude_senior_titles: bool = True
    exclude_pure_frontend: bool = True
    exclude_nontechnical_pm: bool = True


class EmployerTarget(BaseModel):
    """Priority employer entry with canonical name, aliases, and markets."""

    model_config = ConfigDict(frozen=True)

    name: str
    aliases: tuple[str, ...] = ()
    markets: tuple[str, ...] = ()
    category: str = "regional_technical_target"
    career_url: str | None = None

    @field_validator("markets")
    @classmethod
    def _validate_markets(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_country_tuple(value, strict=True)


class LimitsConfig(BaseModel):
    """Result caps, score floor, digest length, and LLM extraction budget."""

    model_config = ConfigDict(frozen=True)

    max_results: int = Field(default=20, ge=0)
    max_per_country: int = Field(default=6, ge=1)
    max_per_employer: int = Field(default=4, ge=1)
    minimum_score: int = Field(default=55, ge=0, le=100)
    max_digest_chars: int = Field(default=12000, ge=500)
    max_llm_extractions: int = Field(default=50, ge=0)


class CoverageConfig(BaseModel):
    """Source coverage policy for standalone vs legacy OpenClaw runs."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    mode: Literal["warn", "error"] = "warn"
    minimum_per_country: MappingProxyType[str, int] = Field(
        default_factory=lambda: MappingProxyType({})
    )

    @field_validator("minimum_per_country", mode="before")
    @classmethod
    def _validate_minimum_per_country(cls, value: Any) -> MappingProxyType[str, int]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise ValueError("minimum_per_country must be a mapping")
        normalized: dict[str, int] = {}
        for raw_key, raw_minimum in value.items():
            if not isinstance(raw_key, str):
                raise ValueError(f"country code key must be a string, got {raw_key!r}")
            code = normalize_country_code(raw_key, strict=True)
            if isinstance(raw_minimum, bool) or not isinstance(raw_minimum, int):
                raise ValueError(
                    f"minimum coverage for {code} must be an integer, got {raw_minimum!r}"
                )
            if raw_minimum < 0:
                raise ValueError(f"minimum coverage for {code} must be non-negative")
            normalized[code] = raw_minimum
        return MappingProxyType(normalized)

    @field_serializer("minimum_per_country")
    def _serialize_minimum_per_country(self, value: Mapping[str, int]) -> dict[str, int]:
        return dict(value)


class DeliveryConfig(BaseModel):
    """Default digest delivery preference."""

    model_config = ConfigDict(frozen=True)

    default_channel: Literal["terminal", "telegram"] = "terminal"


class JevConfig(BaseModel):
    """Optional OpenRouter Jev System One triage, gating, and semantic-fit settings."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    model: str = "typesafe/jev-1.14"
    broad_recall: bool = False
    max_triage_leads: int = Field(default=300, ge=0, le=2000)
    max_page_fetches: int = Field(default=120, ge=0, le=500)
    concurrency: int = Field(default=8, ge=1, le=32)
    reject_threshold: float = Field(default=0.88, ge=0.5, le=1.0)
    non_english_reject_threshold: float = Field(default=0.95, ge=0.5, le=1.0)
    min_fit_score_for_stage_b: float = Field(default=2.2, ge=1.0, le=5.0)
    scoring_bonus_max: int = Field(default=10, ge=0, le=20)
    scoring_penalty_max: int = Field(default=8, ge=0, le=20)

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("jev model must be non-empty")
        return cleaned

    @field_validator(
        "reject_threshold",
        "non_english_reject_threshold",
        "min_fit_score_for_stage_b",
    )
    @classmethod
    def _validate_finite_float(cls, value: float) -> float:
        if isinstance(value, bool) or not math.isfinite(value):
            raise ValueError("jev numeric thresholds must be finite numbers")
        return float(value)


class CandidateProfile(BaseModel):
    """Top-level frozen user profile loaded from profile.yaml."""

    model_config = ConfigDict(frozen=True)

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
        for track in self.tracks:
            if track.id in seen:
                raise ValueError(f"duplicate track id: {track.id}")
            seen.add(track.id)
        return self

    def track_map(self) -> dict[str, TrackConfig]:
        """Return tracks indexed by track ID."""
        return {track.id: track for track in self.tracks}

    def all_target_countries(self) -> tuple[str, ...]:
        """Return primary followed by secondary countries without duplicates."""
        return _normalize_country_tuple(
            (*self.geography.primary_countries, *self.geography.secondary_countries),
            strict=True,
        )
