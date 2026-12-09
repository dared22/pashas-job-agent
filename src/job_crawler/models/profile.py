"""Candidate profile, track, geography, hard-gate, and limit models."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator

VALID_COUNTRY_CODES: frozenset[str] = frozenset(
    "AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR "
    "BS BT BV BW BY BZ CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ "
    "EC EE EG EH ER ES ET EU FI FJ FK FM FO FR GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU "
    "GW GY HK HM HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP KE KG KH KI KM KN KP KR KW "
    "KY KZ LA LB LC LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU "
    "MV MW MX MY MZ NA NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW "
    "PY QA RE RO RS RU RW SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF "
    "TG TH TJ TK TL TM TN TO TR TT TV TW TZ UA UG UK UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT "
    "ZA ZM ZW".split()
)


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True)


def normalize_country_code(value: str, *, strict: bool = False) -> str:
    """Normalize ISO-2 country codes to uppercase ASCII, mapping GB to UK."""
    trimmed = value.strip()
    if len(trimmed) != 2 or not trimmed.isascii() or not trimmed.isalpha():
        raise ValueError(f"invalid ISO alpha-2 country code: {value!r}")
    code = "UK" if trimmed.upper() == "GB" else trimmed.upper()
    if strict and code not in VALID_COUNTRY_CODES:
        raise ValueError(f"invalid ISO alpha-2 country code: {value!r}")
    return code


def _normalize_country_tuple(values: tuple[str, ...] | list[str], *, strict: bool = True) -> tuple[str, ...]:
    return tuple(dict.fromkeys(c for raw in values if (c := normalize_country_code(raw, strict=strict))))


def _blankable_country(value: str | None) -> str | None:
    return None if value is None or not value.strip() else normalize_country_code(value, strict=True)


def _check_finite_float(value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("numeric field must be a finite number")
    return float(value)


CountryCode = Annotated[str, AfterValidator(lambda v: normalize_country_code(v, strict=True))]
BlankableCountryCode = Annotated[str | None, AfterValidator(_blankable_country)]
CountryTuple = Annotated[tuple[str, ...], AfterValidator(lambda v: _normalize_country_tuple(v, strict=True))]
ProbFloat = Annotated[float, Field(ge=0.0, le=1.0), AfterValidator(_check_finite_float)]
ThresholdFloat = Annotated[float, Field(ge=0.5, le=1.0), AfterValidator(_check_finite_float)]
FitScoreFloat = Annotated[float, Field(ge=1.0, le=5.0), AfterValidator(_check_finite_float)]


class CandidateInfo(_FrozenModel):
    name: str | None = None
    summary: str = ""
    graduation_year: int | None = None
    languages: tuple[str, ...] = ()
    work_authorization: tuple[str, ...] = ()
    relocation: bool | str = True


class TrackConfig(_FrozenModel):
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
        if not (slug := re.sub(r"[^a-z0-9_-]+", "_", value.strip().lower()).strip("_")):
            raise ValueError("track id must contain at least one alphanumeric character")
        return slug

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if not (cleaned := value.strip()):
            raise ValueError("track name must be non-empty")
        return cleaned

    @field_validator("icon")
    @classmethod
    def _validate_icon(cls, value: str) -> str:
        return value.strip() or "🎯"


class SkillSignal(_FrozenModel):
    label: str
    terms: tuple[str, ...] = ()
    points: int = Field(default=4, ge=0, le=50)
    only_tracks: tuple[str, ...] = ()


class CrossBonus(_FrozenModel):
    label: str
    group_a_terms: tuple[str, ...] = ()
    group_b_terms: tuple[str, ...] = ()
    points: int = Field(default=10, ge=0, le=50)
    flag_name: str | None = None


class GeographyConfig(_FrozenModel):
    primary_countries: CountryTuple = ("NO", "IE", "NL", "CH")
    secondary_countries: CountryTuple = ("UK",)
    preferred_cities: tuple[str, ...] = ()
    remote_ok: bool = True


class HardGatesConfig(_FrozenModel):
    allow_phd_required: bool = False
    allow_security_clearance: bool = False
    max_years_required: int = Field(default=5, ge=0)
    max_stale_days: int = Field(default=42, ge=1)
    exclude_senior_titles: bool = True
    exclude_pure_frontend: bool = True
    exclude_nontechnical_pm: bool = True


class EmployerTarget(_FrozenModel):
    name: str
    aliases: tuple[str, ...] = ()
    markets: CountryTuple = ()
    category: str = "regional_technical_target"
    career_url: str | None = None


class LimitsConfig(_FrozenModel):
    max_results: int = Field(default=20, ge=0)
    max_per_country: int = Field(default=6, ge=1)
    max_per_employer: int = Field(default=4, ge=1)
    minimum_score: int = Field(default=55, ge=0, le=100)
    max_digest_chars: int = Field(default=12000, ge=500)
    max_llm_extractions: int = Field(default=50, ge=0)


class CoverageConfig(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    mode: Literal["warn", "error"] = "warn"
    minimum_per_country: MappingProxyType[str, int] = Field(default_factory=lambda: MappingProxyType({}))

    @field_validator("minimum_per_country", mode="before")
    @classmethod
    def _validate_minimum_per_country(cls, value: Any) -> MappingProxyType[str, int]:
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
                raise ValueError(f"minimum coverage for {code} must be a non-negative integer, got {v!r}")
            out[code] = v
        return MappingProxyType(out)

    @field_serializer("minimum_per_country")
    def _serialize_minimum_per_country(self, value: Mapping[str, int]) -> dict[str, int]:
        return dict(value)


class DeliveryConfig(_FrozenModel):
    default_channel: Literal["terminal", "telegram"] = "terminal"


class JevConfig(_FrozenModel):
    enabled: bool = False
    model: str = "typesafe/jev-1.14"
    broad_recall: bool = False
    max_triage_leads: int = Field(default=300, ge=0, le=2000)
    max_page_fetches: int = Field(default=120, ge=0, le=500)
    concurrency: int = Field(default=8, ge=1, le=32)
    reject_threshold: ThresholdFloat = 0.88
    non_english_reject_threshold: ThresholdFloat = 0.95
    min_fit_score_for_stage_b: FitScoreFloat = 2.2
    scoring_bonus_max: int = Field(default=10, ge=0, le=20)
    scoring_penalty_max: int = Field(default=8, ge=0, le=20)

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        if not (cleaned := value.strip()):
            raise ValueError("jev model must be non-empty")
        return cleaned


class CandidateProfile(_FrozenModel):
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
        return _normalize_country_tuple((*self.geography.primary_countries, *self.geography.secondary_countries), strict=True)
