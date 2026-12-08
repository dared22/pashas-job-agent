"""Source configuration, attempt health, and raw discovery lead models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from job_crawler.models.profile import normalize_country_code

SourceStatus = Literal["ok", "nothing_new", "blocked", "stale", "error", "skipped"]


class BoardTarget(BaseModel):
    """Single ATS board target (Greenhouse or Lever)."""

    model_config = ConfigDict(frozen=True)

    slug: str
    company: str | None = None
    default_country: str | None = None
    enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def _coerce_string_slug(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"slug": value}
        return value

    @field_validator("slug")
    @classmethod
    def _validate_slug(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("board slug must be non-empty")
        return cleaned

    @field_validator("default_country")
    @classmethod
    def _validate_default_country(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        return normalize_country_code(cleaned, strict=True)


class BindeleddetSourceConfig(BaseModel):
    """Configuration for the Bindeleddet.no public JSON API adapter."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    country: str = "NO"

    @field_validator("country")
    @classmethod
    def _validate_country(cls, value: str) -> str:
        return normalize_country_code(value, strict=True)


class FinnSourceConfig(BaseModel):
    """Configuration for the FINN.no public job search SSR adapter."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    country: str = "NO"
    queries: tuple[str, ...] = ()
    max_queries_per_run: int = Field(default=6, ge=0, le=50)
    max_pages_per_query: int = Field(default=1, ge=1, le=10)

    @field_validator("country")
    @classmethod
    def _validate_country(cls, value: str) -> str:
        return normalize_country_code(value, strict=True)

    @field_validator("queries")
    @classmethod
    def _validate_queries(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            text = raw.strip()
            key = text.lower()
            if text and key not in seen:
                seen.add(key)
                cleaned.append(text)
        return tuple(cleaned)


class ATSBoardsConfig(BaseModel):
    """Configuration for a multi-board ATS provider (Greenhouse or Lever)."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    boards: tuple[BoardTarget, ...] = ()


class BraveSearchConfig(BaseModel):
    """Configuration for optional Brave Web Search discovery."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    max_queries_per_run: int = Field(default=12, ge=0)
    max_results_per_query: int = Field(default=10, ge=1, le=20)


class LinkedInStagingConfig(BaseModel):
    """Configuration for optional Agent-Reach LinkedIn staging reader."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    path: str = "state/linkedin_candidates.json"
    max_age_hours: int = Field(default=24, ge=1)


class SourcesConfig(BaseModel):
    """Top-level discovery source configuration loaded from sources.yaml."""

    model_config = ConfigDict(frozen=True)

    version: int = 1
    bindeleddet: BindeleddetSourceConfig = Field(default_factory=BindeleddetSourceConfig)
    finn: FinnSourceConfig = Field(default_factory=FinnSourceConfig)
    greenhouse: ATSBoardsConfig = Field(default_factory=ATSBoardsConfig)
    lever: ATSBoardsConfig = Field(default_factory=ATSBoardsConfig)
    brave_search: BraveSearchConfig = Field(default_factory=BraveSearchConfig)
    linkedin_staging: LinkedInStagingConfig = Field(default_factory=LinkedInStagingConfig)


class SourceAttempt(BaseModel):
    """Structured outcome for a single discovery source invocation."""

    model_config = ConfigDict(frozen=True)

    id: str
    country: str
    status: SourceStatus
    fetched_count: int = Field(default=0, ge=0)
    new_count: int = Field(default=0, ge=0)
    warning: str | None = None

    @field_validator("country")
    @classmethod
    def _validate_country(cls, value: str) -> str:
        return normalize_country_code(value, strict=True)


class RawLead(BaseModel):
    """Unverified job lead emitted by a discovery source adapter."""

    model_config = ConfigDict(frozen=True)

    title: str
    company: str = ""
    location: str = ""
    country: str | None = None
    url: str
    alternate_urls: tuple[str, ...] = ()
    source_id: str
    description: str | None = None
    posted_at: str | None = None
    deadline: str | None = None
    rolling: bool | None = None
    needs_page_fetch: bool = False
    evidence_verified: bool = False

    @field_validator("country")
    @classmethod
    def _validate_country(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        return normalize_country_code(cleaned, strict=True)
