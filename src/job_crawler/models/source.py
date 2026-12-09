"""Source configuration, attempt health, and raw discovery lead models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from job_crawler.models.profile import BlankableCountryCode, CountryCode, _FrozenModel

SourceStatus = Literal["ok", "nothing_new", "blocked", "stale", "error", "skipped"]


class BoardTarget(_FrozenModel):
    slug: str
    company: str | None = None
    default_country: BlankableCountryCode = None
    enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def _coerce_string_slug(cls, value: Any) -> Any:
        return {"slug": value} if isinstance(value, str) else value

    @field_validator("slug")
    @classmethod
    def _validate_slug(cls, value: str) -> str:
        if not (cleaned := value.strip()):
            raise ValueError("board slug must be non-empty")
        return cleaned


class BindeleddetSourceConfig(_FrozenModel):
    enabled: bool = True
    country: CountryCode = "NO"


class FinnSourceConfig(_FrozenModel):
    enabled: bool = False
    country: CountryCode = "NO"
    queries: tuple[str, ...] = ()
    max_queries_per_run: int = Field(default=6, ge=0, le=50)
    max_pages_per_query: int = Field(default=1, ge=1, le=10)

    @field_validator("queries")
    @classmethod
    def _validate_queries(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: dict[str, str] = {}
        for raw in value:
            if text := raw.strip():
                seen.setdefault(text.lower(), text)
        return tuple(seen.values())


class ATSBoardsConfig(_FrozenModel):
    enabled: bool = True
    boards: tuple[BoardTarget, ...] = ()


class BraveSearchConfig(_FrozenModel):
    enabled: bool = True
    max_queries_per_run: int = Field(default=12, ge=0)
    max_results_per_query: int = Field(default=10, ge=1, le=20)


class LinkedInStagingConfig(_FrozenModel):
    enabled: bool = False
    path: str = "state/linkedin_candidates.json"
    max_age_hours: int = Field(default=24, ge=1)


class SourcesConfig(_FrozenModel):
    version: int = 1
    bindeleddet: BindeleddetSourceConfig = Field(default_factory=BindeleddetSourceConfig)
    finn: FinnSourceConfig = Field(default_factory=FinnSourceConfig)
    greenhouse: ATSBoardsConfig = Field(default_factory=ATSBoardsConfig)
    lever: ATSBoardsConfig = Field(default_factory=ATSBoardsConfig)
    brave_search: BraveSearchConfig = Field(default_factory=BraveSearchConfig)
    linkedin_staging: LinkedInStagingConfig = Field(default_factory=LinkedInStagingConfig)


class SourceAttempt(_FrozenModel):
    id: str
    country: CountryCode
    status: SourceStatus
    fetched_count: int = Field(default=0, ge=0)
    new_count: int = Field(default=0, ge=0)
    warning: str | None = None


class RawLead(_FrozenModel):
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
