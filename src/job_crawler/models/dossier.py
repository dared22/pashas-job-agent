"""Frozen Pydantic v2 models for the Master Candidate Dossier."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _coerce_optional_str(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"expected string, got {type(value).__name__}")
    return value.strip()


def _coerce_optional_date_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        raise ValueError("expected date string, got bool")
    if isinstance(value, int):
        return str(value)
    if not isinstance(value, str):
        raise ValueError(f"expected string, got {type(value).__name__}")
    return value.strip()


def _coerce_optional_scalar_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        raise ValueError("expected string, got bool")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("numeric value must be finite")
        return str(value)
    if not isinstance(value, str):
        raise ValueError(f"expected string, got {type(value).__name__}")
    return value.strip()


def _validate_required_str(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"expected non-empty string, got {type(value).__name__}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("value must be a non-empty string")
    return cleaned


def _validate_slug(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"id must be a string, got {type(value).__name__}")
    slug = _SLUG_CLEAN_RE.sub("_", value.strip().lower()).strip("_-")
    if not slug or not any(ch.isalnum() for ch in slug):
        raise ValueError("id must be a non-empty slug containing at least one alphanumeric character")
    return slug


def _coerce_str_tuple(value: Any) -> tuple[str, ...]:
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


def _reject_bool_int(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"expected integer, got {type(value).__name__}")
    return value


def _coerce_optional_true_bool(value: Any) -> bool:
    if value is None:
        return True
    if not isinstance(value, bool):
        raise ValueError(f"expected boolean, got {type(value).__name__}")
    return value


def _validate_str_mapping(value: Any, *, field_name: str) -> MappingProxyType[str, str]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    out: dict[str, str] = {}
    for k, v in value.items():
        if not isinstance(k, str):
            raise ValueError(f"{field_name} key must be a string, got {k!r}")
        key = k.strip()
        if not key:
            raise ValueError(f"{field_name} keys must be non-empty strings")
        if v is None:
            val = ""
        elif isinstance(v, str):
            val = v.strip()
        else:
            raise ValueError(f"{field_name} value for {key!r} must be a string, got {type(v).__name__}")
        if key in out:
            raise ValueError(f"duplicate {field_name} key after trimming: {key!r}")
        out[key] = val
    return MappingProxyType(out)


def _validate_alias_mapping(value: Any) -> MappingProxyType[str, tuple[str, ...]]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ValueError("skill_aliases must be a mapping")
    out: dict[str, tuple[str, ...]] = {}
    for k, v in value.items():
        if not isinstance(k, str):
            raise ValueError(f"skill_aliases key must be a string, got {k!r}")
        key = k.strip()
        if not key:
            raise ValueError("skill_aliases keys must be non-empty strings")
        if key in out:
            raise ValueError(f"duplicate skill_aliases key after trimming: {key!r}")
        aliases = _coerce_str_tuple(v)
        out[key] = aliases
    return MappingProxyType(out)


OptionalText = Annotated[str, BeforeValidator(_coerce_optional_str)]
OptionalDateText = Annotated[str, BeforeValidator(_coerce_optional_date_str)]
OptionalScalarText = Annotated[str, BeforeValidator(_coerce_optional_scalar_str)]
RequiredText = Annotated[str, BeforeValidator(_validate_required_str)]
SlugId = Annotated[str, BeforeValidator(_validate_slug)]
CleanStrTuple = Annotated[tuple[str, ...], BeforeValidator(_coerce_str_tuple)]
StrictPositiveInt = Annotated[int, BeforeValidator(_reject_bool_int), Field(ge=1)]


class IdentityInfo(_StrictFrozenModel):
    name: OptionalText = ""
    location: OptionalText = ""
    phone: OptionalText = ""
    email: OptionalText = ""
    linkedin: OptionalText = ""
    github: OptionalText = ""
    website: OptionalText = ""


class VerifiedBullet(_StrictFrozenModel):
    id: SlugId
    text: RequiredText
    metrics: CleanStrTuple = ()
    skills: CleanStrTuple = ()
    tracks: CleanStrTuple = ()
    priority: StrictPositiveInt = 1


class ExperienceEntry(_StrictFrozenModel):
    id: SlugId
    role: RequiredText
    organization: RequiredText
    location: OptionalText = ""
    start_date: OptionalDateText = ""
    end_date: OptionalDateText = ""
    bullets: tuple[VerifiedBullet, ...] = ()

    @field_validator("bullets", mode="before")
    @classmethod
    def _coerce_none_bullets(cls, value: Any) -> Any:
        return () if value is None else value


class PublicationEntry(_StrictFrozenModel):
    id: SlugId
    authors: RequiredText
    highlight_author: OptionalText = ""
    title: RequiredText
    venue: OptionalText = ""
    date: OptionalDateText = ""
    status: OptionalText = ""
    url: OptionalText = ""


class EducationEntry(_StrictFrozenModel):
    id: SlugId
    degree: RequiredText
    institution: RequiredText
    location: OptionalText = ""
    start_date: OptionalDateText = ""
    end_date: OptionalDateText = ""
    gpa: OptionalScalarText = ""
    thesis: OptionalText = ""
    supervisors: OptionalText = ""
    highlights: CleanStrTuple = ()


class ProjectEntry(_StrictFrozenModel):
    id: SlugId
    name: RequiredText
    tagline: OptionalText = ""
    url: OptionalText = ""
    start_date: OptionalDateText = ""
    end_date: OptionalDateText = ""
    bullets: tuple[VerifiedBullet, ...] = ()
    featured: Annotated[bool, BeforeValidator(_coerce_optional_true_bool)] = True

    @field_validator("bullets", mode="before")
    @classmethod
    def _coerce_none_bullets(cls, value: Any) -> Any:
        return () if value is None else value


class SkillGroup(_StrictFrozenModel):
    category: RequiredText
    items: CleanStrTuple = ()


class QABank(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    work_authorization: MappingProxyType[str, str] = Field(default_factory=lambda: MappingProxyType({}))
    visa_sponsorship: OptionalText = ""
    earliest_start: OptionalDateText = ""
    graduation_date: OptionalDateText = ""
    relocation: OptionalText = ""
    salary_expectation: OptionalText = ""
    notice_period: OptionalText = ""
    custom_answers: MappingProxyType[str, str] = Field(default_factory=lambda: MappingProxyType({}))

    def for_job(self, job_id: str) -> QABank:
        """Apply posting-specific answers and hide every other posting from the writers."""
        if not any(key.startswith("job:") for key in self.custom_answers):
            return self
        prefix = f"job:{job_id}:"
        overrides = {
            key.removeprefix(prefix).strip().casefold(): value
            for key, value in self.custom_answers.items() if key.startswith(prefix)
        }
        start = overrides.pop("earliest start", self.earliest_start)
        shared = {
            key: value for key, value in self.custom_answers.items()
            if not key.startswith("job:") and key.casefold() not in overrides
        }
        return QABank.model_validate({
            **self.model_dump(), "earliest_start": start, "custom_answers": {**shared, **overrides},
        })

    def application_preferences(self) -> dict[str, str]:
        """Expose just the candidate's confirmed scheduling and office preferences."""
        preferences = {
            key.casefold(): value for key, value in self.custom_answers.items()
            if key.casefold() in {"preferred office", "preferred workload", "preferred duration"} and value
        }
        if self.earliest_start:
            preferences["earliest start"] = self.earliest_start
        return preferences

    @field_validator("work_authorization", mode="before")
    @classmethod
    def _validate_work_authorization(cls, value: Any) -> MappingProxyType[str, str]:
        return _validate_str_mapping(value, field_name="work_authorization")

    @field_validator("custom_answers", mode="before")
    @classmethod
    def _validate_custom_answers(cls, value: Any) -> MappingProxyType[str, str]:
        return _validate_str_mapping(value, field_name="custom_answers")

    @field_serializer("work_authorization", "custom_answers")
    def _serialize_mapping(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)


class StyleConfig(_StrictFrozenModel):
    max_pages: Annotated[int, BeforeValidator(_reject_bool_int), Field(ge=1, le=5)] = 1
    project_slots: Annotated[int, BeforeValidator(_reject_bool_int), Field(ge=1, le=10)] = 2
    locale: OptionalText = "en-US"
    banned_phrases: CleanStrTuple = ()
    voice_samples: CleanStrTuple = ()

    @field_validator("locale")
    @classmethod
    def _default_locale_if_empty(cls, value: str) -> str:
        return value or "en-US"


class CandidateDossier(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    version: StrictPositiveInt = 1
    identity: IdentityInfo = Field(default_factory=IdentityInfo)
    profile_summary: OptionalText = ""
    experiences: tuple[ExperienceEntry, ...] = ()
    publications: tuple[PublicationEntry, ...] = ()
    education: tuple[EducationEntry, ...] = ()
    projects: tuple[ProjectEntry, ...] = ()
    skills: tuple[SkillGroup, ...] = ()
    skill_aliases: MappingProxyType[str, tuple[str, ...]] = Field(default_factory=lambda: MappingProxyType({}))
    additional: CleanStrTuple = ()
    qa_bank: QABank = Field(default_factory=QABank)
    style: StyleConfig = Field(default_factory=StyleConfig)

    @field_validator("experiences", "publications", "education", "projects", "skills", mode="before")
    @classmethod
    def _coerce_none_sequences(cls, value: Any) -> Any:
        return () if value is None else value

    @field_validator("identity", mode="before")
    @classmethod
    def _coerce_none_identity(cls, value: Any) -> Any:
        return IdentityInfo() if value is None else value

    @field_validator("qa_bank", mode="before")
    @classmethod
    def _coerce_none_qa_bank(cls, value: Any) -> Any:
        return QABank() if value is None else value

    @field_validator("style", mode="before")
    @classmethod
    def _coerce_none_style(cls, value: Any) -> Any:
        return StyleConfig() if value is None else value

    @field_validator("skill_aliases", mode="before")
    @classmethod
    def _validate_skill_aliases(cls, value: Any) -> MappingProxyType[str, tuple[str, ...]]:
        return _validate_alias_mapping(value)

    @field_serializer("skill_aliases")
    def _serialize_skill_aliases(self, value: Mapping[str, tuple[str, ...]]) -> dict[str, list[str]]:
        return {k: list(v) for k, v in value.items()}

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> CandidateDossier:
        seen_entry_ids: set[str] = set()
        for section_name, entries in (
            ("experiences", self.experiences),
            ("publications", self.publications),
            ("education", self.education),
            ("projects", self.projects),
        ):
            for entry in entries:
                if entry.id in seen_entry_ids:
                    raise ValueError(f"duplicate entry id {entry.id!r} (found again in {section_name})")
                seen_entry_ids.add(entry.id)

        seen_bullet_ids: set[str] = set()
        for entry in (*self.experiences, *self.projects):
            for bullet in entry.bullets:
                if bullet.id in seen_bullet_ids:
                    raise ValueError(f"duplicate bullet id {bullet.id!r} (found again in entry {entry.id!r})")
                seen_bullet_ids.add(bullet.id)
        return self

    def bullet_map(self) -> dict[str, VerifiedBullet]:
        """Return a mapping of bullet id -> VerifiedBullet across all experiences and projects."""
        return {
            bullet.id: bullet
            for entry in (*self.experiences, *self.projects)
            for bullet in entry.bullets
        }

    def all_skills(self) -> tuple[str, ...]:
        """Return unique verified skills across skill groups and bullets (case-insensitive dedup)."""
        seen_lower: set[str] = set()
        ordered: list[str] = []
        sources = (
            *(item for group in self.skills for item in group.items),
            *(skill for entry in (*self.experiences, *self.projects) for b in entry.bullets for skill in b.skills),
        )
        for skill in sources:
            key = skill.casefold()
            if key not in seen_lower:
                seen_lower.add(key)
                ordered.append(skill)
        return tuple(ordered)

    def alias_map(self) -> dict[str, tuple[str, ...]]:
        """Return a plain dict copy of canonical skill -> alias tuples."""
        return {k: tuple(v) for k, v in self.skill_aliases.items()}


__all__ = [
    "CandidateDossier",
    "EducationEntry",
    "ExperienceEntry",
    "IdentityInfo",
    "ProjectEntry",
    "PublicationEntry",
    "QABank",
    "SkillGroup",
    "StyleConfig",
    "VerifiedBullet",
]
