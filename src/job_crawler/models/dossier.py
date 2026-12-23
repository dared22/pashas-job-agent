"""Frozen Pydantic v2 models for the Master Candidate Dossier."""

from __future__ import annotations

from types import MappingProxyType
from typing import Annotated, Any

from pydantic import BeforeValidator, Field, ValidationInfo, field_validator, model_validator

from job_crawler.models._types import (
    AliasMap,
    CleanStrTuple,
    OptDateStr,
    OptScalarStr,
    OptStr,
    OptTrueBool,
    ReqStr,
    SlugId,
    StrictArbitraryModel,
    StrictFrozenModel,
    StrictPosInt,
    StrMap,
    _no_bool,
    none_to_empty,
)

_Bullets = Annotated[tuple["VerifiedBullet", ...], BeforeValidator(none_to_empty)]


class IdentityInfo(StrictFrozenModel):
    name: OptStr = ""
    location: OptStr = ""
    phone: OptStr = ""
    email: OptStr = ""
    linkedin: OptStr = ""
    github: OptStr = ""
    website: OptStr = ""


class VerifiedBullet(StrictFrozenModel):
    id: SlugId
    text: ReqStr
    metrics: CleanStrTuple = ()
    skills: CleanStrTuple = ()
    tracks: CleanStrTuple = ()
    priority: StrictPosInt = 1


class ExperienceEntry(StrictFrozenModel):
    id: SlugId
    role: ReqStr
    organization: ReqStr
    location: OptStr = ""
    start_date: OptDateStr = ""
    end_date: OptDateStr = ""
    bullets: _Bullets = ()


class PublicationEntry(StrictFrozenModel):
    id: SlugId
    authors: ReqStr
    highlight_author: OptStr = ""
    title: ReqStr
    venue: OptStr = ""
    date: OptDateStr = ""
    status: OptStr = ""
    url: OptStr = ""


class EducationEntry(StrictFrozenModel):
    id: SlugId
    degree: ReqStr
    institution: ReqStr
    location: OptStr = ""
    start_date: OptDateStr = ""
    end_date: OptDateStr = ""
    gpa: OptScalarStr = ""
    thesis: OptStr = ""
    supervisors: OptStr = ""
    highlights: CleanStrTuple = ()


class ProjectEntry(StrictFrozenModel):
    id: SlugId
    name: ReqStr
    tagline: OptStr = ""
    url: OptStr = ""
    start_date: OptDateStr = ""
    end_date: OptDateStr = ""
    bullets: _Bullets = ()
    featured: OptTrueBool = True


class SkillGroup(StrictFrozenModel):
    category: ReqStr
    items: CleanStrTuple = ()


class QABank(StrictArbitraryModel):
    work_authorization: StrMap = Field(default_factory=lambda: MappingProxyType({}))
    visa_sponsorship: OptStr = ""
    earliest_start: OptDateStr = ""
    graduation_date: OptDateStr = ""
    relocation: OptStr = ""
    salary_expectation: OptStr = ""
    notice_period: OptStr = ""
    custom_answers: StrMap = Field(default_factory=lambda: MappingProxyType({}))

    def for_job(self, job_id: str) -> QABank:
        if not any(k.startswith("job:") for k in self.custom_answers):
            return self
        prefix = f"job:{job_id}:"
        overrides = {
            k.removeprefix(prefix).strip().casefold(): v
            for k, v in self.custom_answers.items()
            if k.startswith(prefix)
        }
        start = overrides.pop("earliest start", self.earliest_start)
        shared = {
            k: v
            for k, v in self.custom_answers.items()
            if not k.startswith("job:") and k.casefold() not in overrides
        }
        return QABank.model_validate(
            {
                **self.model_dump(),
                "earliest_start": start,
                "custom_answers": {**shared, **overrides},
            }
        )

    def application_preferences(self) -> dict[str, str]:
        prefs = {
            k.casefold(): v
            for k, v in self.custom_answers.items()
            if k.casefold() in {"preferred office", "preferred workload", "preferred duration"}
            and v
        }
        if self.earliest_start:
            prefs["earliest start"] = self.earliest_start
        return prefs


class StyleConfig(StrictFrozenModel):
    max_pages: Annotated[
        int, BeforeValidator(lambda v: _no_bool(v, require_int=True)), Field(ge=1, le=5)
    ] = 1
    project_slots: Annotated[
        int, BeforeValidator(lambda v: _no_bool(v, require_int=True)), Field(ge=1, le=10)
    ] = 2
    locale: OptStr = "en-US"
    banned_phrases: CleanStrTuple = ()
    voice_samples: CleanStrTuple = ()

    @field_validator("locale")
    @classmethod
    def _default_locale(cls, value: str) -> str:
        return value or "en-US"


class CandidateDossier(StrictArbitraryModel):
    version: StrictPosInt = 1
    identity: IdentityInfo = Field(default_factory=IdentityInfo)
    profile_summary: OptStr = ""
    experiences: Annotated[tuple[ExperienceEntry, ...], BeforeValidator(none_to_empty)] = ()
    publications: Annotated[tuple[PublicationEntry, ...], BeforeValidator(none_to_empty)] = ()
    education: Annotated[tuple[EducationEntry, ...], BeforeValidator(none_to_empty)] = ()
    projects: Annotated[tuple[ProjectEntry, ...], BeforeValidator(none_to_empty)] = ()
    skills: Annotated[tuple[SkillGroup, ...], BeforeValidator(none_to_empty)] = ()
    skill_aliases: AliasMap = Field(default_factory=lambda: MappingProxyType({}))
    additional: CleanStrTuple = ()
    qa_bank: QABank = Field(default_factory=QABank)
    style: StyleConfig = Field(default_factory=StyleConfig)

    @field_validator("identity", "qa_bank", "style", mode="before")
    @classmethod
    def _coerce_none_sections(cls, value: Any, info: ValidationInfo) -> Any:
        return (
            {"identity": IdentityInfo, "qa_bank": QABank, "style": StyleConfig}[
                info.field_name or "identity"
            ]()
            if value is None
            else value
        )

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> CandidateDossier:
        seen_e: set[str] = set()
        for name, entries in (
            ("experiences", self.experiences),
            ("publications", self.publications),
            ("education", self.education),
            ("projects", self.projects),
        ):
            for e in entries:
                if e.id in seen_e:
                    raise ValueError(f"duplicate entry id {e.id!r} (found again in {name})")
                seen_e.add(e.id)
        seen_b: set[str] = set()
        for e in (*self.experiences, *self.projects):
            for b in e.bullets:
                if b.id in seen_b:
                    raise ValueError(
                        f"duplicate bullet id {b.id!r} (found again in entry {e.id!r})"
                    )
                seen_b.add(b.id)
        return self

    def bullet_map(self) -> dict[str, VerifiedBullet]:
        return {b.id: b for e in (*self.experiences, *self.projects) for b in e.bullets}

    def all_skills(self) -> tuple[str, ...]:
        seen: set[str] = set()
        ordered: list[str] = []
        for s in (
            *(i for g in self.skills for i in g.items),
            *(k for e in (*self.experiences, *self.projects) for b in e.bullets for k in b.skills),
        ):
            if (key := s.casefold()) not in seen:
                seen.add(key)
                ordered.append(s)
        return tuple(ordered)

    def alias_map(self) -> dict[str, tuple[str, ...]]:
        return {k: tuple(v) for k, v in self.skill_aliases.items()}
