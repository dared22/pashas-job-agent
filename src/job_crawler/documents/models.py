"""Self-contained frozen Pydantic models for Typst document rendering and ATS checks."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class RenderBullet(_FrozenModel):
    id: str
    text: str
    priority: int = 1


class RenderExperience(_FrozenModel):
    role: str
    organization: str
    location: str = ""
    dates: str = ""
    bullets: tuple[RenderBullet, ...] = ()


class RenderPublication(_FrozenModel):
    authors: str
    highlight_author: str = ""
    title: str
    venue: str = ""
    date: str = ""
    status: str = ""
    url: str = ""


class RenderEducation(_FrozenModel):
    degree: str
    institution: str
    location: str = ""
    dates: str = ""
    highlights: tuple[str, ...] = ()


class RenderProject(_FrozenModel):
    name: str
    tagline: str = ""
    dates: str = ""
    bullets: tuple[RenderBullet, ...] = ()
    url: str = ""


class RenderSkillGroup(_FrozenModel):
    category: str
    items: tuple[str, ...] = ()


class RenderCVData(_FrozenModel):
    name: str
    location: str = ""
    phone: str = ""
    email: str = ""
    linkedin: str = ""
    github: str = ""
    website: str = ""
    profile_summary: str = ""
    experiences: tuple[RenderExperience, ...] = ()
    publications: tuple[RenderPublication, ...] = ()
    education: tuple[RenderEducation, ...] = ()
    projects: tuple[RenderProject, ...] = ()
    skills: tuple[RenderSkillGroup, ...] = ()
    additional: str = ""


class RenderCoverLetterData(_FrozenModel):
    name: str
    location: str = ""
    phone: str = ""
    email: str = ""
    linkedin: str = ""
    github: str = ""
    date_str: str = ""
    recipient_company: str = ""
    recipient_role: str = ""
    subject_line: str = ""
    salutation: str = ""
    paragraphs: tuple[str, ...] = ()
    sign_off: str = "Sincerely,"
    signature_name: str = ""


class RenderResult(_FrozenModel):
    pdf_path: Path
    page_count: int
    compacted: bool
    compaction_steps: tuple[str, ...] = ()
    extracted_text: str
    fill_ratio: float | None = None
    font_size_pt: float | None = None


class ATSParseCheck(_FrozenModel):
    passed: bool
    page_count: int
    found_name: bool
    found_email: bool
    found_sections: tuple[str, ...] = ()
    missing_sections: tuple[str, ...] = ()
    has_soft_hyphens: bool
    has_replacement_chars: bool
    issues: tuple[str, ...] = ()


class KeywordCoverageReport(_FrozenModel):
    must_have_total: int
    nice_to_have_total: int
    covered_must_have: tuple[str, ...] = ()
    covered_nice_to_have: tuple[str, ...] = ()
    missing_must_have: tuple[str, ...] = ()
    missing_nice_to_have: tuple[str, ...] = ()
    reframeable_in_dossier: tuple[str, ...] = ()
    true_gaps: tuple[str, ...] = ()
    weighted_score: float
    must_have_coverage: float
