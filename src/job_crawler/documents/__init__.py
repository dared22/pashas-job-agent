"""Typst CV & cover letter rendering, ATS parseability verification, and keyword coverage."""

from job_crawler.documents.ats_check import (
    DEFAULT_TECH_ALIASES,
    check_pdf_ats_parseability,
    compute_keyword_coverage,
    extract_pdf_text,
)
from job_crawler.documents.models import (
    ATSParseCheck,
    KeywordCoverageReport,
    RenderBullet,
    RenderCoverLetterData,
    RenderCVData,
    RenderEducation,
    RenderExperience,
    RenderProject,
    RenderPublication,
    RenderResult,
    RenderSkillGroup,
)
from job_crawler.documents.renderer import (
    DEFAULT_COVER_LETTER_TEMPLATE,
    DEFAULT_CV_TEMPLATE,
    DocumentRenderError,
    render_cover_letter_pdf,
    render_cv_pdf,
)

__all__ = [
    "ATSParseCheck",
    "DEFAULT_COVER_LETTER_TEMPLATE",
    "DEFAULT_CV_TEMPLATE",
    "DEFAULT_TECH_ALIASES",
    "DocumentRenderError",
    "KeywordCoverageReport",
    "RenderBullet",
    "RenderCVData",
    "RenderCoverLetterData",
    "RenderEducation",
    "RenderExperience",
    "RenderProject",
    "RenderPublication",
    "RenderResult",
    "RenderSkillGroup",
    "check_pdf_ats_parseability",
    "compute_keyword_coverage",
    "extract_pdf_text",
    "render_cover_letter_pdf",
    "render_cv_pdf",
]
