"""Fact-locked CV & cover letter tailoring engine, deterministic verifier, and adversarial critic GAN loop."""

from __future__ import annotations

from job_crawler.tailor.cover_letter import (
    build_render_cover_letter_data,
    generate_cover_letter,
    humanize_cover_letter,
)
from job_crawler.tailor.critic import (
    build_critic_client,
    build_panel_client,
    critique_application,
    panel_verdict,
    review_panel,
)
from job_crawler.tailor.cv_tailor import (
    build_baseline_cv_data,
    build_render_cv_data,
    generate_cv_plan,
)
from job_crawler.tailor.matcher import match_dossier_to_requirements
from job_crawler.tailor.packet import build_cv_diff, safe_filename_segment, write_application_packet
from job_crawler.tailor.pipeline import TailorVerificationError, tailor_application_packet
from job_crawler.tailor.qa_filler import generate_qa_answers
from job_crawler.tailor.requirements import extract_job_requirements
from job_crawler.tailor.verifier import verify_tailored_content

__all__ = [
    "TailorVerificationError",
    "build_baseline_cv_data",
    "build_critic_client",
    "build_cv_diff",
    "build_panel_client",
    "build_render_cover_letter_data",
    "build_render_cv_data",
    "critique_application",
    "extract_job_requirements",
    "generate_cover_letter",
    "generate_cv_plan",
    "generate_qa_answers",
    "humanize_cover_letter",
    "match_dossier_to_requirements",
    "panel_verdict",
    "review_panel",
    "safe_filename_segment",
    "tailor_application_packet",
    "verify_tailored_content",
    "write_application_packet",
]
