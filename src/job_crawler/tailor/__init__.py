"""Fact-locked CV & cover letter tailoring engine, deterministic verifier, and adversarial critic GAN loop."""

from __future__ import annotations

from job_crawler.tailor.critic import (
    build_critic_client,
    build_panel_client,
    critique_application,
    panel_verdict,
    review_panel,
)
from job_crawler.tailor.generators import (
    build_baseline_cv_data,
    build_render_cover_letter_data,
    build_render_cv_data,
    generate_cover_letter,
    generate_cv_plan,
    generate_qa_answers,
    humanize_cover_letter,
)
from job_crawler.tailor.matching import (
    RankedProject,
    default_baseline_project_ids,
    extract_job_requirements,
    match_dossier_to_requirements,
    rank_projects_for_job,
)
from job_crawler.tailor.packet import (
    build_cv_diff,
    safe_filename_segment,
    write_application_packet,
)
from job_crawler.tailor.pipeline import TailorVerificationError, tailor_application_packet
from job_crawler.tailor.verifier import verify_tailored_content

__all__ = [
    "RankedProject",
    "TailorVerificationError",
    "build_baseline_cv_data",
    "build_critic_client",
    "build_cv_diff",
    "build_panel_client",
    "build_render_cover_letter_data",
    "build_render_cv_data",
    "critique_application",
    "default_baseline_project_ids",
    "extract_job_requirements",
    "generate_cover_letter",
    "generate_cv_plan",
    "generate_qa_answers",
    "humanize_cover_letter",
    "match_dossier_to_requirements",
    "panel_verdict",
    "rank_projects_for_job",
    "review_panel",
    "safe_filename_segment",
    "tailor_application_packet",
    "verify_tailored_content",
    "write_application_packet",
]
