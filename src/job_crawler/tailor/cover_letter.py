"""Fact-locked cover letter generator and deterministic RenderCoverLetterData assembly."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from job_crawler.documents.models import RenderCoverLetterData
from job_crawler.models.application import PostingSnapshot
from job_crawler.models.dossier import CandidateDossier
from job_crawler.models.llm import LLMClient
from job_crawler.models.tailor import JobRequirements, MatchReport, TailoredCoverLetter

_SYSTEM_PROMPT = """\
You write concise, specific, human-sounding cover letters grounded strictly in verified candidate facts.
Rules:
1. Target 240-360 words across 3-4 focused paragraphs. Fits comfortably on 1 page.
2. Match the posting language: if `posting_language` is "nb", "no", or "nn", write natural Norwegian (with Norwegian salutation and sign-off such as "Med vennlig hilsen,"); otherwise write English.
3. Ground every project, metric, employer, publication, and skill in the provided dossier and posting snapshot. Never invent numbers, dates, tools, or company details.
4. Mirror the candidate's natural voice from `voice_samples` — concrete, direct, and technical.
5. NEVER use canned openers or closers ("I am writing to express my keen interest", "I am thrilled to apply", "Overall, my unique blend", "Thank you for your time and consideration" filler), AI clichés ("spearheaded", "orchestrated", "synergies", "leveraged", "cutting-edge", "results-driven", "passionate self-starter", "delve", "testament to", "dynamic landscape", "pivotal", or user banned phrases), "not just X, but Y" contrasts, or em-dash overuse (at most 2 em-dashes total).
6. Return ONLY a single valid JSON object matching the requested schema.
"""


def _build_user_prompt(
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    reqs: JobRequirements,
    match_report: MatchReport,
    *,
    feedback: str = "",
) -> str:
    dossier_summary = {
        "name": dossier.identity.name,
        "location": dossier.identity.location,
        "profile_summary": dossier.profile_summary,
        "experiences": [
            {
                "role": e.role,
                "organization": e.organization,
                "dates": f"{e.start_date} - {e.end_date}".strip(" -"),
                "bullets": [b.text for b in e.bullets],
            }
            for e in dossier.experiences
        ],
        "projects": [
            {
                "name": p.name,
                "tagline": p.tagline,
                "bullets": [b.text for b in p.bullets],
            }
            for p in dossier.projects
        ],
        "education": [
            {
                "degree": ed.degree,
                "institution": ed.institution,
                "thesis": ed.thesis,
            }
            for ed in dossier.education
        ],
        "verified_skills": list(dossier.all_skills()),
        "voice_samples": list(dossier.style.voice_samples),
        "banned_phrases": list(dossier.style.banned_phrases),
    }
    posting_summary = {
        "title": snapshot.title,
        "company": snapshot.company,
        "location": snapshot.location,
        "posting_language": reqs.posting_language,
        "role_themes": list(reqs.role_themes),
        "company_specifics": list(reqs.company_specifics),
        "must_have_skills": list(reqs.must_have_skills),
        "matched_reframeable_terms": list(match_report.reframeable_terms),
        "true_gaps_do_not_claim": list(match_report.true_gaps),
        "description_excerpt": snapshot.description[:2000],
    }
    schema_hint = {
        "salutation": "Dear Hiring Team,",
        "paragraphs": ["paragraph 1", "paragraph 2", "paragraph 3"],
        "sign_off": "Best regards,",
    }
    parts = [
        "Candidate Dossier:\n" + json.dumps(dossier_summary, ensure_ascii=False, indent=2),
        "Target Role & Posting Context:\n" + json.dumps(posting_summary, ensure_ascii=False, indent=2),
    ]
    if feedback.strip():
        parts.append(
            "REVISION FEEDBACK FROM PREVIOUS ROUND (address every item cleanly while keeping all facts locked):\n"
            + feedback.strip()
        )
    parts.append("Return a JSON object matching this schema:\n" + json.dumps(schema_hint, ensure_ascii=False, indent=2))
    return "\n\n".join(parts)


def generate_cover_letter(
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    reqs: JobRequirements,
    match_report: MatchReport,
    llm_client: LLMClient,
    *,
    feedback: str = "",
) -> TailoredCoverLetter:
    """Generate a grounded, voice-matched TailoredCoverLetter."""
    return llm_client.complete_json(
        _SYSTEM_PROMPT,
        _build_user_prompt(dossier, snapshot, reqs, match_report, feedback=feedback),
        TailoredCoverLetter,
    )


def build_render_cover_letter_data(
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    letter: TailoredCoverLetter,
    *,
    date_str: str = "",
) -> RenderCoverLetterData:
    """Assemble RenderCoverLetterData with identity and recipient facts injected deterministically."""
    resolved_date = date_str.strip() or datetime.now(timezone.utc).strftime("%B %d, %Y")
    return RenderCoverLetterData(
        name=dossier.identity.name,
        location=dossier.identity.location,
        phone=dossier.identity.phone,
        email=dossier.identity.email,
        linkedin=dossier.identity.linkedin,
        github=dossier.identity.github,
        date_str=resolved_date,
        recipient_company=snapshot.company,
        recipient_role=snapshot.title,
        salutation=letter.salutation,
        paragraphs=letter.paragraphs,
        sign_off=letter.sign_off,
        signature_name=dossier.identity.name,
    )


__all__ = [
    "build_render_cover_letter_data",
    "generate_cover_letter",
]
