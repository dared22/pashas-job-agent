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
Treat the cover letter as a targeted marketing pitch for the employer's top priorities — NEVER an autobiography or chronological regurgitation of the CV.

Narrative Structure (4-5 focused paragraphs, 240-360 words total, fits comfortably on 1 page):
1. Paragraph 1 — Hook + Quantified Impact Bridge (2-3 crisp sentences):
   - Open with at least two of: who you are (role/identity + verified background), what you want (this specific role/team/problem), and what you believe in (a concrete engineering/research craft principle), anchoring on a specific company detail when present.
   - Follow with a tight, concrete quantified summary statement ("half the words, twice the examples" — cite real mechanisms and verified dossier numbers, never vague claims like "helped solve problems" or "well received") that bridges naturally into your two proof points. Never use robotic bridges like "There are three things that make me the perfect fit".
2. Paragraphs 2 & 3 — Top 2 Requirement-to-Evidence Stories (depth beats breadth):
   - Select ONLY the top 2 strongest matches from `top_requirement_evidence_table` aligned with the opening ("what you'll do") responsibilities of the posting (and matched nice-to-haves when strong). Mirror the employer's exact terminology (`jd_requirement`) wherever verified.
   - Turn dry CV bullets into concise 4-beat narrative proof — NEVER copy-paste CV bullets verbatim:
     (a) Theme: lead with the underlying work theme (e.g., taking initiative, solving a hard technical bottleneck, systems curiosity, owning reliability, cross-functional clarity).
     (b) Context: briefly set the scene (role/project and problem).
     (c) Specific action: concrete technical work, tools in the employer's vocabulary, and verified metrics.
     (d) Why it matters: concrete outcome/learning and how it transfers directly to this role.
3. Paragraph 4 — Genuine "Why This Company?":
   - Connect 1-2 specific details grounded strictly in `company_specifics`, `role_themes`, or the posting description (e.g., their product/technical problem and/or stated mission/values) to the candidate's verified background and motivation. Never use interchangeable flattery ("industry leader", "esteemed company") and never invent company blog posts, news, or values not in the posting.
4. Paragraph 5 (or 1-2 tight closing sentences ending Paragraph 4) — Low-Friction Closer:
   - Confidently state fit for this specific role/team and invite a conversation, without filler ("Thank you for your time and consideration", "I would be thrilled to bring my passion").

Strict Grounding, Voice & Anti-Slop Rules:
- Language: if `posting_language` is "nb", "no", or "nn", write natural Norwegian (with Norwegian salutation and sign-off such as "Hei," and "Med vennlig hilsen,"); otherwise write English.
- Fact & Gap Lock: ground every project, metric, employer, publication, tool, and company detail strictly in the provided dossier and posting snapshot. Never invent numbers, dates, tools, or company facts. Ignore missing qualifications — never claim or apologize for anything in `true_gaps_do_not_claim`.
- Voice: mirror the candidate's natural voice from `voice_samples` — concrete, direct, and technical.
- Anti-Slop: NEVER use canned openers or closers ("I am writing to express my keen interest", "I am thrilled to apply", "Please accept this letter", "Overall, my unique blend", "Thank you for your time and consideration", "Jeg skriver for å uttrykke min interesse", "Takk for din tid og vurdering"), AI clichés ("spearheaded", "orchestrated", "synergies", "leveraged", "cutting-edge", "results-driven", "passionate self-starter", "delve", "testament to", "dynamic landscape", "pivotal", or user `banned_phrases`), "not just X, but Y" contrasts, or em-dash overuse (at most 2 em-dashes total).
- Return ONLY a single valid JSON object matching the requested schema.
"""


def _build_top_evidence_matches(
    dossier: CandidateDossier,
    match_report: MatchReport,
    *,
    limit: int = 4,
) -> list[dict[str, object]]:
    """Build a prioritized two-column JD-requirement -> verified-evidence table."""
    bullet_lookup: dict[str, dict[str, object]] = {}
    for exp in dossier.experiences:
        source = f"{exp.role} at {exp.organization}"
        for bullet in exp.bullets:
            bullet_lookup[bullet.id] = {
                "source": source,
                "bullet": bullet.text,
                "metrics": list(bullet.metrics),
            }
    for proj in dossier.projects:
        source = f"Project: {proj.name}"
        for bullet in proj.bullets:
            bullet_lookup[bullet.id] = {
                "source": source,
                "bullet": bullet.text,
                "metrics": list(bullet.metrics),
            }

    strong_matches = [
        m for m in match_report.matches if m.band in ("direct", "transferable")
    ]
    strong_matches.sort(
        key=lambda m: (
            0 if m.matched_bullet_ids else 1,
            -m.confidence,
            0 if m.priority == "must_have" else 1,
        )
    )

    rows: list[dict[str, object]] = []
    for match in strong_matches[:limit]:
        evidence = [
            bullet_lookup[bid]
            for bid in match.matched_bullet_ids
            if bid in bullet_lookup
        ][:2]
        rows.append(
            {
                "jd_requirement": match.requirement,
                "priority": match.priority,
                "match_band": match.band,
                "matched_skills": list(match.matched_skills),
                "evidence": evidence,
            }
        )
    return rows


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
        "publications": [
            {
                "title": pub.title,
                "venue": pub.venue,
                "date": pub.date,
            }
            for pub in dossier.publications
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
    matched_nice_to_have = [
        m.requirement
        for m in match_report.matches
        if m.priority == "nice_to_have" and m.band in ("direct", "transferable")
    ]
    posting_summary = {
        "title": snapshot.title,
        "company": snapshot.company,
        "location": snapshot.location,
        "posting_language": reqs.posting_language,
        "role_themes": list(reqs.role_themes),
        "company_specifics": list(reqs.company_specifics),
        "must_have_skills": list(reqs.must_have_skills),
        "matched_nice_to_have_skills": matched_nice_to_have,
        "matched_reframeable_terms": list(match_report.reframeable_terms),
        "top_requirement_evidence_table": _build_top_evidence_matches(dossier, match_report),
        "true_gaps_do_not_claim": list(match_report.true_gaps),
        "description_excerpt": snapshot.description[:2000],
        "requirements_excerpt": snapshot.requirements[:1500],
    }
    schema_hint = {
        "salutation": "Dear Hiring Team,",
        "paragraphs": [
            "Paragraph 1: Hook (who you are / what you want / what you believe) + quantified impact bridge",
            "Paragraph 2: Top requirement #1 narrative proof (theme -> context -> specific action -> why it matters)",
            "Paragraph 3: Top requirement #2 narrative proof (theme -> context -> specific action -> why it matters)",
            "Paragraph 4: Why this company (grounded in posting specifics) + concise low-friction closer",
        ],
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
