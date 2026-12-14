"""Fact-locked CV tailoring generator and deterministic RenderCVData assembly."""

from __future__ import annotations

import json

from job_crawler.documents.models import (
    RenderBullet,
    RenderCVData,
    RenderEducation,
    RenderExperience,
    RenderProject,
    RenderPublication,
    RenderSkillGroup,
)
from job_crawler.models.application import PostingSnapshot
from job_crawler.models.dossier import CandidateDossier
from job_crawler.models.llm import LLMClient
from job_crawler.models.tailor import JobRequirements, MatchReport, TailoredCVPlan

_SYSTEM_PROMPT = """\
You are a precision CV editor producing minimal, surgical, fact-locked edits for a 1-page CV.
Hard truthfulness rules:
1. NEVER invent numbers, percentages, metrics, dates, employers, job titles, degrees, or skills.
2. Only edit bullets when needed to align terminology with verified matches or improve clarity. Leave already-strong bullets out of `bullet_edits` so they stay verbatim from the master dossier.
3. Every `bullet_id` in `bullet_edits` MUST exist in the candidate dossier.
4. Every number/percentage/year/currency token in an edited bullet MUST already appear in that exact source bullet or its parent entry.
5. Every skill in `skill_groups` MUST come strictly from the candidate's verified skills or skill aliases. NEVER add true gaps.
6. Match the candidate's natural writing voice from `voice_samples`.
7. Never use AI clichés ("spearheaded", "orchestrated", "synergies", "leveraged", "cutting-edge", "results-driven", "passionate self-starter", "delve", "testament to", "dynamic landscape", "pivotal", or any user banned phrases), "not just X, but Y" contrasts, bold-lead bullet prefixes (like "**Impact:**"), or em-dash overuse (at most 2 em-dashes total).
8. Keep the CV concise enough to fit cleanly on 1 page.
9. Return ONLY a single valid JSON object matching the requested schema.
"""


def _format_dates(start: str, end: str) -> str:
    s = start.strip()
    e = end.strip()
    if s and e:
        return f"{s} – {e}"
    return s or e


def _build_user_prompt(
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    reqs: JobRequirements,
    match_report: MatchReport,
    *,
    feedback: str = "",
) -> str:
    dossier_view = {
        "profile_summary": dossier.profile_summary,
        "experiences": [
            {
                "id": exp.id,
                "role": exp.role,
                "organization": exp.organization,
                "dates": _format_dates(exp.start_date, exp.end_date),
                "bullets": [
                    {
                        "id": b.id,
                        "text": b.text,
                        "metrics": list(b.metrics),
                        "skills": list(b.skills),
                        "priority": b.priority,
                    }
                    for b in exp.bullets
                ],
            }
            for exp in dossier.experiences
        ],
        "projects": [
            {
                "id": proj.id,
                "name": proj.name,
                "tagline": proj.tagline,
                "bullets": [
                    {
                        "id": b.id,
                        "text": b.text,
                        "metrics": list(b.metrics),
                        "skills": list(b.skills),
                        "priority": b.priority,
                    }
                    for b in proj.bullets
                ],
            }
            for proj in dossier.projects
        ],
        "publications": [{"id": p.id, "title": p.title, "venue": p.venue} for p in dossier.publications],
        "verified_skills": list(dossier.all_skills()),
        "skill_aliases": {k: list(v) for k, v in dossier.alias_map().items()},
        "current_skill_groups": [
            {"category": g.category, "items": list(g.items)} for g in dossier.skills
        ],
        "voice_samples": list(dossier.style.voice_samples),
        "banned_phrases": list(dossier.style.banned_phrases),
    }
    target_view = {
        "title": snapshot.title,
        "company": snapshot.company,
        "requirements": reqs.model_dump(mode="json"),
        "match_report": match_report.model_dump(mode="json"),
    }
    schema_hint = {
        "profile_summary": "string (concise 2-3 sentence summary tailored to the role)",
        "experience_ids": ["existing experience id"],
        "project_ids": ["existing project id"],
        "publication_ids": ["existing publication id"],
        "bullet_edits": [{"bullet_id": "existing bullet id", "text": "surgically edited bullet text"}],
        "skill_groups": [{"category": "string", "items": ["verified skill only"]}],
        "include_additional": True,
    }
    parts = [
        "Master Candidate Dossier (source of truth):\n" + json.dumps(dossier_view, ensure_ascii=False, indent=2),
        "Target Job & Match Report:\n" + json.dumps(target_view, ensure_ascii=False, indent=2),
    ]
    if feedback.strip():
        parts.append(
            "REVISION FEEDBACK FROM PREVIOUS ROUND (fix every item surgically while keeping all facts locked):\n"
            + feedback.strip()
        )
    parts.append("Return a JSON object matching this schema:\n" + json.dumps(schema_hint, ensure_ascii=False, indent=2))
    return "\n\n".join(parts)


def generate_cv_plan(
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    reqs: JobRequirements,
    match_report: MatchReport,
    llm_client: LLMClient,
    *,
    feedback: str = "",
) -> TailoredCVPlan:
    """Generate a constrained TailoredCVPlan anchored to the verified dossier."""
    return llm_client.complete_json(
        _SYSTEM_PROMPT,
        _build_user_prompt(dossier, snapshot, reqs, match_report, feedback=feedback),
        TailoredCVPlan,
    )


def build_render_cv_data(dossier: CandidateDossier, plan: TailoredCVPlan) -> RenderCVData:
    """Assemble RenderCVData deterministically from ``dossier`` + ``plan``.

    All fixed facts (identity, organizations, roles, dates, locations, education,
    publications, project names/taglines/dates, bullet IDs & priorities) are
    injected strictly from ``dossier`` so the LLM can never alter them.
    """
    edit_map = {edit.bullet_id: edit.text for edit in plan.bullet_edits}

    exp_by_id = {exp.id: exp for exp in dossier.experiences}
    selected_exps = (
        [exp_by_id[eid] for eid in plan.experience_ids if eid in exp_by_id]
        if plan.experience_ids
        else list(dossier.experiences)
    )
    render_experiences = tuple(
        RenderExperience(
            role=exp.role,
            organization=exp.organization,
            location=exp.location,
            dates=_format_dates(exp.start_date, exp.end_date),
            bullets=tuple(
                RenderBullet(
                    id=b.id,
                    text=edit_map.get(b.id, b.text),
                    priority=b.priority,
                )
                for b in exp.bullets
            ),
        )
        for exp in selected_exps
    )

    pub_by_id = {pub.id: pub for pub in dossier.publications}
    selected_pubs = (
        [pub_by_id[pid] for pid in plan.publication_ids if pid in pub_by_id]
        if plan.publication_ids
        else list(dossier.publications)
    )
    render_publications = tuple(
        RenderPublication(
            authors=pub.authors,
            highlight_author=pub.highlight_author,
            title=pub.title,
            venue=pub.venue,
            date=pub.date,
            status=pub.status,
        )
        for pub in selected_pubs
    )

    render_education: list[RenderEducation] = []
    for edu in dossier.education:
        highlights: list[str] = []
        existing_folded = {h.casefold() for h in edu.highlights}
        if edu.gpa and f"gpa: {edu.gpa}".casefold() not in existing_folded:
            highlights.append(f"GPA: {edu.gpa}")
        if edu.thesis and f"thesis: {edu.thesis}".casefold() not in existing_folded:
            highlights.append(f"Thesis: {edu.thesis}")
        if edu.supervisors and f"supervisors: {edu.supervisors}".casefold() not in existing_folded:
            highlights.append(f"Supervisors: {edu.supervisors}")
        highlights.extend(edu.highlights)
        render_education.append(
            RenderEducation(
                degree=edu.degree,
                institution=edu.institution,
                location=edu.location,
                dates=_format_dates(edu.start_date, edu.end_date),
                highlights=tuple(highlights),
            )
        )

    proj_by_id = {proj.id: proj for proj in dossier.projects}
    selected_projs = (
        [proj_by_id[pid] for pid in plan.project_ids if pid in proj_by_id]
        if plan.project_ids
        else list(dossier.projects)
    )
    render_projects = tuple(
        RenderProject(
            name=proj.name,
            tagline=proj.tagline,
            dates=_format_dates(proj.start_date, proj.end_date),
            bullets=tuple(
                RenderBullet(
                    id=b.id,
                    text=edit_map.get(b.id, b.text),
                    priority=b.priority,
                )
                for b in proj.bullets
            ),
        )
        for proj in selected_projs
    )

    if plan.skill_groups:
        render_skills = tuple(
            RenderSkillGroup(category=g.category, items=g.items)
            for g in plan.skill_groups
            if g.items
        )
    else:
        render_skills = tuple(
            RenderSkillGroup(category=g.category, items=g.items)
            for g in dossier.skills
            if g.items
        )

    additional_text = "; ".join(dossier.additional) if (plan.include_additional and dossier.additional) else ""

    return RenderCVData(
        name=dossier.identity.name,
        location=dossier.identity.location,
        phone=dossier.identity.phone,
        email=dossier.identity.email,
        linkedin=dossier.identity.linkedin,
        github=dossier.identity.github,
        website=dossier.identity.website,
        profile_summary=plan.profile_summary or dossier.profile_summary,
        experiences=render_experiences,
        publications=render_publications,
        education=tuple(render_education),
        projects=render_projects,
        skills=render_skills,
        additional=additional_text,
    )


def build_baseline_cv_data(dossier: CandidateDossier) -> RenderCVData:
    """Build unedited baseline RenderCVData directly from the master dossier."""
    baseline_plan = TailoredCVPlan(
        profile_summary=dossier.profile_summary,
        experience_ids=tuple(e.id for e in dossier.experiences),
        project_ids=tuple(p.id for p in dossier.projects),
        publication_ids=tuple(p.id for p in dossier.publications),
        bullet_edits=(),
        skill_groups=tuple(RenderSkillGroup(category=g.category, items=g.items) for g in dossier.skills),
        include_additional=bool(dossier.additional),
    )
    return build_render_cv_data(dossier, baseline_plan)


__all__ = [
    "build_baseline_cv_data",
    "build_render_cv_data",
    "generate_cv_plan",
]
