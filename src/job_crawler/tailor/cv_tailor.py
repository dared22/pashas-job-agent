"""Fact-locked CV tailoring generator and deterministic RenderCVData assembly."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import re

from job_crawler.documents.ats_check import (
    _build_synonym_lookup,
    _canonical_keyword,
    _contains_term,
    _equivalence_key,
    _expand_variants,
)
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
from job_crawler.models.dossier import CandidateDossier, ProjectEntry
from job_crawler.models.llm import LLMClient
from job_crawler.models.tailor import JobRequirements, MatchReport, TailoredCVPlan
from job_crawler.tailor.matcher import _content_tokens

_SYSTEM_PROMPT = """\
You are a precision CV editor producing minimal, surgical, fact-locked edits for a 1-page CV.
Hard truthfulness & preservation rules:
1. NEVER invent numbers, percentages, metrics, dates, employers, job titles, degrees, or skills.
2. NEVER delete or omit any experience entry from `dossier.experiences`, and NEVER delete any bullet from any experience or selected project. Always include ALL experience IDs from `required_experience_ids` in `experience_ids`. Only refine/align bullet wording to mirror JD terminology truthfully; leave already-strong bullets out of `bullet_edits` so they stay verbatim from the master dossier.
3. Project pool swapping: the candidate maintains a pool of projects in `dossier.projects` (pre-ranked by `jd_relevance_score` against this role). Select EXACTLY `target_project_slots` unique project IDs in `project_ids` that best fit this specific role — swap out default/featured projects whenever other projects in the pool align better with the job description. Keep ALL bullets of every selected project intact (only refine wording truthfully; never delete bullets).
4. Every `bullet_id` in `bullet_edits` MUST exist in the candidate dossier (and belong to an experience or one of your selected `project_ids`).
5. Every number/percentage/year/currency token in an edited bullet MUST already appear in that exact source bullet or its parent entry.
6. Every skill in `skill_groups` MUST come strictly from the candidate's verified skills or skill aliases. NEVER add true gaps.
7. Match the candidate's natural writing voice from `voice_samples`.
8. Never use AI clichés ("spearheaded", "orchestrated", "synergies", "leveraged", "cutting-edge", "results-driven", "passionate self-starter", "delve", "testament to", "dynamic landscape", "pivotal", or any user banned phrases), "not just X, but Y" contrasts, bold-lead bullet prefixes (like "**Impact:**"), or em-dash overuse (at most 2 em-dashes total).
9. Keep the CV concise enough to fit cleanly on 1 page while preserving all experiences and all bullets.
10. Return ONLY a single valid JSON object matching the requested schema.
"""


@dataclass(frozen=True)
class RankedProject:
    """Deterministic JD relevance ranking for a candidate project pool entry."""

    project: ProjectEntry
    score: float
    matched_requirements: tuple[str, ...] = ()
    matched_skills: tuple[str, ...] = ()


_GPA_PREFIX_RE = re.compile(r"^gpa\b", re.IGNORECASE)
_THESIS_PREFIX_RE = re.compile(r"^thesis\b", re.IGNORECASE)
_SUPERVISOR_PREFIX_RE = re.compile(r"^supervisors?\b", re.IGNORECASE)


def _format_dates(start: str, end: str) -> str:
    s = start.strip()
    e = end.strip()
    if s and e:
        return f"{s} – {e}"
    return s or e


def _format_edu_highlight(value: str, label: str, existing_prefix_re: re.Pattern[str]) -> str:
    cleaned = value.strip()
    if existing_prefix_re.match(cleaned):
        return cleaned
    return f"{label}: {cleaned}"


def _normalize_highlight_key(text: str) -> str:
    return " ".join(text.split()).casefold()


def _join_additional(items: Sequence[str]) -> str:
    """Join additional CV entries without creating awkward ``.;`` punctuation."""
    cleaned = [item.strip() for item in items if item and item.strip()]
    if not cleaned:
        return ""
    parts: list[str] = [cleaned[0]]
    for item in cleaned[1:]:
        sep = " " if parts[-1].endswith((".", "!", "?", ";")) else "; "
        parts.append(sep + item)
    return "".join(parts)


def _skill_matches_variants(
    skill: str,
    variant_keys: set[str],
    variants: tuple[str, ...],
    synonym_lookup: Mapping[str, frozenset[str]],
) -> bool:
    skey = _canonical_keyword(skill)
    s_variants = synonym_lookup.get(skey, frozenset({skey}))
    return bool(variant_keys & s_variants) or any(_contains_term(skill, v) for v in variants)


def rank_projects_for_job(
    dossier: CandidateDossier,
    reqs: JobRequirements,
    match_report: MatchReport,
) -> tuple[RankedProject, ...]:
    """Deterministically rank every project in ``dossier.projects`` by JD relevance.

    Combines ``MatchReport`` evidence (bullet IDs, skills, priority, confidence),
    direct requirement matches against project skills/text, and role title/theme/track
    overlap. Ties break toward ``featured`` projects first, then original dossier order.
    """
    if not dossier.projects:
        return ()

    synonym_lookup = _build_synonym_lookup(dossier.alias_map())
    role_context_tokens = _content_tokens(" ".join((reqs.role_title, *reqs.role_themes)))
    title_tokens = _content_tokens(reqs.role_title)
    theme_token_sets = [toks for theme in reqs.role_themes if (toks := _content_tokens(theme))]

    scored: list[tuple[int, RankedProject]] = []
    for idx, proj in enumerate(dossier.projects):
        proj_bullet_ids = {b.id for b in proj.bullets}
        proj_skills = tuple(dict.fromkeys(skill for b in proj.bullets for skill in b.skills))
        proj_tracks = tuple(dict.fromkeys(track for b in proj.bullets for track in b.tracks))
        proj_text = " ".join(p for p in (proj.name, proj.tagline, *(b.text for b in proj.bullets)) if p)
        proj_track_text = " ".join(t.replace("_", " ").replace("-", " ") for t in proj_tracks)
        proj_tokens = _content_tokens(f"{proj_text} {' '.join(proj_skills)} {proj_track_text}")

        score = 0.0
        matched_reqs: list[str] = []
        seen_req_keys: set[str] = set()
        matched_skills: list[str] = []
        seen_skill_keys: set[str] = set()

        def _add_req(term: str) -> None:
            key = _equivalence_key(term, synonym_lookup)
            if key and key not in seen_req_keys:
                seen_req_keys.add(key)
                matched_reqs.append(term)

        def _add_skill(skill: str) -> None:
            key = skill.casefold()
            if key not in seen_skill_keys:
                seen_skill_keys.add(key)
                matched_skills.append(skill)

        # 1. MatchReport overlap (must-have vs nice-to-have weighted by confidence)
        for match in match_report.matches:
            if match.band == "gap":
                continue
            priority_weight = 3.0 if match.priority == "must_have" else 1.5
            conf_scale = match.confidence / 100.0
            variants = _expand_variants(match.requirement, synonym_lookup)
            variant_keys = {_canonical_keyword(v) for v in variants}

            proj_skill_hits = [
                s for s in proj_skills if _skill_matches_variants(s, variant_keys, variants, synonym_lookup)
            ]
            bullet_id_hit = bool(proj_bullet_ids & set(match.matched_bullet_ids))
            text_hit = any(_contains_term(proj_text, v) for v in variants)

            if bullet_id_hit:
                score += priority_weight * conf_scale * 3.0
                _add_req(match.requirement)
                for skill in proj_skill_hits:
                    _add_skill(skill)
                if not proj_skill_hits:
                    proj_skill_folded = {s.casefold(): s for s in proj_skills}
                    for skill in match.matched_skills:
                        if skill.casefold() in proj_skill_folded:
                            _add_skill(proj_skill_folded[skill.casefold()])
            elif proj_skill_hits:
                score += priority_weight * conf_scale * 2.5
                _add_req(match.requirement)
                for skill in proj_skill_hits:
                    _add_skill(skill)
            elif text_hit:
                score += priority_weight * conf_scale * 1.8
                _add_req(match.requirement)

        # 2. Direct requirement matches not already captured via MatchReport
        for priority_weight, req_items in (
            (3.0, reqs.must_have_skills),
            (1.5, reqs.nice_to_have_skills),
        ):
            for raw_req in req_items:
                req_key = _equivalence_key(raw_req, synonym_lookup)
                if not req_key or req_key in seen_req_keys:
                    continue
                variants = _expand_variants(raw_req, synonym_lookup)
                variant_keys = {_canonical_keyword(v) for v in variants}
                proj_skill_hits = [
                    s for s in proj_skills if _skill_matches_variants(s, variant_keys, variants, synonym_lookup)
                ]
                if proj_skill_hits:
                    score += priority_weight * 2.0
                    _add_req(raw_req)
                    for skill in proj_skill_hits:
                        _add_skill(skill)
                elif any(_contains_term(proj_text, v) for v in variants):
                    score += priority_weight * 1.2
                    _add_req(raw_req)

        # 3. Role themes, role title, and bullet tracks alignment
        if proj_tokens:
            for theme_tokens in theme_token_sets:
                score += (len(theme_tokens & proj_tokens) / len(theme_tokens)) * 2.5
            if title_tokens:
                score += (len(title_tokens & proj_tokens) / len(title_tokens)) * 2.0
        if role_context_tokens:
            for track in proj_tracks:
                track_tokens = _content_tokens(track.replace("_", " ").replace("-", " "))
                if track_tokens:
                    score += (len(track_tokens & role_context_tokens) / len(track_tokens)) * 2.0

        scored.append(
            (
                idx,
                RankedProject(
                    project=proj,
                    score=round(score, 2),
                    matched_requirements=tuple(matched_reqs),
                    matched_skills=tuple(matched_skills),
                ),
            )
        )

    scored.sort(key=lambda pair: (-pair[1].score, not pair[1].project.featured, pair[0]))
    return tuple(rp for _, rp in scored)


def default_baseline_project_ids(dossier: CandidateDossier) -> tuple[str, ...]:
    """Select default baseline project IDs: featured projects first, then remaining, up to project_slots."""
    target_slots = min(dossier.style.project_slots, len(dossier.projects))
    if target_slots == 0:
        return ()
    ordered = [p.id for p in dossier.projects if p.featured] + [
        p.id for p in dossier.projects if not p.featured
    ]
    return tuple(ordered[:target_slots])


def _build_user_prompt(
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    reqs: JobRequirements,
    match_report: MatchReport,
    *,
    feedback: str = "",
) -> str:
    ranked_projects = rank_projects_for_job(dossier, reqs, match_report)
    target_project_slots = min(dossier.style.project_slots, len(dossier.projects))

    dossier_view = {
        "profile_summary": dossier.profile_summary,
        "required_experience_ids": [exp.id for exp in dossier.experiences],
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
                        "tracks": list(b.tracks),
                        "priority": b.priority,
                    }
                    for b in exp.bullets
                ],
            }
            for exp in dossier.experiences
        ],
        "target_project_slots": target_project_slots,
        "projects": [
            {
                "id": rp.project.id,
                "name": rp.project.name,
                "tagline": rp.project.tagline,
                "featured": rp.project.featured,
                "jd_relevance_score": rp.score,
                "matched_requirements": list(rp.matched_requirements),
                "matched_skills": list(rp.matched_skills),
                "bullets": [
                    {
                        "id": b.id,
                        "text": b.text,
                        "metrics": list(b.metrics),
                        "skills": list(b.skills),
                        "tracks": list(b.tracks),
                        "priority": b.priority,
                    }
                    for b in rp.project.bullets
                ],
            }
            for rp in ranked_projects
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
        "experience_ids": ["ALL experience ids from required_experience_ids — NEVER omit any"],
        "project_ids": [
            f"EXACTLY {target_project_slots} best-fitting unique project ids from the ranked projects pool"
        ],
        "publication_ids": ["existing publication id"],
        "bullet_edits": [{"bullet_id": "existing bullet id", "text": "surgically edited bullet text"}],
        "skill_groups": [{"category": "string", "items": ["verified skill only"]}],
        "include_additional": True,
    }
    parts = [
        "Master Candidate Dossier (source of truth):\n" + json.dumps(dossier_view, ensure_ascii=False, indent=2),
        "Target Job & Match Report:\n" + json.dumps(target_view, ensure_ascii=False, indent=2),
        (
            "Selection & Preservation Constraints:\n"
            f"- Keep ALL {len(dossier.experiences)} experience(s) and ALL of their bullets intact (only refine wording truthfully; never delete).\n"
            f"- Select EXACTLY {target_project_slots} project(s) from the {len(dossier.projects)}-project pool ranked above, "
            "swapping featured defaults whenever higher-relevance pool projects fit this role better; keep ALL bullets of every selected project intact."
        ),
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


def build_render_cv_data(
    dossier: CandidateDossier,
    plan: TailoredCVPlan,
    *,
    fallback_project_ids: Sequence[str] | None = None,
) -> RenderCVData:
    """Assemble RenderCVData deterministically from ``dossier`` + ``plan``.

    All fixed facts (identity, organizations, roles, dates, locations, education,
    publications, project names/taglines/dates, bullet IDs & priorities) are
    injected strictly from ``dossier`` so the LLM can never alter them.

    Preservation guarantees:
    - ALL experiences in ``dossier.experiences`` and ALL of their bullets are
      always rendered (any LLM omission in ``plan.experience_ids`` is ignored).
    - Exactly ``min(dossier.style.project_slots, len(dossier.projects))`` unique
      projects are rendered (valid unique ``plan.project_ids`` first, filling any
      shortfall from ``fallback_project_ids`` then featured/remaining pool projects,
      and capping cleanly if too many were returned), preserving ALL bullets of
      each selected project.
    """
    edit_map = {edit.bullet_id: edit.text for edit in plan.bullet_edits}

    # Always render 100% of dossier.experiences and 100% of their bullets.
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
        for exp in dossier.experiences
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
            url=pub.url,
        )
        for pub in selected_pubs
    )

    render_education: list[RenderEducation] = []
    for edu in dossier.education:
        highlights: list[str] = []
        existing_folded = {_normalize_highlight_key(h) for h in edu.highlights}
        for raw_value, label, prefix_re in (
            (edu.gpa, "GPA", _GPA_PREFIX_RE),
            (edu.thesis, "Thesis", _THESIS_PREFIX_RE),
            (edu.supervisors, "Supervisors", _SUPERVISOR_PREFIX_RE),
        ):
            cleaned_raw = raw_value.strip()
            if not cleaned_raw:
                continue
            formatted = _format_edu_highlight(cleaned_raw, label, prefix_re)
            if (
                _normalize_highlight_key(formatted) not in existing_folded
                and _normalize_highlight_key(cleaned_raw) not in existing_folded
            ):
                highlights.append(formatted)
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

    target_project_slots = min(dossier.style.project_slots, len(dossier.projects))
    proj_by_id = {proj.id: proj for proj in dossier.projects}
    selected_proj_ids: list[str] = []
    seen_proj_ids: set[str] = set()

    def _fill_projects(candidate_ids: Sequence[str]) -> None:
        for pid in candidate_ids:
            if len(selected_proj_ids) >= target_project_slots:
                break
            if pid in proj_by_id and pid not in seen_proj_ids:
                selected_proj_ids.append(pid)
                seen_proj_ids.add(pid)

    if target_project_slots > 0:
        _fill_projects(plan.project_ids)
        if fallback_project_ids is not None and len(selected_proj_ids) < target_project_slots:
            _fill_projects(fallback_project_ids)
        if len(selected_proj_ids) < target_project_slots:
            featured_first = [p.id for p in dossier.projects if p.featured] + [
                p.id for p in dossier.projects if not p.featured
            ]
            _fill_projects(featured_first)

    selected_projs = [proj_by_id[pid] for pid in selected_proj_ids]
    render_projects = tuple(
        RenderProject(
            name=proj.name,
            tagline=proj.tagline,
            dates=_format_dates(proj.start_date, proj.end_date),
            url=proj.url,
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

    additional_text = _join_additional(dossier.additional) if (plan.include_additional and dossier.additional) else ""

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
    """Build unedited baseline RenderCVData directly from the master dossier.

    Selects ``featured`` projects first (up to ``style.project_slots``), falling
    back to the first ``project_slots`` projects so ``ats_before`` vs ``ats_after``
    accurately measures ATS improvement from swapping pool projects.
    """
    baseline_plan = TailoredCVPlan(
        profile_summary=dossier.profile_summary,
        experience_ids=tuple(e.id for e in dossier.experiences),
        project_ids=default_baseline_project_ids(dossier),
        publication_ids=tuple(p.id for p in dossier.publications),
        bullet_edits=(),
        skill_groups=tuple(RenderSkillGroup(category=g.category, items=g.items) for g in dossier.skills),
        include_additional=bool(dossier.additional),
    )
    return build_render_cv_data(dossier, baseline_plan)


__all__ = [
    "RankedProject",
    "build_baseline_cv_data",
    "build_render_cv_data",
    "default_baseline_project_ids",
    "generate_cv_plan",
    "rank_projects_for_job",
]
