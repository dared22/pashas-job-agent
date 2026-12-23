"""Job requirement extraction, deterministic dossier matching, and JD project ranking."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from job_crawler.documents.ats_check import (
    _build_synonym_lookup,
    _canonical_keyword,
    _contains_term,
    _equivalence_key,
    _expand_variants,
)
from job_crawler.models import (
    JobRequirements,
    LLMClient,
    MatchBand,
    MatchReport,
    PostingSnapshot,
    RequirementMatch,
    RequirementPriority,
)
from job_crawler.models.dossier import CandidateDossier, ProjectEntry, VerifiedBullet

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#._/-]*", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
        "using",
        "experience",
        "knowledge",
        "strong",
        "skills",
        "skill",
        "working",
        "familiarity",
        "understanding",
        "hands",
        "hands-on",
        "proficiency",
        "proficient",
    }
)

_REQ_SYSTEM_PROMPT = (
    "You are a precise technical job-posting analyst. Extract structured requirements strictly from the provided job posting snapshot.\n"
    "1. Ground every skill, theme, company specific, and screening prompt in the posting text; never invent unsupported requirements, technologies, or company facts.\n"
    "2. Separate mandatory/core qualifications into `must_have_skills` and preferred/bonus ones into `nice_to_have_skills`.\n"
    '3. Skills feed a literal CV keyword matcher: use individual canonical terms (e.g. "Python", "LLMs", "machine learning", "Google Cloud Platform"), one per entry. Never put sentences, compound lists, traits, education, achievements, eligibility or experience requirements in skills lists; put responsibilities, business problems and non-skill qualifications in role_themes. Leave lists empty when no skills are named. Keep employer terminology; a team\'s current stack is not automatically a hiring requirement; ways to stand out belong in nice_to_have_skills.\n'
    '4. Set `posting_language` to the ISO 639-1 code of the posting (e.g. "en", "nb", "no", "de", "sv", "da").\n'
    "5. Include explicit application questions/prompts in `screening_prompts`, preserving every requested choice (office, start, duration, workload) and full wording of any case question or postscript.\n"
    "6. Return ONLY a single valid JSON object matching the requested schema."
)

_REQ_SCHEMA_HINT = {
    "role_title": "string",
    "company": "string",
    "must_have_skills": ["string"],
    "nice_to_have_skills": ["string"],
    "role_themes": ["string"],
    "company_specifics": ["string"],
    "posting_language": "en",
    "screening_prompts": ["string"],
}


@dataclass(frozen=True)
class RankedProject:
    """Deterministic JD relevance ranking for a candidate project pool entry."""

    project: ProjectEntry
    score: float
    matched_requirements: tuple[str, ...] = ()
    matched_skills: tuple[str, ...] = ()


def _format_dates(start: str, end: str) -> str:
    s, e = start.strip(), end.strip()
    return f"{s} – {e}" if s and e else (s or e)


def _content_tokens(text: str) -> frozenset[str]:
    return frozenset(
        t
        for tok in _TOKEN_RE.findall(text)
        if len(t := tok.casefold().strip(".,;:/-")) >= 2 and t not in _STOPWORDS
    )


def _skill_matches(
    skill: str,
    variant_keys: set[str],
    variants: tuple[str, ...],
    syn_lookup: Mapping[str, frozenset[str]],
    skill_key: str | None = None,
) -> bool:
    sk = skill_key if skill_key is not None else _canonical_keyword(skill)
    return bool(variant_keys & syn_lookup.get(sk, frozenset({sk}))) or any(
        _contains_term(skill, v) for v in variants
    )


def extract_job_requirements(snapshot: PostingSnapshot, llm_client: LLMClient) -> JobRequirements:
    """Extract structured JobRequirements strictly grounded in ``snapshot``."""
    payload = {
        "title": snapshot.title,
        "company": snapshot.company,
        "location": snapshot.location,
        "country": snapshot.country,
        "seniority": snapshot.seniority,
        "language_requirement": snapshot.language_requirement,
        "work_authorization": snapshot.work_authorization,
        "skills": list(snapshot.skills),
        "description": snapshot.description,
        "requirements": snapshot.requirements,
    }
    user_prompt = (
        f"Extract structured job requirements from this posting snapshot:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        f"Return a JSON object matching this schema:\n{json.dumps(_REQ_SCHEMA_HINT, ensure_ascii=False, indent=2)}"
    )
    extracted = llm_client.complete_json(_REQ_SYSTEM_PROMPT, user_prompt, JobRequirements)
    seen: set[str] = set()
    clean_must = [
        s for s in extracted.must_have_skills if (k := s.casefold()) not in seen and not seen.add(k)
    ]
    clean_nice = [
        s
        for s in extracted.nice_to_have_skills
        if (k := s.casefold()) not in seen and not seen.add(k)
    ]
    return extracted.model_copy(
        update={
            "role_title": extracted.role_title or snapshot.title,
            "company": extracted.company or snapshot.company,
            "must_have_skills": tuple(clean_must),
            "nice_to_have_skills": tuple(clean_nice),
        }
    )


def _match_single_requirement(
    requirement: str,
    priority: RequirementPriority,
    *,
    dossier_skills: tuple[str, ...],
    skill_keys: Mapping[str, str],
    bullets: tuple[VerifiedBullet, ...],
    context_corpus: str,
    syn_lookup: Mapping[str, frozenset[str]],
) -> RequirementMatch:
    variants = _expand_variants(requirement, syn_lookup)
    vkeys = {_canonical_keyword(v) for v in variants}
    matched_skills: list[str] = []
    seen_sk: set[str] = set()

    def _add_sk(skill: str) -> None:
        if (k := skill.casefold()) not in seen_sk:
            seen_sk.add(k)
            matched_skills.append(skill)

    direct_skill = False
    for skill in dossier_skills:
        if _skill_matches(skill, vkeys, variants, syn_lookup, skill_keys[skill]):
            direct_skill = True
            _add_sk(skill)

    direct_bids, related_bids, req_toks, best_bov = [], [], _content_tokens(requirement), 0.0
    for bullet in bullets:
        b_hit = any(
            (_add_sk(bs), True)[1]
            for bs in bullet.skills
            if _skill_matches(bs, vkeys, variants, syn_lookup)
        )
        if b_hit or any(_contains_term(bullet.text, v) for v in variants):
            direct_bids.append(bullet.id)
        elif req_toks and (
            btoks := _content_tokens(" ".join((bullet.text, *bullet.skills, *bullet.tracks)))
        ):
            ov = len(req_toks & btoks) / len(req_toks)
            best_bov = max(best_bov, ov)
            if ov >= 0.34:
                related_bids.append(bullet.id)
                for bs in bullet.skills:
                    if _content_tokens(bs) & req_toks:
                        _add_sk(bs)

    best_sov = 0.0
    if not direct_skill and req_toks:
        for skill in dossier_skills:
            if stoks := _content_tokens(skill):
                ov = len(req_toks & stoks) / len(req_toks)
                best_sov = max(best_sov, ov)
                if ov >= 0.5:
                    _add_sk(skill)

    matched_bids = tuple(direct_bids or related_bids)
    if direct_skill and direct_bids:
        conf = 96
    elif direct_skill or direct_bids:
        conf = 92
    elif context_corpus and any(_contains_term(context_corpus, v) for v in variants):
        conf = 90
    else:
        ov = max(best_bov, best_sov)
        conf = (
            min(88, 75 + round((ov - 0.65) * 35))
            if ov >= 0.65
            else min(74, 60 + round((ov - 0.40) * 55))
            if ov >= 0.40
            else min(59, 45 + round((ov - 0.20) * 70))
            if ov >= 0.20
            else round(ov * 100)
        )

    band: MatchBand = next(
        (
            b
            for t, b in ((90, "direct"), (75, "transferable"), (60, "adjacent"), (45, "weak"))
            if conf >= t
        ),
        "gap",
    )  # type: ignore[assignment]
    if band == "direct":
        strategy = (
            f"Reframe verified alias ({', '.join(matched_skills[:2])}) using JD spelling '{requirement}'."
            if matched_skills
            and all(
                _canonical_keyword(s) != _canonical_keyword(requirement) for s in matched_skills
            )
            else f"Verified direct match; surface '{requirement}' prominently in Skills and matched bullets."
        )
    elif band == "transferable":
        strategy = f"Bridge from verified adjacent experience ({', '.join(matched_skills[:3]) or ', '.join(matched_bids[:2]) or 'verified bullets'}) without claiming unverified tools."
    elif band == "adjacent":
        strategy = f"Mention adjacent foundation ({', '.join(matched_skills[:2]) or ', '.join(matched_bids[:2]) or 'related background'}) accurately without overclaiming '{requirement}'."
    elif band == "weak":
        strategy = (
            f"Weak evidence only; do not add '{requirement}' to Skills or make direct claims."
        )
    else:
        strategy = f"True gap — do NOT fabricate '{requirement}' anywhere in CV or cover letter."

    return RequirementMatch(
        requirement=requirement,
        priority=priority,
        confidence=conf,
        band=band,
        matched_bullet_ids=matched_bids,
        matched_skills=tuple(matched_skills),
        reframing_strategy=strategy,
    )


def match_dossier_to_requirements(dossier: CandidateDossier, reqs: JobRequirements) -> MatchReport:
    """Deterministically match verified dossier evidence against JobRequirements."""
    syn = _build_synonym_lookup(dossier.alias_map())
    d_skills = dossier.all_skills()
    sk_keys = {s: _canonical_keyword(s) for s in d_skills}
    bullets = tuple(b for e in (*dossier.experiences, *dossier.projects) for b in e.bullets)
    ctx_corpus = "\n".join(
        p
        for p in (
            dossier.profile_summary,
            *dossier.additional,
            *(
                x
                for ed in dossier.education
                for x in (ed.degree, ed.institution, ed.thesis, *ed.highlights)
            ),
            *(x for pub in dossier.publications for x in (pub.title, pub.venue)),
        )
        if p
    )

    seen_eq: set[str] = set()
    ordered: list[tuple[str, RequirementPriority]] = []
    for prio, items in (
        ("must_have", reqs.must_have_skills),
        ("nice_to_have", reqs.nice_to_have_skills),
    ):
        for raw in items:
            if (c := raw.strip()) and (eq := _equivalence_key(c, syn)) not in seen_eq:
                seen_eq.add(eq)
                ordered.append((c, prio))  # type: ignore[arg-type]

    matches = tuple(
        _match_single_requirement(
            req,
            prio,
            dossier_skills=d_skills,
            skill_keys=sk_keys,
            bullets=bullets,
            context_corpus=ctx_corpus,
            syn_lookup=syn,
        )
        for req, prio in ordered
    )
    ms = [m.confidence for m in matches if m.priority == "must_have"]
    ns = [m.confidence for m in matches if m.priority == "nice_to_have"]
    overall = round(
        0.65 * (sum(ms) / len(ms)) + 0.35 * (sum(ns) / len(ns))
        if (ms and ns)
        else (sum(ms) / len(ms) if ms else (sum(ns) / len(ns) if ns else 100.0)),
        2,
    )
    return MatchReport(
        matches=matches,
        overall_fit=overall,
        reframeable_terms=tuple(
            m.requirement for m in matches if m.band in ("direct", "transferable")
        ),
        true_gaps=tuple(m.requirement for m in matches if m.band in ("gap", "weak")),
    )


def rank_projects_for_job(
    dossier: CandidateDossier,
    reqs: JobRequirements,
    match_report: MatchReport,
) -> tuple[RankedProject, ...]:
    """Deterministically rank every project in ``dossier.projects`` by JD relevance."""
    if not dossier.projects:
        return ()
    syn = _build_synonym_lookup(dossier.alias_map())
    role_ctx_toks = _content_tokens(" ".join((reqs.role_title, *reqs.role_themes)))
    title_toks = _content_tokens(reqs.role_title)
    theme_sets = [toks for theme in reqs.role_themes if (toks := _content_tokens(theme))]

    scored: list[tuple[int, RankedProject]] = []
    for idx, proj in enumerate(dossier.projects):
        p_bids = {b.id for b in proj.bullets}
        p_skills = tuple(dict.fromkeys(s for b in proj.bullets for s in b.skills))
        p_tracks = tuple(dict.fromkeys(t for b in proj.bullets for t in b.tracks))
        p_text = " ".join(
            p for p in (proj.name, proj.tagline, *(b.text for b in proj.bullets)) if p
        )
        p_track_text = " ".join(t.replace("_", " ").replace("-", " ") for t in p_tracks)
        p_toks = _content_tokens(f"{p_text} {' '.join(p_skills)} {p_track_text}")
        p_sk_map = {s.casefold(): s for s in p_skills}

        score, m_reqs, seen_reqs, m_skills, seen_sk = 0.0, [], set(), [], set()

        def _record(term: str, skills: Sequence[str] = ()) -> None:
            if (k := _equivalence_key(term, syn)) and k not in seen_reqs:
                seen_reqs.add(k)
                m_reqs.append(term)
            for s in skills:
                if (sk := s.casefold()) not in seen_sk:
                    seen_sk.add(sk)
                    m_skills.append(s)

        for m in match_report.matches:
            if m.band == "gap":
                continue
            pw, cs = (3.0 if m.priority == "must_have" else 1.5), m.confidence / 100.0
            vs = _expand_variants(m.requirement, syn)
            vk = {_canonical_keyword(v) for v in vs}
            hits = [s for s in p_skills if _skill_matches(s, vk, vs, syn)]
            if p_bids & set(m.matched_bullet_ids):
                score += pw * cs * 3.0
                _record(
                    m.requirement,
                    hits
                    or [
                        p_sk_map[s.casefold()] for s in m.matched_skills if s.casefold() in p_sk_map
                    ],
                )
            elif hits:
                score += pw * cs * 2.5
                _record(m.requirement, hits)
            elif any(_contains_term(p_text, v) for v in vs):
                score += pw * cs * 1.8
                _record(m.requirement)

        for pw, items in ((3.0, reqs.must_have_skills), (1.5, reqs.nice_to_have_skills)):
            for raw in items:
                if not (rk := _equivalence_key(raw, syn)) or rk in seen_reqs:
                    continue
                vs = _expand_variants(raw, syn)
                vk = {_canonical_keyword(v) for v in vs}
                if hits := [s for s in p_skills if _skill_matches(s, vk, vs, syn)]:
                    score += pw * 2.0
                    _record(raw, hits)
                elif any(_contains_term(p_text, v) for v in vs):
                    score += pw * 1.2
                    _record(raw)

        if p_toks:
            score += sum((len(tt & p_toks) / len(tt)) * 2.5 for tt in theme_sets)
            if title_toks:
                score += (len(title_toks & p_toks) / len(title_toks)) * 2.0
        if role_ctx_toks:
            score += sum(
                (len(tr & role_ctx_toks) / len(tr)) * 2.0
                for t in p_tracks
                if (tr := _content_tokens(t.replace("_", " ").replace("-", " ")))
            )
        scored.append((idx, RankedProject(proj, round(score, 2), tuple(m_reqs), tuple(m_skills))))

    scored.sort(key=lambda pair: (-pair[1].score, not pair[1].project.featured, pair[0]))
    return tuple(rp for _, rp in scored)


def default_baseline_project_ids(dossier: CandidateDossier) -> tuple[str, ...]:
    """Select default baseline project IDs: featured projects first, then remaining, up to project_slots."""
    slots = min(dossier.style.project_slots, len(dossier.projects))
    if not slots:
        return ()
    return tuple(
        (
            [p.id for p in dossier.projects if p.featured]
            + [p.id for p in dossier.projects if not p.featured]
        )[:slots]
    )
