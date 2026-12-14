"""Deterministic confidence-banded matching between CandidateDossier and JobRequirements."""

from __future__ import annotations

import re
from collections.abc import Mapping

from job_crawler.documents.ats_check import (
    _build_synonym_lookup,
    _canonical_keyword,
    _contains_term,
    _equivalence_key,
    _expand_variants,
)
from job_crawler.models.dossier import CandidateDossier, VerifiedBullet
from job_crawler.models.tailor import (
    JobRequirements,
    MatchBand,
    MatchReport,
    RequirementMatch,
    RequirementPriority,
)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#._/-]*", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "as", "at", "be", "by", "for", "from", "in", "into",
        "is", "of", "on", "or", "the", "to", "with", "using", "experience",
        "knowledge", "strong", "skills", "skill", "working", "familiarity",
        "understanding", "hands", "hands-on", "proficiency", "proficient",
    }
)


def _content_tokens(text: str) -> frozenset[str]:
    tokens = {tok.casefold().strip(".,;:/-") for tok in _TOKEN_RE.findall(text)}
    return frozenset(tok for tok in tokens if len(tok) >= 2 and tok not in _STOPWORDS)


def _band_for_confidence(confidence: int) -> MatchBand:
    if confidence >= 90:
        return "direct"
    if confidence >= 75:
        return "transferable"
    if confidence >= 60:
        return "adjacent"
    if confidence >= 45:
        return "weak"
    return "gap"


def _collect_context_corpus(dossier: CandidateDossier) -> str:
    parts: list[str] = [dossier.profile_summary, *dossier.additional]
    for edu in dossier.education:
        parts.extend((edu.degree, edu.institution, edu.thesis, *edu.highlights))
    for pub in dossier.publications:
        parts.extend((pub.title, pub.venue))
    return "\n".join(p for p in parts if p)


def _match_single_requirement(
    requirement: str,
    priority: RequirementPriority,
    *,
    dossier_skills: tuple[str, ...],
    skill_keys: Mapping[str, str],
    bullets: tuple[VerifiedBullet, ...],
    context_corpus: str,
    synonym_lookup: Mapping[str, frozenset[str]],
) -> RequirementMatch:
    variants = _expand_variants(requirement, synonym_lookup)
    variant_keys = {_canonical_keyword(v) for v in variants}

    matched_skills: list[str] = []
    seen_skills: set[str] = set()

    def _add_skill(skill: str) -> None:
        key = skill.casefold()
        if key not in seen_skills:
            seen_skills.add(key)
            matched_skills.append(skill)

    # 1. Exact or alias match against dossier verified skills
    direct_skill_hit = False
    for skill in dossier_skills:
        skey = skill_keys[skill]
        skill_variants = synonym_lookup.get(skey, frozenset({skey}))
        if (variant_keys & skill_variants) or any(_contains_term(skill, v) for v in variants):
            direct_skill_hit = True
            _add_skill(skill)

    # 2. Check bullets (skills, text, tracks)
    direct_bullet_ids: list[str] = []
    related_bullet_ids: list[str] = []
    req_tokens = _content_tokens(requirement)

    best_bullet_overlap = 0.0
    for bullet in bullets:
        bullet_skill_hit = False
        for bskill in bullet.skills:
            bkey = _canonical_keyword(bskill)
            b_variants = synonym_lookup.get(bkey, frozenset({bkey}))
            if (variant_keys & b_variants) or any(_contains_term(bskill, v) for v in variants):
                bullet_skill_hit = True
                _add_skill(bskill)

        bullet_text_hit = any(_contains_term(bullet.text, v) for v in variants)
        if bullet_skill_hit or bullet_text_hit:
            direct_bullet_ids.append(bullet.id)
            continue

        # Token / track overlap for transferable or adjacent evidence
        if req_tokens:
            bullet_corpus = " ".join((bullet.text, *bullet.skills, *bullet.tracks))
            bullet_tokens = _content_tokens(bullet_corpus)
            if bullet_tokens:
                overlap = len(req_tokens & bullet_tokens) / len(req_tokens)
                if overlap > best_bullet_overlap:
                    best_bullet_overlap = overlap
                if overlap >= 0.34:
                    related_bullet_ids.append(bullet.id)
                    for bskill in bullet.skills:
                        if _content_tokens(bskill) & req_tokens:
                            _add_skill(bskill)

    context_direct_hit = any(_contains_term(context_corpus, v) for v in variants) if context_corpus else False

    # 3. Also check partial token overlap against dossier_skills when no direct hit
    best_skill_overlap = 0.0
    if not direct_skill_hit and req_tokens:
        for skill in dossier_skills:
            s_tokens = _content_tokens(skill)
            if not s_tokens:
                continue
            overlap = len(req_tokens & s_tokens) / len(req_tokens)
            if overlap > best_skill_overlap:
                best_skill_overlap = overlap
            if overlap >= 0.5:
                _add_skill(skill)

    # 4. Determine confidence score and band
    matched_bullet_ids = tuple(direct_bullet_ids or related_bullet_ids)
    if direct_skill_hit and direct_bullet_ids:
        confidence = 96
    elif direct_skill_hit or direct_bullet_ids:
        confidence = 92
    elif context_direct_hit:
        confidence = 90
    else:
        best_overlap = max(best_bullet_overlap, best_skill_overlap)
        if best_overlap >= 0.65:
            confidence = min(88, 75 + round((best_overlap - 0.65) * 35))
        elif best_overlap >= 0.40:
            confidence = min(74, 60 + round((best_overlap - 0.40) * 55))
        elif best_overlap >= 0.20:
            confidence = min(59, 45 + round((best_overlap - 0.20) * 70))
        else:
            confidence = round(best_overlap * 100)

    band = _band_for_confidence(confidence)

    if band == "direct":
        if matched_skills and all(_canonical_keyword(s) != _canonical_keyword(requirement) for s in matched_skills):
            strategy = f"Reframe verified alias ({', '.join(matched_skills[:2])}) using JD spelling '{requirement}'."
        else:
            strategy = f"Verified direct match; surface '{requirement}' prominently in Skills and matched bullets."
    elif band == "transferable":
        evidence = ", ".join(matched_skills[:3]) or ", ".join(matched_bullet_ids[:2]) or "verified bullets"
        strategy = f"Bridge from verified adjacent experience ({evidence}) without claiming unverified tools."
    elif band == "adjacent":
        evidence = ", ".join(matched_skills[:2]) or ", ".join(matched_bullet_ids[:2]) or "related background"
        strategy = f"Mention adjacent foundation ({evidence}) accurately without overclaiming '{requirement}'."
    elif band == "weak":
        strategy = f"Weak evidence only; do not add '{requirement}' to Skills or make direct claims."
    else:
        strategy = f"True gap — do NOT fabricate '{requirement}' anywhere in CV or cover letter."

    return RequirementMatch(
        requirement=requirement,
        priority=priority,
        confidence=confidence,
        band=band,
        matched_bullet_ids=matched_bullet_ids,
        matched_skills=tuple(matched_skills),
        reframing_strategy=strategy,
    )


def match_dossier_to_requirements(
    dossier: CandidateDossier,
    reqs: JobRequirements,
) -> MatchReport:
    """Deterministically match verified dossier evidence against JobRequirements."""
    synonym_lookup = _build_synonym_lookup(dossier.alias_map())
    dossier_skills = dossier.all_skills()
    skill_keys = {skill: _canonical_keyword(skill) for skill in dossier_skills}
    bullets = tuple(
        bullet
        for entry in (*dossier.experiences, *dossier.projects)
        for bullet in entry.bullets
    )
    context_corpus = _collect_context_corpus(dossier)

    seen_equiv: set[str] = set()
    ordered_reqs: list[tuple[str, RequirementPriority]] = []
    for priority, items in (
        ("must_have", reqs.must_have_skills),
        ("nice_to_have", reqs.nice_to_have_skills),
    ):
        for raw_req in items:
            cleaned = raw_req.strip()
            if not cleaned:
                continue
            eq_key = _equivalence_key(cleaned, synonym_lookup)
            if eq_key in seen_equiv:
                continue
            seen_equiv.add(eq_key)
            ordered_reqs.append((cleaned, priority))

    matches: list[RequirementMatch] = [
        _match_single_requirement(
            req,
            priority,
            dossier_skills=dossier_skills,
            skill_keys=skill_keys,
            bullets=bullets,
            context_corpus=context_corpus,
            synonym_lookup=synonym_lookup,
        )
        for req, priority in ordered_reqs
    ]

    must_scores = [m.confidence for m in matches if m.priority == "must_have"]
    nice_scores = [m.confidence for m in matches if m.priority == "nice_to_have"]
    if must_scores and nice_scores:
        must_avg = sum(must_scores) / len(must_scores)
        nice_avg = sum(nice_scores) / len(nice_scores)
        overall_fit = round(0.65 * must_avg + 0.35 * nice_avg, 2)
    elif must_scores:
        overall_fit = round(sum(must_scores) / len(must_scores), 2)
    elif nice_scores:
        overall_fit = round(sum(nice_scores) / len(nice_scores), 2)
    else:
        overall_fit = 100.0

    reframeable_terms = tuple(
        m.requirement for m in matches if m.band in ("direct", "transferable")
    )
    true_gaps = tuple(
        m.requirement for m in matches if m.band in ("gap", "weak")
    )

    return MatchReport(
        matches=tuple(matches),
        overall_fit=overall_fit,
        reframeable_terms=reframeable_terms,
        true_gaps=true_gaps,
    )


__all__ = ["match_dossier_to_requirements"]
