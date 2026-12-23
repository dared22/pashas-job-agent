"""Deterministic truthfulness, provenance, and anti-slop verification gate."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from job_crawler.documents.ats_check import _build_synonym_lookup, _canonical_keyword
from job_crawler.documents.models import RenderBullet, RenderCVData
from job_crawler.models.application import PostingSnapshot
from job_crawler.models.dossier import CandidateDossier, ExperienceEntry, ProjectEntry, VerifiedBullet
from job_crawler.models.tailor import (
    TailoredCVPlan,
    TailoredCoverLetter,
    VerificationIssue,
    VerificationReport,
)

# Captures currency-prefixed numbers, percentages, multipliers, unit-suffixed numbers, years, and plain numbers.
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<!\w)"
    r"(?:(?:NOK|EUR|USD|GBP|SEK|DKK|CHF)\s*|[€$£])?"
    r"\d+(?:[.,]\d+)*"
    r"(?:\s*(?:%|x|×|k|K|M|B|ms|s|GB|TB|MB|KB|kr|NOK|EUR|USD|\+))?"
    r"(?!\w)",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]*", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "as", "at", "by", "for", "from", "in", "into",
        "of", "on", "or", "the", "to", "with", "via", "using", "across",
    }
)

_DEFAULT_CLICHES: tuple[str, ...] = (
    "spearheaded",
    "orchestrated",
    "synergies",
    "synergy",
    "leveraged",
    "cutting-edge",
    "results-driven",
    "passionate self-starter",
    "delve",
    "testament to",
    "dynamic landscape",
    "pivotal",
    "tapestry",
    "revolutionized",
    "game-changer",
    "thought leader",
    "hit the ground running",
)

_CONTRAST_SLOP_RE = re.compile(
    r"\bnot\s+(?:just|only|merely)\b[^.!?\n]{1,120}\bbut(?:\s+also)?\b",
    re.IGNORECASE,
)

_BOLD_LEAD_BULLET_RE = re.compile(r"^\s*\*\*[^*\n]{1,40}:?\*\*\s*")

_CANNED_COVER_LETTER_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "canned opener",
        re.compile(r"\bi am writing to express my (?:keen |strong |sincere )?interest\b", re.IGNORECASE),
    ),
    (
        "canned opener",
        re.compile(r"\bi am (?:thrilled|excited|delighted) to (?:apply|submit my application)\b", re.IGNORECASE),
    ),
    (
        "canned opener",
        re.compile(r"\bplease accept this (?:letter|application) as\b", re.IGNORECASE),
    ),
    (
        "canned opener",
        re.compile(r"\bwith this letter,?\s+i (?:wish|am writing) to apply\b", re.IGNORECASE),
    ),
    (
        "canned opener",
        re.compile(
            r"\bjeg skriver for å (?:uttrykke min (?:store )?interesse|søke på stillingen)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "formulaic bridge",
        re.compile(
            r"\bmake(?:s)? me the (?:perfect|ideal) (?:fit|candidate) for this (?:position|role)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "generic flattery",
        re.compile(r"\byour (?:esteemed|prestigious) (?:company|organization)\b", re.IGNORECASE),
    ),
    (
        "generic flattery",
        re.compile(r"\b(?:is|as) an? industry leader\b", re.IGNORECASE),
    ),
    (
        "canned closer",
        re.compile(r"\boverall,\s+my unique blend\b", re.IGNORECASE),
    ),
    (
        "canned closer",
        re.compile(r"\bi believe my unique combination of\b", re.IGNORECASE),
    ),
    (
        "canned closer",
        re.compile(r"\bi would be thrilled to bring my passion\b", re.IGNORECASE),
    ),
    (
        "canned closer",
        re.compile(r"\bthank you for your time and consideration\b", re.IGNORECASE),
    ),
    (
        "canned closer",
        re.compile(r"\btakk for din tid og vurdering\b", re.IGNORECASE),
    ),
)

_COMPANY_LEGAL_SUFFIX_RE = re.compile(
    r"(?:,?\s+(?:as|asa|ab|oy|aps|a/s|inc\.?|llc|ltd\.?|limited|corp\.?|corporation|gmbh|bv|s\.a\.?))+\s*$",
    re.IGNORECASE,
)

_SAFE_PROSE_NUMBERS = frozenset({"1", "2", "3"})
_MAX_EM_DASHES = 2
_MIN_VERBATIM_BULLET_WORDS = 8


def _normalize_prose(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).rstrip(".!?;:").casefold()


def _company_mentioned(company: str, text: str) -> bool:
    cleaned = company.strip()
    if not cleaned:
        return True
    candidates = [cleaned]
    core = _COMPANY_LEGAL_SUFFIX_RE.sub("", cleaned).strip()
    if len(core) >= 2 and core.casefold() != cleaned.casefold():
        candidates.append(core)
    return any(
        re.search(rf"(?<!\w){re.escape(cand)}(?!\w)", text, re.IGNORECASE) is not None
        for cand in candidates
    )


def _normalize_numeric_token(raw: str) -> str:
    cleaned = re.sub(r"\s+", "", raw.strip()).replace(",", "").replace("×", "x")
    return cleaned.casefold()


def _extract_numeric_tokens(text: str) -> set[str]:
    return {_normalize_numeric_token(m.group(0)) for m in _NUMERIC_TOKEN_RE.finditer(text) if m.group(0).strip()}


def _expand_allowed_numeric_tokens(tokens: Iterable[str]) -> set[str]:
    """Expand verified source numeric tokens with strictly truthful equivalent notations.

    - Dropping a trailing ``+`` (e.g. ``5000+`` -> ``5000``) is conservative and never inflates a claim.
    - Exact ``k`` / ``m`` magnitude equivalents (e.g. ``5000`` <-> ``5k``, ``1.5m`` <-> ``1500000``)
      are allowed while preserving the ``+`` constraint (never adding ``+`` if the source lacked it).
    """
    expanded: set[str] = set()
    for raw_tok in tokens:
        tok = raw_tok.strip().casefold()
        if not tok:
            continue
        expanded.add(tok)
        has_plus = tok.endswith("+")
        base = tok[:-1] if has_plus else tok
        if has_plus and base:
            expanded.add(base)

        def _add_equiv(val: str) -> None:
            expanded.add(val)
            if has_plus:
                expanded.add(f"{val}+")

        # Pure integer -> compact k / m form (e.g. 5000 -> 5k, 2000000 -> 2m)
        if base.isdigit() and len(base) <= 18:
            try:
                num = int(base)
            except ValueError:
                continue
            if num >= 1_000_000 and num % 1_000_000 == 0:
                _add_equiv(f"{num // 1_000_000}m")
            elif num >= 1_000 and num % 1_000 == 0:
                _add_equiv(f"{num // 1_000}k")
        # Compact k / m form -> expanded integer form (e.g. 5k -> 5000, 1.5m -> 1500000)
        elif 2 <= len(base) <= 18 and base[-1] in ("k", "m"):
            prefix = base[:-1]
            try:
                val = float(prefix)
            except ValueError:
                continue
            mult = 1_000 if base[-1] == "k" else 1_000_000
            scaled = val * mult
            if scaled > 0 and scaled < 1e18 and scaled.is_integer():
                _add_equiv(str(int(scaled)))
    return expanded


def _content_words(text: str) -> set[str]:
    return {
        tok.casefold().strip(".,;:-")
        for tok in _WORD_RE.findall(text)
        if len(tok) >= 2 and tok.casefold() not in _STOPWORDS
    }


def _collect_dossier_numeric_tokens(dossier: CandidateDossier) -> set[str]:
    tokens: set[str] = set()
    texts: list[str] = [
        dossier.profile_summary,
        *dossier.additional,
        *dossier.qa_bank.application_preferences().values(),
        dossier.qa_bank.graduation_date,
        dossier.qa_bank.salary_expectation,
        dossier.qa_bank.notice_period,
    ]
    for exp in dossier.experiences:
        texts.extend((exp.role, exp.organization, exp.start_date, exp.end_date))
        for b in exp.bullets:
            texts.append(b.text)
            texts.extend(b.metrics)
    for proj in dossier.projects:
        texts.extend((proj.name, proj.tagline, proj.start_date, proj.end_date))
        for b in proj.bullets:
            texts.append(b.text)
            texts.extend(b.metrics)
    for edu in dossier.education:
        texts.extend((edu.degree, edu.institution, edu.start_date, edu.end_date, edu.gpa, edu.thesis, *edu.highlights))
    for pub in dossier.publications:
        texts.extend((pub.title, pub.venue, pub.date))
    for text in texts:
        if text:
            tokens.update(_extract_numeric_tokens(text))
    return _expand_allowed_numeric_tokens(tokens)


def _bullet_parent_map(dossier: CandidateDossier) -> dict[str, tuple[VerifiedBullet, ExperienceEntry | ProjectEntry]]:
    mapping: dict[str, tuple[VerifiedBullet, ExperienceEntry | ProjectEntry]] = {}
    for entry in (*dossier.experiences, *dossier.projects):
        for bullet in entry.bullets:
            mapping[bullet.id] = (bullet, entry)
    return mapping


def _allowed_tokens_for_bullet(bullet: VerifiedBullet, parent: ExperienceEntry | ProjectEntry) -> set[str]:
    parts: list[str] = [bullet.text, *bullet.metrics, parent.start_date, parent.end_date]
    if isinstance(parent, ExperienceEntry):
        parts.extend((parent.role, parent.organization))
    else:
        parts.extend((parent.name, parent.tagline))
    tokens: set[str] = set()
    for part in parts:
        if part:
            tokens.update(_extract_numeric_tokens(part))
    return _expand_allowed_numeric_tokens(tokens)


def _allowed_skill_keys(dossier: CandidateDossier) -> set[str]:
    synonym_lookup = _build_synonym_lookup(dossier.alias_map())
    allowed: set[str] = set()

    def _add_with_synonyms(term: str) -> None:
        key = _canonical_keyword(term)
        if not key:
            return
        allowed.add(key)
        allowed.update(synonym_lookup.get(key, ()))

    for skill in dossier.all_skills():
        _add_with_synonyms(skill)
    for canonical, aliases in dossier.alias_map().items():
        _add_with_synonyms(canonical)
        for alias in aliases:
            _add_with_synonyms(alias)
    return allowed


def _compile_phrase_patterns(phrases: Iterable[str]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    patterns: list[tuple[str, re.Pattern[str]]] = []
    seen: set[str] = set()
    for raw in phrases:
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        escaped = re.escape(cleaned).replace(r"\ ", r"\s+")
        patterns.append((cleaned, re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)))
    return tuple(patterns)


def _format_dates(start: str, end: str) -> str:
    s = start.strip()
    e = end.strip()
    if s and e:
        return f"{s} – {e}"
    return s or e


def _check_bullet_integrity(
    expected_bullets: Sequence[VerifiedBullet],
    rendered_bullets: Sequence[RenderBullet],
    *,
    location: str,
    entry_kind: str,
    entry_id: str,
    issues: list[VerificationIssue],
) -> None:
    expected_ids = [b.id for b in expected_bullets]
    expected_set = set(expected_ids)
    rendered_ids = [b.id for b in rendered_bullets]
    rendered_set = set(rendered_ids)

    missing = [bid for bid in expected_ids if bid not in rendered_set]
    if missing:
        issues.append(
            VerificationIssue(
                category="structure",
                location=location,
                detail=(
                    f"{entry_kind} {entry_id!r} is missing bullet(s) {', '.join(repr(bid) for bid in missing)}; "
                    "bullets must never be deleted."
                ),
                severity="error",
            )
        )

    extra = [bid for bid in rendered_ids if bid not in expected_set]
    if extra:
        issues.append(
            VerificationIssue(
                category="structure",
                location=location,
                detail=(
                    f"{entry_kind} {entry_id!r} contains unexpected bullet(s) {', '.join(repr(bid) for bid in extra)} "
                    "not belonging to this dossier entry."
                ),
                severity="error",
            )
        )

    if len(rendered_ids) != len(rendered_set):
        issues.append(
            VerificationIssue(
                category="structure",
                location=location,
                detail=f"{entry_kind} {entry_id!r} contains duplicate bullet IDs.",
                severity="error",
            )
        )

    for bullet in rendered_bullets:
        if not bullet.text.strip():
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=location,
                    detail=(
                        f"{entry_kind} {entry_id!r} has blank text for bullet {bullet.id!r}; "
                        "bullets must never be deleted or emptied."
                    ),
                    severity="error",
                )
            )


def _lint_ai_tells(
    text: str,
    location: str,
    phrase_patterns: tuple[tuple[str, re.Pattern[str]], ...],
    issues: list[VerificationIssue],
    *,
    check_bold_lead: bool = False,
    check_canned_letter: bool = False,
) -> None:
    if not text.strip():
        return

    for phrase, pattern in phrase_patterns:
        if pattern.search(text):
            issues.append(
                VerificationIssue(
                    category="ai_slop",
                    location=location,
                    detail=f"Blocked cliché or banned phrase detected: {phrase!r}.",
                    severity="error",
                )
            )

    if match := _CONTRAST_SLOP_RE.search(text):
        issues.append(
            VerificationIssue(
                category="ai_slop",
                location=location,
                detail=f"AI contrast-slop pattern detected: {match.group(0)!r}.",
                severity="error",
            )
        )

    if check_bold_lead and _BOLD_LEAD_BULLET_RE.search(text):
        issues.append(
            VerificationIssue(
                category="ai_slop",
                location=location,
                detail="Bold-lead bullet prefix (e.g. '**Impact:**') is disallowed.",
                severity="error",
            )
        )

    if check_canned_letter:
        for label, pattern in _CANNED_COVER_LETTER_RES:
            if match := pattern.search(text):
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location=location,
                        detail=f"Canned cover-letter {label} detected: {match.group(0)!r}.",
                        severity="error",
                    )
                )


def verify_tailored_content(
    dossier: CandidateDossier,
    plan: TailoredCVPlan,
    cv_data: RenderCVData,
    cover_letter: TailoredCoverLetter | None = None,
    *,
    snapshot: PostingSnapshot | None = None,
) -> VerificationReport:
    """Run deterministic truthfulness, provenance, edit-guard, and anti-slop checks."""
    issues: list[VerificationIssue] = []

    bullet_parents = _bullet_parent_map(dossier)
    dossier_numbers = _collect_dossier_numeric_tokens(dossier)
    allowed_skills = _allowed_skill_keys(dossier)
    phrase_patterns = _compile_phrase_patterns((*_DEFAULT_CLICHES, *dossier.style.banned_phrases))

    # 1. Entity & structural provenance locks on plan IDs and rendered identity
    valid_exp_ids = {e.id for e in dossier.experiences}
    for eid in plan.experience_ids:
        if eid not in valid_exp_ids:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"plan.experience_ids[{eid}]",
                    detail=f"Unknown experience_id not present in dossier: {eid!r}.",
                )
            )

    valid_proj_ids = {p.id for p in dossier.projects}
    for pid in plan.project_ids:
        if pid not in valid_proj_ids:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"plan.project_ids[{pid}]",
                    detail=f"Unknown project_id not present in dossier: {pid!r}.",
                )
            )

    valid_pub_ids = {p.id for p in dossier.publications}
    for pub_id in plan.publication_ids:
        if pub_id not in valid_pub_ids:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"plan.publication_ids[{pub_id}]",
                    detail=f"Unknown publication_id not present in dossier: {pub_id!r}.",
                )
            )

    if cv_data.name != dossier.identity.name:
        issues.append(
            VerificationIssue(
                category="entity_lock",
                location="cv_data.name",
                detail=f"Rendered CV name {cv_data.name!r} does not match dossier identity {dossier.identity.name!r}.",
            )
        )
    if cv_data.email != dossier.identity.email:
        issues.append(
            VerificationIssue(
                category="entity_lock",
                location="cv_data.email",
                detail=f"Rendered CV email {cv_data.email!r} does not match dossier identity {dossier.identity.email!r}.",
            )
        )

    valid_exp_triples = {(e.organization, e.role) for e in dossier.experiences}
    for idx, exp in enumerate(cv_data.experiences):
        if (exp.organization, exp.role) not in valid_exp_triples:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"cv_data.experiences[{idx}]",
                    detail=f"Experience ({exp.role!r} at {exp.organization!r}) does not match any verified dossier entry.",
                )
            )

    valid_edu_pairs = {(e.institution, e.degree) for e in dossier.education}
    for idx, edu in enumerate(cv_data.education):
        if (edu.institution, edu.degree) not in valid_edu_pairs:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"cv_data.education[{idx}]",
                    detail=f"Education ({edu.degree!r} at {edu.institution!r}) does not match any verified dossier entry.",
                )
            )

    valid_proj_names = {p.name for p in dossier.projects}
    for idx, proj in enumerate(cv_data.projects):
        if proj.name not in valid_proj_names:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"cv_data.projects[{idx}]",
                    detail=f"Project {proj.name!r} does not match any verified dossier entry.",
                )
            )

    valid_pub_titles = {p.title for p in dossier.publications}
    for idx, pub in enumerate(cv_data.publications):
        if pub.title not in valid_pub_titles:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"cv_data.publications[{idx}]",
                    detail=f"Publication {pub.title!r} does not match any verified dossier entry.",
                )
            )

    # 1b. Structural preservation locks: never delete experiences/bullets; enforce project slot count & project bullets
    unmatched_rendered_exp_indices = list(range(len(cv_data.experiences)))
    for exp in dossier.experiences:
        exp_dates = _format_dates(exp.start_date, exp.end_date)
        exp_bullet_ids = {b.id for b in exp.bullets}
        matched_exp_idx: int | None = None
        best_exp_score = -1

        for r_idx in unmatched_rendered_exp_indices:
            r_exp = cv_data.experiences[r_idx]
            if (r_exp.organization, r_exp.role) != (exp.organization, exp.role):
                continue
            r_bullet_ids = {b.id for b in r_exp.bullets}
            score = 0
            if exp_bullet_ids and (exp_bullet_ids & r_bullet_ids):
                score += 100 + len(exp_bullet_ids & r_bullet_ids)
            if r_exp.dates == exp_dates:
                score += 10
            if r_exp.location == exp.location:
                score += 1
            if score > best_exp_score:
                best_exp_score = score
                matched_exp_idx = r_idx

        if matched_exp_idx is None:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=f"cv_data.experiences[{exp.id}]",
                    detail=(
                        f"Missing experience {exp.id!r} ({exp.role!r} at {exp.organization!r}) in rendered CV; "
                        "experiences must never be deleted."
                    ),
                    severity="error",
                )
            )
            continue

        unmatched_rendered_exp_indices.remove(matched_exp_idx)
        _check_bullet_integrity(
            exp.bullets,
            cv_data.experiences[matched_exp_idx].bullets,
            location=f"cv_data.experiences[{exp.id}]",
            entry_kind="Experience",
            entry_id=exp.id,
            issues=issues,
        )

    for r_idx in unmatched_rendered_exp_indices:
        r_exp = cv_data.experiences[r_idx]
        if (r_exp.organization, r_exp.role) in valid_exp_triples:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=f"cv_data.experiences[{r_idx}]",
                    detail=(
                        f"Duplicate rendered experience ({r_exp.role!r} at {r_exp.organization!r}); "
                        f"expected {len(dossier.experiences)} experience(s), got {len(cv_data.experiences)}."
                    ),
                    severity="error",
                )
            )

    expected_project_slots = min(dossier.style.project_slots, len(dossier.projects))
    if len(cv_data.projects) != expected_project_slots:
        issues.append(
            VerificationIssue(
                category="structure",
                location="cv_data.projects",
                detail=(
                    f"Rendered CV has {len(cv_data.projects)} project(s), expected exactly "
                    f"{expected_project_slots} (style.project_slots={dossier.style.project_slots}, "
                    f"pool_size={len(dossier.projects)})."
                ),
                severity="error",
            )
        )

    required_plan_proj_ids = tuple(
        dict.fromkeys(pid for pid in plan.project_ids if pid in valid_proj_ids)
    )[:expected_project_slots]
    required_plan_proj_set = set(required_plan_proj_ids)

    unmatched_dossier_proj_indices = list(range(len(dossier.projects)))
    rendered_matched_proj_ids: set[str] = set()
    for r_idx, r_proj in enumerate(cv_data.projects):
        if r_proj.name not in valid_proj_names:
            continue
        r_bullet_ids = {b.id for b in r_proj.bullets}
        matched_proj_idx: int | None = None
        best_proj_score = -1

        for p_idx in unmatched_dossier_proj_indices:
            proj = dossier.projects[p_idx]
            if proj.name != r_proj.name:
                continue
            proj_bullet_ids = {b.id for b in proj.bullets}
            score = 0
            if proj_bullet_ids and (proj_bullet_ids & r_bullet_ids):
                score += 100 + len(proj_bullet_ids & r_bullet_ids)
            if proj.id in required_plan_proj_set:
                score += 20
            if r_proj.tagline == proj.tagline:
                score += 10
            if r_proj.dates == _format_dates(proj.start_date, proj.end_date):
                score += 5
            if score > best_proj_score:
                best_proj_score = score
                matched_proj_idx = p_idx

        if matched_proj_idx is None:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=f"cv_data.projects[{r_idx}]",
                    detail=f"Duplicate rendered project {r_proj.name!r}; each selected project must be unique.",
                    severity="error",
                )
            )
            continue

        unmatched_dossier_proj_indices.remove(matched_proj_idx)
        matched_proj = dossier.projects[matched_proj_idx]
        rendered_matched_proj_ids.add(matched_proj.id)
        _check_bullet_integrity(
            matched_proj.bullets,
            r_proj.bullets,
            location=f"cv_data.projects[{matched_proj.id}]",
            entry_kind="Project",
            entry_id=matched_proj.id,
            issues=issues,
        )

    for req_pid in required_plan_proj_ids:
        if req_pid not in rendered_matched_proj_ids:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=f"cv_data.projects[{req_pid}]",
                    detail=(
                        f"Selected project {req_pid!r} from plan.project_ids is missing from rendered CV; "
                        "rendered projects must include the plan's selected pool projects."
                    ),
                    severity="error",
                )
            )

    # 2. Profile summary numeric lock + anti-slop
    if plan.profile_summary:
        for tok in sorted(_extract_numeric_tokens(plan.profile_summary) - dossier_numbers):
            issues.append(
                VerificationIssue(
                    category="numeric_lock",
                    location="cv.profile_summary",
                    detail=f"Unverified numeric token {tok!r} in profile_summary not found in dossier.",
                )
            )
        _lint_ai_tells(plan.profile_summary, "cv.profile_summary", phrase_patterns, issues)

    # 3. Bullet edits: entity lock, duplicate check, numeric lock, edit-distance guard, anti-slop
    seen_edit_ids: set[str] = set()
    for edit in plan.bullet_edits:
        if edit.bullet_id in seen_edit_ids:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=f"cv.bullet[{edit.bullet_id}]",
                    detail=f"Duplicate bullet edit for bullet_id {edit.bullet_id!r}.",
                )
            )
            continue
        seen_edit_ids.add(edit.bullet_id)

        entry_pair = bullet_parents.get(edit.bullet_id)
        if entry_pair is None:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"cv.bullet[{edit.bullet_id}]",
                    detail=f"Bullet edit references unknown bullet_id {edit.bullet_id!r}.",
                )
            )
            continue

        source_bullet, parent_entry = entry_pair
        allowed_nums = _allowed_tokens_for_bullet(source_bullet, parent_entry)
        invented_nums = sorted(_extract_numeric_tokens(edit.text) - allowed_nums)
        for tok in invented_nums:
            issues.append(
                VerificationIssue(
                    category="numeric_lock",
                    location=f"cv.bullet[{edit.bullet_id}]",
                    detail=f"Invented or altered numeric token {tok!r} not present in source bullet {edit.bullet_id!r}.",
                )
            )

        # Edit-distance / token-overlap guard
        src_words = _content_words(source_bullet.text)
        edit_words = _content_words(edit.text)
        if src_words and edit_words:
            overlap = len(src_words & edit_words)
            recall = overlap / len(src_words)
            jaccard = overlap / len(src_words | edit_words)
            if recall < 0.35 or jaccard < 0.25:
                issues.append(
                    VerificationIssue(
                        category="edit_guard",
                        location=f"cv.bullet[{edit.bullet_id}]",
                        detail=(
                            f"Extreme rewrite of source bullet {edit.bullet_id!r} "
                            f"(token recall={recall:.2f}, jaccard={jaccard:.2f}); keep edits surgical."
                        ),
                        severity="error",
                    )
                )
            elif recall < 0.55 or jaccard < 0.40:
                issues.append(
                    VerificationIssue(
                        category="edit_guard",
                        location=f"cv.bullet[{edit.bullet_id}]",
                        detail=(
                            f"Heavy rewrite of source bullet {edit.bullet_id!r} "
                            f"(token recall={recall:.2f}, jaccard={jaccard:.2f}); prefer minimal edits."
                        ),
                        severity="warning",
                    )
                )

        _lint_ai_tells(
            edit.text,
            f"cv.bullet[{edit.bullet_id}]",
            phrase_patterns,
            issues,
            check_bold_lead=True,
        )

    # 4. Skill provenance lock
    for group in plan.skill_groups:
        for item in group.items:
            if _canonical_keyword(item) not in allowed_skills:
                issues.append(
                    VerificationIssue(
                        category="skill_lock",
                        location=f"cv.skill_groups[{group.category}]",
                        detail=f"Skill {item!r} is not present in dossier.all_skills() or dossier.alias_map().",
                    )
                )

    # 5. CV-wide em-dash overuse check (profile_summary + all rendered bullets)
    cv_em_dash_text = "\n".join(
        [
            cv_data.profile_summary,
            *(b.text for exp in cv_data.experiences for b in exp.bullets),
            *(b.text for proj in cv_data.projects for b in proj.bullets),
        ]
    )
    cv_em_dashes = cv_em_dash_text.count("\u2014")
    if cv_em_dashes > _MAX_EM_DASHES:
        issues.append(
            VerificationIssue(
                category="ai_slop",
                location="cv",
                detail=f"Em-dash overuse in CV ({cv_em_dashes} em-dashes; max {_MAX_EM_DASHES}).",
                severity="error",
            )
        )

    # 6. Cover letter verification (numeric lock, structure, anti-slop, em-dash overuse)
    if cover_letter is not None:
        if not cover_letter.paragraphs:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location="cover_letter",
                    detail="Cover letter must contain at least one non-empty paragraph.",
                    severity="error",
                )
            )
        else:
            allowed_letter_nums = set(dossier_numbers) | _SAFE_PROSE_NUMBERS
            if snapshot is not None:
                for snap_text in (
                    snapshot.title,
                    snapshot.company,
                    snapshot.description,
                    snapshot.requirements,
                    snapshot.compensation or "",
                    snapshot.deadline or "",
                ):
                    if snap_text:
                        allowed_letter_nums.update(_expand_allowed_numeric_tokens(_extract_numeric_tokens(snap_text)))

            verbatim_bullets = [
                (bid, _normalize_prose(bullet.text))
                for bid, (bullet, _) in bullet_parents.items()
                if len(_WORD_RE.findall(bullet.text)) >= _MIN_VERBATIM_BULLET_WORDS
            ]
            flagged_verbatim_ids: set[str] = set()

            for idx, para in enumerate(cover_letter.paragraphs):
                loc = f"cover_letter.paragraphs[{idx}]"
                for tok in sorted(_extract_numeric_tokens(para) - allowed_letter_nums):
                    issues.append(
                        VerificationIssue(
                            category="numeric_lock",
                            location=loc,
                            detail=f"Unverified numeric token {tok!r} in cover letter not found in dossier or posting.",
                        )
                    )
                _lint_ai_tells(
                    para,
                    loc,
                    phrase_patterns,
                    issues,
                    check_canned_letter=True,
                )
                norm_para = _normalize_prose(para)
                for bid, norm_bullet in verbatim_bullets:
                    if bid not in flagged_verbatim_ids and norm_bullet and norm_bullet in norm_para:
                        flagged_verbatim_ids.add(bid)
                        issues.append(
                            VerificationIssue(
                                category="structure",
                                location=loc,
                                detail=(
                                    f"Cover letter reproduces dossier bullet {bid!r} verbatim; "
                                    "reframe as a narrative proof story (theme -> context -> action -> why it matters) "
                                    "instead of regurgitating the CV."
                                ),
                                severity="warning",
                            )
                        )

            letter_full = "\n".join((cover_letter.salutation, *cover_letter.paragraphs, cover_letter.sign_off))
            letter_em_dashes = letter_full.count("\u2014")
            if letter_em_dashes > _MAX_EM_DASHES:
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location="cover_letter",
                        detail=f"Em-dash overuse in cover letter ({letter_em_dashes} em-dashes; max {_MAX_EM_DASHES}).",
                        severity="error",
                    )
                )

            if snapshot is not None and snapshot.company.strip():
                if not _company_mentioned(snapshot.company, letter_full):
                    issues.append(
                        VerificationIssue(
                            category="structure",
                            location="cover_letter",
                            detail=(
                                f"Cover letter never mentions target company {snapshot.company!r}; "
                                "Name the employer and explain a specific reason for choosing this work."
                            ),
                            severity="warning",
                        )
                    )

            word_count = len(re.findall(r"\b\w+\b", " ".join(cover_letter.paragraphs)))
            if word_count < 120 or word_count > 300:
                issues.append(
                    VerificationIssue(
                        category="structure",
                        location="cover_letter",
                        detail=f"Cover letter body word count ({word_count}) is outside the recommended 120-300 word range.",
                        severity="warning",
                    )
                )

            para_count = len(cover_letter.paragraphs)
            if para_count == 1 and word_count >= 120:
                issues.append(
                    VerificationIssue(
                        category="structure",
                        location="cover_letter",
                        detail="Split the single long paragraph into 3–5 distinct entries in the paragraphs array.",
                        severity="error",
                    )
                )
            elif para_count > 6:
                issues.append(
                    VerificationIssue(
                        category="structure",
                        location="cover_letter",
                        detail=(
                            f"Cover letter has {para_count} paragraph(s); aim for 3-5 focused, scannable paragraphs."
                        ),
                        severity="warning",
                    )
                )

    passed = not any(issue.severity == "error" for issue in issues)
    return VerificationReport(passed=passed, issues=tuple(issues))


__all__ = ["verify_tailored_content"]
