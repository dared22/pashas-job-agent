"""Deterministic truthfulness, provenance, and anti-slop verification gate."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence

from job_crawler.documents.ats_check import _build_synonym_lookup, _canonical_keyword
from job_crawler.documents.models import RenderBullet, RenderCVData
from job_crawler.models import (
    PostingSnapshot,
    TailoredCoverLetter,
    TailoredCVPlan,
    VerificationCategory,
    VerificationIssue,
    VerificationReport,
    VerificationSeverity,
)
from job_crawler.models.dossier import (
    CandidateDossier,
    ExperienceEntry,
    ProjectEntry,
    VerifiedBullet,
)
from job_crawler.tailor.matching import _format_dates

_NUMERIC_TOKEN_RE = re.compile(
    r"(?<!\w)(?:(?:NOK|EUR|USD|GBP|SEK|DKK|CHF)\s*|[€$£])?\d+(?:[.,]\d+)*"
    r"(?:\s*(?:%|x|×|k|K|M|B|ms|s|GB|TB|MB|KB|kr|NOK|EUR|USD|\+))?(?!\w)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]*", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
        "via",
        "using",
        "across",
    }
)
_DEFAULT_CLICHES = (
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
    r"\bnot\s+(?:just|only|merely)\b[^.!?\n]{1,120}\bbut(?:\s+also)?\b", re.IGNORECASE
)
_BOLD_LEAD_BULLET_RE = re.compile(r"^\s*\*\*[^*\n]{1,40}:?\*\*\s*")
_CANNED_COVER_LETTER_RES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pat, re.IGNORECASE))
    for label, pat in (
        (
            "canned opener",
            r"\bi am writing to express my (?:keen |strong |sincere )?interest\b|\bi am (?:thrilled|excited|delighted) to (?:apply|submit my application)\b|\bplease accept this (?:letter|application) as\b|\bwith this letter,?\s+i (?:wish|am writing) to apply\b|\bjeg skriver for å (?:uttrykke min (?:store )?interesse|søke på stillingen)\b",
        ),
        (
            "formulaic bridge",
            r"\bmake(?:s)? me the (?:perfect|ideal) (?:fit|candidate) for this (?:position|role)\b",
        ),
        (
            "generic flattery",
            r"\byour (?:esteemed|prestigious) (?:company|organization)\b|\b(?:is|as) an? industry leader\b",
        ),
        (
            "canned closer",
            r"\boverall,\s+my unique blend\b|\bi believe my unique combination of\b|\bi would be thrilled to bring my passion\b|\bthank you for your time and consideration\b|\btakk for din tid og vurdering\b",
        ),
    )
)
_COMPANY_SUFFIX_RE = re.compile(
    r"(?:,?\s+(?:as|asa|ab|oy|aps|a/s|inc\.?|llc|ltd\.?|limited|corp\.?|corporation|gmbh|bv|s\.a\.?))+\s*$",
    re.IGNORECASE,
)
_SAFE_PROSE_NUMBERS = frozenset({"1", "2", "3"})
_MAX_EM_DASHES, _MIN_VERBATIM_WORDS = 2, 8


def _norm_prose(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).rstrip(".!?;:").casefold()


def _extract_nums(text: str) -> set[str]:
    return {
        re.sub(r"\s+", "", r).replace(",", "").replace("×", "x").casefold()
        for m in _NUMERIC_TOKEN_RE.finditer(text)
        if (r := m.group(0).strip())
    }


def _expand_nums(tokens: Iterable[str]) -> set[str]:
    """Expand source numeric tokens with truthful equivalents (dropping '+', exact k/m scaling)."""
    expanded: set[str] = set()
    for raw in tokens:
        if not (tok := raw.strip().casefold()):
            continue
        expanded.add(tok)
        has_plus = tok.endswith("+")
        base = tok[:-1] if has_plus else tok
        if has_plus and base:
            expanded.add(base)
        if base.isdigit() and len(base) <= 18:
            num = int(base)
            eq = (
                f"{num // 1_000_000}m"
                if (num >= 1_000_000 and num % 1_000_000 == 0)
                else (f"{num // 1_000}k" if (num >= 1_000 and num % 1_000 == 0) else "")
            )
            if eq:
                expanded.update((eq, f"{eq}+") if has_plus else (eq,))
        elif 2 <= len(base) <= 18 and base[-1] in ("k", "m"):
            try:
                scaled = float(base[:-1]) * (1_000 if base[-1] == "k" else 1_000_000)
            except ValueError:
                continue
            if 0 < scaled < 1e18 and scaled.is_integer():
                eq = str(int(scaled))
                expanded.update((eq, f"{eq}+") if has_plus else (eq,))
    return expanded


def _best_match(indices: Sequence[int], score_fn: Callable[[int], int | None]) -> int | None:
    best_idx, best_score = None, -1
    for idx in indices:
        if (sc := score_fn(idx)) is not None and sc > best_score:
            best_idx, best_score = idx, sc
    return best_idx


def _company_mentioned(company: str, text: str) -> bool:
    cleaned = company.strip()
    if not cleaned:
        return True
    core = _COMPANY_SUFFIX_RE.sub("", cleaned).strip()
    cands = (
        [cleaned, core] if len(core) >= 2 and core.casefold() != cleaned.casefold() else [cleaned]
    )
    return any(re.search(rf"(?<!\w){re.escape(c)}(?!\w)", text, re.IGNORECASE) for c in cands)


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

    def _add(
        cat: VerificationCategory, loc: str, detail: str, sev: VerificationSeverity = "error"
    ) -> None:
        issues.append(VerificationIssue(category=cat, location=loc, detail=detail, severity=sev))

    def _check_bullets(
        expected: Sequence[VerifiedBullet],
        rendered: Sequence[RenderBullet],
        loc: str,
        kind: str,
        eid: str,
    ) -> None:
        exp_ids, ren_ids = [b.id for b in expected], [b.id for b in rendered]
        exp_set, ren_set = set(exp_ids), set(ren_ids)
        if missing := [bid for bid in exp_ids if bid not in ren_set]:
            _add(
                "structure",
                loc,
                f"{kind} {eid!r} is missing bullet(s) {', '.join(repr(x) for x in missing)}; bullets must never be deleted.",
            )
        if extra := [bid for bid in ren_ids if bid not in exp_set]:
            _add(
                "structure",
                loc,
                f"{kind} {eid!r} contains unexpected bullet(s) {', '.join(repr(x) for x in extra)} not belonging to this dossier entry.",
            )
        if len(ren_ids) != len(ren_set):
            _add("structure", loc, f"{kind} {eid!r} contains duplicate bullet IDs.")
        for b in rendered:
            if not b.text.strip():
                _add(
                    "structure",
                    loc,
                    f"{kind} {eid!r} has blank text for bullet {b.id!r}; bullets must never be deleted or emptied.",
                )

    def _lint(text: str, loc: str, *, bold_lead: bool = False, canned_letter: bool = False) -> None:
        if not text.strip():
            return
        for phrase, pat in phrase_patterns:
            if pat.search(text):
                _add("ai_slop", loc, f"Blocked cliché or banned phrase detected: {phrase!r}.")
        if m := _CONTRAST_SLOP_RE.search(text):
            _add("ai_slop", loc, f"AI contrast-slop pattern detected: {m.group(0)!r}.")
        if bold_lead and _BOLD_LEAD_BULLET_RE.search(text):
            _add("ai_slop", loc, "Bold-lead bullet prefix (e.g. '**Impact:**') is disallowed.")
        if canned_letter:
            for label, pat in _CANNED_COVER_LETTER_RES:
                if m := pat.search(text):
                    _add("ai_slop", loc, f"Canned cover-letter {label} detected: {m.group(0)!r}.")

    bullet_parents: dict[str, tuple[VerifiedBullet, ExperienceEntry | ProjectEntry]] = {
        b.id: (b, entry)
        for entry in (*dossier.experiences, *dossier.projects)
        for b in entry.bullets
    }
    dossier_texts = [
        dossier.profile_summary,
        *dossier.additional,
        *dossier.qa_bank.application_preferences().values(),
        dossier.qa_bank.graduation_date,
        dossier.qa_bank.salary_expectation,
        dossier.qa_bank.notice_period,
        *(
            x
            for e in dossier.experiences
            for x in (
                e.role,
                e.organization,
                e.start_date,
                e.end_date,
                *(y for b in e.bullets for y in (b.text, *b.metrics)),
            )
        ),
        *(
            x
            for p in dossier.projects
            for x in (
                p.name,
                p.tagline,
                p.start_date,
                p.end_date,
                *(y for b in p.bullets for y in (b.text, *b.metrics)),
            )
        ),
        *(
            x
            for ed in dossier.education
            for x in (
                ed.degree,
                ed.institution,
                ed.start_date,
                ed.end_date,
                ed.gpa,
                ed.thesis,
                *ed.highlights,
            )
        ),
        *(x for pub in dossier.publications for x in (pub.title, pub.venue, pub.date)),
    ]
    dossier_numbers = _expand_nums(tok for t in dossier_texts if t for tok in _extract_nums(t))
    syn = _build_synonym_lookup(dossier.alias_map())
    allowed_skills = {
        v
        for term in (
            *dossier.all_skills(),
            *(t for k, vs in dossier.alias_map().items() for t in (k, *vs)),
        )
        if (key := _canonical_keyword(term))
        for v in (key, *syn.get(key, ()))
    }
    seen_p: set[str] = set()
    phrase_patterns = tuple(
        (c, re.compile(rf"(?<!\w){re.escape(c).replace(r'\ ', r'\s+')}(?!\w)", re.IGNORECASE))
        for raw in (*_DEFAULT_CLICHES, *dossier.style.banned_phrases)
        if (c := raw.strip()) and (k := c.casefold()) not in seen_p and not seen_p.add(k)
    )

    # 1. Entity & provenance locks
    valid_exp_ids, valid_proj_ids, valid_pub_ids = (
        {e.id for e in dossier.experiences},
        {p.id for p in dossier.projects},
        {p.id for p in dossier.publications},
    )
    for field, ids, valid, label in (
        ("experience_ids", plan.experience_ids, valid_exp_ids, "experience_id"),
        ("project_ids", plan.project_ids, valid_proj_ids, "project_id"),
        ("publication_ids", plan.publication_ids, valid_pub_ids, "publication_id"),
    ):
        for item_id in ids:
            if item_id not in valid:
                _add(
                    "entity_lock",
                    f"plan.{field}[{item_id}]",
                    f"Unknown {label} not present in dossier: {item_id!r}.",
                )

    for attr, label in (("name", "name"), ("email", "email")):
        if getattr(cv_data, attr) != getattr(dossier.identity, attr):
            _add(
                "entity_lock",
                f"cv_data.{attr}",
                f"Rendered CV {label} {getattr(cv_data, attr)!r} does not match dossier identity {getattr(dossier.identity, attr)!r}.",
            )

    valid_exp_pairs, valid_edu_pairs = (
        {(e.organization, e.role) for e in dossier.experiences},
        {(e.institution, e.degree) for e in dossier.education},
    )
    valid_proj_names, valid_pub_titles = (
        {p.name for p in dossier.projects},
        {p.title for p in dossier.publications},
    )
    for loc, ok, msg in (
        *(
            (
                f"cv_data.experiences[{i}]",
                (e.organization, e.role) in valid_exp_pairs,
                f"Experience ({e.role!r} at {e.organization!r}) does not match any verified dossier entry.",
            )
            for i, e in enumerate(cv_data.experiences)
        ),
        *(
            (
                f"cv_data.education[{i}]",
                (ed.institution, ed.degree) in valid_edu_pairs,
                f"Education ({ed.degree!r} at {ed.institution!r}) does not match any verified dossier entry.",
            )
            for i, ed in enumerate(cv_data.education)
        ),
        *(
            (
                f"cv_data.projects[{i}]",
                p.name in valid_proj_names,
                f"Project {p.name!r} does not match any verified dossier entry.",
            )
            for i, p in enumerate(cv_data.projects)
        ),
        *(
            (
                f"cv_data.publications[{i}]",
                pub.title in valid_pub_titles,
                f"Publication {pub.title!r} does not match any verified dossier entry.",
            )
            for i, pub in enumerate(cv_data.publications)
        ),
    ):
        if not ok:
            _add("entity_lock", loc, msg)

    # 1b. Structural preservation locks (experiences + project slots + all bullets)
    unmatched_exps = list(range(len(cv_data.experiences)))
    for exp in dossier.experiences:
        exp_dates, exp_bids = (
            _format_dates(exp.start_date, exp.end_date),
            {b.id for b in exp.bullets},
        )
        best_idx = _best_match(
            unmatched_exps,
            lambda r_idx, e=exp, ed=exp_dates, eb=exp_bids: (
                None
                if (cv_data.experiences[r_idx].organization, cv_data.experiences[r_idx].role)
                != (e.organization, e.role)
                else (
                    100 + ov
                    if (ov := len(eb & {b.id for b in cv_data.experiences[r_idx].bullets}))
                    else 0
                )
                + (10 if cv_data.experiences[r_idx].dates == ed else 0)
                + (1 if cv_data.experiences[r_idx].location == e.location else 0)
            ),
        )
        if best_idx is None:
            _add(
                "structure",
                f"cv_data.experiences[{exp.id}]",
                f"Missing experience {exp.id!r} ({exp.role!r} at {exp.organization!r}) in rendered CV; experiences must never be deleted.",
            )
            continue
        unmatched_exps.remove(best_idx)
        _check_bullets(
            exp.bullets,
            cv_data.experiences[best_idx].bullets,
            f"cv_data.experiences[{exp.id}]",
            "Experience",
            exp.id,
        )

    for r_idx in unmatched_exps:
        rexp = cv_data.experiences[r_idx]
        if (rexp.organization, rexp.role) in valid_exp_pairs:
            _add(
                "structure",
                f"cv_data.experiences[{r_idx}]",
                f"Duplicate rendered experience ({rexp.role!r} at {rexp.organization!r}); expected {len(dossier.experiences)} experience(s), got {len(cv_data.experiences)}.",
            )

    expected_slots = min(dossier.style.project_slots, len(dossier.projects))
    if len(cv_data.projects) != expected_slots:
        _add(
            "structure",
            "cv_data.projects",
            f"Rendered CV has {len(cv_data.projects)} project(s), expected exactly {expected_slots} (style.project_slots={dossier.style.project_slots}, pool_size={len(dossier.projects)}).",
        )

    req_pids = tuple(dict.fromkeys(pid for pid in plan.project_ids if pid in valid_proj_ids))[
        :expected_slots
    ]
    req_pset, unmatched_projs, matched_pids = (
        set(req_pids),
        list(range(len(dossier.projects))),
        set(),
    )
    for r_idx, rp in enumerate(cv_data.projects):
        if rp.name not in valid_proj_names:
            continue
        r_bids = {b.id for b in rp.bullets}
        best_idx = _best_match(
            unmatched_projs,
            lambda p_idx, r=rp, rb=r_bids: (
                None
                if dossier.projects[p_idx].name != r.name
                else (
                    100 + ov
                    if (ov := len({b.id for b in dossier.projects[p_idx].bullets} & rb))
                    else 0
                )
                + (20 if dossier.projects[p_idx].id in req_pset else 0)
                + (10 if r.tagline == dossier.projects[p_idx].tagline else 0)
                + (
                    5
                    if r.dates
                    == _format_dates(
                        dossier.projects[p_idx].start_date, dossier.projects[p_idx].end_date
                    )
                    else 0
                )
            ),
        )
        if best_idx is None:
            _add(
                "structure",
                f"cv_data.projects[{r_idx}]",
                f"Duplicate rendered project {rp.name!r}; each selected project must be unique.",
            )
            continue
        unmatched_projs.remove(best_idx)
        mp = dossier.projects[best_idx]
        matched_pids.add(mp.id)
        _check_bullets(mp.bullets, rp.bullets, f"cv_data.projects[{mp.id}]", "Project", mp.id)

    for req_pid in req_pids:
        if req_pid not in matched_pids:
            _add(
                "structure",
                f"cv_data.projects[{req_pid}]",
                f"Selected project {req_pid!r} from plan.project_ids is missing from rendered CV; rendered projects must include the plan's selected pool projects.",
            )

    # 2. Profile summary & 3. Bullet edits & 4. Skills & 5. Em-dashes
    if plan.profile_summary:
        for tok in sorted(_extract_nums(plan.profile_summary) - dossier_numbers):
            _add(
                "numeric_lock",
                "cv.profile_summary",
                f"Unverified numeric token {tok!r} in profile_summary not found in dossier.",
            )
        _lint(plan.profile_summary, "cv.profile_summary")

    content_words = lambda s: {
        t.casefold().strip(".,;:-")
        for t in _WORD_RE.findall(s)
        if len(t) >= 2 and t.casefold() not in _STOPWORDS
    }  # noqa: E731
    seen_edits: set[str] = set()
    for edit in plan.bullet_edits:
        loc = f"cv.bullet[{edit.bullet_id}]"
        if edit.bullet_id in seen_edits:
            _add("structure", loc, f"Duplicate bullet edit for bullet_id {edit.bullet_id!r}.")
            continue
        seen_edits.add(edit.bullet_id)
        if (pair := bullet_parents.get(edit.bullet_id)) is None:
            _add(
                "entity_lock", loc, f"Bullet edit references unknown bullet_id {edit.bullet_id!r}."
            )
            continue
        src_b, parent = pair
        pparts = (
            (parent.role, parent.organization)
            if isinstance(parent, ExperienceEntry)
            else (parent.name, parent.tagline)
        )
        allowed_nums = _expand_nums(
            tok
            for p in (src_b.text, *src_b.metrics, parent.start_date, parent.end_date, *pparts)
            if p
            for tok in _extract_nums(p)
        )
        for tok in sorted(_extract_nums(edit.text) - allowed_nums):
            _add(
                "numeric_lock",
                loc,
                f"Invented or altered numeric token {tok!r} not present in source bullet {edit.bullet_id!r}.",
            )
        sw, ew = content_words(src_b.text), content_words(edit.text)
        if sw and ew:
            ov = len(sw & ew)
            rec, jac = ov / len(sw), ov / len(sw | ew)
            if rec < 0.35 or jac < 0.25:
                _add(
                    "edit_guard",
                    loc,
                    f"Extreme rewrite of source bullet {edit.bullet_id!r} (token recall={rec:.2f}, jaccard={jac:.2f}); keep edits surgical.",
                )
            elif rec < 0.55 or jac < 0.40:
                _add(
                    "edit_guard",
                    loc,
                    f"Heavy rewrite of source bullet {edit.bullet_id!r} (token recall={rec:.2f}, jaccard={jac:.2f}); prefer minimal edits.",
                    "warning",
                )
        _lint(edit.text, loc, bold_lead=True)

    for grp in plan.skill_groups:
        for item in grp.items:
            if _canonical_keyword(item) not in allowed_skills:
                _add(
                    "skill_lock",
                    f"cv.skill_groups[{grp.category}]",
                    f"Skill {item!r} is not present in dossier.all_skills() or dossier.alias_map().",
                )

    cv_em = "\n".join(
        [
            cv_data.profile_summary,
            *(b.text for e in cv_data.experiences for b in e.bullets),
            *(b.text for p in cv_data.projects for b in p.bullets),
        ]
    ).count("\u2014")
    if cv_em > _MAX_EM_DASHES:
        _add("ai_slop", "cv", f"Em-dash overuse in CV ({cv_em} em-dashes; max {_MAX_EM_DASHES}).")

    # 6. Cover letter verification
    if cover_letter is not None and not cover_letter.paragraphs:
        _add(
            "structure",
            "cover_letter",
            "Cover letter must contain at least one non-empty paragraph.",
        )
    elif cover_letter is not None:
        allowed_lnums = set(dossier_numbers) | _SAFE_PROSE_NUMBERS
        if snapshot is not None:
            allowed_lnums.update(
                _expand_nums(
                    tok
                    for st in (
                        snapshot.title,
                        snapshot.company,
                        snapshot.description,
                        snapshot.requirements,
                        snapshot.compensation or "",
                        snapshot.deadline or "",
                    )
                    if st
                    for tok in _extract_nums(st)
                )
            )
        verbatim = [
            (bid, _norm_prose(b.text))
            for bid, (b, _) in bullet_parents.items()
            if len(_WORD_RE.findall(b.text)) >= _MIN_VERBATIM_WORDS
        ]
        flagged_v: set[str] = set()
        for i, para in enumerate(cover_letter.paragraphs):
            loc = f"cover_letter.paragraphs[{i}]"
            for tok in sorted(_extract_nums(para) - allowed_lnums):
                _add(
                    "numeric_lock",
                    loc,
                    f"Unverified numeric token {tok!r} in cover letter not found in dossier or posting.",
                )
            _lint(para, loc, canned_letter=True)
            np = _norm_prose(para)
            for bid, nb in verbatim:
                if bid not in flagged_v and nb and nb in np:
                    flagged_v.add(bid)
                    _add(
                        "structure",
                        loc,
                        f"Cover letter reproduces dossier bullet {bid!r} verbatim; reframe as a narrative proof story (theme -> context -> action -> why it matters) instead of regurgitating the CV.",
                        "warning",
                    )

        full = "\n".join((cover_letter.salutation, *cover_letter.paragraphs, cover_letter.sign_off))
        if (lem := full.count("\u2014")) > _MAX_EM_DASHES:
            _add(
                "ai_slop",
                "cover_letter",
                f"Em-dash overuse in cover letter ({lem} em-dashes; max {_MAX_EM_DASHES}).",
            )
        if (
            snapshot is not None
            and snapshot.company.strip()
            and not _company_mentioned(snapshot.company, full)
        ):
            _add(
                "structure",
                "cover_letter",
                f"Cover letter never mentions target company {snapshot.company!r}; Name the employer and explain a specific reason for choosing this work.",
                "warning",
            )
        wc, pc = (
            len(re.findall(r"\b\w+\b", " ".join(cover_letter.paragraphs))),
            len(cover_letter.paragraphs),
        )
        if wc < 120 or wc > 300:
            _add(
                "structure",
                "cover_letter",
                f"Cover letter body word count ({wc}) is outside the recommended 120-300 word range.",
                "warning",
            )
        if pc == 1 and wc >= 120:
            _add(
                "structure",
                "cover_letter",
                "Split the single long paragraph into 3–5 distinct entries in the paragraphs array.",
            )
        elif pc > 6:
            _add(
                "structure",
                "cover_letter",
                f"Cover letter has {pc} paragraph(s); aim for 3-5 focused, scannable paragraphs.",
                "warning",
            )

    return VerificationReport(
        passed=not any(i.severity == "error" for i in issues), issues=tuple(issues)
    )
