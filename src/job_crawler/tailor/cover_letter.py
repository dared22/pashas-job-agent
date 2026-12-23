"""Fact-locked 2-stage (Draft -> Humanizer) cover letter generator and deterministic RenderCoverLetterData assembly."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime, timezone

from job_crawler.documents.models import RenderCoverLetterData
from job_crawler.documents.renderer import sanitize_cover_letter_sign_off
from job_crawler.models.application import PostingSnapshot
from job_crawler.models.dossier import CandidateDossier
from job_crawler.models.llm import LLMClient
from job_crawler.models.tailor import (
    JobRequirements,
    MatchReport,
    TailoredCoverLetter,
    VerificationIssue,
)

_MAX_DESCRIPTION_CHARS = 10_000
_MAX_REQUIREMENTS_CHARS = 4_000

_NORWEGIAN_LANGS = frozenset({"nb", "no", "nn"})
_NORWEGIAN_SAMPLE_RE = re.compile(
    r"\b(?:jeg|og|som|hos|med|til|fra|på|å|en|et|forrige|søknaden|virksomheten|maskinlæring)\b|[æøåÆØÅ]",
    re.IGNORECASE,
)

_SYSTEM_PROMPT = """\
You write grounded, understated, human-sounding cover letters in a calm Nordic/European engineering register.
Write like a real MSc engineer/researcher talking peer-to-peer with a hiring team — NEVER like a LinkedIn marketing pitch or a chatbot.

Voice & Tone (follow `<voice_samples>` closely for rhythm and phrasing, NEVER copy old employer names from them):
- Calm, direct, matter-of-fact, and quietly confident. Let concrete technical work and real outcomes speak instead of adjectives or self-promotion.
- Acknowledge team context naturally ("our team built...", "I worked on...") alongside personal ownership.
- Plain declarative sentences averaging ~18–22 words, alternating 20–28 word technical descriptions with crisp 8–14 word reflective sentences.
- Punctuation DNA: ZERO em-dashes (—), ZERO en-dashes (–) in prose, ZERO semicolons (;), and ZERO rhetorical mid-sentence colons (:). Avoid contractions in formal English ("I am", "I have", "I would").
- Salutation: leave `salutation` empty (`""`) unless the posting explicitly names a hiring manager or contact person (the rendered header already prints date, company, and subject line cleanly).
- Sign-off: return ONLY the closing phrase (`"Sincerely,"` or `"Best regards,"` in English; `"Med vennlig hilsen,"` in Norwegian). NEVER include the candidate's name inside `sign_off` — the template prints the signature separately.

Structure (4–5 focused paragraphs, ~300–400 words total, fits comfortably on 1 page):
1. Paragraph 1 — Direct Anchor & Motivation (2–3 sentences):
   - Open plainly with why this specific role/team at this company makes sense for you, anchored in 1–2 concrete details from the posting (problem, domain, product, or team setup).
   - Never open with a craft manifesto ("My rule is..."), an abstract aphorism, or a canned opener ("I am writing to express my keen interest", "I am thrilled to apply").
2. Paragraph 2 — Academic & Technical Grounding (2–3 sentences):
   - Briefly establish who you are from the dossier (degree, specialization, exchange/thesis if relevant) and what motivates you about turning models/data systems into reliable tools people actually use.
3. Paragraphs 3 & 4 — Top 2 Verified Evidence Stories (depth beats breadth):
   - Pick the top 2 strongest matches from `top_requirement_evidence_table` aligned with the posting's main responsibilities. Mirror the employer's exact verified terminology (`jd_requirement`) naturally, and explicitly name your verified stack/tools that match the posting's core must-haves (e.g. Python, PyTorch, SQL, scikit-learn) inside the stories rather than leaving them implicit.
   - Never copy-paste CV bullets verbatim and never open paragraphs with abstract-noun slogans ("Making retrieval defensible is..."). Start with the concrete role or project ("This summer, I worked as...", "Before Cognite, I worked as...", "In the NBIM hackathon, I built..."), describe the concrete systems/tools and verified metrics, and end with one quiet, honest takeaway or link to this role.
4. Paragraph 5 — Grounded Company/Role Fit & Low-Pressure Closer (2–3 sentences):
   - Connect 1–2 verified details from `company_specifics`, `role_themes`, or the posting description to what you want to contribute and learn on this team.
   - Close warmly and politely without pushy sales asks ("talk about which model I could own first") or hollow filler ("Thank you for your time and consideration").

Strict Grounding & Language Rules:
- Language: if `posting_language` is "nb", "no", or "nn", write natural Norwegian (Bokmål) mirroring the Norwegian `<voice_samples>` with `"Med vennlig hilsen,"`; otherwise write natural English.
- Fact & Gap Lock: EVERY project, metric, employer, publication, tool, date, and company detail MUST come strictly from the candidate dossier or the posting text provided below. Never invent numbers, scale claims ("millions of searches"), company values, blog posts, or tools. Never claim or apologize for anything in `true_gaps_do_not_claim`.
- Keep all dates/tenses consistent with `current_date` (do not describe a completed past internship as "finishing" or "currently").
- Return ONLY a single valid JSON object matching the requested schema.
"""

_HUMANIZER_SYSTEM_PROMPT = """\
You are a meticulous human copy-editor applying anti-AI-slop principles (human-writer, unslop, humanizer) to polish a draft cover letter so it reads unmistakably like the author of `<voice_samples>` — never like an LLM.

HARD FACT-LOCK (non-negotiable):
- Do NOT invent or alter ANY number, percentage, metric, date, employer, project, publication, tool, scale figure, or company detail.
- Every factual claim in your edited output MUST already be present in the Draft or explicitly supported by the Target Posting context.
- Preserve the candidate's verified technical terms and the employer's matched keywords naturally.
- Never copy company names from `<voice_samples>` into the letter (those samples are STYLE-ONLY references from past applications).
- Keep `sign_off` as ONLY the closing phrase (e.g. `"Sincerely,"`, `"Best regards,"`, or `"Med vennlig hilsen,"`) with NO candidate name attached.

DE-SLOPPING & HUMANIZING CHECKLIST (fix every instance you find):
1. Kill staging instead of stating:
   - Remove contrast frames ("not just X, but Y", "it's not X, it's Y", "X rather than Y" when staged, "This does not mean X. It means Y.", Norwegian "ikke bare X, men også Y"). State the concrete point directly.
   - Remove aphorisms and thesis-statement openers ("My rule is...", "Making X defensible is...", "At its core...", "What really matters...", "The real challenge is...", "Here's the thing"). Start paragraphs with concrete facts, roles, or projects.
   - Remove moralizing one-line closers that explain what an example already showed ("This shows the importance of...", "Ultimately, ...", "Overall, ...").
2. Enforce the author's exact punctuation & rhythm DNA from `<voice_samples>`:
   - ZERO em-dashes (—), ZERO en-dashes (–) in prose, ZERO double hyphens (--), ZERO semicolons (;), and ZERO rhetorical mid-sentence colons (:). Use plain periods and commas.
   - Avoid contractions in formal English ("I am", "I have", "I would") unless matching an explicitly casual sample.
   - Vary sentence length naturally (burstiness): break dense 30+ word jargon chains into cleaner ~18–22 word sentences paired with occasional crisp 8–14 word reflective sentences.
   - Never start 3 consecutive sentences with the same word ("I ...", "Jeg ...").
3. Strip inflation, shallow tails, and AI vocabulary:
   - Cut bolted-on participial tails (", highlighting...", ", underscoring...", ", showcasing...", ", fostering...", ", ensuring...", ", reflecting...", ", demonstrating...").
   - Replace fancy "is/has" substitutes ("serves as", "stands as", "boasts", "features") with "is", "has", or concrete verbs.
   - Replace stock AI words (delve, pivotal, leverage, utilize, landscape, tapestry, meticulous, intricate, vibrant, cutting-edge, spearheaded, orchestrated, synergies, results-driven, testament; Norwegian: brenner for, lidenskap for, resultatorientert, dynamisk miljø, umiddelbar verdi, fremragende resultater, ideell kandidat, med stor entusiasme) with plain human wording.
   - Break forced groups of three (tricolons) unless three distinct real items are genuinely needed.
4. Calibrate Nordic/European understated warmth:
   - Replace pushy US sales closers ("which model I could own first", "bring immediate impact") with Pavel's calm, warm, direct closing style shown in `<voice_samples>`.
   - Target ~300–400 words across 4–5 clean paragraphs.

Return ONLY a single valid JSON object matching the requested schema.
"""


def _is_norwegian_text(text: str) -> bool:
    return bool(_NORWEGIAN_SAMPLE_RE.search(text))


def _select_language_voice_samples(
    voice_samples: Sequence[str],
    posting_language: str,
) -> list[str]:
    """Prefer voice samples matching the posting language, falling back to all samples."""
    cleaned = [s.strip() for s in voice_samples if s and s.strip()]
    if not cleaned:
        return []
    is_no = posting_language.strip().casefold() in _NORWEGIAN_LANGS
    matched = [s for s in cleaned if _is_norwegian_text(s) == is_no]
    return matched if matched else cleaned


def _format_voice_samples_block(voice_samples: Sequence[str], posting_language: str) -> str:
    selected = _select_language_voice_samples(voice_samples, posting_language)
    if not selected:
        return ""
    lines = [
        "<voice_samples note=\"STYLE-ONLY excerpts from the candidate's past accepted letters. Mirror their sentence length, calm tone, directness, and plain punctuation. NEVER copy old company names from these excerpts.\">"
    ]
    for idx, sample in enumerate(selected, start=1):
        lines.append(f"[Sample {idx}]\n{sample}")
    lines.append("</voice_samples>")
    return "\n\n".join(lines)


def _sanitize_sign_off(sign_off: str, candidate_name: str) -> str:
    """Strip any trailing candidate name (standalone, inline, or punctuated) from sign_off."""
    return sanitize_cover_letter_sign_off(sign_off, candidate_name, default_if_empty="Sincerely,")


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
    current_date: str = "",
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
                "dates": f"{p.start_date} - {p.end_date}".strip(" -"),
                "bullets": [b.text for b in p.bullets],
            }
            for p in dossier.projects
        ],
        "publications": [
            {
                "title": pub.title,
                "venue": pub.venue,
                "date": pub.date,
                "status": pub.status,
            }
            for pub in dossier.publications
        ],
        "education": [
            {
                "degree": ed.degree,
                "institution": ed.institution,
                "dates": f"{ed.start_date} - {ed.end_date}".strip(" -"),
                "thesis": ed.thesis,
                "highlights": list(ed.highlights),
            }
            for ed in dossier.education
        ],
        "verified_skills": list(dossier.all_skills()),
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
        "current_date": current_date or datetime.now(timezone.utc).strftime("%d.%m.%Y"),
        "posting_language": reqs.posting_language,
        "role_themes": list(reqs.role_themes),
        "company_specifics": list(reqs.company_specifics),
        "must_have_skills": list(reqs.must_have_skills),
        "matched_nice_to_have_skills": matched_nice_to_have,
        "matched_reframeable_terms": list(match_report.reframeable_terms),
        "top_requirement_evidence_table": _build_top_evidence_matches(dossier, match_report),
        "true_gaps_do_not_claim": list(match_report.true_gaps),
        "description_excerpt": snapshot.description[:_MAX_DESCRIPTION_CHARS],
        "requirements_excerpt": snapshot.requirements[:_MAX_REQUIREMENTS_CHARS],
    }
    is_no = reqs.posting_language.strip().casefold() in _NORWEGIAN_LANGS
    schema_hint = {
        "salutation": "",
        "paragraphs": [
            "Paragraph 1: Direct anchor on this role/company and genuine motivation grounded in the posting",
            "Paragraph 2: Concise academic/technical grounding and what motivates your applied work",
            "Paragraph 3: Concrete evidence story #1 (verified role/project, systems, metrics, quiet takeaway)",
            "Paragraph 4: Concrete evidence story #2 (team/project context, stack, metrics, quiet takeaway)",
            "Paragraph 5: Grounded company/team fit + warm, low-pressure closing sentence",
        ],
        "sign_off": "Med vennlig hilsen," if is_no else "Sincerely,",
    }
    parts: list[str] = []
    voice_block = _format_voice_samples_block(dossier.style.voice_samples, reqs.posting_language)
    if voice_block:
        parts.append(voice_block)
    parts.append("Candidate Dossier:\n" + json.dumps(dossier_summary, ensure_ascii=False, indent=2))
    parts.append("Target Role & Posting Context:\n" + json.dumps(posting_summary, ensure_ascii=False, indent=2))
    if feedback.strip():
        parts.append(
            "REVISION FEEDBACK FROM PREVIOUS ROUND (address every item cleanly while keeping all facts locked):\n"
            + feedback.strip()
        )
    parts.append("Return a JSON object matching this schema:\n" + json.dumps(schema_hint, ensure_ascii=False, indent=2))
    return "\n\n".join(parts)


def _build_humanizer_user_prompt(
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    reqs: JobRequirements,
    draft: TailoredCoverLetter,
    *,
    feedback: str = "",
    verifier_issues: Sequence[VerificationIssue] = (),
    true_gaps: Sequence[str] = (),
) -> str:
    is_no = reqs.posting_language.strip().casefold() in _NORWEGIAN_LANGS
    parts: list[str] = []
    voice_block = _format_voice_samples_block(dossier.style.voice_samples, reqs.posting_language)
    if voice_block:
        parts.append(voice_block)

    context = {
        "candidate_name": dossier.identity.name,
        "target_company": snapshot.company,
        "target_role": snapshot.title,
        "posting_language": reqs.posting_language,
        "banned_phrases": list(dossier.style.banned_phrases),
        "true_gaps_do_not_claim": list(true_gaps),
        "company_specifics": list(reqs.company_specifics),
        "posting_description_excerpt": snapshot.description[:_MAX_DESCRIPTION_CHARS],
    }
    parts.append("Target Context (fact-check reference only):\n" + json.dumps(context, ensure_ascii=False, indent=2))
    parts.append("Draft Cover Letter to Humanize:\n" + json.dumps(draft.model_dump(mode="json"), ensure_ascii=False, indent=2))

    issue_lines = [
        f"- [{issue.category}/{issue.severity}] {issue.location}: {issue.detail}"
        for issue in verifier_issues
        if issue.location.startswith("cover_letter")
    ]
    if issue_lines:
        parts.append(
            "DETERMINISTIC LINTER FINDINGS ON DRAFT (fix every single one while preserving verified facts):\n"
            + "\n".join(issue_lines)
        )
    if feedback.strip():
        parts.append("ADDITIONAL REVISION FEEDBACK:\n" + feedback.strip())

    schema_hint = {
        "salutation": draft.salutation,
        "paragraphs": ["polished paragraph 1", "polished paragraph 2", "..."],
        "sign_off": "Med vennlig hilsen," if is_no else "Sincerely,",
    }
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
    current_date: str = "",
) -> TailoredCoverLetter:
    """Stage 1: Generate a grounded, voice-conditioned TailoredCoverLetter draft."""
    raw = llm_client.complete_json(
        _SYSTEM_PROMPT,
        _build_user_prompt(
            dossier,
            snapshot,
            reqs,
            match_report,
            feedback=feedback,
            current_date=current_date,
        ),
        TailoredCoverLetter,
    )
    sanitized_sign_off = _sanitize_sign_off(raw.sign_off, dossier.identity.name)
    if sanitized_sign_off == raw.sign_off:
        return raw
    return raw.model_copy(update={"sign_off": sanitized_sign_off})


def humanize_cover_letter(
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    reqs: JobRequirements,
    draft: TailoredCoverLetter,
    llm_client: LLMClient,
    *,
    feedback: str = "",
    verifier_issues: Sequence[VerificationIssue] = (),
    true_gaps: Sequence[str] = (),
) -> TailoredCoverLetter:
    """Stage 2: Fact-locked humanizer / unslop copy-editor pass matching the candidate's real voice.

    Freezes salutation and sanitized sign_off from the verified Stage 1 draft so Stage 2 can
    never inject unverified names or metrics outside the body paragraphs.
    """
    raw = llm_client.complete_json(
        _HUMANIZER_SYSTEM_PROMPT,
        _build_humanizer_user_prompt(
            dossier,
            snapshot,
            reqs,
            draft,
            feedback=feedback,
            verifier_issues=verifier_issues,
            true_gaps=true_gaps,
        ),
        TailoredCoverLetter,
    )
    frozen_sign_off = _sanitize_sign_off(draft.sign_off, dossier.identity.name)
    return raw.model_copy(
        update={
            "salutation": draft.salutation,
            "sign_off": frozen_sign_off,
        }
    )


def _format_subject_line(role: str, posting_language: str) -> str:
    cleaned = role.strip()
    if not cleaned:
        return ""
    if posting_language.strip().casefold() in _NORWEGIAN_LANGS:
        return f"Søknad på stilling som {cleaned}"
    return f"Application for {cleaned}"


def build_render_cover_letter_data(
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    letter: TailoredCoverLetter,
    *,
    date_str: str = "",
    posting_language: str = "en",
) -> RenderCoverLetterData:
    """Assemble RenderCoverLetterData with identity, recipient, Rystad date/subject, and sanitized sign-off."""
    resolved_date = date_str.strip() or datetime.now(timezone.utc).strftime("%d.%m.%Y")
    sanitized_sign_off = _sanitize_sign_off(letter.sign_off, dossier.identity.name)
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
        subject_line=_format_subject_line(snapshot.title, posting_language),
        salutation=letter.salutation,
        paragraphs=letter.paragraphs,
        sign_off=sanitized_sign_off,
        signature_name=dossier.identity.name,
    )


__all__ = [
    "build_render_cover_letter_data",
    "generate_cover_letter",
    "humanize_cover_letter",
]
