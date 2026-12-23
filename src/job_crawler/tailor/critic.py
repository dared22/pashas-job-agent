"""Adversarial Critic LLM (GAN Discriminator) for blinded PDF text evaluation."""

from __future__ import annotations

import json
from collections.abc import Sequence

from job_crawler.config.secrets import SecretsConfig
from job_crawler.llm.openai_client import DEFAULT_OPENAI_BASE_URL, OpenAICompatClient
from job_crawler.models.application import PostingSnapshot
from job_crawler.models.llm import LLMClient
from job_crawler.models.tailor import AdversarialCritique, JobRequirements

MIN_OVERALL_PASS_SCORE = 8.0
MIN_HUMAN_AUTHENTICITY_PASS_SCORE = 8.0
MIN_CLAIM_PLAUSIBILITY_PASS_SCORE = 9.0

_MAX_CRITIC_DESCRIPTION_CHARS = 10_000
_MAX_CRITIC_REQUIREMENTS_CHARS = 4_000

_CRITIC_SYSTEM_PROMPT = """\
You are a skeptical Nordic/European senior engineering manager and adversarial AI-slop detector.
You receive the plain text extracted from the final rendered CV PDF and Cover Letter PDF, the target job posting description and requirements excerpts (up to 10,000 / 4,000 characters) plus extracted posting specifics, and authentic prose writing samples from the candidate.

Evaluate the application harshly on 5 axes (each 0.0 to 10.0):
1. `human_authenticity`: Does the cover letter read like a real MSc engineer/researcher wrote it calmly and directly, or like ChatGPT/LLM prose?
   - Heavily penalize AI tells: staging ("not just X, but Y", "it's not X, it's Y", "ikke bare X, men Y"), colon aphorisms/punchlines ("My rule is...:"), abstract-noun topic-sentence slogans ("Making X defensible is..."), em-dashes/semicolons in cover letter prose, shallow "-ing" participial tails (", highlighting...", ", underscoring..."), forced triads, stock AI vocabulary, US hustle-bro sales tone ("which model I could own first"), canned openers/closers, and chronological CV bullet regurgitation.
   - Reward calm, plain declarative engineering prose with natural sentence-length variety (alternating concrete ~20w technical sentences with occasional crisp 8–14w reflective sentences).
2. `voice_match`: Does the cover letter genuinely mirror the candidate's provided `candidate_voice_samples` in sentence rhythm, understated Nordic humility, punctuation restraint (no rhetorical colons, no dashes, no semicolons), and natural phrasing?
3. `keyword_naturalness`: Are verified role keywords — using the employer's exact terminology from the posting — woven naturally into real technical work rather than awkwardly stuffed or replaced by vague synonyms?
4. `claim_plausibility`: Are every metric, scope claim, timeline/tense, technical skill, and company reference strictly consistent with the CV PDF and the provided target posting excerpts?
   - IMPORTANT: Check every company detail carefully against the ENTIRE provided `target_description_excerpt`, `target_requirements_excerpt`, and `posting_company_specifics` before flagging it as invented. Do NOT flag a company fact that actually appears in the provided posting context.
   - Do NOT penalize a qualitative research outcome in the cover letter if it matches the verified CV text verbatim (e.g. an accepted paper or model comparison already stated on the CV).
   - DO penalize any company detail, metric, or timeline that genuinely contradicts the CV dates or is completely absent from the posting, and flag formatting artifacts such as duplicated signature names.
5. `specificity`: Does the cover letter feel genuinely written for THIS company and role rather than interchangeable boilerplate?
   - Check that it avoids resume-regurgitation, goes deep on the top 1–2 most relevant engineering/research experiences in narrative form, connects 1–2 concrete verified details from the posting (problem, domain, product, or team setup) to the candidate's motivation ("Why this company?") instead of generic flattery, and closes warmly and cleanly without filler or pushy sales asks.

Also set three atomic boolean audit fields honestly:
- `has_unverified_company_claim`: `true` ONLY if the cover letter asserts a company metric, product feature, or fact NOT supported anywhere in the posting context provided.
- `sounds_like_ai_slop`: `true` if the cover letter shows obvious LLM prose habits (colon aphorisms, abstract slogans, staging contrasts, hype/sales register, robotic cadence, or AI buzzwords).
- `voice_matches_samples`: `true` if the cover letter's tone, humility, punctuation, and cadence match `candidate_voice_samples`; `false` if it reads like a different persona (e.g., LinkedIn marketer or essayist).

Set `overall_score` (0.0 to 10.0) and `verdict`:
- `"pass"` ONLY if `overall_score >= 8.0`, `human_authenticity >= 8.0`, `claim_plausibility >= 9.0`, `has_unverified_company_claim == false`, `sounds_like_ai_slop == false`, and `voice_matches_samples == true`.
- Otherwise `"revise"`, and populate `flagged_spans` with exact quoted text, `tell_category`, and a concrete `fix_instruction` for each problem.

Return ONLY a single valid JSON object matching the requested schema.
"""


def build_critic_client(
    secrets: SecretsConfig,
    *,
    timeout: float = 60.0,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    backoff_cap: float = 8.0,
    temperature: float | None = None,
) -> OpenAICompatClient:
    """Build an OpenAICompatClient configured from ``secrets.effective_critic_*()``."""
    return OpenAICompatClient(
        api_key=secrets.effective_critic_api_key(),
        base_url=secrets.effective_critic_base_url() or DEFAULT_OPENAI_BASE_URL,
        model=secrets.effective_critic_model(),
        timeout=timeout,
        max_retries=max_retries,
        backoff_base=backoff_base,
        backoff_cap=backoff_cap,
        temperature=temperature,
    )


def _enforce_pass_thresholds(critique: AdversarialCritique) -> AdversarialCritique:
    """Deterministically enforce rubric score thresholds and explicit atomic boolean audit gates."""
    meets_thresholds = (
        critique.overall_score >= MIN_OVERALL_PASS_SCORE
        and critique.human_authenticity >= MIN_HUMAN_AUTHENTICITY_PASS_SCORE
        and critique.claim_plausibility >= MIN_CLAIM_PLAUSIBILITY_PASS_SCORE
        and critique.has_unverified_company_claim is False
        and critique.sounds_like_ai_slop is False
        and critique.voice_matches_samples is True
    )
    enforced_verdict = "pass" if (critique.verdict == "pass" and meets_thresholds) else "revise"
    if enforced_verdict == critique.verdict:
        return critique
    return critique.model_copy(update={"verdict": enforced_verdict})


def critique_application(
    cv_pdf_text: str,
    cover_letter_pdf_text: str,
    snapshot: PostingSnapshot,
    voice_samples: Sequence[str],
    critic_client: LLMClient,
    *,
    reqs: JobRequirements | None = None,
) -> AdversarialCritique:
    """Run blinded 5-axis adversarial evaluation on pypdf-extracted CV and cover letter text."""
    payload: dict[str, object] = {
        "target_role": snapshot.title,
        "target_company": snapshot.company,
        "target_description_excerpt": snapshot.description[:_MAX_CRITIC_DESCRIPTION_CHARS],
        "target_requirements_excerpt": snapshot.requirements[:_MAX_CRITIC_REQUIREMENTS_CHARS],
        "candidate_voice_samples": list(voice_samples),
        "cv_pdf_text": cv_pdf_text,
        "cover_letter_pdf_text": cover_letter_pdf_text,
    }
    if reqs is not None:
        payload["posting_company_specifics"] = list(reqs.company_specifics)
        payload["posting_role_themes"] = list(reqs.role_themes)
    schema_hint = {
        "human_authenticity": 8.5,
        "voice_match": 8.5,
        "keyword_naturalness": 8.5,
        "claim_plausibility": 9.5,
        "specificity": 8.5,
        "overall_score": 8.7,
        "verdict": "pass",
        "has_unverified_company_claim": False,
        "sounds_like_ai_slop": False,
        "voice_matches_samples": True,
        "summary": "Brief assessment.",
        "flagged_spans": [
            {
                "document": "cover_letter",
                "quoted_text": "exact offending phrase",
                "tell_category": "ai_cliche",
                "fix_instruction": "concrete rewrite instruction",
            }
        ],
    }
    user_prompt = (
        "Critique the following extracted PDF texts for this application:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Return a JSON object matching this schema:\n"
        f"{json.dumps(schema_hint, ensure_ascii=False, indent=2)}"
    )
    raw = critic_client.complete_json(_CRITIC_SYSTEM_PROMPT, user_prompt, AdversarialCritique)
    return _enforce_pass_thresholds(raw)


__all__ = [
    "MIN_CLAIM_PLAUSIBILITY_PASS_SCORE",
    "MIN_HUMAN_AUTHENTICITY_PASS_SCORE",
    "MIN_OVERALL_PASS_SCORE",
    "build_critic_client",
    "critique_application",
]
