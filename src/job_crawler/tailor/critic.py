"""Adversarial Critic LLM (GAN Discriminator) for blinded PDF text evaluation."""

from __future__ import annotations

import json
from collections.abc import Sequence

from job_crawler.config.secrets import SecretsConfig
from job_crawler.llm.openai_client import DEFAULT_OPENAI_BASE_URL, OpenAICompatClient
from job_crawler.models.application import PostingSnapshot
from job_crawler.models.llm import LLMClient
from job_crawler.models.tailor import AdversarialCritique

MIN_OVERALL_PASS_SCORE = 8.0
MIN_HUMAN_AUTHENTICITY_PASS_SCORE = 8.0
MIN_CLAIM_PLAUSIBILITY_PASS_SCORE = 9.0

_CRITIC_SYSTEM_PROMPT = """\
You are a skeptical senior hiring manager and adversarial AI-detection critic.
You receive ONLY the plain text extracted from the final rendered CV PDF and Cover Letter PDF, plus the target job posting and a few authentic writing samples from the candidate.
Evaluate the application harshly on 5 axes (each 0.0 to 10.0):
1. `human_authenticity`: Does this read like a real engineer/researcher wrote it, or like ChatGPT/LLM prose? Penalize buzzwords, formulaic triads, contrast-slop ("not just X, but Y"), robotic transitions (e.g. "There are three things that make me the perfect fit"), canned openers/closers, and chronological resume-regurgitation in the cover letter.
2. `voice_match`: Does the tone and syntax match the candidate's provided `voice_samples`?
3. `keyword_naturalness`: Are role keywords — using the employer's exact terminology from the posting where verified — woven naturally into real work rather than replaced by vague synonyms or awkwardly stuffed?
4. `claim_plausibility`: Are every metric, scope claim, and technical skill concrete, internally consistent, and plausible? Penalize inflated claims, vague unquantified impact summaries ("helped solve problems", "well received", "made things easier") when concrete mechanisms/metrics exist in the CV, and invented company facts/blog posts not in the posting.
5. `specificity`: Does the application read as a targeted marketing pitch for THIS company and role rather than interchangeable boilerplate? For the cover letter specifically, check whether:
   - The opener delivers a clear hook (who they are / what they want / what they believe) plus a concise, concrete impact bridge.
   - The body goes deep on only the top 1-2 priority responsibilities from the posting using a narrative proof arc (theme -> context -> specific action -> why it matters) instead of copy-pasting or summarizing the whole CV.
   - The "Why this company?" angle ties real posting details (problem, product, domain, or stated values) to the candidate's motivation rather than generic flattery ("industry leader") that would fit any employer.
   - The closing is crisp and low-friction without filler.

Set `overall_score` (0.0 to 10.0) and `verdict`:
- `"pass"` ONLY if `overall_score >= 8.0`, `human_authenticity >= 8.0`, and `claim_plausibility >= 9.0`.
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
    """Deterministically enforce the pass rubric thresholds regardless of LLM self-verdict."""
    meets_thresholds = (
        critique.overall_score >= MIN_OVERALL_PASS_SCORE
        and critique.human_authenticity >= MIN_HUMAN_AUTHENTICITY_PASS_SCORE
        and critique.claim_plausibility >= MIN_CLAIM_PLAUSIBILITY_PASS_SCORE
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
) -> AdversarialCritique:
    """Run blinded 5-axis adversarial evaluation on pypdf-extracted CV and cover letter text."""
    payload = {
        "target_role": snapshot.title,
        "target_company": snapshot.company,
        "target_description_excerpt": snapshot.description[:2000],
        "target_requirements_excerpt": snapshot.requirements[:1500],
        "candidate_voice_samples": list(voice_samples),
        "cv_pdf_text": cv_pdf_text,
        "cover_letter_pdf_text": cover_letter_pdf_text,
    }
    schema_hint = {
        "human_authenticity": 8.5,
        "voice_match": 8.5,
        "keyword_naturalness": 8.5,
        "claim_plausibility": 9.5,
        "specificity": 8.5,
        "overall_score": 8.7,
        "verdict": "pass",
        "summary": "Brief assessment.",
        "flagged_spans": [
            {
                "document": "cv",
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
