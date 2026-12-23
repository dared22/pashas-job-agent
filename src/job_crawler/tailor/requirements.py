"""Structured job requirements extraction grounded strictly in a PostingSnapshot."""

from __future__ import annotations

import json

from job_crawler.models.application import PostingSnapshot
from job_crawler.models.llm import LLMClient
from job_crawler.models.tailor import JobRequirements

_SYSTEM_PROMPT = """\
You are a precise technical job-posting analyst.
Extract structured requirements strictly from the provided job posting snapshot.
Rules:
1. Ground every skill, theme, company specific, and screening prompt in the posting text.
2. Never invent requirements, technologies, or company facts that are not supported by the posting.
3. Separate mandatory/core qualifications into `must_have_skills` and preferred/bonus ones into `nice_to_have_skills`.
4. Skills feed a literal CV keyword matcher. Use individual canonical terms such as "Python", "LLMs",
   "machine learning" or "Google Cloud Platform", one per entry. Never put sentences, compound lists,
   traits, education, achievements, eligibility or experience requirements into the skills lists.
   Put responsibilities, business problems and non-skill qualifications in role_themes. Leave lists
   empty when no skills are named. Keep employer terminology. A team's current stack is not automatically
   a hiring requirement. Skills listed as ways to stand out belong in nice_to_have_skills.
5. Set `posting_language` to the ISO 639-1 language code of the posting (e.g. "en", "nb", "no", "de", "sv", "da").
6. Include any explicit application questions or prompts mentioned in the posting in `screening_prompts`.
   When a posting asks for preferences, preserve every requested choice, including office, start,
   duration and workload when specified. Keep the full wording of any case question or postscript.
7. Return ONLY a single valid JSON object matching the requested schema.
"""


def _build_user_prompt(snapshot: PostingSnapshot) -> str:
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
    schema_hint = {
        "role_title": "string",
        "company": "string",
        "must_have_skills": ["string"],
        "nice_to_have_skills": ["string"],
        "role_themes": ["string"],
        "company_specifics": ["string"],
        "posting_language": "en",
        "screening_prompts": ["string"],
    }
    return (
        "Extract structured job requirements from this posting snapshot:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Return a JSON object matching this schema:\n"
        f"{json.dumps(schema_hint, ensure_ascii=False, indent=2)}"
    )


def extract_job_requirements(snapshot: PostingSnapshot, llm_client: LLMClient) -> JobRequirements:
    """Extract structured JobRequirements strictly grounded in ``snapshot``."""
    extracted = llm_client.complete_json(
        _SYSTEM_PROMPT,
        _build_user_prompt(snapshot),
        JobRequirements,
    )

    must_seen: set[str] = set()
    clean_must: list[str] = []
    for skill in extracted.must_have_skills:
        key = skill.casefold()
        if key not in must_seen:
            must_seen.add(key)
            clean_must.append(skill)

    clean_nice: list[str] = []
    for skill in extracted.nice_to_have_skills:
        key = skill.casefold()
        if key not in must_seen:
            must_seen.add(key)
            clean_nice.append(skill)

    return extracted.model_copy(
        update={
            "role_title": extracted.role_title or snapshot.title,
            "company": extracted.company or snapshot.company,
            "must_have_skills": tuple(clean_must),
            "nice_to_have_skills": tuple(clean_nice),
        }
    )


__all__ = ["extract_job_requirements"]
