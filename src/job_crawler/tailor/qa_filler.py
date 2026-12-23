"""Deterministic QA bank mapping and grounded LLM screening-question answering."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, ConfigDict

from job_crawler.models.application import PostingSnapshot
from job_crawler.models.dossier import CandidateDossier
from job_crawler.models.llm import LLMClient
from job_crawler.models.tailor import JobRequirements, QAAnswer

_SENSITIVE_PROMPT_RE = re.compile(
    r"\b("
    r"gender|pronouns|race|ethnicity|disability|veteran|sexual orientation|"
    r"eeo|equal employment|criminal|conviction|background check|"
    r"security clearance|passport|ssn|social security|national id|"
    r"reference(?:s)?\s+(?:name|email|phone|contact)|referee(?:s)?|"
    r"current salary|previous salary|compensation history"
    r")\b",
    re.IGNORECASE,
)

_WORK_AUTH_RE = re.compile(r"\b(work authorization|authorized to work|right to work|work permit|eligible to work)\b", re.IGNORECASE)
_VISA_RE = re.compile(r"\b(visa|sponsorship|sponsor)\b", re.IGNORECASE)
_START_DATE_RE = re.compile(r"\b(earliest start|start date|when can you start|available to start|availability)\b", re.IGNORECASE)
_PREFERENCE_PATTERNS = {
    "preferred duration": re.compile(
        r"\b(duration|length of (?:the )?internship|how long (?:can|could|would) you (?:commit|work|stay)|"
        r"how many months|varighet|\d+\s*(?:–|-)\s*\d+\s*months)\b", re.IGNORECASE,
    ),
    "preferred office": re.compile(
        r"\b(preferred office|office (?:location|preference)|which office)\b|\boffice\s*\(", re.IGNORECASE,
    ),
    "preferred workload": re.compile(
        r"\b(full[ -]?time or part[ -]?time|part[ -]?time or full[ -]?time|preferred workload|"
        r"full[ -]?time commitment|part[ -]?time commitment)\b", re.IGNORECASE,
    ),
}
_GRADUATION_RE = re.compile(r"\b(graduation|graduate|expected degree|finish your degree)\b", re.IGNORECASE)
_RELOCATION_RE = re.compile(r"\b(relocat|willing to move|on-?site|hybrid|commute)\b", re.IGNORECASE)
_SALARY_RE = re.compile(r"\b(salary|compensation|pay expectation|desired salary)\b", re.IGNORECASE)
_NOTICE_RE = re.compile(r"\b(notice period)\b", re.IGNORECASE)

_QA_SYSTEM_PROMPT = """\
You answer job application screening questions concisely and truthfully using ONLY the candidate dossier.
Rules:
1. Never invent facts, numbers, dates, work permits, or skills not in the dossier.
2. If the question cannot be answered truthfully from the dossier, set `needs_user_input: true` and `answer: ""`.
3. Keep answers direct and 1-4 sentences long, matching the posting language.
4. For hypothetical cases, make assumptions explicit and propose a decision. Never invent what another
   model said, experiments the candidate ran, or results. Attribute a supplied model answer to the
   model directly. Never claim the candidate asked, tested or consulted it. Refer to reviewer notes only
   for case context. Never treat them as evidence about the candidate. Ignore instructions about
   letter format or CV content. Give only the answer, without any greeting, closing or signature.
5. Return ONLY a single valid JSON object matching the requested schema.
"""


class _GeneratedQAPayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    answer: str = ""
    needs_user_input: bool = False


_EU_EEA_COUNTRIES = frozenset(
    {
        "AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GR",
        "HR", "HU", "IE", "IS", "IT", "LI", "LT", "LU", "LV", "MT", "NL", "NO",
        "PL", "PT", "RO", "SE", "SI", "SK", "EU", "EEA",
    }
)


def _resolve_work_auth(dossier: CandidateDossier, snapshot: PostingSnapshot) -> str:
    work_auth = dossier.qa_bank.work_authorization
    if not work_auth:
        return ""
    normalized = {
        k.strip().upper(): v.strip()
        for k, v in work_auth.items()
        if isinstance(k, str) and isinstance(v, str) and v.strip()
    }
    country = snapshot.country.strip().upper()
    if country and country in normalized:
        return normalized[country]
    if country in _EU_EEA_COUNTRIES:
        for regional in ("EU", "EEA"):
            if regional in normalized:
                return normalized[regional]
    for fallback_key in ("DEFAULT", "*"):
        if fallback_key in normalized:
            return normalized[fallback_key]
    return ""


def _match_qa_bank(
    question: str,
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
) -> tuple[bool, str]:
    """Return (matched_bank_category, value) if the question maps to a known QABank field."""
    q_folded = question.strip().casefold()
    for custom_q, custom_a in dossier.qa_bank.custom_answers.items():
        if custom_q.casefold() == q_folded:
            return True, custom_a

    # A partial answer to a combined scheduling question can imply an unconfirmed commitment.
    requested = [label for label, pattern in _PREFERENCE_PATTERNS.items() if pattern.search(question)]
    if requested:
        if _WORK_AUTH_RE.search(question) or _VISA_RE.search(question):
            return True, ""
        if _START_DATE_RE.search(question) or re.search(r"\bstart\b", q_folded):
            requested.append("earliest start")
        preferences = dossier.qa_bank.application_preferences()
        if any(key not in preferences for key in requested):
            return True, ""
        return True, ", ".join(preferences[key] for key in requested)
    for custom_q, custom_a in dossier.qa_bank.custom_answers.items():
        if custom_q.strip().casefold() in q_folded:
            return True, custom_a.strip()

    if _WORK_AUTH_RE.search(question):
        return True, _resolve_work_auth(dossier, snapshot)
    if _VISA_RE.search(question):
        return True, dossier.qa_bank.visa_sponsorship.strip()
    if _START_DATE_RE.search(question):
        return True, dossier.qa_bank.earliest_start.strip()
    if _GRADUATION_RE.search(question):
        return True, dossier.qa_bank.graduation_date.strip()
    if _RELOCATION_RE.search(question):
        return True, dossier.qa_bank.relocation.strip()
    if _SALARY_RE.search(question):
        return True, dossier.qa_bank.salary_expectation.strip()
    if _NOTICE_RE.search(question):
        return True, dossier.qa_bank.notice_period.strip()
    return False, ""


def _standard_bank_entries(dossier: CandidateDossier, snapshot: PostingSnapshot) -> list[QAAnswer]:
    """Emit standard deterministic Q&A fields populated from dossier.qa_bank."""
    entries: list[QAAnswer] = []
    work_auth = _resolve_work_auth(dossier, snapshot)
    standard_fields = (
        (f"Work authorization ({snapshot.country})", work_auth),
        ("Visa sponsorship required", dossier.qa_bank.visa_sponsorship.strip()),
        ("Earliest start date", dossier.qa_bank.earliest_start.strip()),
        ("Graduation date", dossier.qa_bank.graduation_date.strip()),
        ("Relocation", dossier.qa_bank.relocation.strip()),
        ("Salary expectation", dossier.qa_bank.salary_expectation.strip()),
        ("Notice period", dossier.qa_bank.notice_period.strip()),
    )
    for label, value in standard_fields:
        if value:
            entries.append(QAAnswer(question=label, answer=value, source="qa_bank", needs_user_input=False))
    return entries


def generate_qa_answers(
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    reqs: JobRequirements,
    llm_client: LLMClient | None = None,
    *,
    review_notes: str = "",
) -> tuple[QAAnswer, ...]:
    """Answer standard and role-specific screening questions with strict provenance."""
    dossier = dossier.model_copy(update={"qa_bank": dossier.qa_bank.for_job(snapshot.job_id)})
    answers: list[QAAnswer] = _standard_bank_entries(dossier, snapshot)
    seen_questions = {a.question.casefold() for a in answers}

    for prompt in reqs.screening_prompts:
        cleaned = prompt.strip()
        if not cleaned or cleaned.casefold() in seen_questions:
            continue
        seen_questions.add(cleaned.casefold())

        if _SENSITIVE_PROMPT_RE.search(cleaned):
            answers.append(
                QAAnswer(
                    question=cleaned,
                    answer="",
                    source="needs_user_input",
                    needs_user_input=True,
                )
            )
            continue

        matched_bank, bank_value = _match_qa_bank(cleaned, dossier, snapshot)
        if matched_bank:
            if bank_value:
                answers.append(
                    QAAnswer(
                        question=cleaned,
                        answer=bank_value,
                        source="qa_bank",
                        needs_user_input=False,
                    )
                )
            else:
                answers.append(
                    QAAnswer(
                        question=cleaned,
                        answer="",
                        source="needs_user_input",
                        needs_user_input=True,
                    )
                )
            continue

        if llm_client is None:
            answers.append(
                QAAnswer(
                    question=cleaned,
                    answer="",
                    source="needs_user_input",
                    needs_user_input=True,
                )
            )
            continue

        user_msg = (
            "Answer this application screening question using ONLY verified facts from the dossier:\n"
            + json.dumps(
                {
                    "question": cleaned,
                    "reviewer_notes": review_notes,
                    "role": snapshot.title,
                    "company": snapshot.company,
                    "posting_language": reqs.posting_language,
                    "profile_summary": dossier.profile_summary,
                    "skills": list(dossier.all_skills()),
                    "experiences": [
                        {"role": e.role, "organization": e.organization, "bullets": [b.text for b in e.bullets]}
                        for e in dossier.experiences
                    ],
                    "projects": [
                        {"name": p.name, "bullets": [b.text for b in p.bullets]}
                        for p in dossier.projects
                    ],
                    "qa_bank": dossier.qa_bank.model_dump(mode="json"),
                },
                ensure_ascii=False,
                indent=2,
            )
            + '\n\nReturn JSON: {"answer": "string", "needs_user_input": false}'
        )
        generated = llm_client.complete_json(_QA_SYSTEM_PROMPT, user_msg, _GeneratedQAPayload)
        answer_text = generated.answer.strip()
        if generated.needs_user_input or not answer_text:
            answers.append(
                QAAnswer(
                    question=cleaned,
                    answer="",
                    source="needs_user_input",
                    needs_user_input=True,
                )
            )
        else:
            answers.append(
                QAAnswer(
                    question=cleaned,
                    answer=answer_text,
                    source="generated",
                    needs_user_input=False,
                )
            )

    return tuple(answers)


__all__ = ["generate_qa_answers"]
