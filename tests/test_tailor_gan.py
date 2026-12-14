"""End-to-end tests for the fact-locked Tailor GAN loop, critic, matcher, QA filler, and packet builder."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel
import pytest

from job_crawler.config.secrets import SecretsConfig
from job_crawler.documents.ats_check import extract_pdf_text
from job_crawler.documents.models import RenderSkillGroup
from job_crawler.models.application import PostingSnapshot
from job_crawler.models.dossier import (
    CandidateDossier,
    EducationEntry,
    ExperienceEntry,
    IdentityInfo,
    ProjectEntry,
    QABank,
    SkillGroup,
    StyleConfig,
    VerifiedBullet,
)
from job_crawler.models.tailor import (
    AdversarialCritique,
    CriticFlaggedSpan,
    JobRequirements,
    TailoredBulletEdit,
    TailoredCVPlan,
    TailoredCoverLetter,
)
from job_crawler.tailor.critic import build_critic_client, critique_application
from job_crawler.tailor.matcher import match_dossier_to_requirements
from job_crawler.tailor.pipeline import TailorVerificationError, tailor_application_packet
from job_crawler.tailor.qa_filler import generate_qa_answers
from job_crawler.tracker.store import ApplicationStore

T = TypeVar("T", bound=BaseModel)


class _ScriptedLLMClient:
    """Deterministic fake LLMClient that records prompts and serves queued Pydantic responses."""

    def __init__(self, responses: dict[type[BaseModel], list[BaseModel]], *, model: str = "fake-gen") -> None:
        self._responses: dict[type[BaseModel], list[BaseModel]] = {
            k: list(v) for k, v in responses.items()
        }
        self._model = model
        self.calls: list[tuple[type[BaseModel], str, str]] = []

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str | None:
        return "https://fake.local/v1"

    def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
        self.calls.append((response_model, system, user))
        queue = self._responses.get(response_model)
        if not queue:
            # Support internal helper models like _GeneratedQAPayload by name fallback
            for key, items in self._responses.items():
                if key.__name__ == response_model.__name__ and items:
                    queue = items
                    break
        if not queue:
            # Generic fallback for QA payload
            if response_model.__name__ == "_GeneratedQAPayload":
                return response_model.model_validate(
                    {
                        "answer": "I optimized a PyTorch inference pipeline at Nordic AI Lab, cutting p95 latency by 38%.",
                        "needs_user_input": False,
                    }
                )
            raise AssertionError(f"No scripted response queued for {response_model.__name__}")
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        return response_model.model_validate(item.model_dump())


def _sample_dossier() -> CandidateDossier:
    return CandidateDossier(
        identity=IdentityInfo(
            name="Ada Lovelace",
            location="Oslo, Norway",
            phone="+47 900 00 000",
            email="ada@example.org",
            linkedin="linkedin.com/in/ada",
            github="github.com/ada",
        ),
        profile_summary="ML engineer focused on PyTorch inference optimization and production Python services.",
        experiences=(
            ExperienceEntry(
                id="nordic_ai",
                role="Machine Learning Intern",
                organization="Nordic AI Lab",
                location="Oslo",
                start_date="2024-06",
                end_date="2024-08",
                bullets=(
                    VerifiedBullet(
                        id="nai_b1",
                        text="Built a PyTorch inference pipeline that cut p95 latency by 38% across 120 daily batch jobs.",
                        metrics=("38%", "120"),
                        skills=("Python", "PyTorch", "Docker"),
                        tracks=("ml_engineer",),
                        priority=1,
                    ),
                    VerifiedBullet(
                        id="nai_b2",
                        text="Implemented database feature caching and automated pytest checks in CI pipelines.",
                        metrics=(),
                        skills=("PostgreSQL", "pytest", "CI/CD"),
                        tracks=("backend",),
                        priority=2,
                    ),
                ),
            ),
        ),
        education=(
            EducationEntry(
                id="ntnu_msc",
                degree="MSc Computer Science",
                institution="NTNU",
                location="Trondheim",
                start_date="2021",
                end_date="2026",
                gpa="4.9/5.0",
                thesis="Sparse Attention for Long-Context Forecasting",
            ),
        ),
        projects=(
            ProjectEntry(
                id="fast_eval",
                name="FastEval",
                tagline="Lightweight LLM evaluation harness",
                start_date="2025",
                end_date="2025",
                bullets=(
                    VerifiedBullet(
                        id="fe_b1",
                        text="Authored an async Python benchmark runner evaluating 500 prompts in under 45s.",
                        metrics=("500", "45s"),
                        skills=("Python", "asyncio"),
                        tracks=("ml_engineer",),
                        priority=1,
                    ),
                ),
            ),
        ),
        skills=(
            SkillGroup(category="Languages", items=("Python", "SQL")),
            SkillGroup(category="ML & Systems", items=("PyTorch", "Docker")),
        ),
        skill_aliases={
            "PostgreSQL": ("Postgres",),
            "CI/CD": ("GitHub Actions",),
        },
        additional=("Norwegian (native), English (fluent)",),
        qa_bank=QABank(
            work_authorization={"NO": "EU/EEA citizen, full work authorization in Norway"},
            visa_sponsorship="No",
            earliest_start="August 2026",
            graduation_date="June 2026",
        ),
        style=StyleConfig(
            max_pages=1,
            voice_samples=("I built a small benchmark runner to catch latency regressions before shipping.",),
        ),
    )


def _sample_snapshot() -> PostingSnapshot:
    return PostingSnapshot(
        job_id="a1b2c3d4e5f60718",
        url="https://boards.greenhouse.io/fjordanalytics/jobs/42",
        ats_platform="greenhouse",
        title="ML Platform Engineer",
        company="Fjord Analytics",
        location="Oslo, Norway",
        country="NO",
        description=(
            "Fjord Analytics builds real-time maritime forecasting models in Oslo. "
            "You will work with Python, PyTorch, PostgreSQL, Docker, and GitHub Actions "
            "to keep inference pipelines reliable and fast."
        ),
        requirements="Must have Python, PyTorch, PostgreSQL, Docker. Nice to have: GitHub Actions, Rust.",
        skills=("Python", "PyTorch", "PostgreSQL", "Docker", "GitHub Actions", "Rust"),
        saved_at="2026-04-01T12:00:00+00:00",
    )


def _sample_reqs() -> JobRequirements:
    return JobRequirements(
        role_title="ML Platform Engineer",
        company="Fjord Analytics",
        must_have_skills=("Python", "PyTorch", "PostgreSQL", "Docker"),
        nice_to_have_skills=("GitHub Actions", "Rust"),
        role_themes=("low-latency inference", "reproducible evaluation"),
        company_specifics=("maritime forecasting models in Oslo",),
        posting_language="en",
        screening_prompts=(
            "Are you authorized to work in Norway?",
            "Describe a production ML latency optimization you shipped.",
            "Please share your gender identity (optional EEO).",
        ),
    )


def _clean_letter_round1() -> TailoredCoverLetter:
    return TailoredCoverLetter(
        salutation="Dear Fjord Analytics Team,",
        paragraphs=(
            "Your ML Platform Engineer role in Oslo caught my attention because of its focus on real-time maritime forecasting models. At Nordic AI Lab, I built a PyTorch inference pipeline that cut p95 latency by 38% across 120 daily batch jobs.",
            "In my FastEval project, I wrote an async Python harness evaluating 500 prompts in under 45s, and at Nordic AI Lab I paired PostgreSQL feature caching with automated pytest runs in GitHub Actions.",
            "I am finishing my MSc in Computer Science at NTNU with a thesis on sparse attention forecasting and would welcome a conversation about how I can contribute to Fjord Analytics.",
        ),
        sign_off="Best regards,",
    )


def _clean_letter_round2() -> TailoredCoverLetter:
    return TailoredCoverLetter(
        salutation="Dear Fjord Analytics Team,",
        paragraphs=(
            "Fjord Analytics runs real-time maritime forecasting in Oslo, which aligns directly with my recent systems work. At Nordic AI Lab, I built a PyTorch inference pipeline that cut p95 latency by 38% across 120 daily batch jobs.",
            "Alongside production inference, I wrote FastEval, an async Python benchmark runner that evaluates 500 prompts in under 45s, and set up PostgreSQL feature caching with automated pytest checks in GitHub Actions.",
            "I complete my MSc in Computer Science at NTNU in June 2026 and would gladly discuss how my Python, PyTorch, and Docker experience fits your platform team.",
        ),
        sign_off="Best regards,",
    )


def test_matcher_assigns_confidence_bands_and_separates_reframeable_vs_gaps() -> None:
    dossier = _sample_dossier()
    reqs = _sample_reqs()

    report = match_dossier_to_requirements(dossier, reqs)
    by_req = {m.requirement: m for m in report.matches}

    assert by_req["PyTorch"].band == "direct"
    assert by_req["PyTorch"].confidence >= 90
    assert "nai_b1" in by_req["PyTorch"].matched_bullet_ids

    # PostgreSQL is in bullet skills & aliases -> direct
    assert by_req["PostgreSQL"].band == "direct"
    # GitHub Actions is an alias of CI/CD -> direct
    assert by_req["GitHub Actions"].band == "direct"
    # Rust is completely absent -> gap
    assert by_req["Rust"].band == "gap"
    assert "Rust" in report.true_gaps
    assert "PostgreSQL" in report.reframeable_terms
    assert 0.0 <= report.overall_fit <= 100.0


def test_qa_filler_maps_bank_sensitive_and_generated_answers() -> None:
    dossier = _sample_dossier()
    snapshot = _sample_snapshot()
    reqs = _sample_reqs()
    llm = _ScriptedLLMClient({})

    answers = generate_qa_answers(dossier, snapshot, reqs, llm_client=llm)
    by_q = {a.question: a for a in answers}

    auth_ans = by_q["Are you authorized to work in Norway?"]
    assert auth_ans.source == "qa_bank"
    assert auth_ans.needs_user_input is False
    assert "EU/EEA" in auth_ans.answer

    eeo_ans = by_q["Please share your gender identity (optional EEO)."]
    assert eeo_ans.source == "needs_user_input"
    assert eeo_ans.needs_user_input is True
    assert eeo_ans.answer == ""

    gen_ans = by_q["Describe a production ML latency optimization you shipped."]
    assert gen_ans.source == "generated"
    assert gen_ans.needs_user_input is False
    assert "38%" in gen_ans.answer


def test_critic_enforces_deterministic_pass_thresholds_and_client_builder() -> None:
    snapshot = _sample_snapshot()
    # Critic LLM claims "pass" despite claim_plausibility=8.5 (< 9.0)
    lenient_critic = _ScriptedLLMClient(
        {
            AdversarialCritique: [
                AdversarialCritique(
                    human_authenticity=8.6,
                    voice_match=8.5,
                    keyword_naturalness=8.4,
                    claim_plausibility=8.5,
                    specificity=8.8,
                    overall_score=8.5,
                    verdict="pass",
                    summary="Looks good overall.",
                    flagged_spans=(),
                )
            ]
        },
        model="fake-critic",
    )

    critique = critique_application("CV text", "Letter text", snapshot, ("sample",), lenient_critic)
    assert critique.verdict == "revise"

    secrets = SecretsConfig(
        openai_api_key="sk-gen-key",
        critic_model="anthropic/claude-3.7-sonnet",
        critic_api_key="sk-or-critic-key",
    )
    client = build_critic_client(secrets)
    try:
        assert client.model == "anthropic/claude-3.7-sonnet"
        assert client.base_url == "https://openrouter.ai/api/v1"
    finally:
        client.close()


def test_tailor_gan_converges_round2_builds_atomic_packet_and_updates_tracker(tmp_path: Path) -> None:
    dossier = _sample_dossier()
    snapshot = _sample_snapshot()
    fixed_now = datetime(2026, 4, 5, 10, 0, tzinfo=timezone.utc)

    # Round 1 omits PostgreSQL & GitHub Actions from Skills; Round 2 includes them and fixes Critic span
    plan_r1 = TailoredCVPlan(
        profile_summary="ML engineer focused on PyTorch inference optimization and production Python services.",
        experience_ids=("nordic_ai",),
        project_ids=("fast_eval",),
        publication_ids=(),
        bullet_edits=(),
        skill_groups=(
            RenderSkillGroup(category="Languages", items=("Python", "SQL")),
            RenderSkillGroup(category="ML & Systems", items=("PyTorch", "Docker")),
        ),
    )
    plan_r2 = TailoredCVPlan(
        profile_summary="ML engineer focused on Python, PyTorch inference pipelines, PostgreSQL, and Docker.",
        experience_ids=("nordic_ai",),
        project_ids=("fast_eval",),
        publication_ids=(),
        bullet_edits=(
            TailoredBulletEdit(
                bullet_id="nai_b2",
                text="Implemented PostgreSQL feature caching and automated pytest checks in GitHub Actions CI pipelines.",
            ),
        ),
        skill_groups=(
            RenderSkillGroup(category="Languages", items=("Python", "SQL")),
            RenderSkillGroup(category="ML & Systems", items=("PyTorch", "PostgreSQL", "Docker", "GitHub Actions")),
        ),
    )

    gen_client = _ScriptedLLMClient(
        {
            JobRequirements: [_sample_reqs()],
            TailoredCVPlan: [plan_r1, plan_r2],
            TailoredCoverLetter: [_clean_letter_round1(), _clean_letter_round2()],
        }
    )
    critic_client = _ScriptedLLMClient(
        {
            AdversarialCritique: [
                AdversarialCritique(
                    human_authenticity=7.4,
                    voice_match=7.8,
                    keyword_naturalness=7.5,
                    claim_plausibility=9.2,
                    specificity=7.9,
                    overall_score=7.8,
                    verdict="revise",
                    summary="Opening sounds slightly template-like; surface PostgreSQL and GitHub Actions in CV.",
                    flagged_spans=(
                        CriticFlaggedSpan(
                            document="cover_letter",
                            quoted_text="caught my attention because of its focus",
                            tell_category="generic_opener",
                            fix_instruction="Open directly with Fjord Analytics maritime forecasting work.",
                        ),
                    ),
                ),
                AdversarialCritique(
                    human_authenticity=8.8,
                    voice_match=8.7,
                    keyword_naturalness=9.0,
                    claim_plausibility=9.5,
                    specificity=8.9,
                    overall_score=8.9,
                    verdict="pass",
                    summary="Direct, grounded, human voice throughout.",
                    flagged_spans=(),
                ),
            ]
        },
        model="fake-critic",
    )

    store = ApplicationStore(tmp_path / "applications.json")
    output_root = tmp_path / "packets"

    result = tailor_application_packet(
        dossier,
        snapshot,
        gen_client,
        output_root=output_root,
        critic_client=critic_client,
        tracker_store=store,
        max_rounds=3,
        enable_critic=True,
        now=fixed_now,
    )

    assert result.best_round == 2
    assert len(result.rounds) == 2
    assert result.rounds[0].critique is not None and result.rounds[0].critique.verdict == "revise"
    assert result.rounds[1].critique is not None and result.rounds[1].critique.verdict == "pass"
    assert result.critique is not None and result.critique.overall_score == 8.9
    assert result.ats_after.weighted_score > result.ats_before.weighted_score

    # Verify Round 2 cover letter generator prompt received Critic's flagged span
    letter_calls = [u for m, _, u in gen_client.calls if m is TailoredCoverLetter]
    assert len(letter_calls) == 2
    assert "caught my attention because of its focus" in letter_calls[1]

    # Verify Round 2 CV generator prompt received missed reframeable keywords
    cv_calls = [u for m, _, u in gen_client.calls if m is TailoredCVPlan]
    assert len(cv_calls) == 2
    assert "PostgreSQL" in cv_calls[1]

    # Verify all packet artifacts exist and PDFs are valid 1-page ATS-parseable PDFs
    for path in (
        result.cv_pdf_path,
        result.cover_letter_pdf_path,
        result.qa_answers_path,
        result.ats_report_path,
        result.critic_report_path,
        result.cv_diff_path,
        result.manifest_path,
    ):
        assert path.is_file(), f"missing packet file: {path}"

    assert result.cv_pdf_path.name == "Ada_Lovelace_Fjord_Analytics_CV.pdf"
    assert result.cover_letter_pdf_path.name == "Ada_Lovelace_Fjord_Analytics_CoverLetter.pdf"

    cv_text, cv_pages = extract_pdf_text(result.cv_pdf_path)
    letter_text, letter_pages = extract_pdf_text(result.cover_letter_pdf_path)
    assert cv_pages == 1
    assert letter_pages == 1
    assert "Ada Lovelace" in cv_text
    assert "PostgreSQL" in cv_text
    assert "Fjord Analytics" in letter_text

    diff_text = result.cv_diff_path.read_text(encoding="utf-8")
    assert "--- master_dossier" in diff_text
    assert "+++ tailored_cv" in diff_text
    assert "PostgreSQL feature caching" in diff_text

    manifest: dict[str, Any] = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["best_round"] == 2
    assert manifest["scores"]["critic_overall"] == 8.9

    # Verify ApplicationStore updated to packet_ready with scores
    tracked = store.get(snapshot.job_id)
    assert tracked is not None
    assert tracked.status == "packet_ready"
    assert tracked.packet_dir == str(result.packet_dir)
    assert tracked.cv_pdf_path == str(result.cv_pdf_path)
    assert tracked.ats_score_before == result.ats_before.weighted_score
    assert tracked.ats_score_after == result.ats_after.weighted_score
    assert tracked.critic_score == 8.9


def test_tailor_gan_retains_best_verified_round_when_max_rounds_reached(tmp_path: Path) -> None:
    dossier = _sample_dossier()
    snapshot = _sample_snapshot()

    valid_plan = TailoredCVPlan(
        profile_summary="ML engineer focused on Python, PyTorch, PostgreSQL, and Docker.",
        experience_ids=("nordic_ai",),
        project_ids=("fast_eval",),
        publication_ids=(),
        bullet_edits=(),
        skill_groups=(
            RenderSkillGroup(category="Languages", items=("Python", "SQL")),
            RenderSkillGroup(category="ML & Systems", items=("PyTorch", "PostgreSQL", "Docker", "GitHub Actions")),
        ),
    )
    # Round 2 hallucinates a metric (99%) so verifier MUST reject it
    hallucinated_plan = valid_plan.model_copy(
        update={
            "bullet_edits": (
                TailoredBulletEdit(
                    bullet_id="nai_b1",
                    text="Built a PyTorch inference pipeline that cut p95 latency by 99% across 120 daily batch jobs.",
                ),
            )
        }
    )

    gen_client = _ScriptedLLMClient(
        {
            JobRequirements: [_sample_reqs()],
            TailoredCVPlan: [valid_plan, hallucinated_plan, valid_plan],
            TailoredCoverLetter: [_clean_letter_round1(), _clean_letter_round1(), _clean_letter_round2()],
        }
    )
    # Round 1 gets 7.9 (revise), Round 2 is NOT sent to critic because verifier failed, Round 3 gets 7.2 (revise)
    critic_client = _ScriptedLLMClient(
        {
            AdversarialCritique: [
                AdversarialCritique(
                    human_authenticity=7.9,
                    voice_match=8.0,
                    keyword_naturalness=8.2,
                    claim_plausibility=9.2,
                    specificity=8.0,
                    overall_score=7.9,
                    verdict="revise",
                    summary="Close, minor polish needed.",
                    flagged_spans=(),
                ),
                AdversarialCritique(
                    human_authenticity=7.1,
                    voice_match=7.2,
                    keyword_naturalness=7.5,
                    claim_plausibility=9.0,
                    specificity=7.2,
                    overall_score=7.2,
                    verdict="revise",
                    summary="Slightly more generic than round 1.",
                    flagged_spans=(),
                ),
            ]
        },
        model="fake-critic",
    )

    result = tailor_application_packet(
        dossier,
        snapshot,
        gen_client,
        output_root=tmp_path / "packets",
        critic_client=critic_client,
        max_rounds=3,
        enable_critic=True,
    )

    assert len(result.rounds) == 3
    assert result.rounds[0].verification.passed is True
    assert result.rounds[1].verification.passed is False
    assert result.rounds[1].critique is None
    assert result.rounds[2].verification.passed is True
    # Best verified round is Round 1 (score 7.9 > 7.2)
    assert result.best_round == 1
    assert result.critique is not None and result.critique.overall_score == 7.9
    cv_text, _ = extract_pdf_text(result.cv_pdf_path)
    assert "99%" not in cv_text
    assert "38%" in cv_text


def test_tailor_gan_no_critic_mode_skips_critic_and_finishes_in_one_round(tmp_path: Path) -> None:
    dossier = _sample_dossier()
    snapshot = _sample_snapshot()

    valid_plan = TailoredCVPlan(
        profile_summary="ML engineer focused on Python, PyTorch, PostgreSQL, and Docker.",
        experience_ids=("nordic_ai",),
        project_ids=("fast_eval",),
        publication_ids=(),
        bullet_edits=(),
        skill_groups=(
            RenderSkillGroup(category="Languages", items=("Python", "SQL")),
            RenderSkillGroup(category="ML & Systems", items=("PyTorch", "PostgreSQL", "Docker", "GitHub Actions")),
        ),
    )

    gen_client = _ScriptedLLMClient(
        {
            JobRequirements: [_sample_reqs()],
            TailoredCVPlan: [valid_plan],
            TailoredCoverLetter: [_clean_letter_round2()],
        }
    )
    unused_critic = _ScriptedLLMClient({}, model="unused-critic")
    store = ApplicationStore(tmp_path / "applications.json")

    result = tailor_application_packet(
        dossier,
        snapshot,
        gen_client,
        output_root=tmp_path / "packets",
        critic_client=unused_critic,
        tracker_store=store,
        max_rounds=3,
        enable_critic=False,
    )

    assert len(result.rounds) == 1
    assert result.best_round == 1
    assert result.critique is None
    assert unused_critic.calls == []
    tracked = store.get(snapshot.job_id)
    assert tracked is not None
    assert tracked.status == "packet_ready"
    assert tracked.critic_score is None


def test_tailor_gan_raises_without_writing_packet_or_updating_tracker_when_all_rounds_fail_verification(
    tmp_path: Path,
) -> None:
    dossier = _sample_dossier()
    snapshot = _sample_snapshot()

    hallucinated_plan = TailoredCVPlan(
        profile_summary="ML engineer with 10 years of experience.",
        experience_ids=("nordic_ai",),
        project_ids=("fast_eval",),
        publication_ids=(),
        bullet_edits=(
            TailoredBulletEdit(
                bullet_id="nai_b1",
                text="Built a PyTorch inference pipeline that cut p95 latency by 99% across 120 daily batch jobs.",
            ),
        ),
        skill_groups=(
            RenderSkillGroup(category="ML & Systems", items=("PyTorch", "Kubernetes")),
        ),
    )

    gen_client = _ScriptedLLMClient(
        {
            JobRequirements: [_sample_reqs()],
            TailoredCVPlan: [hallucinated_plan, hallucinated_plan],
            TailoredCoverLetter: [_clean_letter_round1(), _clean_letter_round1()],
        }
    )
    store = ApplicationStore(tmp_path / "applications.json")
    output_root = tmp_path / "packets"

    with pytest.raises(TailorVerificationError, match="deterministic verification"):
        tailor_application_packet(
            dossier,
            snapshot,
            gen_client,
            output_root=output_root,
            tracker_store=store,
            max_rounds=2,
            enable_critic=False,
        )

    assert not (output_root / snapshot.job_id).exists()
    assert store.get(snapshot.job_id) is None


def test_qa_filler_does_not_leak_eu_or_no_work_auth_into_non_eu_country() -> None:
    dossier = _sample_dossier().model_copy(
        update={
            "qa_bank": QABank(
                work_authorization={
                    "NO": "Norwegian citizen",
                    "EU": "EU/EEA work authorization",
                },
                visa_sponsorship="No",
            )
        }
    )
    us_snapshot = _sample_snapshot().model_copy(
        update={"country": "US", "location": "New York, NY"}
    )
    reqs = _sample_reqs().model_copy(
        update={"screening_prompts": ("Are you authorized to work in the United States?",)}
    )

    answers = generate_qa_answers(dossier, us_snapshot, reqs, llm_client=None)
    by_q = {a.question: a for a in answers}

    assert "Work authorization (US)" not in by_q
    us_auth = by_q["Are you authorized to work in the United States?"]
    assert us_auth.source == "needs_user_input"
    assert us_auth.needs_user_input is True
    assert us_auth.answer == ""

    # Confirm EU/EEA country (e.g. SE) still resolves EU fallback cleanly
    se_snapshot = _sample_snapshot().model_copy(update={"country": "SE", "location": "Stockholm"})
    se_reqs = _sample_reqs().model_copy(
        update={"screening_prompts": ("Are you authorized to work in Sweden?",)}
    )
    se_answers = generate_qa_answers(dossier, se_snapshot, se_reqs, llm_client=None)
    se_by_q = {a.question: a for a in se_answers}
    assert se_by_q["Are you authorized to work in Sweden?"].source == "qa_bank"
    assert se_by_q["Are you authorized to work in Sweden?"].answer == "EU/EEA work authorization"

