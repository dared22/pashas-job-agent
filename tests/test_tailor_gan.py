"""End-to-end tests for the fact-locked Tailor GAN loop, critic, matcher, QA filler, and packet builder."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from job_crawler.config.settings import SecretsConfig
from job_crawler.documents.ats_check import extract_pdf_text
from job_crawler.documents.models import RenderSkillGroup
from job_crawler.models import (
    AdversarialCritique,
    CriticFlaggedSpan,
    DocumentReview,
    JobRequirements,
    PostingSnapshot,
    TailoredBulletEdit,
    TailoredCoverLetter,
    TailoredCVPlan,
)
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
from job_crawler.tailor.critic import (
    build_critic_client,
    critique_application,
    panel_verdict,
    review_panel,
)
from job_crawler.tailor.generators import generate_qa_answers
from job_crawler.tailor.matching import match_dossier_to_requirements
from job_crawler.tailor.pipeline import TailorVerificationError, tailor_application_packet
from job_crawler.tracker.store import ApplicationStore

T = TypeVar("T", bound=BaseModel)


class _ScriptedLLMClient:
    """Deterministic fake LLMClient that records prompts and serves queued Pydantic responses."""

    def __init__(
        self, responses: dict[type[BaseModel], list[BaseModel]], *, model: str = "fake-gen"
    ) -> None:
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
            voice_samples=(
                "I built a small benchmark runner to catch latency regressions before shipping.",
            ),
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


def test_qa_custom_answer_and_combined_authorization_question() -> None:
    bank = QABank(visa_sponsorship="Yes", custom_answers={"visa for this role": "No"})
    dossier = _sample_dossier().model_copy(update={"qa_bank": bank})
    reqs = _sample_reqs().model_copy(
        update={
            "screening_prompts": (
                "Do you need a visa for this role?",
                "Do you need a visa and what is your preferred duration?",
            )
        }
    )
    custom, combined = generate_qa_answers(dossier, _sample_snapshot(), reqs)[-2:]
    assert custom.answer == "No"
    assert combined.needs_user_input and not combined.answer


def test_job_preferences_override_defaults_and_stay_private() -> None:
    bank = QABank(
        earliest_start="July 2026",
        custom_answers={
            "Preferred office": "Paris",
            "Preferred workload": "full-time",
            "job:one:Preferred office": "Oslo",
            "job:one:Earliest start": "fall 2027",
            "job:one:Preferred duration": "Flexible from 6 to 12 months",
            "job:two:Preferred office": "Berlin",
        },
    )
    scoped = bank.for_job("one")
    assert "Berlin" not in scoped.model_dump_json()
    assert "Paris" not in scoped.model_dump_json()
    assert bank.for_job("other").earliest_start == "July 2026"
    assert "preferred duration" not in bank.for_job("two").application_preferences()
    question = "Indicate office (Oslo or Munich), start, duration (6–12 months) and full-time or part-time."
    reqs = _sample_reqs().model_copy(update={"screening_prompts": (question,)})
    dossier = _sample_dossier().model_copy(update={"qa_bank": bank})
    answer = generate_qa_answers(
        dossier, _sample_snapshot().model_copy(update={"job_id": "one"}), reqs
    )[-1]
    assert set(answer.answer.split(", ")) == {
        "Oslo",
        "fall 2027",
        "full-time",
        "Flexible from 6 to 12 months",
    }
    assert answer.source == "qa_bank" and not answer.needs_user_input


def test_combined_duration_question_requires_confirmation() -> None:
    reqs = _sample_reqs().model_copy(
        update={
            "screening_prompts": (
                "Give your start date, duration (6–12 months) and preferred office.",
            )
        }
    )
    llm = _ScriptedLLMClient({})
    answer = generate_qa_answers(_sample_dossier(), _sample_snapshot(), reqs, llm)[-1]
    assert answer.needs_user_input and not answer.answer
    assert not llm.calls
    bank = QABank(
        earliest_start="August 2026",
        custom_answers={
            "Preferred office": "Oslo",
            "Preferred duration": "6 months",
            "Preferred workload": "full-time",
        },
    )
    dossier = _sample_dossier().model_copy(update={"qa_bank": bank})
    answer = generate_qa_answers(dossier, _sample_snapshot(), reqs, llm)[-1]
    assert not answer.needs_user_input
    assert set(answer.answer.split(", ")) == {"Oslo", "6 months", "August 2026"}


@pytest.mark.parametrize("axis", ["voice_match", "keyword_naturalness", "specificity"])
def test_weak_individual_axis_prevents_a_pass(axis: str) -> None:
    scores = dict.fromkeys(
        (
            "human_authenticity",
            "voice_match",
            "keyword_naturalness",
            "claim_plausibility",
            "specificity",
            "overall_score",
        ),
        9.5,
    )
    scores[axis] = 5.0
    critic = _ScriptedLLMClient(
        {AdversarialCritique: [AdversarialCritique(**scores, verdict="pass")]}
    )
    assert critique_application("CV", "Letter", _sample_snapshot(), (), critic).verdict == "revise"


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


def test_tailor_gan_converges_round2_builds_atomic_packet_and_updates_tracker(
    tmp_path: Path,
) -> None:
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
            RenderSkillGroup(
                category="ML & Systems", items=("PyTorch", "PostgreSQL", "Docker", "GitHub Actions")
            ),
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
    assert plan_r1.profile_summary in letter_calls[0]
    assert plan_r2.profile_summary in letter_calls[1]
    assert dossier.identity.phone not in letter_calls[0]
    assert "caught my attention because of its focus" in letter_calls[1]

    # Verify Round 2 CV generator prompt received missed reframeable keywords
    cv_calls = [u for m, _, u in gen_client.calls if m is TailoredCVPlan]
    assert len(cv_calls) == 2
    assert "PostgreSQL" in cv_calls[1]
    assert plan_r1.model_dump_json() in cv_calls[1]
    assert _clean_letter_round1().model_dump_json() in letter_calls[1]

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


def test_letter_only_revision_preserves_cv_and_cannot_reroll_identical_reviews(
    tmp_path: Path,
) -> None:
    reqs = _sample_reqs().model_copy(
        update={
            "must_have_skills": ("Python",),
            "nice_to_have_skills": (),
            "screening_prompts": (),
        }
    )
    generator = _ScriptedLLMClient(
        {
            JobRequirements: [reqs],
            TailoredCVPlan: [_clean_plan_round1()],
            TailoredCoverLetter: [
                _clean_letter_round1(),
                _clean_letter_round1(),
                _clean_letter_round2(),
            ],
        }
    )
    passing = AdversarialCritique(
        human_authenticity=9,
        voice_match=9,
        keyword_naturalness=9,
        claim_plausibility=9,
        specificity=9,
        overall_score=9,
        verdict="pass",
    )
    issue = CriticFlaggedSpan(
        document="cover_letter",
        quoted_text="caught my attention",
        tell_category="generic",
        fix_instruction="Explain the reason for choosing this team.",
    )
    critic = _ScriptedLLMClient(
        {
            AdversarialCritique: [passing.model_copy(update={"flagged_spans": (issue,)}), passing],
        }
    )
    result = tailor_application_packet(
        _sample_dossier(),
        _sample_snapshot(),
        generator,
        output_root=tmp_path,
        critic_client=critic,
        review_notes="Review the forecast baseline.",
    )
    assert result.best_round == 3
    assert [r.critique.verdict for r in result.rounds] == ["revise", "revise", "pass"]
    assert len(critic.calls) == 2
    assert all("Review the forecast baseline." not in user for _, _, user in critic.calls)
    for model, _, user in generator.calls:
        if model in (TailoredCVPlan, TailoredCoverLetter):
            assert "Review the forecast baseline." in user
    assert sum(model is TailoredCVPlan for model, _, _ in generator.calls) == 1


def _panel_grade(**overrides: Any) -> DocumentReview:
    scores = dict.fromkeys(
        (
            "cv_score",
            "cover_letter_score",
            "overall_score",
            "human_authenticity",
            "voice_match",
            "keyword_naturalness",
            "claim_plausibility",
            "specificity",
        ),
        9.5,
    )
    return DocumentReview(**{**scores, "verdict": "pass", **overrides})


def test_panel_revises_weaker_letter_blindly_and_keeps_individual_scores(tmp_path: Path) -> None:
    reqs = _sample_reqs().model_copy(
        update={
            "must_have_skills": ("Python",),
            "nice_to_have_skills": (),
            "screening_prompts": (),
        }
    )
    generator = _ScriptedLLMClient(
        {
            JobRequirements: [reqs],
            TailoredCVPlan: [_clean_plan_round1()],
        }
    )
    editor = _ScriptedLLMClient(
        {
            TailoredCoverLetter: [_clean_letter_round1(), _clean_letter_round2()],
        },
        model="editor",
    )
    first = _ScriptedLLMClient({DocumentReview: [_panel_grade(), _panel_grade()]}, model="first")
    second = _ScriptedLLMClient(
        {
            DocumentReview: [
                _panel_grade(cover_letter_score=8.7, summary="Discuss a decision on the ship."),
                _panel_grade(cv_score=9.2),
            ]
        },
        model="second",
    )
    dossier = _sample_dossier()
    packet = tailor_application_packet(
        dossier,
        _sample_snapshot(),
        generator,
        output_root=tmp_path,
        reviewers=(first, second),
        letter_client=editor,
        target_score=9.0,
        max_rounds=3,
        case_response="A fixed share with a holdout.",
        review_notes="Private editorial advice.\n## CV\nKeep bullet B.\n## Cover letter\nRetain opening A.",
    )
    assert len(packet.rounds) == packet.best_round == 2
    assert len(first.calls) == len(second.calls) == 2
    assert first.calls == second.calls
    for _, _, payload in first.calls:
        assert "A fixed share with a holdout." in payload
        assert "Private editorial advice." not in payload
        assert "Discuss a decision on the ship." not in payload
        assert dossier.identity.email not in payload
    assert sum(model is TailoredCVPlan for model, _, _ in generator.calls) == 1
    assert len(editor.calls) == 2
    cv_prompt = next(user for model, _, user in generator.calls if model is TailoredCVPlan)
    assert "Keep bullet B." in cv_prompt and "Retain opening A." not in cv_prompt
    for _, _, user in editor.calls:
        assert "Keep bullet B." not in user
        assert "Retain opening A." in user and "Private editorial advice." in user
    assert "Discuss a decision on the ship." in editor.calls[-1][2]
    assert json.loads(packet.manifest_path.read_text())["writers"] == {
        "cv": generator.model,
        "cover_letter": "editor",
    }
    report = json.loads(packet.critic_report_path.read_text())
    assert report["rounds"][0]["reviews"]["second"]["cover_letter_score"] == 8.7
    assert report["reviews"]["first"]["cv_score"] == 9.5
    assert report["critique"]["overall_score"] == 9.2


@pytest.mark.parametrize("reviewer", ["writer", "editor"])
def test_panel_rejects_writer_reviewing_own_work(tmp_path: Path, reviewer: str) -> None:
    writer = _ScriptedLLMClient({}, model="writer")
    editor = _ScriptedLLMClient({}, model="editor")
    with pytest.raises(ValueError, match="independent"):
        tailor_application_packet(
            _sample_dossier(),
            _sample_snapshot(),
            writer,
            output_root=tmp_path,
            letter_client=editor,
            reviewers=(
                _ScriptedLLMClient({}, model=reviewer),
                _ScriptedLLMClient({}, model="other"),
            ),
        )
    assert not writer.calls and not editor.calls


def test_panel_never_averages_away_a_weak_or_missing_review() -> None:
    grades = {"a": _panel_grade(), "b": _panel_grade(cover_letter_score=6)}
    assert panel_verdict(grades).verdict == "revise"
    assert panel_verdict(grades).overall_score == 6
    with pytest.raises(ValueError):
        panel_verdict({"a": _panel_grade()})
    first = _ScriptedLLMClient({DocumentReview: [_panel_grade()]}, model="first")
    with pytest.raises(ValueError):
        review_panel("cv", "letter", _sample_snapshot(), _sample_dossier(), [first, first])
    assert not first.calls
    from job_crawler.llm.client import LLMError

    broken = _FailingCriticClient()
    broken.model = "unavailable"
    with pytest.raises(LLMError):
        review_panel("cv", "letter", _sample_snapshot(), _sample_dossier(), [first, broken])
    assert broken.calls == 1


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
            RenderSkillGroup(
                category="ML & Systems", items=("PyTorch", "PostgreSQL", "Docker", "GitHub Actions")
            ),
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
            TailoredCoverLetter: [
                _clean_letter_round1(),
                _clean_letter_round1(),
                _clean_letter_round2(),
            ],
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
            RenderSkillGroup(
                category="ML & Systems", items=("PyTorch", "PostgreSQL", "Docker", "GitHub Actions")
            ),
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
        skill_groups=(RenderSkillGroup(category="ML & Systems", items=("PyTorch", "Kubernetes")),),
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


def _clean_plan_round1() -> TailoredCVPlan:
    return TailoredCVPlan(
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


def test_verifier_allows_truthful_numeric_notation_equivalents() -> None:
    """Dropping trailing '+' or using exact k/m equivalents is truthful; adding '+' or altering numbers is blocked."""
    from job_crawler.tailor.generators import build_render_cv_data
    from job_crawler.tailor.verifier import verify_tailored_content

    base_dossier = _sample_dossier()
    proj = base_dossier.projects[0]
    updated_bullet = proj.bullets[0].model_copy(
        update={
            "text": "Published open-source evaluation toolkit with 5,000+ lifetime downloads on Hugging Face.",
            "metrics": ("5,000+ lifetime downloads",),
        }
    )
    dossier = base_dossier.model_copy(
        update={"projects": (proj.model_copy(update={"bullets": (updated_bullet,)}),)}
    )
    snapshot = _sample_snapshot()
    plan = _clean_plan_round1()
    cv_data = build_render_cv_data(dossier, plan)

    # Cover letter writes "over 5,000" and "5k" derived from dossier's "5,000+"
    letter_ok = _clean_letter_round1().model_copy(
        update={
            "paragraphs": (
                "At Nordic AI Labs I built a PyTorch inference pipeline that reduced p95 latency by 38% across 120 daily batch jobs.",
                "I also published an open-source evaluation toolkit with over 5,000 lifetime downloads (5k downloads on Hugging Face).",
                "I would welcome the chance to discuss how this background applies to the Applied ML Engineer role in Oslo.",
            )
        }
    )
    rep_ok = verify_tailored_content(dossier, plan, cv_data, letter_ok, snapshot=snapshot)
    assert rep_ok.passed is True, rep_ok.issues

    # Inflating a number without '+' in source (120 -> 120+) or inventing 6,000 must still fail
    letter_inflated = _clean_letter_round1().model_copy(
        update={
            "paragraphs": (
                "At Nordic AI Labs I built a PyTorch inference pipeline across 120+ daily batch jobs with 6,000 downloads.",
            )
        }
    )
    rep_bad = verify_tailored_content(dossier, plan, cv_data, letter_inflated, snapshot=snapshot)
    assert rep_bad.passed is False
    bad_details = " ".join(i.detail for i in rep_bad.issues if i.category == "numeric_lock")
    assert "120+" in bad_details
    assert "6000" in bad_details


class _FailingCriticClient:
    """Fake critic client that always raises LLMError (e.g. HTTP 400 invalid CRITIC_MODEL)."""

    def __init__(
        self, message: str = "LLM rejected the request for model 'bad/critic-model' (HTTP 400)."
    ) -> None:
        from job_crawler.llm.client import LLMError

        self._err = LLMError(message)
        self.calls = 0

    def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
        self.calls += 1
        raise self._err


def test_tailor_gan_falls_back_to_primary_llm_when_dedicated_critic_fails(tmp_path: Path) -> None:
    dossier = _sample_dossier()
    snapshot = _sample_snapshot()
    failing_critic = _FailingCriticClient()

    gen_client = _ScriptedLLMClient(
        {
            JobRequirements: [_sample_reqs()],
            TailoredCVPlan: [_clean_plan_round1()],
            TailoredCoverLetter: [_clean_letter_round1()],
            AdversarialCritique: [
                AdversarialCritique(
                    human_authenticity=8.8,
                    voice_match=8.6,
                    keyword_naturalness=8.9,
                    claim_plausibility=9.4,
                    specificity=8.7,
                    overall_score=8.9,
                    verdict="pass",
                    summary="Fallback critic approved.",
                )
            ],
        }
    )

    result = tailor_application_packet(
        dossier,
        snapshot,
        gen_client,
        output_root=tmp_path / "packets",
        critic_client=failing_critic,
        max_rounds=2,
        enable_critic=True,
    )

    assert failing_critic.calls == 1
    assert result.critique is not None
    assert result.critique.verdict == "pass"
    assert result.cv_pdf_path.exists()
    assert result.cover_letter_pdf_path.exists()


def test_tailor_gan_degrades_gracefully_when_all_critics_fail(tmp_path: Path) -> None:
    from job_crawler.llm.client import LLMError

    dossier = _sample_dossier()
    snapshot = _sample_snapshot()
    failing_critic = _FailingCriticClient()

    class _FallbackFailingCriticGen(_ScriptedLLMClient):
        def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
            if response_model is AdversarialCritique:
                raise LLMError("Critic unavailable")
            return super().complete_json(system, user, response_model)

    gen_client = _FallbackFailingCriticGen(
        {
            JobRequirements: [_sample_reqs()],
            TailoredCVPlan: [_clean_plan_round1()],
            TailoredCoverLetter: [_clean_letter_round1()],
        }
    )

    result = tailor_application_packet(
        dossier,
        snapshot,
        gen_client,
        output_root=tmp_path / "packets",
        critic_client=failing_critic,
        max_rounds=3,
        enable_critic=True,
    )

    assert len(result.rounds) == 1
    assert result.critique is None
    assert result.cv_pdf_path.exists()
    assert result.cover_letter_pdf_path.exists()


def test_cover_letter_generator_uses_evidence_and_removes_duplicate_signatures() -> None:
    from job_crawler.tailor.generators import generate_cover_letter

    dossier = _sample_dossier()
    snapshot = _sample_snapshot()
    reqs = _sample_reqs()
    match_report = match_dossier_to_requirements(dossier, reqs)
    letter = _clean_letter_round2()
    signed = letter.model_copy(
        update={
            "sign_off": "Best regards,\nAda Lovelace",
            "paragraphs": (*letter.paragraphs, "Ada Lovelace"),
        }
    )
    llm = _ScriptedLLMClient({TailoredCoverLetter: [signed]})

    assert generate_cover_letter(dossier, snapshot, reqs, match_report, llm) == letter

    assert len(llm.calls) == 1
    _, system_prompt, user_prompt = llm.calls[0]

    assert "top_requirement_evidence_table" in system_prompt
    assert "August 2026" in user_prompt
    assert dossier.qa_bank.work_authorization["NO"] not in user_prompt

    # User prompt passes structured two-column requirement -> evidence table without leaking true gaps
    marker = "Target Role & Posting Context:\n"
    start = user_prompt.index(marker) + len(marker)
    end = user_prompt.index("\n\nReturn a JSON object", start)
    posting_ctx = json.loads(user_prompt[start:end])

    table = posting_ctx["top_requirement_evidence_table"]
    assert 1 <= len(table) <= 4
    # Equally strong bullet-backed must-haves win tie-break over nice-to-haves
    assert table[0]["priority"] == "must_have"
    # True gap ("Rust") is excluded from evidence table and stays in true_gaps_do_not_claim
    table_reqs = {row["jd_requirement"] for row in table}
    assert "Rust" not in table_reqs
    assert "Rust" in posting_ctx["true_gaps_do_not_claim"]
    # Concrete verified evidence bullets & metrics are attached to matched requirements
    pytorch_rows = [row for row in table if row["jd_requirement"] == "PyTorch"]
    assert len(pytorch_rows) == 1
    assert pytorch_rows[0]["evidence"]
    assert "38%" in pytorch_rows[0]["evidence"][0]["metrics"]
    assert "GitHub Actions" in posting_ctx["matched_nice_to_have_skills"]
    assert "Must have Python" in posting_ctx["requirements_excerpt"]

    # Higher-confidence bullet-backed nice-to-have outranks lower-confidence bulletless must-have
    from job_crawler.models import MatchReport, RequirementMatch
    from job_crawler.tailor.generators import _build_top_evidence_matches

    custom_report = MatchReport(
        matches=(
            RequirementMatch(
                requirement="Distributed Systems",
                priority="must_have",
                confidence=78,
                band="transferable",
                matched_bullet_ids=(),
                matched_skills=("Python",),
            ),
            RequirementMatch(
                requirement="PyTorch",
                priority="nice_to_have",
                confidence=96,
                band="direct",
                matched_bullet_ids=("nai_b1",),
                matched_skills=("PyTorch",),
            ),
        ),
        overall_fit=87.0,
        reframeable_terms=("Distributed Systems", "PyTorch"),
        true_gaps=(),
    )
    ranked = _build_top_evidence_matches(dossier, custom_report, limit=2)
    assert [row["jd_requirement"] for row in ranked] == ["PyTorch", "Distributed Systems"]


def test_critic_receives_full_posting_and_source_evidence_without_a_passing_example() -> None:
    snapshot = _sample_snapshot()
    critic = _ScriptedLLMClient(
        {
            AdversarialCritique: [
                AdversarialCritique(
                    human_authenticity=8.8,
                    voice_match=8.6,
                    keyword_naturalness=8.9,
                    claim_plausibility=9.4,
                    specificity=8.7,
                    overall_score=8.9,
                    verdict="pass",
                    summary="Strong narrative cover letter.",
                )
            ]
        },
        model="fake-critic",
    )

    dossier = _sample_dossier()
    snapshot = snapshot.model_copy(
        update={"description": "a" * 2500 + "A dilemma at the very end."}
    )
    critique_application("CV text", "Letter text", snapshot, ("sample",), critic, dossier=dossier)
    assert len(critic.calls) == 1
    _, system, user = critic.calls[0]
    assert "case or postscript" in system
    assert "A dilemma at the very end." in user
    assert dossier.experiences[0].bullets[0].text in user
    assert dossier.qa_bank.work_authorization["NO"] not in user
    assert '"verdict": "pass"' not in user


def test_humanizer_stage_falls_back_to_draft_on_hallucination_metric_swap_or_gap_claim(
    tmp_path: Path,
) -> None:
    dossier = _sample_dossier()
    snapshot = _sample_snapshot()
    plan = TailoredCVPlan(
        profile_summary="ML engineer focused on Python, PyTorch inference pipelines, PostgreSQL, and Docker.",
        experience_ids=("nordic_ai",),
        project_ids=("fast_eval",),
        publication_ids=(),
        bullet_edits=(),
        skill_groups=(
            RenderSkillGroup(category="Languages", items=("Python", "SQL")),
            RenderSkillGroup(
                category="ML & Systems", items=("PyTorch", "PostgreSQL", "Docker", "GitHub Actions")
            ),
        ),
    )

    # Case A: Hallucinated metric (99%)
    bad_hallucinated = TailoredCoverLetter(
        salutation="",
        paragraphs=(
            "At Nordic AI Lab, I built a PyTorch inference pipeline that boosted revenue by 99% across 120 daily batch jobs.",
        ),
        sign_off="Sincerely,",
    )
    # Case B: Swapping two otherwise dossier-valid metrics (replaces 38% with 45s / drops 38% and adds 4.9/5.0)
    base_draft = _clean_letter_round2()
    bad_metric_swap = base_draft.model_copy(
        update={
            "paragraphs": (
                base_draft.paragraphs[0].replace("38%", "45s"),
                *base_draft.paragraphs[1:],
            )
        }
    )
    # Case C: Introducing an unsupported true_gap skill ("Rust") without triggering numeric_lock
    bad_gap_inject = base_draft.model_copy(
        update={
            "paragraphs": (
                base_draft.paragraphs[0],
                base_draft.paragraphs[1] + " I also wrote Rust services for low-latency serving.",
                base_draft.paragraphs[2],
            )
        }
    )
    # Case D: Exchanging two existing metrics already present in the draft between claims (38% <-> 500)
    bad_metric_exchange = base_draft.model_copy(
        update={
            "paragraphs": (
                base_draft.paragraphs[0].replace("38%", "500"),
                base_draft.paragraphs[1].replace("500", "38%"),
                base_draft.paragraphs[2],
            )
        }
    )
    # Case E: Exchanging two existing metrics inside the same sentence (38% <-> 120)
    bad_same_sentence_swap = base_draft.model_copy(
        update={
            "paragraphs": (
                base_draft.paragraphs[0].replace("by 38% across 120", "by 120 across 38%"),
                base_draft.paragraphs[1],
                base_draft.paragraphs[2],
            )
        }
    )
    # Case F1: Introducing an unknown sentence-initial employer ALONE
    bad_unknown_employer = base_draft.model_copy(
        update={
            "paragraphs": (
                base_draft.paragraphs[0],
                base_draft.paragraphs[1] + " Acme hired me to lead its engineering team.",
                base_draft.paragraphs[2],
            )
        }
    )
    # Case F2: Introducing an unknown tool ALONE
    bad_unknown_tool = base_draft.model_copy(
        update={
            "paragraphs": (
                base_draft.paragraphs[0],
                base_draft.paragraphs[1] + " I used Terraform to automate the cluster.",
                base_draft.paragraphs[2],
            )
        }
    )
    # Case F3: Reusing an existing number ("38%") in an extra fabricated claim
    bad_reused_number = base_draft.model_copy(
        update={
            "paragraphs": (
                base_draft.paragraphs[0],
                base_draft.paragraphs[1] + " That also lowered cloud spend by 38%.",
                base_draft.paragraphs[2],
            )
        }
    )

    passing_critic = AdversarialCritique(
        human_authenticity=8.8,
        voice_match=8.7,
        keyword_naturalness=8.8,
        claim_plausibility=9.5,
        specificity=8.8,
        overall_score=8.9,
        verdict="pass",
        summary="Clean draft.",
    )

    for idx, candidate_polished in enumerate(
        (
            bad_hallucinated,
            bad_metric_swap,
            bad_gap_inject,
            bad_metric_exchange,
            bad_same_sentence_swap,
            bad_unknown_employer,
            bad_unknown_tool,
            bad_reused_number,
        )
    ):
        gen_client = _ScriptedLLMClient(
            {
                JobRequirements: [_sample_reqs()],
                TailoredCVPlan: [plan],
                TailoredCoverLetter: [base_draft, candidate_polished],
            }
        )
        crit_client = _ScriptedLLMClient(
            {AdversarialCritique: [passing_critic]}, model="fake-critic"
        )
        result = tailor_application_packet(
            dossier,
            snapshot,
            gen_client,
            output_root=tmp_path / f"packets_{idx}",
            critic_client=crit_client,
            max_rounds=1,
            enable_critic=True,
            enable_humanizer=True,
        )
        letter_text, pages = extract_pdf_text(result.cover_letter_pdf_path)
        norm = " ".join(letter_text.split())
        assert pages == 1
        assert "cut p95 latency by 38% across 120" in norm
        assert "99%" not in norm
        assert "Rust" not in norm
        assert "Acme" not in norm
        assert "Terraform" not in norm
        assert "cloud spend" not in norm

    # Case G: Changing a factual small duration (2 -> 3 years) or dropping a singular magnitude ("2 million")
    scale_snap = snapshot.model_copy(
        update={
            "description": snapshot.description
            + " Our maritime models serve 2 million vessel tracks across 2 years of live telemetry."
        }
    )
    mag_draft = base_draft.model_copy(
        update={
            "paragraphs": (
                base_draft.paragraphs[0]
                + " Over 2 years of research, I focused on models handling 2 million events.",
                base_draft.paragraphs[1],
                base_draft.paragraphs[2],
            )
        }
    )
    bad_duration_change = mag_draft.model_copy(
        update={
            "paragraphs": (
                mag_draft.paragraphs[0].replace("2 years", "3 years"),
                mag_draft.paragraphs[1],
                mag_draft.paragraphs[2],
            )
        }
    )
    bad_dropped_magnitude = mag_draft.model_copy(
        update={
            "paragraphs": (
                mag_draft.paragraphs[0].replace("2 million events", "2 events"),
                mag_draft.paragraphs[1],
                mag_draft.paragraphs[2],
            )
        }
    )
    for idx, candidate_polished in enumerate((bad_duration_change, bad_dropped_magnitude)):
        gen_client = _ScriptedLLMClient(
            {
                JobRequirements: [_sample_reqs()],
                TailoredCVPlan: [plan],
                TailoredCoverLetter: [mag_draft, candidate_polished],
            }
        )
        crit_client = _ScriptedLLMClient(
            {AdversarialCritique: [passing_critic]}, model="fake-critic"
        )
        result = tailor_application_packet(
            dossier,
            scale_snap,
            gen_client,
            output_root=tmp_path / f"packets_mag_{idx}",
            critic_client=crit_client,
            max_rounds=1,
            enable_critic=True,
            enable_humanizer=True,
        )
        letter_text, pages = extract_pdf_text(result.cover_letter_pdf_path)
        norm_text = " ".join(letter_text.split())
        assert pages == 1
        assert "2 years" in norm_text
        assert "3 years" not in norm_text
        assert "2 million" in norm_text

    # Case H: Legitimate prose polish preserving all metrics, context, magnitudes, and entities IS accepted
    good_polish = mag_draft.model_copy(
        update={
            "paragraphs": (
                mag_draft.paragraphs[0].replace(
                    "which aligns directly with my recent systems work",
                    "which connects well with my recent engineering work",
                ),
                mag_draft.paragraphs[1],
                mag_draft.paragraphs[2],
            )
        }
    )
    gen_good = _ScriptedLLMClient(
        {
            JobRequirements: [_sample_reqs()],
            TailoredCVPlan: [plan],
            TailoredCoverLetter: [mag_draft, good_polish],
        }
    )
    crit_good = _ScriptedLLMClient({AdversarialCritique: [passing_critic]}, model="fake-critic")
    res_good = tailor_application_packet(
        dossier,
        scale_snap,
        gen_good,
        output_root=tmp_path / "packets_good",
        critic_client=crit_good,
        max_rounds=1,
        enable_critic=True,
        enable_humanizer=True,
    )
    good_text, _ = extract_pdf_text(res_good.cover_letter_pdf_path)
    assert "connects well with my recent engineering work" in " ".join(good_text.split())

    # Case I: --no-critic mode (enable_critic=False) skips Stage 2 humanizer completely
    gen_no_critic = _ScriptedLLMClient(
        {
            JobRequirements: [_sample_reqs()],
            TailoredCVPlan: [plan],
            TailoredCoverLetter: [base_draft, bad_unknown_employer],
        }
    )
    res_no_critic = tailor_application_packet(
        dossier,
        snapshot,
        gen_no_critic,
        output_root=tmp_path / "packets_no_critic",
        max_rounds=1,
        enable_critic=False,
        enable_humanizer=True,
    )
    cl_calls = [u for m, _, u in gen_no_critic.calls if m is TailoredCoverLetter]
    assert len(cl_calls) == 1
    no_critic_text, _ = extract_pdf_text(res_no_critic.cover_letter_pdf_path)
    assert "Acme" not in no_critic_text

    # Case J: Critic outage or exhausted revise rounds NEVER publish an unapproved humanized rewrite
    from job_crawler.llm.client import LLMError

    class _AlwaysFailingCritic:
        model = "broken-critic"
        base_url = "https://broken.local/v1"

        def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
            raise LLMError("critic outage")

    class _FailingFallbackGenClient(_ScriptedLLMClient):
        def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
            if response_model is AdversarialCritique:
                raise LLMError("primary critic fallback also unavailable")
            return super().complete_json(system, user, response_model)

    gen_outage = _FailingFallbackGenClient(
        {
            JobRequirements: [_sample_reqs()],
            TailoredCVPlan: [plan],
            TailoredCoverLetter: [mag_draft, good_polish],
        }
    )
    res_outage = tailor_application_packet(
        dossier,
        scale_snap,
        gen_outage,
        output_root=tmp_path / "packets_critic_outage",
        critic_client=_AlwaysFailingCritic(),
        max_rounds=1,
        enable_critic=True,
        enable_humanizer=True,
    )
    outage_text = " ".join(extract_pdf_text(res_outage.cover_letter_pdf_path)[0].split())
    assert "which aligns directly with my recent systems work" in outage_text
    assert "connects well with my recent engineering work" not in outage_text

    revise_critic = AdversarialCritique(
        human_authenticity=7.5,
        voice_match=7.8,
        keyword_naturalness=8.0,
        claim_plausibility=9.2,
        specificity=8.0,
        overall_score=7.7,
        verdict="revise",
        summary="Still needs revision.",
    )
    gen_exhausted = _ScriptedLLMClient(
        {
            JobRequirements: [_sample_reqs()],
            TailoredCVPlan: [plan, plan],
            TailoredCoverLetter: [mag_draft, good_polish, mag_draft, good_polish],
        }
    )
    crit_exhausted = _ScriptedLLMClient(
        {AdversarialCritique: [revise_critic, revise_critic]},
        model="fake-critic",
    )
    res_exhausted = tailor_application_packet(
        dossier,
        scale_snap,
        gen_exhausted,
        output_root=tmp_path / "packets_revise_exhausted",
        critic_client=crit_exhausted,
        max_rounds=2,
        enable_critic=True,
        enable_humanizer=True,
    )
    exhausted_text = " ".join(extract_pdf_text(res_exhausted.cover_letter_pdf_path)[0].split())
    assert "which aligns directly with my recent systems work" in exhausted_text
    assert "connects well with my recent engineering work" not in exhausted_text


def _pool_dossier() -> CandidateDossier:
    """Dossier with 2 experiences and a 5-project pool (2 featured frontend/mobile, 3 non-featured ML/data)."""
    base = _sample_dossier()
    second_exp = ExperienceEntry(
        id="ntnu_ta",
        role="Graduate Teaching Assistant",
        organization="NTNU Department of Computer Science",
        location="Trondheim",
        start_date="2023-08",
        end_date="2024-05",
        bullets=(
            VerifiedBullet(
                id="ta_b1",
                text="Led weekly algorithms and Python systems labs for 45 undergraduate students.",
                metrics=("45",),
                skills=("Python",),
                tracks=("software_engineering",),
                priority=1,
            ),
            VerifiedBullet(
                id="ta_b2",
                text="Wrote automated pytest grading suites catching memory leaks in student submissions.",
                metrics=(),
                skills=("Python", "pytest"),
                tracks=("backend",),
                priority=2,
            ),
        ),
    )
    five_projects = (
        ProjectEntry(
            id="proj_web_dash",
            name="CampusEvents UI",
            tagline="Interactive React campus calendar",
            start_date="2024",
            end_date="2024",
            featured=True,
            bullets=(
                VerifiedBullet(
                    id="web_b1",
                    text="Built a responsive React and TypeScript event calendar used by 300 students.",
                    metrics=("300",),
                    skills=("React", "TypeScript"),
                    tracks=("frontend",),
                    priority=1,
                ),
            ),
        ),
        ProjectEntry(
            id="proj_ios_notes",
            name="QuickSketch iOS",
            tagline="Offline Swift drawing notebook",
            start_date="2023",
            end_date="2023",
            featured=True,
            bullets=(
                VerifiedBullet(
                    id="ios_b1",
                    text="Built a SwiftUI canvas app with local CoreData persistence for iPad users.",
                    metrics=(),
                    skills=("Swift", "SwiftUI"),
                    tracks=("mobile",),
                    priority=1,
                ),
            ),
        ),
        ProjectEntry(
            id="proj_ml_serve",
            name="TorchServeLite",
            tagline="Low-latency PyTorch inference API with PostgreSQL telemetry",
            start_date="2025",
            end_date="2025",
            featured=False,
            bullets=(
                VerifiedBullet(
                    id="mls_b1",
                    text="Built a containerized Python and PyTorch inference API serving 250 requests per second with Docker.",
                    metrics=("250",),
                    skills=("Python", "PyTorch", "Docker"),
                    tracks=("ml_engineer",),
                    priority=1,
                ),
                VerifiedBullet(
                    id="mls_b2",
                    text="Logged request latency into PostgreSQL and ran automated regression tests in GitHub Actions.",
                    metrics=(),
                    skills=("PostgreSQL", "GitHub Actions"),
                    tracks=("ml_engineer", "backend"),
                    priority=2,
                ),
            ),
        ),
        ProjectEntry(
            id="proj_dist_train",
            name="ForecastBench",
            tagline="Reproducible PyTorch time-series evaluation harness",
            start_date="2025",
            end_date="2025",
            featured=False,
            bullets=(
                VerifiedBullet(
                    id="fb_b1",
                    text="Authored a Python and PyTorch evaluation harness comparing 6 forecasting models in Docker containers.",
                    metrics=("6",),
                    skills=("Python", "PyTorch", "Docker"),
                    tracks=("ml_engineer",),
                    priority=1,
                ),
            ),
        ),
        ProjectEntry(
            id="proj_sql_etl",
            name="GridStream ETL",
            tagline="Batch SQL warehouse loader",
            start_date="2024",
            end_date="2024",
            featured=False,
            bullets=(
                VerifiedBullet(
                    id="etl_b1",
                    text="Engineered daily Python batch ingestion pipelines loading sensor feeds into PostgreSQL.",
                    metrics=(),
                    skills=("Python", "PostgreSQL"),
                    tracks=("data_engineering",),
                    priority=1,
                ),
            ),
        ),
    )
    return base.model_copy(
        update={
            "experiences": (*base.experiences, second_exp),
            "projects": five_projects,
            "skills": (
                SkillGroup(category="Languages", items=("Python", "SQL", "TypeScript", "Swift")),
                SkillGroup(category="Frontend", items=("React", "SwiftUI")),
            ),
            "style": base.style.model_copy(update={"project_slots": 2}),
        }
    )


def test_build_render_cv_data_preserves_all_experiences_and_bullets_even_when_llm_omits_ids() -> (
    None
):
    from job_crawler.tailor.generators import build_render_cv_data
    from job_crawler.tailor.verifier import verify_tailored_content

    dossier = _pool_dossier()
    # LLM tries to omit "ntnu_ta" completely from experience_ids, yet edits one of its bullets
    incomplete_plan = TailoredCVPlan(
        profile_summary="ML engineer focused on Python, PyTorch, and Docker.",
        experience_ids=("nordic_ai",),
        project_ids=("proj_ml_serve", "proj_dist_train"),
        publication_ids=(),
        bullet_edits=(
            TailoredBulletEdit(
                bullet_id="ta_b2",
                text="Wrote automated pytest grading suites catching memory leaks across student Python submissions.",
            ),
        ),
        skill_groups=(
            RenderSkillGroup(category="Languages", items=("Python", "SQL")),
            RenderSkillGroup(category="ML & Systems", items=("PyTorch", "PostgreSQL", "Docker")),
        ),
    )

    cv_data = build_render_cv_data(dossier, incomplete_plan)
    assert len(cv_data.experiences) == 2
    assert [e.organization for e in cv_data.experiences] == [
        "Nordic AI Lab",
        "NTNU Department of Computer Science",
    ]
    assert [b.id for b in cv_data.experiences[0].bullets] == ["nai_b1", "nai_b2"]
    assert [b.id for b in cv_data.experiences[1].bullets] == ["ta_b1", "ta_b2"]
    # Edited bullet applied; untouched bullets stay verbatim
    assert "student Python submissions" in cv_data.experiences[1].bullets[1].text
    assert cv_data.experiences[1].bullets[0].text == dossier.experiences[1].bullets[0].text

    # Also verify empty experience_ids still preserves 100% of experiences
    empty_exp_cv = build_render_cv_data(
        dossier, incomplete_plan.model_copy(update={"experience_ids": ()})
    )
    assert len(empty_exp_cv.experiences) == 2
    assert verify_tailored_content(dossier, incomplete_plan, cv_data).passed is True


def test_experience_order_requires_a_complete_permutation() -> None:
    from job_crawler.tailor.generators import build_render_cv_data
    from job_crawler.tailor.verifier import verify_tailored_content

    dossier = _pool_dossier()
    plan = TailoredCVPlan(
        experience_ids=("ntnu_ta", "nordic_ai"),
        project_ids=("proj_ml_serve", "proj_dist_train"),
    )
    expected = [entry.organization for entry in dossier.experiences]
    cv = build_render_cv_data(dossier, plan)
    assert [entry.organization for entry in cv.experiences] == expected[::-1]
    assert verify_tailored_content(dossier, plan, cv).passed
    for invalid in [("ntnu_ta",), ("ntnu_ta", "unknown"), ("ntnu_ta", "ntnu_ta")]:
        fallback = build_render_cv_data(
            dossier, plan.model_copy(update={"experience_ids": invalid})
        )
        assert [entry.organization for entry in fallback.experiences] == expected


def test_project_pool_ranking_slot_enforcement_and_prompt_contract() -> None:
    from job_crawler.tailor import (
        build_baseline_cv_data,
        build_render_cv_data,
        generate_cv_plan,
        rank_projects_for_job,
    )

    dossier = _pool_dossier()
    snapshot = _sample_snapshot()
    reqs = _sample_reqs()
    match_report = match_dossier_to_requirements(dossier, reqs)

    # Baseline CV uses the 2 featured projects (CampusEvents UI, QuickSketch iOS)
    baseline = build_baseline_cv_data(dossier)
    assert [p.name for p in baseline.projects] == ["CampusEvents UI", "QuickSketch iOS"]

    # Deterministic JD ranking puts the 2 ML platform projects at the top of the 5-project pool
    ranked = rank_projects_for_job(dossier, reqs, match_report)
    ranked_ids = [rp.project.id for rp in ranked]
    assert ranked_ids[:2] == ["proj_ml_serve", "proj_dist_train"]
    assert ranked[0].score > ranked[2].score > ranked[3].score

    # Prompt includes ranked project pool, target_project_slots, required_experience_ids, and preservation rules
    scripted_plan = TailoredCVPlan(
        profile_summary="ML engineer focused on Python, PyTorch, PostgreSQL, and Docker.",
        experience_ids=("nordic_ai", "ntnu_ta"),
        project_ids=("proj_ml_serve", "proj_dist_train"),
    )
    llm = _ScriptedLLMClient({TailoredCVPlan: [scripted_plan]})
    generate_cv_plan(dossier, snapshot, reqs, match_report, llm)
    assert len(llm.calls) == 1
    _, sys_prompt, user_prompt = llm.calls[0]
    assert "NEVER delete or omit any experience" in sys_prompt
    assert "target_project_slots" in sys_prompt

    marker = "Master Candidate Dossier (source of truth):\n"
    start = user_prompt.index(marker) + len(marker)
    end = user_prompt.index("\n\nTarget Job & Match Report:", start)
    dossier_payload = json.loads(user_prompt[start:end])
    assert dossier_payload["required_experience_ids"] == ["nordic_ai", "ntnu_ta"]
    assert dossier_payload["target_project_slots"] == 2
    assert [p["id"] for p in dossier_payload["projects"][:2]] == [
        "proj_ml_serve",
        "proj_dist_train",
    ]
    assert dossier_payload["projects"][0]["jd_relevance_score"] == ranked[0].score

    # Slot enforcement: shortfall filled from fallback_project_ids; overflow capped to project_slots=2
    short_plan = scripted_plan.model_copy(update={"project_ids": ("proj_ml_serve",)})
    filled_cv = build_render_cv_data(dossier, short_plan, fallback_project_ids=ranked_ids)
    assert [p.name for p in filled_cv.projects] == ["TorchServeLite", "ForecastBench"]
    assert [b.id for b in filled_cv.projects[0].bullets] == ["mls_b1", "mls_b2"]
    assert [b.id for b in filled_cv.projects[1].bullets] == ["fb_b1"]

    overflow_plan = scripted_plan.model_copy(
        update={
            "project_ids": ("proj_ml_serve", "proj_dist_train", "proj_sql_etl", "proj_web_dash")
        }
    )
    capped_cv = build_render_cv_data(dossier, overflow_plan, fallback_project_ids=ranked_ids)
    assert [p.name for p in capped_cv.projects] == ["TorchServeLite", "ForecastBench"]


def test_tailor_gan_swaps_pool_projects_preserves_all_experiences_and_improves_ats(
    tmp_path: Path,
) -> None:
    dossier = _pool_dossier()
    snapshot = _sample_snapshot()

    # LLM intentionally omits 2nd experience and returns only 1 project; pipeline must keep both experiences
    # and fill the 2nd project slot from the JD-ranked pool ("proj_dist_train").
    swapped_plan = TailoredCVPlan(
        profile_summary="ML engineer focused on Python, PyTorch inference pipelines, PostgreSQL, and Docker.",
        experience_ids=("nordic_ai",),
        project_ids=("proj_ml_serve",),
        publication_ids=(),
        bullet_edits=(
            TailoredBulletEdit(
                bullet_id="mls_b1",
                text="Built a containerized Python and PyTorch low-latency inference API serving 250 requests per second with Docker.",
            ),
        ),
        skill_groups=(
            RenderSkillGroup(category="Languages", items=("Python", "SQL")),
            RenderSkillGroup(
                category="ML & Systems", items=("PyTorch", "PostgreSQL", "Docker", "GitHub Actions")
            ),
        ),
    )
    pool_letter = TailoredCoverLetter(
        salutation="Dear Fjord Analytics Team,",
        paragraphs=(
            "Fjord Analytics runs real-time maritime forecasting in Oslo, which aligns directly with my recent systems work. At Nordic AI Lab, I built a PyTorch inference pipeline that cut p95 latency by 38% across 120 daily batch jobs.",
            "In my TorchServeLite project, I built a containerized Python and PyTorch inference API serving 250 requests per second with Docker and PostgreSQL telemetry, alongside ForecastBench comparing 6 forecasting models.",
            "I complete my MSc in Computer Science at NTNU in June 2026 and would gladly discuss how my Python, PyTorch, PostgreSQL, and Docker experience fits your platform team.",
        ),
        sign_off="Best regards,",
    )
    gen_client = _ScriptedLLMClient(
        {
            JobRequirements: [_sample_reqs()],
            TailoredCVPlan: [swapped_plan],
            TailoredCoverLetter: [pool_letter],
        }
    )

    result = tailor_application_packet(
        dossier,
        snapshot,
        gen_client,
        output_root=tmp_path / "packets",
        max_rounds=2,
        enable_critic=False,
    )

    assert result.rounds[0].verification.passed is True
    assert result.ats_after.weighted_score > result.ats_before.weighted_score

    cv_text, cv_pages = extract_pdf_text(result.cv_pdf_path)
    assert cv_pages == 1
    # Both experiences preserved even though LLM omitted ntnu_ta
    assert "Nordic AI Lab" in cv_text
    assert "NTNU Department of Computer Science" in cv_text
    # Swapped ML projects rendered; irrelevant featured projects swapped out
    assert "TorchServeLite" in cv_text
    assert "ForecastBench" in cv_text
    assert "CampusEvents UI" not in cv_text
    assert "QuickSketch iOS" not in cv_text
    # All bullets of TorchServeLite preserved including aligned edit
    assert "low-latency inference API" in cv_text
    assert "PostgreSQL" in cv_text


def test_build_render_cv_data_avoids_duplicate_edu_prefixes_and_cleanly_joins_additional() -> None:
    from job_crawler.tailor.generators import build_baseline_cv_data, build_render_cv_data

    base = _sample_dossier()
    dossier = base.model_copy(
        update={
            "education": (
                EducationEntry(
                    id="msc_prefixed",
                    degree="MSc Financial Mathematics",
                    institution="University of Oslo",
                    start_date="2025",
                    end_date="2027",
                    gpa="GPA: 4.9/5.0",
                    thesis="Thesis (in progress, expected 2027): Neural SDEs for market microstructure.",
                    supervisors="Supervisor: Prof. Alice Smith",
                    highlights=("Coursework in stochastic calculus.",),
                ),
                EducationEntry(
                    id="bsc_mixed",
                    degree="BSc Computer Science",
                    institution="NTNU",
                    start_date="2022",
                    end_date="2025",
                    gpa="4.8/5.0",
                    thesis="Thesis:   sparse  attention",
                    supervisors="Supervisors: Prof. A, Prof. B",
                    highlights=("thesis: Sparse Attention",),
                ),
                EducationEntry(
                    id="exchange_plain",
                    degree="Exchange Semester",
                    institution="ETH Zurich",
                    start_date="2024",
                    end_date="2024",
                    thesis="Bayesian Regime Switching",
                    supervisors="Prof. Bob Jones",
                ),
            ),
            "additional": (
                "Board member, Nordic Student Quant Society (2022–2024).",
                "Member of ACM.",
            ),
        }
    )

    cv_data = build_baseline_cv_data(dossier)
    assert cv_data.education[0].highlights == (
        "GPA: 4.9/5.0",
        "Thesis (in progress, expected 2027): Neural SDEs for market microstructure.",
        "Supervisor: Prof. Alice Smith",
        "Coursework in stochastic calculus.",
    )
    assert cv_data.education[1].highlights == (
        "GPA: 4.8/5.0",
        "Supervisors: Prof. A, Prof. B",
        "thesis: Sparse Attention",
    )
    assert cv_data.education[2].highlights == (
        "Thesis: Bayesian Regime Switching",
        "Supervisors: Prof. Bob Jones",
    )
    assert (
        cv_data.additional
        == "Board member, Nordic Student Quant Society (2022–2024). Member of ACM."
    )
    assert ".;" not in cv_data.additional

    # Fragment items join cleanly with "; "; mixed terminal punctuation joins with " " or "; " appropriately.
    fragment_dossier = base.model_copy(
        update={"additional": ("Norwegian (native)", "English (fluent)")}
    )
    assert build_render_cv_data(fragment_dossier, _clean_plan_round1()).additional == (
        "Norwegian (native); English (fluent)"
    )

    mixed_dossier = base.model_copy(
        update={
            "additional": (
                "Hackathon winner!",
                "Norwegian (native)",
                "References available on request.",
            )
        }
    )
    assert build_render_cv_data(mixed_dossier, _clean_plan_round1()).additional == (
        "Hackathon winner! Norwegian (native); References available on request."
    )
