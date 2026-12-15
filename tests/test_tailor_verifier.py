"""Adversarial tests for the deterministic truthfulness, provenance, and anti-slop verifier."""

from __future__ import annotations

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
    TailoredBulletEdit,
    TailoredCVPlan,
    TailoredCoverLetter,
)
from job_crawler.tailor.cv_tailor import build_render_cv_data
from job_crawler.tailor.verifier import verify_tailored_content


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
                        text="Implemented PostgreSQL feature caching and automated pytest checks in GitHub Actions.",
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
            SkillGroup(category="Languages", items=("Python", "SQL", "C++")),
            SkillGroup(category="ML & Systems", items=("PyTorch", "PostgreSQL", "Docker", "CI/CD")),
        ),
        skill_aliases={
            "PostgreSQL": ("Postgres",),
            "PyTorch": ("Torch",),
            "CI/CD": ("GitHub Actions",),
        },
        additional=("Norwegian (native), English (fluent)",),
        qa_bank=QABank(
            work_authorization={"NO": "EU/EEA citizen, full work authorization in Norway"},
            visa_sponsorship="No",
            earliest_start="August 2026",
        ),
        style=StyleConfig(
            max_pages=1,
            banned_phrases=("world-class", "rockstar"),
            voice_samples=("I built a small benchmark runner to measure latency regressions before shipping.",),
        ),
    )


def _valid_plan() -> TailoredCVPlan:
    return TailoredCVPlan(
        profile_summary="ML engineer focused on Python, PyTorch inference pipelines, and PostgreSQL-backed services.",
        experience_ids=("nordic_ai",),
        project_ids=("fast_eval",),
        publication_ids=(),
        bullet_edits=(
            TailoredBulletEdit(
                bullet_id="nai_b1",
                text="Built a Python and PyTorch inference pipeline that reduced p95 latency by 38% across 120 daily batch jobs.",
            ),
        ),
        skill_groups=(
            RenderSkillGroup(category="Languages", items=("Python", "SQL")),
            RenderSkillGroup(category="ML & Systems", items=("PyTorch", "Postgres", "Docker", "GitHub Actions")),
        ),
        include_additional=True,
    )


def _valid_cover_letter() -> TailoredCoverLetter:
    return TailoredCoverLetter(
        salutation="Dear Hiring Team,",
        paragraphs=(
            "At Nordic AI Lab, I built a PyTorch inference pipeline that reduced p95 latency by 38% across 120 daily batch jobs. Your ML Platform role stood out because the team runs similar low-latency forecasting workloads in Python.",
            "In my FastEval project, I wrote an async Python harness that evaluates 500 prompts in under 45s, paired with PostgreSQL feature caching and automated pytest checks in GitHub Actions. That work maps directly to your focus on reproducible evaluation and reliable production services.",
            "I am finishing my MSc in Computer Science at NTNU with a thesis on sparse attention and would welcome the chance to discuss how my systems and ML background fits the team in Oslo.",
        ),
        sign_off="Best regards,",
    )


def test_valid_human_cv_and_cover_letter_pass_cleanly() -> None:
    dossier = _sample_dossier()
    plan = _valid_plan()
    cv_data = build_render_cv_data(dossier, plan)
    letter = _valid_cover_letter()

    report = verify_tailored_content(dossier, plan, cv_data, letter)
    assert report.passed is True
    assert all(issue.severity != "error" for issue in report.issues)


def test_numeric_lock_catches_invented_percentage_and_altered_metric() -> None:
    dossier = _sample_dossier()
    plan = _valid_plan().model_copy(
        update={
            "bullet_edits": (
                TailoredBulletEdit(
                    bullet_id="nai_b1",
                    text="Built a PyTorch inference pipeline that cut p95 latency by 65% across 120 daily batch jobs and saved $50k.",
                ),
            ),
        }
    )
    cv_data = build_render_cv_data(dossier, plan)

    report = verify_tailored_content(dossier, plan, cv_data, _valid_cover_letter())
    assert report.passed is False
    numeric_issues = [i for i in report.issues if i.category == "numeric_lock"]
    assert any("65%" in i.detail for i in numeric_issues)
    assert any("$50k" in i.detail for i in numeric_issues)


def test_numeric_lock_catches_invented_number_in_cover_letter_but_allows_snapshot_number() -> None:
    dossier = _sample_dossier()
    plan = _valid_plan()
    cv_data = build_render_cv_data(dossier, plan)
    snapshot = PostingSnapshot(
        job_id="abc1234567890def",
        url="https://example.com/jobs/1",
        title="ML Engineer",
        company="Fjord Analytics",
        description="Join a 25-person ML platform team in Oslo.",
        saved_at="2026-01-01T00:00:00+00:00",
    )

    bad_letter = _valid_cover_letter().model_copy(
        update={
            "paragraphs": (
                "At Nordic AI Lab, I built a PyTorch pipeline that improved throughput by 82% for 25 engineers.",
                *_valid_cover_letter().paragraphs[1:],
            )
        }
    )
    report = verify_tailored_content(dossier, plan, cv_data, bad_letter, snapshot=snapshot)
    assert report.passed is False
    numeric_issues = [i for i in report.issues if i.category == "numeric_lock"]
    assert any("82%" in i.detail for i in numeric_issues)
    # 25 appears in snapshot.description so it must NOT be flagged
    assert not any("'25'" in i.detail for i in numeric_issues)


def test_skill_lock_catches_fabricated_skills_and_allows_aliases() -> None:
    dossier = _sample_dossier()
    plan = _valid_plan().model_copy(
        update={
            "skill_groups": (
                RenderSkillGroup(category="ML & Systems", items=("PyTorch", "Postgres", "Kubernetes", "Rust")),
            )
        }
    )
    cv_data = build_render_cv_data(dossier, plan)

    report = verify_tailored_content(dossier, plan, cv_data, _valid_cover_letter())
    assert report.passed is False
    skill_issues = [i for i in report.issues if i.category == "skill_lock"]
    flagged = " ".join(i.detail for i in skill_issues)
    assert "Kubernetes" in flagged
    assert "Rust" in flagged
    assert "Postgres" not in flagged
    assert "PyTorch" not in flagged


def test_entity_lock_catches_unknown_bullet_id_and_tampered_identity() -> None:
    dossier = _sample_dossier()
    plan = _valid_plan().model_copy(
        update={
            "bullet_edits": (
                TailoredBulletEdit(bullet_id="nonexistent_b9", text="Built something."),
            ),
        }
    )
    cv_data = build_render_cv_data(dossier, plan).model_copy(update={"name": "Impostor Name"})

    report = verify_tailored_content(dossier, plan, cv_data, _valid_cover_letter())
    assert report.passed is False
    entity_issues = [i for i in report.issues if i.category == "entity_lock"]
    assert any("nonexistent_b9" in i.detail for i in entity_issues)
    assert any("Impostor Name" in i.detail for i in entity_issues)


def test_ai_tell_linter_catches_cliches_banned_phrases_contrast_slop_em_dash_bold_lead_and_canned_opener() -> None:
    dossier = _sample_dossier()
    plan = _valid_plan().model_copy(
        update={
            "profile_summary": "A world-class, results-driven ML engineer — building systems — with speed — and clarity.",
            "bullet_edits": (
                TailoredBulletEdit(
                    bullet_id="nai_b1",
                    text="**Impact:** Spearheaded a PyTorch inference pipeline that cut p95 latency by 38% across 120 daily batch jobs, delivering not just speed, but also synergies.",
                ),
            ),
        }
    )
    cv_data = build_render_cv_data(dossier, plan)
    slop_letter = TailoredCoverLetter(
        salutation="Dear Hiring Team,",
        paragraphs=(
            "I am writing to express my keen interest in this pivotal role at Fjord Analytics.",
            "My work at Nordic AI Lab — cutting p95 latency by 38% — across 120 daily jobs — is a testament to my rockstar mindset.",
            "Overall, my unique blend of Python and PyTorch makes me an ideal candidate.",
        ),
        sign_off="Best regards,",
    )

    report = verify_tailored_content(dossier, plan, cv_data, slop_letter)
    assert report.passed is False
    slop_details = [i.detail.lower() for i in report.issues if i.category == "ai_slop"]
    assert any("world-class" in d for d in slop_details)
    assert any("results-driven" in d for d in slop_details)
    assert any("spearheaded" in d for d in slop_details)
    assert any("bold-lead" in d for d in slop_details)
    assert any("contrast-slop" in d for d in slop_details)
    assert any("em-dash overuse" in d for d in slop_details)
    assert any("canned cover-letter" in d for d in slop_details)
    assert any("rockstar" in d for d in slop_details)


def test_edit_guard_catches_extreme_unrelated_rewrite() -> None:
    dossier = _sample_dossier()
    plan = _valid_plan().model_copy(
        update={
            "bullet_edits": (
                TailoredBulletEdit(
                    bullet_id="nai_b2",
                    text="Designed cloud telemetry dashboards for enterprise financial compliance audits.",
                ),
            )
        }
    )
    cv_data = build_render_cv_data(dossier, plan)

    report = verify_tailored_content(dossier, plan, cv_data, _valid_cover_letter())
    assert report.passed is False
    edit_issues = [i for i in report.issues if i.category == "edit_guard" and i.severity == "error"]
    assert len(edit_issues) == 1


def test_cover_letter_verifier_catches_canned_flattery_bridges_and_norwegian_cliches() -> None:
    dossier = _sample_dossier()
    plan = _valid_plan()
    cv_data = build_render_cv_data(dossier, plan)

    en_cliche_letter = TailoredCoverLetter(
        salutation="Dear Hiring Team,",
        paragraphs=(
            "Please accept this letter as my application to your prestigious company.",
            "There are three things that make me the perfect fit for this position at Fjord Analytics, which is an industry leader.",
            "Thank you for your time and consideration.",
        ),
        sign_off="Best regards,",
    )
    en_report = verify_tailored_content(dossier, plan, cv_data, en_cliche_letter)
    assert en_report.passed is False
    en_details = [i.detail.lower() for i in en_report.issues if i.category == "ai_slop"]
    assert any("canned opener" in d for d in en_details)
    assert any("formulaic bridge" in d for d in en_details)
    assert any("generic flattery" in d for d in en_details)
    assert any("canned closer" in d for d in en_details)

    no_cliche_letter = TailoredCoverLetter(
        salutation="Hei,",
        paragraphs=(
            "Jeg skriver for å uttrykke min store interesse for stillingen hos Fjord Analytics.",
            "Jeg jobbet med PyTorch ved Nordic AI Lab og reduserte p95-latens med 38%.",
            "Takk for din tid og vurdering.",
        ),
        sign_off="Med vennlig hilsen,",
    )
    no_report = verify_tailored_content(dossier, plan, cv_data, no_cliche_letter)
    assert no_report.passed is False
    no_details = [i.detail.lower() for i in no_report.issues if i.category == "ai_slop"]
    assert any("canned opener" in d for d in no_details)
    assert any("canned closer" in d for d in no_details)


def test_cover_letter_verifier_warns_on_verbatim_cv_regurgitation_missing_company_and_wall_of_text() -> None:
    dossier = _sample_dossier()
    plan = _valid_plan()
    cv_data = build_render_cv_data(dossier, plan)
    snapshot = PostingSnapshot(
        job_id="abc1234567890def",
        url="https://example.com/jobs/1",
        title="ML Platform Engineer",
        company="Fjord Analytics AS",
        description="Build low-latency maritime forecasting pipelines in Oslo.",
        saved_at="2026-01-01T00:00:00+00:00",
    )

    # Single wall-of-text paragraph (>120 words), copy-pastes nai_b1 verbatim, never mentions company
    wall_para = (
        "At Nordic AI Lab, I Built a PyTorch inference pipeline that cut p95 latency by 38% across 120 daily batch jobs. "
        "I also worked across Python, Docker, PostgreSQL, and automated pytest checks in GitHub Actions to keep services dependable. "
        "During my MSc in Computer Science at NTNU, I wrote my thesis on sparse attention for long-context forecasting and built FastEval, "
        "an async Python harness evaluating 500 prompts in under 45s so regressions showed up before deployment. "
        "I enjoy working on production inference bottlenecks where profiling, clean data models, and reproducible evaluation matter every day. "
        "That habit of measuring latency before and after every change also helped our team isolate database caching issues quickly during peak runs. "
        "I am completing my degree in Trondheim and would welcome a conversation about how my engineering background transfers to this role in Oslo."
    )
    wall_letter = TailoredCoverLetter(
        salutation="Dear Hiring Team,",
        paragraphs=(wall_para,),
        sign_off="Best regards,",
    )
    report = verify_tailored_content(dossier, plan, cv_data, wall_letter, snapshot=snapshot)
    assert report.passed is True  # warnings do not hard-fail verification
    warnings = [i.detail.lower() for i in report.issues if i.category == "structure" and i.severity == "warning"]
    assert any("verbatim" in w and "nai_b1" in w for w in warnings)
    assert any("never mentions target company" in w for w in warnings)
    assert any("1 paragraph(s)" in w for w in warnings)

    # Mentioning core company name without legal suffix ("Fjord Analytics") suppresses company warning
    grounded_letter = _valid_cover_letter().model_copy(
        update={
            "salutation": "Dear Fjord Analytics Team,",
        }
    )
    grounded_report = verify_tailored_content(dossier, plan, cv_data, grounded_letter, snapshot=snapshot)
    assert grounded_report.passed is True
    assert not any("never mentions target company" in i.detail.lower() for i in grounded_report.issues)
