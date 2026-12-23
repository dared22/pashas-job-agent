"""Adversarial tests for the deterministic truthfulness, provenance, and anti-slop verifier."""

from __future__ import annotations

from job_crawler.documents.models import RenderSkillGroup
from job_crawler.models import (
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
from job_crawler.tailor.generators import build_render_cv_data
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
            voice_samples=(
                "I built a small benchmark runner to measure latency regressions before shipping.",
            ),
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
            RenderSkillGroup(
                category="ML & Systems", items=("PyTorch", "Postgres", "Docker", "GitHub Actions")
            ),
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
                RenderSkillGroup(
                    category="ML & Systems", items=("PyTorch", "Postgres", "Kubernetes", "Rust")
                ),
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


def test_ai_tell_linter_catches_cliches_banned_phrases_contrast_slop_em_dash_bold_lead_and_canned_opener() -> (
    None
):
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


def test_cover_letter_verifier_rejects_wall_of_text_and_warns_on_copied_bullets_and_missing_company() -> (
    None
):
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
    assert report.passed is False
    assert any(i.severity == "error" and "single long paragraph" in i.detail for i in report.issues)
    warnings = [
        i.detail.lower()
        for i in report.issues
        if i.category == "structure" and i.severity == "warning"
    ]
    assert any("verbatim" in w and "nai_b1" in w for w in warnings)
    assert any("never mentions target company" in w for w in warnings)

    # Mentioning core company name without legal suffix ("Fjord Analytics") suppresses company warning
    grounded_letter = _valid_cover_letter().model_copy(
        update={
            "salutation": "Dear Fjord Analytics Team,",
        }
    )
    grounded_report = verify_tailored_content(
        dossier, plan, cv_data, grounded_letter, snapshot=snapshot
    )
    assert grounded_report.passed is True
    assert not any(
        "never mentions target company" in i.detail.lower() for i in grounded_report.issues
    )


def test_verifier_catches_missing_experience_deleted_bullet_and_duplicate_experience() -> None:
    base = _sample_dossier()
    second_exp = ExperienceEntry(
        id="fjord_data",
        role="Data Engineering Intern",
        organization="Fjord Data AS",
        location="Bergen",
        start_date="2023-06",
        end_date="2023-08",
        bullets=(
            VerifiedBullet(
                id="fd_b1",
                text="Built SQL ingestion jobs processing 20 daily telemetry tables.",
                metrics=("20",),
                skills=("SQL", "Python"),
                priority=1,
            ),
        ),
    )
    dossier = base.model_copy(update={"experiences": (*base.experiences, second_exp)})
    plan = _valid_plan().model_copy(update={"experience_ids": ("nordic_ai", "fjord_data")})
    full_cv = build_render_cv_data(dossier, plan)
    assert verify_tailored_content(dossier, plan, full_cv).passed is True

    # 1. Dropped experience -> structure error
    missing_exp_cv = full_cv.model_copy(update={"experiences": (full_cv.experiences[0],)})
    missing_exp_report = verify_tailored_content(dossier, plan, missing_exp_cv)
    assert missing_exp_report.passed is False
    struct_errors = [
        i for i in missing_exp_report.issues if i.category == "structure" and i.severity == "error"
    ]
    assert any(
        "fjord_data" in i.detail and "missing experience" in i.detail.lower() for i in struct_errors
    )

    # 2. Dropped bullet inside an experience -> structure error
    trimmed_first = full_cv.experiences[0].model_copy(
        update={"bullets": (full_cv.experiences[0].bullets[0],)}
    )
    missing_bullet_cv = full_cv.model_copy(
        update={"experiences": (trimmed_first, full_cv.experiences[1])}
    )
    missing_bullet_report = verify_tailored_content(dossier, plan, missing_bullet_cv)
    assert missing_bullet_report.passed is False
    bullet_errors = [
        i
        for i in missing_bullet_report.issues
        if i.category == "structure" and i.severity == "error"
    ]
    assert any("nai_b2" in i.detail and "missing bullet" in i.detail.lower() for i in bullet_errors)

    # 3. Duplicated experience -> structure error
    dup_exp_cv = full_cv.model_copy(
        update={"experiences": (full_cv.experiences[0], full_cv.experiences[0])}
    )
    dup_report = verify_tailored_content(dossier, plan, dup_exp_cv)
    assert dup_report.passed is False
    dup_errors = [
        i for i in dup_report.issues if i.category == "structure" and i.severity == "error"
    ]
    assert any("fjord_data" in i.detail for i in dup_errors)
    assert any("duplicate rendered experience" in i.detail.lower() for i in dup_errors)


def test_verifier_catches_wrong_project_slot_count_duplicate_project_and_deleted_project_bullet() -> (
    None
):
    base = _sample_dossier()
    pool_projects = (
        ProjectEntry(
            id="proj_a",
            name="Project Alpha",
            tagline="Alpha service",
            featured=True,
            bullets=(
                VerifiedBullet(id="pa_b1", text="Built Alpha API in Python.", skills=("Python",)),
                VerifiedBullet(
                    id="pa_b2",
                    text="Added Docker deployment pipeline for Alpha.",
                    skills=("Docker",),
                ),
            ),
        ),
        ProjectEntry(
            id="proj_b",
            name="Project Beta",
            tagline="Beta harness",
            featured=True,
            bullets=(
                VerifiedBullet(
                    id="pb_b1", text="Implemented PyTorch benchmark suite.", skills=("PyTorch",)
                ),
            ),
        ),
        ProjectEntry(
            id="proj_c",
            name="Project Gamma",
            tagline="Gamma cache",
            featured=False,
            bullets=(
                VerifiedBullet(
                    id="pc_b1", text="Built PostgreSQL query cache.", skills=("PostgreSQL",)
                ),
            ),
        ),
    )
    dossier = base.model_copy(
        update={
            "projects": pool_projects,
            "style": base.style.model_copy(update={"project_slots": 2}),
        }
    )
    plan = _valid_plan().model_copy(update={"project_ids": ("proj_a", "proj_c")})
    valid_cv = build_render_cv_data(dossier, plan)
    assert len(valid_cv.projects) == 2
    assert verify_tailored_content(dossier, plan, valid_cv).passed is True

    # 1. Too few projects (1 instead of 2) -> structure error
    too_few_cv = valid_cv.model_copy(update={"projects": (valid_cv.projects[0],)})
    too_few_report = verify_tailored_content(dossier, plan, too_few_cv)
    assert too_few_report.passed is False
    assert any(
        i.category == "structure" and i.severity == "error" and "expected exactly 2" in i.detail
        for i in too_few_report.issues
    )

    # 2. Too many projects (3 instead of 2) -> structure error
    plan_three = plan.model_copy(update={"project_ids": ("proj_a", "proj_b", "proj_c")})
    cv_three_all = build_render_cv_data(
        dossier.model_copy(update={"style": dossier.style.model_copy(update={"project_slots": 3})}),
        plan_three,
    )
    too_many_report = verify_tailored_content(dossier, plan, cv_three_all)
    assert too_many_report.passed is False
    assert any(
        i.category == "structure" and i.severity == "error" and "expected exactly 2" in i.detail
        for i in too_many_report.issues
    )

    # 3. Duplicate project occupying both slots -> structure error
    dup_proj_cv = valid_cv.model_copy(
        update={"projects": (valid_cv.projects[0], valid_cv.projects[0])}
    )
    dup_proj_report = verify_tailored_content(dossier, plan, dup_proj_cv)
    assert dup_proj_report.passed is False
    assert any(
        i.category == "structure"
        and i.severity == "error"
        and "duplicate rendered project" in i.detail.lower()
        for i in dup_proj_report.issues
    )

    # 4. Selected project missing a bullet -> structure error
    trimmed_alpha = valid_cv.projects[0].model_copy(
        update={"bullets": (valid_cv.projects[0].bullets[0],)}
    )
    missing_proj_bullet_cv = valid_cv.model_copy(
        update={"projects": (trimmed_alpha, valid_cv.projects[1])}
    )
    missing_proj_bullet_report = verify_tailored_content(dossier, plan, missing_proj_bullet_cv)
    assert missing_proj_bullet_report.passed is False
    assert any(
        i.category == "structure" and i.severity == "error" and "pa_b2" in i.detail
        for i in missing_proj_bullet_report.issues
    )

    # 5. Rendered CV swaps in unselected pool project (proj_b instead of plan's proj_c) -> structure error
    unselected_cv = build_render_cv_data(
        dossier,
        plan.model_copy(update={"project_ids": ("proj_a", "proj_b")}),
    )
    mismatch_report = verify_tailored_content(dossier, plan, unselected_cv)
    assert mismatch_report.passed is False
    assert any(
        i.category == "structure" and i.severity == "error" and "proj_c" in i.detail
        for i in mismatch_report.issues
    )


def test_cover_letter_verifier_catches_staged_tells_norwegian_slop_magnitudes_and_duplicate_signature() -> (
    None
):
    dossier = _sample_dossier()
    plan = _valid_plan()
    cv_data = build_render_cv_data(dossier, plan)
    snapshot = PostingSnapshot(
        job_id="abc1234567890def",
        url="https://example.com/jobs/1",
        title="ML Engineer",
        company="Fjord Analytics",
        description="Build reliable maritime forecasting systems in Oslo.",
        saved_at="2026-01-01T00:00:00+00:00",
    )

    slop_letter = TailoredCoverLetter(
        salutation="",
        paragraphs=(
            "My rule is that models need baselines, and at Nordic AI Lab I built a PyTorch pipeline underscoring impact.",
            "Here's the thing: it's not a script, it's a platform, and we ran 120 daily jobs serving millions of users.",
            "At Fjord Analytics, I would bring the same focus, showcasing fast execution.",
        ),
        sign_off="Best regards,\nAda Lovelace",
    )
    report = verify_tailored_content(dossier, plan, cv_data, slop_letter, snapshot=snapshot)
    assert report.passed is False
    details = [i.detail.lower() for i in report.issues]
    assert any("staged cover-letter" in d for d in details)
    assert any("contrast-slop" in d for d in details)
    assert any("ungrounded magnitude term 'millions'" in d for d in details)
    assert any("sign_off should contain only" in d for d in details)

    # Norwegian AI slop tells
    no_slop = TailoredCoverLetter(
        salutation="",
        paragraphs=(
            "Jeg brenner for AI og er resultatorientert i et dynamisk miljø hos Fjord Analytics.",
            "Systemet gir ikke bare fart, men også umiddelbar verdi.",
        ),
        sign_off="Med vennlig hilsen,",
    )
    no_report = verify_tailored_content(dossier, plan, cv_data, no_slop, snapshot=snapshot)
    assert no_report.passed is False
    no_details = [i.detail.lower() for i in no_report.issues if i.category == "ai_slop"]
    assert any("brenner for" in d for d in no_details)
    assert any("resultatorientert" in d for d in no_details)
    assert any("contrast-slop" in d for d in no_details)

    # Grounded magnitude word present in snapshot is allowed
    scale_snap = snapshot.model_copy(
        update={"description": "We handle millions of queries a day across Nordic marketplaces."}
    )
    clean_scale_letter = _valid_cover_letter().model_copy(
        update={
            "paragraphs": (
                "Fjord Analytics handles millions of queries across Nordic marketplaces, which connects closely to my latency work at Nordic AI Lab.",
                *_valid_cover_letter().paragraphs[1:],
            )
        }
    )
    scale_report = verify_tailored_content(
        dossier, plan, cv_data, clean_scale_letter, snapshot=scale_snap
    )
    assert scale_report.passed is True

    # Magnitude word supported by extra_grounding_text (e.g. case_response) is allowed
    case_scale_report = verify_tailored_content(
        dossier,
        plan,
        cv_data,
        clean_scale_letter,
        snapshot=snapshot,
        extra_grounding_text="The reference answer discussed millions of queries.",
    )
    assert case_scale_report.passed is True

    # Magnitude word supported solely by education highlight, project tagline, or bullet metric is allowed
    edu_mag_dossier = dossier.model_copy(
        update={
            "education": (
                dossier.education[0].model_copy(
                    update={
                        "highlights": (
                            "Analyzed millions of sensor observations in graduate seminar.",
                        )
                    }
                ),
            )
        }
    )
    edu_mag_cv = build_render_cv_data(edu_mag_dossier, plan)
    assert (
        verify_tailored_content(
            edu_mag_dossier, plan, edu_mag_cv, clean_scale_letter, snapshot=snapshot
        ).passed
        is True
    )

    proj_mag_dossier = dossier.model_copy(
        update={
            "projects": (
                dossier.projects[0].model_copy(
                    update={"tagline": "Benchmark harness across millions of prompts"}
                ),
            )
        }
    )
    proj_mag_cv = build_render_cv_data(proj_mag_dossier, plan)
    assert (
        verify_tailored_content(
            proj_mag_dossier, plan, proj_mag_cv, clean_scale_letter, snapshot=snapshot
        ).passed
        is True
    )

    metric_mag_dossier = dossier.model_copy(
        update={
            "experiences": (
                dossier.experiences[0].model_copy(
                    update={
                        "bullets": (
                            dossier.experiences[0]
                            .bullets[0]
                            .model_copy(
                                update={"metrics": ("38%", "120", "millions of predictions")}
                            ),
                            *dossier.experiences[0].bullets[1:],
                        )
                    }
                ),
            )
        }
    )
    metric_mag_cv = build_render_cv_data(metric_mag_dossier, plan)
    assert (
        verify_tailored_content(
            metric_mag_dossier, plan, metric_mag_cv, clean_scale_letter, snapshot=snapshot
        ).passed
        is True
    )


def test_humanizer_fact_preservation_catches_shared_verb_swaps_singular_magnitudes_reused_numbers_and_sentence_initial_employers() -> (
    None
):
    from job_crawler.models import MatchReport
    from job_crawler.tailor.verifier import verify_humanizer_fact_preservation

    dossier = _sample_dossier()
    match_report = MatchReport(overall_fit=85.0, true_gaps=("Rust",))
    snapshot = PostingSnapshot(
        job_id="abc1234567890def",
        url="https://example.com/jobs/1",
        title="ML Engineer",
        company="Fjord Analytics",
        description="Build reliable maritime forecasting systems in Oslo across 2 million events.",
        saved_at="2026-01-01T00:00:00+00:00",
    )

    draft = TailoredCoverLetter(
        salutation="",
        paragraphs=(
            "At Nordic AI Lab, I reduced latency by 38%. I reduced costs by 20% while processing 2 million events for Fjord Analytics.",
            "In FastEval, my Python runner evaluated 500 prompts in under 45s.",
        ),
        sign_off="Sincerely,",
    )

    # 1. Shared-verb metric swap ("reduced latency 38% / reduced costs 20%" -> swapped)
    shared_verb_swap = draft.model_copy(
        update={
            "paragraphs": (
                "At Nordic AI Lab, I reduced latency by 20%. I reduced costs by 38% while processing 2 million events for Fjord Analytics.",
                draft.paragraphs[1],
            )
        }
    )
    issues_swap = verify_humanizer_fact_preservation(
        draft, shared_verb_swap, dossier, match_report, snapshot=snapshot
    )
    assert any(i.category == "numeric_lock" for i in issues_swap)

    # 2. Singular magnitude drop ("2 million events" -> "2 events")
    singular_mag_drop = draft.model_copy(
        update={
            "paragraphs": (
                draft.paragraphs[0].replace("2 million events", "2 events"),
                draft.paragraphs[1],
            )
        }
    )
    issues_mag = verify_humanizer_fact_preservation(
        draft, singular_mag_drop, dossier, match_report, snapshot=snapshot
    )
    assert any(i.category == "numeric_lock" and "million" in i.detail.lower() for i in issues_mag)

    # 3. Reusing an existing number ("38%") in an extra fabricated claim
    reused_num = draft.model_copy(
        update={
            "paragraphs": (
                draft.paragraphs[0] + " That also improved memory usage by 38%.",
                draft.paragraphs[1],
            )
        }
    )
    issues_reuse = verify_humanizer_fact_preservation(
        draft, reused_num, dossier, match_report, snapshot=snapshot
    )
    assert any(
        i.category == "numeric_lock" and "additional claim" in i.detail.lower()
        for i in issues_reuse
    )

    # 4. Sentence-initial unknown employer ALONE (no tool injected)
    unknown_employer = draft.model_copy(
        update={
            "paragraphs": (
                draft.paragraphs[0],
                draft.paragraphs[1] + " Acme hired me to lead its engineering team.",
            )
        }
    )
    issues_emp = verify_humanizer_fact_preservation(
        draft, unknown_employer, dossier, match_report, snapshot=snapshot
    )
    assert any(i.category == "entity_lock" and "acme" in i.detail.lower() for i in issues_emp)

    # 5. Unsupported tool ALONE (no employer injected, lowercase)
    unknown_tool = draft.model_copy(
        update={
            "paragraphs": (
                draft.paragraphs[0],
                draft.paragraphs[1] + " I deployed terraform modules for the benchmark.",
            )
        }
    )
    issues_tool = verify_humanizer_fact_preservation(
        draft, unknown_tool, dossier, match_report, snapshot=snapshot
    )
    assert any(i.category == "entity_lock" and "terraform" in i.detail.lower() for i in issues_tool)

    # 6. Legitimate prose polish preserving all metrics, singular magnitude, and entities passes cleanly
    clean_polish = draft.model_copy(
        update={
            "paragraphs": (
                "At Nordic AI Lab, I cut latency by 38%. I also lowered costs by 20% while handling 2 million events relevant to Fjord Analytics.",
                "For FastEval, my Python runner checked 500 prompts in under 45s.",
            )
        }
    )
    assert (
        verify_humanizer_fact_preservation(
            draft, clean_polish, dossier, match_report, snapshot=snapshot
        )
        == ()
    )

    # 7. Swapping metric nouns while keeping distinct verbs ("cut latency 38% / lowered costs 20%" -> swapped nouns)
    verb_draft = TailoredCoverLetter(
        salutation="",
        paragraphs=(
            "At Nordic AI Lab, I cut latency by 38%. I lowered costs by 20%.",
            "In FastEval, my runner evaluated 500 prompts in under 45s for Fjord Analytics.",
        ),
        sign_off="Sincerely,",
    )
    swapped_nouns = verb_draft.model_copy(
        update={
            "paragraphs": (
                "At Nordic AI Lab, I cut costs by 38%. I lowered latency by 20%.",
                verb_draft.paragraphs[1],
            )
        }
    )
    assert any(
        i.category == "numeric_lock"
        for i in verify_humanizer_fact_preservation(
            verb_draft, swapped_nouns, dossier, match_report, snapshot=snapshot
        )
    )
    legit_verb_sub = verb_draft.model_copy(
        update={
            "paragraphs": (
                "At Nordic AI Lab, I reduced latency by 38%. I trimmed costs by 20%.",
                verb_draft.paragraphs[1],
            )
        }
    )
    assert (
        verify_humanizer_fact_preservation(
            verb_draft, legit_verb_sub, dossier, match_report, snapshot=snapshot
        )
        == ()
    )

    # 8. Repeated magnitudes, repeated spelled quantities, and altered spelled magnitude coefficients
    mag_draft = TailoredCoverLetter(
        salutation="",
        paragraphs=(
            "At Nordic AI Lab, I processed 2 million events and 3 million records over two years for Fjord Analytics.",
            "My pipeline handled two million events in FastEval.",
        ),
        sign_off="Sincerely,",
    )
    dropped_second_mag = mag_draft.model_copy(
        update={
            "paragraphs": (
                "At Nordic AI Lab, I processed 2 million events and 3 records over two years for Fjord Analytics.",
                mag_draft.paragraphs[1],
            )
        }
    )
    assert any(
        i.category == "numeric_lock"
        for i in verify_humanizer_fact_preservation(
            mag_draft, dropped_second_mag, dossier, match_report, snapshot=snapshot
        )
    )
    repeated_spelled_qty = mag_draft.model_copy(
        update={
            "paragraphs": (
                mag_draft.paragraphs[0],
                "My pipeline handled two million events in FastEval over two years.",
            )
        }
    )
    assert any(
        i.category == "numeric_lock"
        for i in verify_humanizer_fact_preservation(
            mag_draft, repeated_spelled_qty, dossier, match_report, snapshot=snapshot
        )
    )
    altered_spelled_coeff = mag_draft.model_copy(
        update={
            "paragraphs": (
                mag_draft.paragraphs[0],
                "My pipeline handled three million events in FastEval.",
            )
        }
    )
    assert any(
        i.category == "numeric_lock"
        for i in verify_humanizer_fact_preservation(
            mag_draft, altered_spelled_coeff, dossier, match_report, snapshot=snapshot
        )
    )

    # 9. Sentence-initial employer with different verb, ordinary tool (Python), and symbol-bearing languages (C++, C#)
    no_python_draft = TailoredCoverLetter(
        salutation="",
        paragraphs=(
            "At Nordic AI Lab, I built an inference pipeline that cut latency by 38% for Fjord Analytics.",
        ),
        sign_off="Sincerely,",
    )
    for snippet, expected_tok in (
        (" Acme recruited me to lead engineering.", "acme"),
        (" Python powered the prototype.", "python"),
        (" C++ powered the prototype.", "c++"),
        (" C# powered the prototype.", "c#"),
    ):
        cand = no_python_draft.model_copy(
            update={"paragraphs": (no_python_draft.paragraphs[0] + snippet,)}
        )
        errs = verify_humanizer_fact_preservation(
            no_python_draft, cand, dossier, match_report, snapshot=snapshot
        )
        assert any(
            i.category == "entity_lock" and expected_tok in i.detail.lower() for i in errs
        ), f"Expected entity_lock for {expected_tok!r}, got {errs}"

    # 10. Invented entities or metrics outside body paragraphs (salutation / sign_off) are rejected
    bad_salutation = draft.model_copy(update={"salutation": "Dear Acme Hiring Team,"})
    assert any(
        i.location == "cover_letter.salutation"
        for i in verify_humanizer_fact_preservation(
            draft, bad_salutation, dossier, match_report, snapshot=snapshot
        )
    )
    bad_sign_off = draft.model_copy(update={"sign_off": "Sincerely, 99%"})
    assert any(
        i.location == "cover_letter.sign_off"
        for i in verify_humanizer_fact_preservation(
            draft, bad_sign_off, dossier, match_report, snapshot=snapshot
        )
    )
    plan = _valid_plan()
    cv_data = build_render_cv_data(dossier, plan)
    bad_meta_report = verify_tailored_content(
        dossier, plan, cv_data, bad_sign_off, snapshot=snapshot
    )
    assert bad_meta_report.passed is False
    assert any(
        i.category == "numeric_lock" and i.location == "cover_letter.sign_off"
        for i in bad_meta_report.issues
    )

    # 11. Norwegian Unicode names (Æ, Ø, Å) pass identity preservation cleanly without ASCII truncation false positives
    no_draft = TailoredCoverLetter(
        salutation="",
        paragraphs=(
            "Jeg jobbet hos Ørsted i Ålesund og Bærum med 120 jobber for Fjord Analytics.",
        ),
        sign_off="Med vennlig hilsen,",
    )
    no_polish = no_draft.model_copy(
        update={
            "paragraphs": (
                "Hos Ørsted i Ålesund og Bærum kjørte jeg 120 jobber som er relevante for Fjord Analytics.",
            )
        }
    )
    assert (
        verify_humanizer_fact_preservation(
            no_draft, no_polish, dossier, match_report, snapshot=snapshot
        )
        == ()
    )

    # 12. Arbitrary non-list verbs ("slashed"/"decreased") cannot mask swapped metric nouns
    arb_verb_draft = TailoredCoverLetter(
        salutation="",
        paragraphs=(
            "At Nordic AI Lab, I slashed latency by 38%. I decreased costs by 20% for Fjord Analytics.",
        ),
        sign_off="Sincerely,",
    )
    arb_verb_swapped = arb_verb_draft.model_copy(
        update={
            "paragraphs": (
                "At Nordic AI Lab, I slashed costs by 38%. I decreased latency by 20% for Fjord Analytics.",
            )
        }
    )
    assert any(
        i.category == "numeric_lock"
        for i in verify_humanizer_fact_preservation(
            arb_verb_draft, arb_verb_swapped, dossier, match_report, snapshot=snapshot
        )
    )
    arb_verb_legit = arb_verb_draft.model_copy(
        update={
            "paragraphs": (
                "At Nordic AI Lab, I lowered latency by 38%. I cut costs by 20% for Fjord Analytics.",
            )
        }
    )
    assert (
        verify_humanizer_fact_preservation(
            arb_verb_draft, arb_verb_legit, dossier, match_report, snapshot=snapshot
        )
        == ()
    )

    # 13. Magnitude unit noun binding catches shared modifiers ("daily events" -> "daily records") and removed units
    mod_mag_draft = TailoredCoverLetter(
        salutation="",
        paragraphs=("At Nordic AI Lab, I processed two million daily events for Fjord Analytics.",),
        sign_off="Sincerely,",
    )
    changed_unit_shared_mod = mod_mag_draft.model_copy(
        update={
            "paragraphs": (
                "At Nordic AI Lab, I processed two million daily records for Fjord Analytics.",
            )
        }
    )
    removed_unit = mod_mag_draft.model_copy(
        update={"paragraphs": ("At Nordic AI Lab, I processed two million for Fjord Analytics.",)}
    )
    assert any(
        i.category == "numeric_lock"
        for i in verify_humanizer_fact_preservation(
            mod_mag_draft, changed_unit_shared_mod, dossier, match_report, snapshot=snapshot
        )
    )
    assert any(
        i.category == "numeric_lock"
        for i in verify_humanizer_fact_preservation(
            mod_mag_draft, removed_unit, dossier, match_report, snapshot=snapshot
        )
    )

    # 14. Sentence-initial unknown employer caught regardless of irregular verb or intervening adverb
    for snippet in (
        " Acme chose me.",
        " Acme quickly chose me for the team.",
    ):
        cand = no_python_draft.model_copy(
            update={"paragraphs": (no_python_draft.paragraphs[0] + snippet,)}
        )
        errs = verify_humanizer_fact_preservation(
            no_python_draft, cand, dossier, match_report, snapshot=snapshot
        )
        assert any(i.category == "entity_lock" and "acme" in i.detail.lower() for i in errs)

    # 15. Mid-sentence C++ and C# identity preservation passes cleanly without extracting stray 'c'
    cpp_draft = TailoredCoverLetter(
        salutation="",
        paragraphs=(
            "At Nordic AI Lab, I use C++ and C# for low-latency services relevant to Fjord Analytics.",
        ),
        sign_off="Sincerely,",
    )
    assert (
        verify_humanizer_fact_preservation(
            cpp_draft, cpp_draft, dossier, match_report, snapshot=snapshot
        )
        == ()
    )
