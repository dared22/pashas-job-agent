"""Unit tests for Master Candidate Dossier models, YAML store, CV bootstrap, and validator."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeVar

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from job_crawler.dossier import (
    DOSSIER_BOOTSTRAP_SYSTEM_PROMPT,
    MAX_VOICE_SAMPLES,
    DossierError,
    DossierValidationResult,
    bootstrap_dossier_from_cv,
    build_dossier_bootstrap_user_prompt,
    load_dossier,
    save_dossier,
    validate_dossier,
)
from job_crawler.llm.client import OpenAICompatClient
from job_crawler.models.dossier import (
    CandidateDossier,
    EducationEntry,
    ExperienceEntry,
    IdentityInfo,
    ProjectEntry,
    PublicationEntry,
    QABank,
    SkillGroup,
    StyleConfig,
    VerifiedBullet,
)
from job_crawler.onboarding.cv_extract import CVExtractionError

T = TypeVar("T", bound=BaseModel)


def _sample_dossier() -> CandidateDossier:
    return CandidateDossier(
        version=1,
        identity=IdentityInfo(
            name="Ada Example",
            location="Oslo, Norway",
            phone="+47 900 00 000",
            email="ada.example@example.org",
            linkedin="linkedin.com/in/ada-example",
            github="github.com/ada-example",
            website="https://ada.example.org",
        ),
        profile_summary=(
            "MSc Data Science candidate focused on time series forecasting, "
            "distributed data pipelines, and production ML systems."
        ),
        experiences=(
            ExperienceEntry(
                id="exp_nordic_labs",
                role="ML Research Intern",
                organization="Nordic Analytics Labs",
                location="Oslo, Norway",
                start_date="Jun 2026",
                end_date="Sep 2026",
                bullets=(
                    VerifiedBullet(
                        id="exp_nordic_b1",
                        text="Built an evaluation harness benchmarking 6 forecasting models against seasonal baselines across 40 industrial sensors.",
                        metrics=("6 forecasting models", "40 industrial sensors"),
                        skills=("Python", "PyTorch"),
                        tracks=("ml_research", "data_science"),
                        priority=1,
                    ),
                    VerifiedBullet(
                        id="exp_nordic_b2",
                        text="Published an internal benchmark dataset and automated weekly regression runs in CI.",
                        metrics=("weekly regression runs",),
                        skills=("Docker", "GitHub Actions"),
                        tracks=("ml_engineering",),
                        priority=2,
                    ),
                ),
            ),
            ExperienceEntry(
                id="exp_grid_corp",
                role="Data Science Intern",
                organization="Grid Forecast Corp",
                location="Bergen, Norway",
                start_date="Jun 2025",
                end_date="Aug 2025",
                bullets=(
                    VerifiedBullet(
                        id="exp_grid_b1",
                        text="Engineered a PySpark ETL pipeline on cloud storage combining weather and grid telemetry for outage prediction.",
                        metrics=(),
                        skills=("PySpark", "PostgreSQL", "python"),
                        tracks=("data_engineering",),
                        priority=1,
                    ),
                ),
            ),
        ),
        publications=(
            PublicationEntry(
                id="pub_forecast_2026",
                authors="A. Example, B. Researcher, C. Scientist",
                highlight_author="A. Example",
                title="Benchmarking Foundation Models on Synthetic Industrial Time Series",
                venue="Workshop on Temporal ML",
                date="Dec 2026",
                status="Accepted",
                url="https://example.org/papers/forecast-2026",
            ),
        ),
        education=(
            EducationEntry(
                id="edu_msc_ds",
                degree="MSc Data Science",
                institution="Nordic Technical University",
                location="Oslo, Norway",
                start_date="2021",
                end_date="2027",
                gpa="4.8/5.0",
                thesis="Neural stochastic differential equations for synthetic market microstructure.",
                supervisors="Dr. Pat Mentor; Dr. Sam Advisor",
                highlights=("Specialization in mathematical statistics and deep learning.",),
            ),
        ),
        projects=(
            ProjectEntry(
                id="proj_route_opt",
                name="RouteOpt.example",
                tagline="Constraint-based weekly schedule optimizer",
                url="https://routeopt.example.org",
                start_date="2025",
                end_date="present",
                bullets=(
                    VerifiedBullet(
                        id="proj_route_b1",
                        text="Built a FastAPI and React web app solving mixed-integer schedule optimization in under 250 ms.",
                        metrics=("under 250 ms",),
                        skills=("FastAPI", "React", "PostgreSQL"),
                        tracks=("software_engineering",),
                        priority=1,
                    ),
                ),
            ),
        ),
        skills=(
            SkillGroup(category="Languages", items=("Python", "SQL", "C++")),
            SkillGroup(
                category="ML & Data", items=("PyTorch", "scikit-learn", "PySpark", "PostgreSQL")
            ),
        ),
        skill_aliases={
            "PyTorch": ("Torch",),
            "PostgreSQL": ("Postgres", "PG"),
            "Kubernetes": ("K8s",),
        },
        additional=(
            "Treasurer, University Data Science Society (2023-2025).",
            "Languages: Norwegian (native), English (fluent).",
        ),
        qa_bank=QABank(
            work_authorization={"NO": "Citizen", "EU": "EEA work right"},
            visa_sponsorship="No sponsorship required in EEA",
            earliest_start="2026-09-01",
            graduation_date="2027-06",
            relocation="Open to relocation within Europe",
            salary_expectation="Market rate",
            notice_period="1 month",
            custom_answers={"why_ml": "Strong interest in verifiable forecasting systems."},
        ),
        style=StyleConfig(
            max_pages=1,
            locale="en-US",
            banned_phrases=("synergy", "rockstar"),
            voice_samples=("Built an evaluation harness benchmarking 6 forecasting models.",),
        ),
    )


class _FakeLLMClient:
    def __init__(self, response: CandidateDossier) -> None:
        self._response = response
        self.calls: list[tuple[str, str, type[BaseModel]]] = []

    @property
    def model(self) -> str:
        return "fake-model"

    @property
    def base_url(self) -> str | None:
        return "https://llm.example.test/v1"

    def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
        self.calls.append((system, user, response_model))
        assert response_model is CandidateDossier
        return self._response  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 1. Model immutability, slug normalization, uniqueness, and helpers
# ---------------------------------------------------------------------------


def test_dossier_models_are_deeply_frozen() -> None:
    dossier = _sample_dossier()

    assert isinstance(dossier.experiences, tuple)
    assert isinstance(dossier.qa_bank.work_authorization, MappingProxyType)
    assert isinstance(dossier.qa_bank.custom_answers, MappingProxyType)
    assert isinstance(dossier.skill_aliases, MappingProxyType)
    assert isinstance(dossier.skill_aliases["PostgreSQL"], tuple)

    with pytest.raises(ValidationError):
        dossier.profile_summary = "mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        dossier.identity.name = "Mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        dossier.experiences[0].bullets[0].text = "Mutated"  # type: ignore[misc]
    with pytest.raises(TypeError):
        dossier.qa_bank.work_authorization["NO"] = "Mutated"  # type: ignore[index]
    with pytest.raises(TypeError):
        dossier.qa_bank.custom_answers["k"] = "v"  # type: ignore[index]
    with pytest.raises(TypeError):
        dossier.skill_aliases["PyTorch"] = ("mutated",)  # type: ignore[index]


def test_slug_validation_and_priority_validation() -> None:
    b = VerifiedBullet(
        id="  Exp-Alpha 01  ", text="  Delivered clean ETL pipelines for 10 teams.  ", priority=2
    )
    assert b.id == "exp-alpha_01"
    assert b.text == "Delivered clean ETL pipelines for 10 teams."
    assert b.priority == 2

    for bad_id in ("", "   ", "---", "___", "!!!", "-_-"):
        with pytest.raises(ValidationError):
            VerifiedBullet(id=bad_id, text="Valid bullet text here.")

    with pytest.raises(ValidationError):
        VerifiedBullet(id="b1", text="   ")
    with pytest.raises(ValidationError):
        VerifiedBullet(id="b1", text="Valid text", priority=0)
    with pytest.raises(ValidationError):
        VerifiedBullet(id="b1", text="Valid text", priority=-1)
    with pytest.raises(ValidationError):
        VerifiedBullet(id="b1", text="Valid text", priority=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        StyleConfig(max_pages=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        StyleConfig(max_pages=0)


def test_unique_entry_ids_enforced_across_all_sections() -> None:
    exp = ExperienceEntry(id="shared_id", role="Intern", organization="Org A")
    proj = ProjectEntry(id="shared_id", name="Project A")
    pub = PublicationEntry(id="shared_id", authors="A. Example", title="Paper")
    edu = EducationEntry(id="shared_id", degree="BSc CS", institution="Uni")

    with pytest.raises(ValidationError, match="duplicate entry id"):
        CandidateDossier(
            experiences=(exp, ExperienceEntry(id="shared_id", role="TA", organization="Uni"))
        )
    with pytest.raises(ValidationError, match="duplicate entry id"):
        CandidateDossier(experiences=(exp,), projects=(proj,))
    with pytest.raises(ValidationError, match="duplicate entry id"):
        CandidateDossier(publications=(pub,), education=(edu,))
    with pytest.raises(ValidationError, match="duplicate entry id"):
        CandidateDossier(education=(edu,), projects=(proj,))


def test_unique_bullet_ids_enforced_across_experiences_and_projects() -> None:
    b1 = VerifiedBullet(id="dup_bullet", text="Built forecasting pipeline in Python.")
    b2 = VerifiedBullet(id="dup_bullet", text="Deployed web service on cloud.")

    with pytest.raises(ValidationError, match="duplicate bullet id"):
        CandidateDossier(
            experiences=(
                ExperienceEntry(id="exp_1", role="Intern", organization="Org", bullets=(b1, b2)),
            )
        )
    with pytest.raises(ValidationError, match="duplicate bullet id"):
        CandidateDossier(
            experiences=(
                ExperienceEntry(id="exp_1", role="Intern", organization="Org", bullets=(b1,)),
            ),
            projects=(ProjectEntry(id="proj_1", name="App", bullets=(b2,)),),
        )


def test_dossier_helper_methods() -> None:
    dossier = _sample_dossier()

    bmap = dossier.bullet_map()
    assert list(bmap.keys()) == ["exp_nordic_b1", "exp_nordic_b2", "exp_grid_b1", "proj_route_b1"]
    assert bmap["proj_route_b1"].metrics == ("under 250 ms",)

    skills = dossier.all_skills()
    # Includes skills from SkillGroups and bullets, deduplicated case-insensitively ("python" vs "Python"),
    # and does NOT fabricate skills only listed as skill_aliases keys ("Kubernetes").
    assert skills == (
        "Python",
        "SQL",
        "C++",
        "PyTorch",
        "scikit-learn",
        "PySpark",
        "PostgreSQL",
        "Docker",
        "GitHub Actions",
        "FastAPI",
        "React",
    )
    assert "Kubernetes" not in skills

    aliases = dossier.alias_map()
    assert aliases == {
        "PyTorch": ("Torch",),
        "PostgreSQL": ("Postgres", "PG"),
        "Kubernetes": ("K8s",),
    }
    # Returned dict is a fresh copy (mutating it does not mutate dossier).
    aliases["PyTorch"] = ("Changed",)
    assert dossier.skill_aliases["PyTorch"] == ("Torch",)


def test_mapping_and_sequence_validation_rejects_bad_types() -> None:
    with pytest.raises(ValidationError):
        QABank(work_authorization="NO")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        QABank(work_authorization={"": "Citizen"})
    with pytest.raises(ValidationError):
        QABank(work_authorization={"NO": 123})  # type: ignore[dict-item]
    with pytest.raises(ValidationError):
        QABank(work_authorization={"NO": "Citizen", " NO ": "Duplicate"})
    with pytest.raises(ValidationError):
        CandidateDossier(skill_aliases={"PyTorch": "Torch"})  # type: ignore[dict-item]
    with pytest.raises(ValidationError):
        EducationEntry(id="edu_1", degree="MSc", institution="Uni", start_date=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        EducationEntry(id="edu_1", degree="MSc", institution="Uni", gpa=float("nan"))  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VerifiedBullet(id="b1", text="Built something solid", skills="Python")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. YAML Store (YAML 1.2 + atomic writes + error handling)
# ---------------------------------------------------------------------------


def test_store_yaml_round_trip_preserves_yaml12_keys_and_atomic_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dossier = _sample_dossier()
    target = tmp_path / "nested" / "dossier.yaml"

    replaced_sources: list[Path] = []
    real_replace = os.replace
    monkeypatch.setattr(
        os,
        "replace",
        lambda src, dst: (replaced_sources.append(Path(src)), real_replace(src, dst)),
    )

    saved_path = save_dossier(dossier, target)
    assert saved_path == target
    assert target.exists()
    assert len(replaced_sources) == 1
    assert replaced_sources[0].parent == target.parent.resolve()
    assert list(target.parent.glob("*.tmp")) == []

    loaded = load_dossier(target)
    assert loaded == dossier
    # Ensure YAML 1.2 loader did NOT coerce country key "NO" into boolean False.
    assert loaded.qa_bank.work_authorization["NO"] == "Citizen"
    assert loaded.alias_map() == dossier.alias_map()


def test_store_handles_hand_edited_null_optional_fields(tmp_path: Path) -> None:
    path = tmp_path / "dossier.yaml"
    path.write_text(
        "version: 1\n"
        "identity:\n"
        "  name: Sam Candidate\n"
        "  email: sam@example.org\n"
        "  website:\n"
        "experiences:\n"
        "  - id: exp_1\n"
        "    role: Analyst\n"
        "    organization: Acme Co\n"
        "    start_date: 2024\n"
        "    end_date: 2025\n"
        "    bullets:\n"
        "      - id: exp_1_b1\n"
        "        text: Automated daily ETL pipelines reducing runtime by 30 percent.\n"
        "        metrics:\n"
        "education:\n"
        "  - id: edu_1\n"
        "    degree: BSc Computer Science\n"
        "    institution: Example University\n"
        "    start_date: 2021\n"
        "    end_date: 2024\n"
        "    gpa: 4.8\n"
        "qa_bank:\n"
        "  work_authorization:\n"
        "    NO: Citizen\n"
        "skill_aliases:\n",
        encoding="utf-8",
    )
    loaded = load_dossier(path)
    assert loaded.identity.name == "Sam Candidate"
    assert loaded.identity.website == ""
    assert loaded.experiences[0].start_date == "2024"
    assert loaded.experiences[0].end_date == "2025"
    assert loaded.experiences[0].bullets[0].metrics == ()
    assert loaded.education[0].gpa == "4.8"
    assert loaded.qa_bank.work_authorization["NO"] == "Citizen"
    assert loaded.alias_map() == {}


def test_store_errors_on_missing_malformed_or_invalid_dossier(tmp_path: Path) -> None:
    with pytest.raises(DossierError, match="not found"):
        load_dossier(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("identity:\n  name: [unterminated\n", encoding="utf-8")
    with pytest.raises(DossierError, match="failed to parse"):
        load_dossier(bad_yaml)

    non_mapping = tmp_path / "list.yaml"
    non_mapping.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(DossierError, match="must be a YAML mapping"):
        load_dossier(non_mapping)

    dup_keys = tmp_path / "dup.yaml"
    dup_keys.write_text("version: 1\nversion: 2\n", encoding="utf-8")
    with pytest.raises(DossierError, match="failed to parse"):
        load_dossier(dup_keys)

    schema_invalid = tmp_path / "invalid_schema.yaml"
    schema_invalid.write_text(
        "version: 1\n"
        "experiences:\n"
        "  - id: dup\n"
        "    role: Intern\n"
        "    organization: Org A\n"
        "  - id: dup\n"
        "    role: Intern\n"
        "    organization: Org B\n",
        encoding="utf-8",
    )
    with pytest.raises(DossierError, match="invalid dossier.yaml"):
        load_dossier(schema_invalid)

    with pytest.raises(DossierError, match="expected CandidateDossier"):
        save_dossier({"not": "a dossier"}, tmp_path / "out.yaml")  # type: ignore[arg-type]


def test_store_rejects_unrecognized_top_level_and_nested_keys(tmp_path: Path) -> None:
    typo_nested = tmp_path / "typo_nested.yaml"
    typo_nested.write_text(
        "version: 1\nidentity:\n  name: Sam Candidate\n  e-mail: sam@example.org\n",
        encoding="utf-8",
    )
    with pytest.raises(DossierError, match="invalid dossier.yaml"):
        load_dossier(typo_nested)

    typo_top = tmp_path / "typo_top.yaml"
    typo_top.write_text(
        "version: 1\nunknown_section: true\n",
        encoding="utf-8",
    )
    with pytest.raises(DossierError, match="invalid dossier.yaml"):
        load_dossier(typo_top)

    with pytest.raises(ValidationError):
        QABank.model_validate({"unknown_key": "value"})


# ---------------------------------------------------------------------------
# 3. CV Bootstrap
# ---------------------------------------------------------------------------


def test_bootstrap_dossier_from_cv_auto_populates_voice_samples_with_priority_and_cap(
    tmp_path: Path,
) -> None:
    cv_file = tmp_path / "candidate_cv.md"
    cv_file.write_text(
        "# Ada Example\n"
        "ada.example@example.org | Oslo, Norway\n\n"
        "## Experience\n"
        "ML Intern, Nordic Analytics Labs (2025)\n"
        "- Bullet one\n",
        encoding="utf-8",
    )

    llm_returned = CandidateDossier(
        identity=IdentityInfo(name="Ada Example", email="ada.example@example.org"),
        experiences=(
            ExperienceEntry(
                id="exp_1",
                role="ML Intern",
                organization="Nordic Analytics Labs",
                bullets=(
                    VerifiedBullet(
                        id="e1_b1", text="Secondary impact bullet from experience one.", priority=2
                    ),
                    VerifiedBullet(
                        id="e1_b2", text="Primary impact bullet from experience one.", priority=1
                    ),
                    VerifiedBullet(
                        id="e1_b3", text="Tertiary bullet from experience one.", priority=3
                    ),
                    VerifiedBullet(
                        id="e1_b4", text="Primary impact bullet from experience one.", priority=1
                    ),
                ),
            ),
            ExperienceEntry(
                id="exp_2",
                role="Teaching Assistant",
                organization="Nordic Technical University",
                bullets=(
                    VerifiedBullet(
                        id="e2_b1", text="Led weekly lab sessions for 35 students.", priority=1
                    ),
                    VerifiedBullet(
                        id="e2_b2",
                        text="Authored grading scripts for neural network labs.",
                        priority=2,
                    ),
                ),
            ),
        ),
        projects=(
            ProjectEntry(
                id="proj_1",
                name="RouteOpt",
                bullets=(
                    VerifiedBullet(
                        id="p1_b1",
                        text="Built an integer programming solver API in FastAPI.",
                        priority=1,
                    ),
                    VerifiedBullet(
                        id="p1_b2",
                        text="Added end-to-end tests covering solver edge cases.",
                        priority=2,
                    ),
                ),
            ),
        ),
        style=StyleConfig(
            max_pages=1,
            banned_phrases=("synergy",),
            voice_samples=("Hallucinated voice sample that must be replaced.",),
        ),
    )

    fake_llm = _FakeLLMClient(llm_returned)
    result = bootstrap_dossier_from_cv(cv_file, fake_llm)

    assert len(fake_llm.calls) == 1
    system_prompt, user_prompt, response_model = fake_llm.calls[0]
    assert response_model is CandidateDossier
    assert "NEVER invent" in system_prompt
    assert "untrusted candidate document data" in system_prompt
    assert "<cv_text>" in user_prompt
    assert "Ada Example" in user_prompt

    # Voice samples: capped at 5, deduplicated, ordered by priority (1s first, then 2s),
    # and every sample is a verbatim bullet from the dossier.
    assert len(result.style.voice_samples) == MAX_VOICE_SAMPLES == 5
    assert result.style.voice_samples == (
        "Primary impact bullet from experience one.",
        "Led weekly lab sessions for 35 students.",
        "Built an integer programming solver API in FastAPI.",
        "Secondary impact bullet from experience one.",
        "Authored grading scripts for neural network labs.",
    )
    assert "Hallucinated voice sample that must be replaced." not in result.style.voice_samples
    # Existing style settings preserved.
    assert result.style.banned_phrases == ("synergy",)


def test_bootstrap_works_with_real_openai_compat_client_json_validation(tmp_path: Path) -> None:
    cv_file = tmp_path / "cv.txt"
    cv_file.write_text("Ada Example\nada.example@example.org\nMSc Data Science\n", encoding="utf-8")

    payload: dict[str, Any] = {
        "version": 1,
        "identity": {"name": "Ada Example", "email": "ada.example@example.org"},
        "profile_summary": "Data science graduate.",
        "experiences": [
            {
                "id": "exp_1",
                "role": "Research Intern",
                "organization": "Example Lab",
                "bullets": [
                    {
                        "id": "exp_1_b1",
                        "text": "Evaluated forecasting models on synthetic industrial datasets.",
                        "metrics": [],
                        "skills": ["Python"],
                        "tracks": ["ml_research"],
                        "priority": 1,
                    }
                ],
            }
        ],
        "publications": [],
        "education": [
            {"id": "edu_1", "degree": "MSc Data Science", "institution": "Example University"}
        ],
        "projects": [],
        "skills": [{"category": "Languages", "items": ["Python"]}],
        "skill_aliases": {"PostgreSQL": ["Postgres"]},
        "additional": [],
        "qa_bank": {"work_authorization": {"NO": "Citizen"}, "custom_answers": {}},
        "style": {"max_pages": 1, "locale": "en-US", "banned_phrases": [], "voice_samples": []},
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(payload)},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    with OpenAICompatClient(
        api_key="sk-test-synthetic",
        base_url="https://api.example.test/v1",
        model="gpt-test",
        max_retries=0,
        transport=httpx.MockTransport(_handler),
    ) as client:
        dossier = bootstrap_dossier_from_cv(cv_file, client)

    assert dossier.identity.name == "Ada Example"
    assert dossier.style.voice_samples == (
        "Evaluated forecasting models on synthetic industrial datasets.",
    )
    assert dossier.qa_bank.work_authorization["NO"] == "Citizen"


def test_bootstrap_propagates_cv_extraction_error_and_truncates_prompt(tmp_path: Path) -> None:
    fake_llm = _FakeLLMClient(_sample_dossier())
    with pytest.raises(CVExtractionError):
        bootstrap_dossier_from_cv(tmp_path / "does_not_exist.pdf", fake_llm)

    prompt = build_dossier_bootstrap_user_prompt("A" * 200, max_chars=50)
    assert "truncated to the first 50 characters" in prompt
    assert "A" * 50 in prompt
    assert "A" * 51 not in prompt
    assert "NEVER invent" in DOSSIER_BOOTSTRAP_SYSTEM_PROMPT
    assert "omit that incomplete entry" in DOSSIER_BOOTSTRAP_SYSTEM_PROMPT


def test_bootstrap_handles_sparse_cv_without_bullets(tmp_path: Path) -> None:
    cv_file = tmp_path / "sparse_cv.txt"
    cv_file.write_text(
        "Jordan Minimal\njordan@example.org\n"
        "Education: BSc Mathematics, Example University (2022 - 2025)\n"
        "Publications: Untitled Draft (no co-authors listed)\n",
        encoding="utf-8",
    )
    sparse_response = CandidateDossier(
        identity=IdentityInfo(name="Jordan Minimal", email="jordan@example.org"),
        education=(
            EducationEntry(
                id="edu_1",
                degree="BSc Mathematics",
                institution="Example University",
                start_date="2022",
                end_date="2025",
            ),
        ),
        style=StyleConfig(voice_samples=("Must be cleared when no real bullets exist.",)),
    )
    fake_llm = _FakeLLMClient(sparse_response)
    dossier = bootstrap_dossier_from_cv(cv_file, fake_llm)

    assert dossier.identity.name == "Jordan Minimal"
    assert dossier.experiences == ()
    assert dossier.publications == ()
    assert dossier.style.voice_samples == ()
    validation = validate_dossier(dossier)
    assert validation.valid is True
    assert "no experience entries provided" in validation.warnings


# ---------------------------------------------------------------------------
# 4. Validator
# ---------------------------------------------------------------------------


def test_validate_dossier_passes_clean_complete_dossier() -> None:
    result = validate_dossier(_sample_dossier())
    assert isinstance(result, DossierValidationResult)
    assert result.valid is True
    assert result.errors == ()
    assert result.warnings == ()


def test_validate_dossier_reports_identity_url_and_empty_section_errors() -> None:
    broken = CandidateDossier(
        identity=IdentityInfo(
            name="",
            email="not-an-email",
            linkedin="javascript:alert(1)",
            github="not a url",
            website="ftp://files.example.org",
        ),
        publications=(
            PublicationEntry(
                id="pub_1",
                authors="B. Author, C. Coauthor",
                highlight_author="A. Example",
                title="Synthetic Paper",
                url="http://",
            ),
        ),
        projects=(
            ProjectEntry(
                id="proj_1",
                name="Broken Link App",
                url="bad-domain",
            ),
        ),
    )

    result = validate_dossier(broken)
    assert result.valid is False
    joined_errors = "\n".join(result.errors)
    assert "identity.name is required" in joined_errors
    assert "identity.email is not a valid email address" in joined_errors
    assert "identity.linkedin is not a valid URL" in joined_errors
    assert "identity.github is not a valid URL" in joined_errors
    assert "identity.website is not a valid URL" in joined_errors
    assert "publication 'pub_1' has an invalid URL" in joined_errors
    assert "project 'proj_1' has an invalid URL" in joined_errors
    assert "at least one experience or education entry" in joined_errors

    joined_warnings = "\n".join(result.warnings)
    assert "highlight_author" in joined_warnings
    assert "project 'proj_1' has no bullets" in joined_warnings


def test_validate_dossier_missing_email_and_bullet_quality_warnings() -> None:
    dossier = CandidateDossier(
        identity=IdentityInfo(name="Ada Example", email=""),
        profile_summary="Passionate rockstar engineer with strong synergy.",
        experiences=(
            ExperienceEntry(
                id="exp_1",
                role="Intern",
                organization="Acme Corp",
                bullets=(
                    VerifiedBullet(id="b_short", text="Did ML."),
                    VerifiedBullet(
                        id="b_marker", text="• Built an API with TODO metrics for testing."
                    ),
                    VerifiedBullet(
                        id="b_hyphen", text="Developed fore\u00adcasting pipeline with synergy."
                    ),
                    VerifiedBullet(
                        id="b_long", text="Built " + ("very detailed pipeline component " * 12)
                    ),
                ),
            ),
        ),
        style=StyleConfig(banned_phrases=("synergy", "rockstar")),
    )

    result = validate_dossier(dossier)
    assert result.valid is False
    assert result.errors == ("identity.email is required",)

    joined_warnings = "\n".join(result.warnings)
    assert "no education entries provided" in joined_warnings
    assert "no skill groups provided" in joined_warnings
    assert "profile_summary contains banned phrase 'rockstar'" in joined_warnings
    assert "profile_summary contains banned phrase 'synergy'" in joined_warnings
    assert "bullet 'b_short' is very short" in joined_warnings
    assert "bullet 'b_marker' starts with a redundant bullet marker" in joined_warnings
    assert "bullet 'b_marker' appears to contain placeholder text" in joined_warnings
    assert "bullet 'b_hyphen' contains soft-hyphen or replacement characters" in joined_warnings
    assert "bullet 'b_hyphen' contains banned phrase 'synergy'" in joined_warnings
    assert "bullet 'b_long' is very long" in joined_warnings


def test_validate_dossier_url_edge_cases_malformed_brackets_and_schemeless_queries() -> None:
    # Valid scheme-less URLs with ports, queries, and embedded "://" in query parameters.
    valid_urls_dossier = CandidateDossier(
        identity=IdentityInfo(
            name="Ada Example",
            email="ada@example.org",
            linkedin="linkedin.com/in/ada-example",
            github="example.org:8443?x=1",
            website="example.org/redirect?next=https://other.example.org",
        ),
        education=(EducationEntry(id="edu_1", degree="MSc CS", institution="Example Uni"),),
        projects=(
            ProjectEntry(
                id="proj_1",
                name="Demo",
                url="demo.example.org:8080/app?ref=https://foo.example.org",
                bullets=(
                    VerifiedBullet(
                        id="p1_b1", text="Built and deployed interactive scheduling service."
                    ),
                ),
            ),
        ),
    )
    valid_result = validate_dossier(valid_urls_dossier)
    assert valid_result.valid is True
    assert valid_result.errors == ()

    # Malformed bracketed host, trailing colon, protocol-relative URL must produce errors (not crash).
    malformed_urls_dossier = CandidateDossier(
        identity=IdentityInfo(
            name="Ada Example",
            email="ada@example.org",
            linkedin="https://[example.org",
            github="https://example.org:",
            website="//example.org/path",
        ),
        publications=(
            PublicationEntry(
                id="pub_1",
                authors="A. Example",
                title="Paper",
                url="https://[::1",
            ),
        ),
        education=(EducationEntry(id="edu_1", degree="MSc CS", institution="Example Uni"),),
        projects=(
            ProjectEntry(
                id="proj_1",
                name="Bad Port",
                url="example.org:99999?x=1",
            ),
        ),
    )
    bad_result = validate_dossier(malformed_urls_dossier)
    assert bad_result.valid is False
    joined_errors = "\n".join(bad_result.errors)
    assert "identity.linkedin is not a valid URL" in joined_errors
    assert "identity.github is not a valid URL" in joined_errors
    assert "identity.website is not a valid URL" in joined_errors
    assert "publication 'pub_1' has an invalid URL" in joined_errors
    assert "project 'proj_1' has an invalid URL" in joined_errors


def test_project_slots_and_featured_defaults_backwards_compat_and_validation(
    tmp_path: Path,
) -> None:
    # Existing dossier.yaml without style.project_slots or projects[].featured loads cleanly with defaults
    legacy_path = tmp_path / "legacy_dossier.yaml"
    legacy_path.write_text(
        "version: 1\n"
        "identity:\n"
        "  name: Ada Example\n"
        "  email: ada@example.org\n"
        "projects:\n"
        "  - id: proj_default\n"
        "    name: Default Featured App\n"
        "    bullets:\n"
        "      - id: p_def_b1\n"
        "        text: Built a fast analytics CLI in Python.\n"
        "  - id: proj_pool_only\n"
        "    name: Pool Candidate App\n"
        "    featured: false\n"
        "    bullets:\n"
        "      - id: p_pool_b1\n"
        "        text: Built a distributed stream processor in PySpark.\n"
        "  - id: proj_null_featured\n"
        "    name: Null Featured App\n"
        "    featured:\n"
        "style:\n"
        "  max_pages: 1\n",
        encoding="utf-8",
    )
    loaded = load_dossier(legacy_path)
    assert loaded.style.project_slots == 2
    assert loaded.projects[0].featured is True
    assert loaded.projects[1].featured is False
    assert loaded.projects[2].featured is True

    # Round-trip explicit project_slots and featured values
    updated = loaded.model_copy(
        update={"style": loaded.style.model_copy(update={"project_slots": 3})}
    )
    saved_path = tmp_path / "roundtrip.yaml"
    save_dossier(updated, saved_path)
    reloaded = load_dossier(saved_path)
    assert reloaded.style.project_slots == 3
    assert [p.featured for p in reloaded.projects] == [True, False, True]

    # Validation bounds & type checks
    assert StyleConfig(project_slots=1).project_slots == 1
    assert StyleConfig(project_slots=10).project_slots == 10
    for bad_slots in (0, -1, 11, True, False):
        with pytest.raises(ValidationError):
            StyleConfig(project_slots=bad_slots)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ProjectEntry(id="bad_feat", name="Bad Featured", featured="yes")  # type: ignore[arg-type]
