"""Tests for Typst CV/cover letter rendering, ATS parseability, and keyword coverage."""

from __future__ import annotations

from pathlib import Path

import pydantic
import pytest
from pypdf import PdfReader

from job_crawler.documents import (
    ATSParseCheck,
    DocumentRenderError,
    KeywordCoverageReport,
    RenderBullet,
    RenderCoverLetterData,
    RenderCVData,
    RenderEducation,
    RenderExperience,
    RenderProject,
    RenderPublication,
    RenderSkillGroup,
    check_pdf_ats_parseability,
    compute_keyword_coverage,
    extract_pdf_text,
    render_cover_letter_pdf,
    render_cv_pdf,
)


def _sample_cv() -> RenderCVData:
    return RenderCVData(
        name="Ada Lindholm",
        location="Oslo, Norway",
        phone="+47 900 00 123",
        email="ada.lindholm@example.org",
        linkedin="linkedin.com/in/ada-lindholm",
        github="github.com/adalindholm",
        website="adalindholm.example.org",
        profile_summary=(
            "MSc Quantitative Finance & Machine Learning candidate with experience building "
            "low-latency forecasting pipelines, statistical models, and production Python services."
        ),
        experiences=(
            RenderExperience(
                role="Quantitative Research Intern",
                organization="Nordic Alpha Capital",
                location="Oslo",
                dates="Jun 2026 - Sep 2026",
                bullets=(
                    RenderBullet(
                        id="exp-nac-1",
                        text="Built a PyTorch forecasting pipeline benchmarking regime-switching models on intraday equities.",
                        priority=1,
                    ),
                    RenderBullet(
                        id="exp-nac-2",
                        text="Engineered a PostgreSQL and Docker feature store serving 12M daily tick records.",
                        priority=2,
                    ),
                ),
            ),
            RenderExperience(
                role="Teaching Assistant, Stochastic Calculus",
                organization="University of Oslo",
                dates="Aug 2025 - Dec 2025",
                bullets=(
                    RenderBullet(
                        id="exp-uio-1",
                        text="Led weekly problem sessions on Ito calculus and Monte Carlo variance reduction for 35 students.",
                        priority=1,
                    ),
                ),
            ),
        ),
        publications=(
            RenderPublication(
                authors="A. Lindholm, M. Solberg, K. Berg, et al.",
                highlight_author="A. Lindholm",
                title="Calibrating Rough Volatility Models with Neural SDEs",
                venue="ICML Workshop on ML for Finance",
                date="July 2026",
                status="Accepted",
            ),
        ),
        education=(
            RenderEducation(
                degree="MSc Applied Mathematics",
                institution="University of Oslo",
                dates="2024 - 2026",
                highlights=(
                    "Specialization in stochastic analysis and statistical learning.",
                    "Thesis: Neural stochastic differential equations for limit order book dynamics.",
                ),
            ),
        ),
        projects=(
            RenderProject(
                name="QuantLab",
                tagline="Open-source backtesting toolkit",
                dates="2025 - present",
                bullets=(
                    RenderBullet(
                        id="proj-ql-1",
                        text="Implemented vectorized order-book simulation in Python and C++ with CI/CD benchmarks.",
                        priority=1,
                    ),
                ),
            ),
        ),
        skills=(
            RenderSkillGroup(category="Languages", items=("Python", "C++", "SQL", "R")),
            RenderSkillGroup(
                category="ML & Data",
                items=("PyTorch", "scikit-learn", "Hugging Face", "PostgreSQL"),
            ),
            RenderSkillGroup(category="Infrastructure", items=("Docker", "Kubernetes", "CI/CD")),
        ),
        additional="Board member, Nordic Student Quant Society (2024-2026). References available on request.",
    )


def _sample_cover_letter() -> RenderCoverLetterData:
    return RenderCoverLetterData(
        name="Ada Lindholm",
        location="Oslo, Norway",
        phone="+47 900 00 123",
        email="ada.lindholm@example.org",
        linkedin="linkedin.com/in/ada-lindholm",
        github="github.com/adalindholm",
        date_str="10 December 2026",
        recipient_company="Fjord Quant Partners",
        recipient_role="Junior Quantitative Researcher",
        salutation="Dear Hiring Team,",
        paragraphs=(
            "I am writing to apply for the Junior Quantitative Researcher position at Fjord Quant Partners. "
            "During my MSc in Applied Mathematics and research internship at Nordic Alpha Capital, I developed "
            "production forecasting pipelines in Python and C++.",
            "My work combines rigorous stochastic modeling with practical engineering, including building "
            "low-latency PostgreSQL feature stores and publishing neural SDE research accepted at an ICML workshop.",
            "I would welcome the opportunity to discuss how my quantitative modeling and software engineering "
            "background can contribute to your systematic strategies team.",
        ),
        sign_off="Sincerely,",
        signature_name="Ada Lindholm",
    )


def test_models_are_frozen_and_self_contained() -> None:
    cv = _sample_cv()
    with pytest.raises(pydantic.ValidationError):
        cv.name = "Mutated Name"  # type: ignore[misc]

    bullet = RenderBullet(id="b1", text="Original", priority=2)
    with pytest.raises(pydantic.ValidationError):
        bullet.priority = 1  # type: ignore[misc]


def test_render_cv_pdf_one_page_and_ats_roundtrip(tmp_path: Path) -> None:
    out_pdf = tmp_path / "out" / "cv.pdf"
    cv = _sample_cv()

    result = render_cv_pdf(cv, out_pdf)

    assert result.pdf_path == out_pdf
    assert out_pdf.is_file()
    assert result.page_count == 1
    assert result.compacted is False
    assert result.compaction_steps == ()
    assert result.fill_ratio is not None and 0.0 < result.fill_ratio <= 1.0
    assert result.font_size_pt is not None and 8.4 <= result.font_size_pt <= 11.0
    assert "Ada Lindholm" in result.extracted_text
    assert "A. Lindholm" in result.extracted_text
    assert "Accepted." in result.extracted_text

    ats = check_pdf_ats_parseability(
        out_pdf,
        expected_name="Ada Lindholm",
        expected_email="ada.lindholm@example.org",
        expected_sections=(
            "Profile",
            "Experience",
            "Publications",
            "Education",
            "Projects",
            "Skills",
            "Additional",
        ),
        max_pages=1,
    )
    assert isinstance(ats, ATSParseCheck)
    assert ats.passed is True
    assert ats.page_count == 1
    assert ats.found_name is True
    assert ats.found_email is True
    assert ats.missing_sections == ()
    assert ats.has_soft_hyphens is False
    assert ats.has_replacement_chars is False
    assert ats.issues == ()


def test_render_cv_omits_empty_sections(tmp_path: Path) -> None:
    minimal_cv = RenderCVData(
        name="Soren Bakke",
        email="soren.bakke@example.org",
        experiences=(
            RenderExperience(
                role="Software Engineer",
                organization="Fjord Systems",
                dates="2025 - 2026",
                bullets=(RenderBullet(id="b1", text="Built backend APIs in Python."),),
            ),
        ),
        skills=(RenderSkillGroup(category="Empty", items=()),),
    )
    out_pdf = tmp_path / "minimal.pdf"

    result = render_cv_pdf(minimal_cv, out_pdf)

    assert result.page_count == 1
    assert "Experience" in result.extracted_text
    for omitted in ("Profile", "Publications", "Education", "Projects", "Skills", "Additional"):
        assert omitted not in result.extracted_text

    # Prose mentioning "experience" must not satisfy an omitted "Experience" heading.
    prose_only_cv = RenderCVData(
        name="Soren Bakke",
        email="soren.bakke@example.org",
        profile_summary="Engineer with experience building backend APIs.",
    )
    prose_pdf = tmp_path / "prose_only.pdf"
    render_cv_pdf(prose_only_cv, prose_pdf)
    ats = check_pdf_ats_parseability(
        prose_pdf,
        expected_name="Soren Bakke",
        expected_email="soren.bakke@example.org",
        expected_sections=("Profile", "Experience"),
    )
    assert ats.passed is False
    assert ats.found_sections == ("Profile",)
    assert ats.missing_sections == ("Experience",)


def test_special_characters_and_typst_injection_safety(tmp_path: Path) -> None:
    tricky_text = (
        r"Migrated C++ / C# & .NET services saving $1.2M/yr (45% latency cut) "
        r"using #tags, @mentions, *stars*, <brackets>, and C:\builds\v2 in Tromsø, Bærum, Ålesund (æøåÆØÅ)."
    )
    cv = RenderCVData(
        name="Åse Ødegård-Bær",
        location="Tromsø, Norway",
        email="ase@example.org",
        profile_summary=tricky_text,
        experiences=(
            RenderExperience(
                role="Systems Engineer #1 ($100k+)",
                organization="Skjærgård C++ & C# Labs",
                dates="2025 - 2026",
                bullets=(RenderBullet(id="b-special", text=tricky_text, priority=1),),
            ),
        ),
        publications=(
            RenderPublication(
                authors="Å. Ødegård, B. *Test* <Author>",
                highlight_author="Å. Ødegård",
                title="Safe Parsing of #markup $math$ @ref \\slash",
                venue="Nordic Conf",
                date="2026",
                status="Under Review",
            ),
        ),
        skills=(
            RenderSkillGroup(
                category="Core #1", items=("C++", "C#", ".NET", "A/B testing", "CI/CD")
            ),
        ),
    )

    out_pdf = tmp_path / "special_cv.pdf"
    result = render_cv_pdf(cv, out_pdf)

    assert result.page_count == 1
    text = result.extracted_text
    for token in (
        "Åse Ødegård-Bær",
        "C++",
        "C#",
        ".NET",
        "$1.2M",
        "#tags",
        "@mentions",
        "*stars*",
        "<brackets>",
        "æøåÆØÅ",
    ):
        assert token in text

    ats = check_pdf_ats_parseability(
        out_pdf,
        expected_name="Åse Ødegård-Bær",
        expected_email="ase@example.org",
        expected_sections=("Profile", "Experience", "Publications", "Skills"),
    )
    assert ats.passed is True
    assert ats.has_soft_hyphens is False
    assert ats.has_replacement_chars is False


def test_overflow_auto_compaction_from_two_pages_to_one_page(tmp_path: Path) -> None:
    # Build a dense CV that overflows onto 2 pages at default 10pt typography,
    # and verify the typographic auto-fitter smoothly compacts it onto 1 page
    # while preserving EVERY experience, project, and bullet (zero dropped bullets).
    experiences = (
        RenderExperience(
            role="Foundation Models Research Intern",
            organization="Nordic Industrial AI",
            location="Oslo",
            dates="Jun 2026 - Sep 2026",
            bullets=(
                RenderBullet(
                    id="exp-1-high",
                    text="Built an evaluation pipeline benchmarking time series foundation models against seasonal naive baselines on forecasting accuracy.",
                    priority=1,
                ),
                RenderBullet(
                    id="exp-1-mid",
                    text="Curated and published IND-bench, an open benchmark for industrial time-series forecasting with 5,000+ lifetime downloads.",
                    priority=2,
                ),
                RenderBullet(
                    id="exp-1-low",
                    text="Developed synthetic data generation and augmentation methods contributing to a model outperforming public baselines.",
                    priority=3,
                ),
            ),
        ),
        RenderExperience(
            role="Teaching Assistant, Deep Learning",
            organization="University of Oslo",
            location="Oslo",
            dates="Aug 2025 - Dec 2025",
            bullets=(
                RenderBullet(
                    id="exp-2-high",
                    text="Taught deep learning concepts to 30 graduate students through weekly seminar sessions and individual project reviews.",
                    priority=1,
                ),
                RenderBullet(
                    id="exp-2-low",
                    text="Designed and graded programming assignments covering recurrent neural networks, attention, and transformers.",
                    priority=3,
                ),
            ),
        ),
        RenderExperience(
            role="Data Science Intern",
            organization="Fjord Grid Analytics AS",
            location="Oslo",
            dates="Jun 2025 - Aug 2025",
            bullets=(
                RenderBullet(
                    id="exp-3-high",
                    text="Collaborated in a six-person team developing machine learning models predicting power grid outage risk across regional feeders.",
                    priority=1,
                ),
                RenderBullet(
                    id="exp-3-mid",
                    text="Built a PySpark ETL pipeline combining historical outage logs and meteorological features for automated cloud scoring.",
                    priority=2,
                ),
                RenderBullet(
                    id="exp-3-low",
                    text="Awarded Most Socially Beneficial Solution by the regional innovation jury out of 16 participating engineering teams.",
                    priority=4,
                ),
            ),
        ),
        RenderExperience(
            role="Software Engineering Intern",
            organization="Nordic Cloud Systems AS",
            location="Oslo",
            dates="Jun 2024 - Aug 2024",
            bullets=(
                RenderBullet(
                    id="exp-4-high",
                    text="Built asynchronous FastAPI ingestion microservices processing 2M daily telemetry events with automated schema validation and Prometheus alerting.",
                    priority=1,
                ),
                RenderBullet(
                    id="exp-4-mid",
                    text="Optimized PostgreSQL time-series partitioning and composite indexes, cutting p95 dashboard latency by 62% across production clusters.",
                    priority=3,
                ),
                RenderBullet(
                    id="exp-4-low",
                    text="Authored end-to-end integration test suites and Terraform deployment modules enabling zero-downtime blue-green cluster upgrades.",
                    priority=4,
                ),
            ),
        ),
        RenderExperience(
            role="Research Assistant, Applied Statistics",
            organization="NTNU Department of Mathematical Sciences",
            location="Trondheim",
            dates="Jan 2024 - May 2024",
            bullets=(
                RenderBullet(
                    id="exp-5-high",
                    text="Implemented Bayesian state-space filtering algorithms in Python and C++ to estimate volatility regimes on high-frequency equity feeds.",
                    priority=1,
                ),
                RenderBullet(
                    id="exp-5-low",
                    text="Maintained reproducible experiment pipelines and documentation used by twelve graduate researchers across three faculty labs.",
                    priority=4,
                ),
            ),
        ),
    )
    projects = (
        RenderProject(
            name="ForecastEngine",
            tagline="High-throughput time-series library",
            dates="2025 - 2026",
            bullets=(
                RenderBullet(
                    id="proj-1-high",
                    text="Implemented vectorized backtesting and conformal prediction intervals in Python and C++ across 40 forecasting datasets.",
                    priority=1,
                ),
                RenderBullet(
                    id="proj-1-lowest",
                    text="Added automated GitHub Actions benchmark regressions tracking memory footprint and p99 inference latency.",
                    priority=5,
                ),
            ),
        ),
        RenderProject(
            name="OrderBookSim",
            tagline="Limit order book execution simulator",
            dates="2024 - 2025",
            bullets=(
                RenderBullet(
                    id="proj-2-high",
                    text="Built a Hawkes-process limit order book simulator modeling queue priority and market impact under stressed liquidity.",
                    priority=1,
                ),
            ),
        ),
    )
    dense_cv = RenderCVData(
        name="Henrik Solheim",
        location="Oslo, Norway",
        phone="+47 900 11 222",
        email="henrik.solheim@example.org",
        linkedin="linkedin.com/in/henrik-solheim",
        github="github.com/hsolheim",
        profile_summary=(
            "MSc Data Science & Quantitative Finance candidate with research experience in time-series "
            "foundation models, distributed analytics pipelines, and production Python/C++ systems."
        ),
        experiences=experiences,
        publications=(
            RenderPublication(
                authors="H. Solheim, D. Foss, V. Haug, et al.",
                highlight_author="H. Solheim",
                title="Benchmarking Time Series Foundation Models for Industrial Forecasting",
                venue="International Energy AI Conference",
                date="November 2026",
                status="Accepted",
            ),
            RenderPublication(
                authors="V. Haug, H. Solheim, D. Foss, et al.",
                highlight_author="H. Solheim",
                title="IND-Bench: Aligning Evaluation and Simulation for Temporal Foundation Models",
                venue="NeurIPS Workshop on Foundation Models for Temporal Systems",
                date="December 2026",
                status="Accepted",
            ),
        ),
        education=(
            RenderEducation(
                degree="MSc Computer Science",
                institution="NTNU",
                location="Trondheim",
                dates="2021 - 2026",
                highlights=(
                    "Specialization in machine learning, stochastic calculus, and distributed systems.",
                    "Thesis: Neural stochastic differential equations for high-frequency equity volume-price time series.",
                ),
            ),
            RenderEducation(
                degree="Exchange Year",
                institution="University of California, Berkeley",
                dates="2024 - 2025",
                highlights=(
                    "Coursework in deep learning, optimization, statistics, and quantitative finance.",
                ),
            ),
        ),
        projects=projects,
        skills=(
            RenderSkillGroup(
                category="Languages", items=("Python", "C++", "SQL", "Rust", "TypeScript")
            ),
            RenderSkillGroup(
                category="ML & Systems",
                items=("PyTorch", "scikit-learn", "Kubernetes", "Docker", "PostgreSQL", "CI/CD"),
            ),
            RenderSkillGroup(category="Spoken", items=("Norwegian (native)", "English (fluent)")),
        ),
        additional="Open-source maintainer, competitive programmer, and board member of the Nordic Quant Society.",
    )

    # First prove that at default 10pt layout (max_pages=3), this CV overflows onto 2+ pages.
    uncompacted_pdf = tmp_path / "uncompacted.pdf"
    uncompacted = render_cv_pdf(dense_cv, uncompacted_pdf, max_pages=3)
    assert uncompacted.page_count >= 2
    assert uncompacted.compacted is False

    # Now render with max_pages=1 and verify smooth typographic fitting preserves ALL content.
    compacted_pdf = tmp_path / "compacted.pdf"
    compacted = render_cv_pdf(dense_cv, compacted_pdf, max_pages=1)

    assert compacted.page_count == 1
    assert compacted.compacted is True
    assert compacted.compaction_steps
    assert all(step.startswith("typographic_fit:") for step in compacted.compaction_steps)
    assert not any(step.startswith("drop_bullet:") for step in compacted.compaction_steps)
    assert compacted.font_size_pt is not None and 8.4 <= compacted.font_size_pt < 10.0
    assert compacted.fill_ratio is not None and 0.80 <= compacted.fill_ratio <= 0.99

    # Every single experience, project, and even the lowest-priority bullet must be preserved.
    normalized_text = " ".join(compacted.extracted_text.split())
    for exp in experiences:
        assert exp.role in normalized_text
        assert exp.organization in normalized_text
    for proj in projects:
        assert proj.name in normalized_text
    for marker in (
        "5,000+ lifetime downloads",
        "outperforming public baselines",
        "attention, and transformers",
        "Most Socially Beneficial Solution",
        "cutting p95 dashboard latency by 62%",
        "blue-green cluster upgrades",
        "twelve graduate researchers",
        "p99 inference latency",
        "Hawkes-process limit order book",
    ):
        assert marker in normalized_text

    ats = check_pdf_ats_parseability(
        compacted_pdf,
        expected_name="Henrik Solheim",
        expected_email="henrik.solheim@example.org",
        expected_sections=(
            "Profile",
            "Experience",
            "Publications",
            "Education",
            "Projects",
            "Skills",
            "Additional",
        ),
        max_pages=1,
    )
    assert ats.passed is True
    assert ats.has_soft_hyphens is False
    assert ats.has_replacement_chars is False


def test_cover_letter_paragraphs_have_visible_space_in_the_pdf(tmp_path: Path) -> None:
    letter = _sample_cover_letter().model_copy(
        update={
            "paragraphs": ("Alpha " + "analysis " * 35 + "Omega", "Beta", "Gamma"),
        }
    )
    pdf = tmp_path / "paragraphs.pdf"
    render_cover_letter_pdf(letter, pdf)
    positions = {}

    def record_position(text, cm, tm, font, size):
        if text.strip() in {"Alpha", "Omega", "Beta", "Gamma", "analysis"}:
            positions.setdefault(text.strip(), set()).add(round(cm[5] + tm[5], 2))

    PdfReader(pdf).pages[0].extract_text(visitor_text=record_position)
    lines = sorted(positions["analysis"], reverse=True)
    leading = lines[0] - lines[1]
    # The next paragraph needs materially more vertical space than a wrapped line.
    assert min(positions["Omega"]) - max(positions["Beta"]) > 1.5 * leading
    assert min(positions["Beta"]) - max(positions["Gamma"]) > 1.5 * leading


def test_render_cover_letter_pdf_and_compaction(tmp_path: Path) -> None:
    cl = _sample_cover_letter()
    out_pdf = tmp_path / "cover_letter.pdf"

    result = render_cover_letter_pdf(cl, out_pdf)

    assert result.page_count == 1
    assert result.compacted is False
    assert "Fjord Quant Partners" in result.extracted_text
    assert "Junior Quantitative Researcher" in result.extracted_text
    assert "Dear Hiring Team," in result.extracted_text

    ats = check_pdf_ats_parseability(
        out_pdf,
        expected_name="Ada Lindholm",
        expected_email="ada.lindholm@example.org",
        max_pages=1,
    )
    assert ats.passed is True

    # Test signature fallback to candidate name when signature_name is empty and special chars.
    cl_fallback = RenderCoverLetterData(
        name="Maja Østergård",
        email="maja@example.org",
        recipient_company="C++ & C# Research AS",
        recipient_role="Quant Dev ($120k)",
        paragraphs=("Excited to apply for #1 role in Tromsø using .NET & Python.",),
        signature_name="",
    )
    fallback_pdf = tmp_path / "cover_letter_fallback.pdf"
    res2 = render_cover_letter_pdf(cl_fallback, fallback_pdf)
    assert res2.page_count == 1
    assert "Maja Østergård" in res2.extracted_text
    assert "C++ & C# Research AS" in res2.extracted_text

    # Test mild overflow compaction on cover letter.
    para = (
        "Throughout my graduate research and software engineering internships, I have built "
        "end-to-end machine learning systems, statistical evaluation harnesses, and scalable data "
        "infrastructure in Python, SQL, and C++ for demanding production environments."
    )
    long_cl = RenderCoverLetterData(
        name="Ada Lindholm",
        location="Oslo, Norway",
        phone="+47 900 00 123",
        email="ada.lindholm@example.org",
        date_str="10 December 2026",
        recipient_company="Fjord Quant Partners",
        recipient_role="Quantitative Researcher",
        paragraphs=tuple(f"Paragraph {idx}: {para} {para}" for idx in range(1, 9)),
    )
    uncompacted_cl = render_cover_letter_pdf(long_cl, tmp_path / "cl_wide.pdf", max_pages=3)
    assert uncompacted_cl.page_count == 2
    compacted_cl = render_cover_letter_pdf(long_cl, tmp_path / "cl_fit.pdf", max_pages=1)
    assert compacted_cl.compacted is True
    assert compacted_cl.compaction_steps[0].startswith("typographic_fit:")
    assert compacted_cl.fill_ratio is not None and 0.0 < compacted_cl.fill_ratio <= 1.0
    assert compacted_cl.font_size_pt is not None and compacted_cl.font_size_pt < 10.8
    assert compacted_cl.page_count == 1


def test_rystad_cover_letter_dedupes_signature_adds_clickable_links_and_smart_quotes(
    tmp_path: Path,
) -> None:
    from pypdf import PdfReader

    cl = RenderCoverLetterData(
        name="Pavel Gulin",
        location="Oslo, Norway",
        phone="+47 465 50 837",
        email="p.gulin@icloud.com",
        linkedin="linkedin.com/in/pavel-gulin",
        github="github.com/dared22",
        date_str="18.12.2026",
        recipient_company="Rystad Energy",
        recipient_role="Data Scientist",
        subject_line="Application for Data Scientist",
        salutation="",
        paragraphs=('The project was awarded "Most Socially Beneficial Solution" among 16 teams.',),
        sign_off="Best regards,\nPavel Gulin",
        signature_name="Pavel Gulin",
    )
    cl_pdf = tmp_path / "rystad_cl.pdf"
    res = render_cover_letter_pdf(cl, cl_pdf)
    assert res.page_count == 1
    assert "Application for Data Scientist" in res.extracted_text
    assert "“Most Socially Beneficial Solution”" in res.extracted_text
    # Candidate name appears once in header + once in signature (never duplicated in signature!)
    assert res.extracted_text.count("Pavel Gulin") == 2

    # Standalone, inline, and punctuated duplicate signatures are deduplicated both in renderer and direct Typst
    import json

    import typst

    from job_crawler.documents import DEFAULT_COVER_LETTER_TEMPLATE
    from job_crawler.documents.ats_check import extract_pdf_bytes_text

    for idx, variant in enumerate(
        (
            "Best regards, Pavel Gulin",
            "Best regards, Pavel Gulin.",
            "Sincerely,\nPavel Gulin.",
            "Med vennlig hilsen Pavel Gulin!",
        )
    ):
        variant_cl = cl.model_copy(update={"sign_off": variant})
        rendered = render_cover_letter_pdf(variant_cl, tmp_path / f"rystad_sig_{idx}.pdf")
        assert rendered.extracted_text.count("Pavel Gulin") == 2, (
            f"Renderer duplicated name for {variant!r}"
        )

        raw_pdf = typst.compile(
            str(DEFAULT_COVER_LETTER_TEMPLATE),
            root=str(DEFAULT_COVER_LETTER_TEMPLATE.parent),
            sys_inputs={
                "data": json.dumps(variant_cl.model_dump(mode="json")),
                "compact_level": "0",
            },
        )
        raw_text, _ = extract_pdf_bytes_text(raw_pdf)
        assert raw_text.count("Pavel Gulin") == 2, f"Typst template duplicated name for {variant!r}"

    reader = PdfReader(cl_pdf)
    uris = [
        annot.get_object()["/A"]["/URI"]
        for annot in (reader.pages[0].get("/Annots") or [])
        if "/A" in annot.get_object() and "/URI" in annot.get_object()["/A"]
    ]
    assert "mailto:p.gulin@icloud.com" in uris
    assert "https://linkedin.com/in/pavel-gulin" in uris
    assert "https://github.com/dared22" in uris

    # CV also renders clickable contact links and smart quotes
    cv = _sample_cv()
    cv_pdf = tmp_path / "polished_cv.pdf"
    cv_res = render_cv_pdf(cv, cv_pdf)
    assert cv_res.page_count == 1
    cv_reader = PdfReader(cv_pdf)
    cv_uris = [
        annot.get_object()["/A"]["/URI"]
        for annot in (cv_reader.pages[0].get("/Annots") or [])
        if "/A" in annot.get_object() and "/URI" in annot.get_object()["/A"]
    ]
    assert any(u.startswith("mailto:") for u in cv_uris)
    assert any("linkedin.com" in u for u in cv_uris)


def test_renderer_error_handling_and_validation(tmp_path: Path) -> None:
    cv = _sample_cv()

    with pytest.raises(ValueError, match="max_pages"):
        render_cv_pdf(cv, tmp_path / "bad.pdf", max_pages=0)

    with pytest.raises(ValueError, match="max_pages"):
        render_cover_letter_pdf(_sample_cover_letter(), tmp_path / "bad_cl.pdf", max_pages=True)  # type: ignore[arg-type]

    with pytest.raises(DocumentRenderError, match="template not found"):
        render_cv_pdf(cv, tmp_path / "missing_tpl.pdf", template_path=tmp_path / "nope.typ")

    broken_tpl = tmp_path / "broken.typ"
    broken_tpl.write_text("#let x = (\n", encoding="utf-8")
    target = tmp_path / "should_not_exist.pdf"
    with pytest.raises(DocumentRenderError, match="Typst compilation failed"):
        render_cv_pdf(cv, target, template_path=broken_tpl)
    assert not target.exists()


def test_ats_check_detects_failures_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_pdf = tmp_path / "cv.pdf"
    render_cv_pdf(_sample_cv(), out_pdf)

    bad = check_pdf_ats_parseability(
        out_pdf,
        expected_name="Wrong Person",
        expected_email="wrong@example.org",
        expected_sections=("Experience", "Awards"),
        max_pages=1,
    )
    assert bad.passed is False
    assert bad.found_name is False
    assert bad.found_email is False
    assert bad.found_sections == ("Experience",)
    assert bad.missing_sections == ("Awards",)
    assert len(bad.issues) == 3

    # Verify soft hyphen and replacement char detection.
    monkeypatch.setattr(
        "job_crawler.documents.ats_check.extract_pdf_text",
        lambda _p: (
            "Ada Lindholm\nada.lindholm@example.org\nExperi\u00adence\nBroken\ufffdChar",
            2,
        ),
    )
    flagged = check_pdf_ats_parseability(
        out_pdf,
        expected_name="Ada Lindholm",
        expected_email="ada.lindholm@example.org",
        expected_sections=("Experience",),
        max_pages=1,
    )
    assert flagged.passed is False
    assert flagged.page_count == 2
    assert flagged.has_soft_hyphens is True
    assert flagged.has_replacement_chars is True
    assert any("soft-hyphen" in issue for issue in flagged.issues)
    assert any("replacement" in issue for issue in flagged.issues)
    assert any("exceeding max_pages=1" in issue for issue in flagged.issues)

    with pytest.raises(FileNotFoundError):
        extract_pdf_text(tmp_path / "does_not_exist.pdf")

    bad_pdf = tmp_path / "not_a_pdf.pdf"
    bad_pdf.write_bytes(b"not a pdf at all")
    with pytest.raises(ValueError, match="valid PDF"):
        extract_pdf_text(bad_pdf)


def test_keyword_coverage_tech_symbols_aliases_and_weighting() -> None:
    cv_text = (
        "Experienced in C++, C#, .NET, Python, R, scikit-learn, and CI/CD pipelines. "
        "Trained Torch models with HF tokenizers, ran A/B testing experiments, "
        "and deployed services backed by Postgres on K8s. Portfolio at myblog.net. "
        "Also worked with JavaScript and PostgreSQL."
    )

    report = compute_keyword_coverage(
        cv_text,
        must_have=(
            "C++",
            "C#",
            ".NET",
            "scikit-learn",
            "CI/CD",
            "A/B testing",
            "PyTorch",  # matched via Torch alias
            "PostgreSQL",  # matched directly & via Postgres
            "Kubernetes",  # matched via K8s alias
            "Hugging Face",  # matched via HF alias
            "Rust",  # missing, in dossier -> reframeable
            "CUDA",  # missing, not in dossier -> true gap
        ),
        nice_to_have=(
            "R",
            "C",  # must NOT falsely match C++ or C#
            "Java",  # must NOT falsely match JavaScript
            "FastAPI",  # missing, in dossier -> reframeable
            "Scala",  # missing, not in dossier -> true gap
        ),
        dossier_skills=("Rust", "Fast API", "Go"),
        alias_map={"FastAPI": ("Fast API",)},
    )

    assert isinstance(report, KeywordCoverageReport)
    assert report.must_have_total == 12
    assert report.nice_to_have_total == 5
    assert set(report.covered_must_have) == {
        "C++",
        "C#",
        ".NET",
        "scikit-learn",
        "CI/CD",
        "A/B testing",
        "PyTorch",
        "PostgreSQL",
        "Kubernetes",
        "Hugging Face",
    }
    assert report.missing_must_have == ("Rust", "CUDA")
    assert report.covered_nice_to_have == ("R",)
    assert report.missing_nice_to_have == ("C", "Java", "FastAPI", "Scala")
    assert report.reframeable_in_dossier == ("Rust", "FastAPI")
    assert report.true_gaps == ("CUDA", "C", "Java", "Scala")

    expected_must = round((10 / 12) * 100.0, 2)
    expected_weighted = round((0.65 * (10 / 12) + 0.35 * (1 / 5)) * 100.0, 2)
    assert report.must_have_coverage == expected_must
    assert report.weighted_score == expected_weighted


def test_keyword_coverage_boundary_and_edge_cases() -> None:
    # ".NET" must NOT match domain names like "example.net".
    url_only = compute_keyword_coverage(
        "Visit my portfolio at https://example.net and read about JavaScript and NoSQL.",
        must_have=(".NET", "Java", "SQL"),
    )
    assert url_only.covered_must_have == ()
    assert url_only.missing_must_have == (".NET", "Java", "SQL")
    assert url_only.weighted_score == 0.0
    assert url_only.must_have_coverage == 0.0

    # Both empty -> 100.0.
    empty = compute_keyword_coverage("Some CV text", must_have=(), nice_to_have=())
    assert empty.weighted_score == 100.0
    assert empty.must_have_coverage == 100.0

    # Only must_have -> 100% weight on must_have.
    must_only = compute_keyword_coverage("Python and PyTorch", must_have=("Python", "Rust"))
    assert must_only.weighted_score == 50.0
    assert must_only.must_have_coverage == 50.0

    # Only nice_to_have -> 100% weight on nice_to_have.
    nice_only = compute_keyword_coverage(
        "Built with K8s", must_have=(), nice_to_have=("Kubernetes", "Terraform")
    )
    assert nice_only.weighted_score == 50.0
    assert nice_only.must_have_coverage == 100.0

    # Bidirectional alias in dossier reframing: CV misses "Kubernetes", dossier has "K8s".
    reframe = compute_keyword_coverage(
        "Built Python APIs",
        must_have=("Python", "Kubernetes"),
        dossier_skills=("K8s",),
    )
    assert reframe.missing_must_have == ("Kubernetes",)
    assert reframe.reframeable_in_dossier == ("Kubernetes",)
    assert reframe.true_gaps == ()

    # Multi-word keyword split across a PDF line break still matches.
    multiline = compute_keyword_coverage(
        "Experience with Hugging\nFace and A/B\ntesting.",
        must_have=("Hugging Face", "A/B testing"),
    )
    assert multiline.covered_must_have == ("Hugging Face", "A/B testing")
    assert multiline.weighted_score == 100.0

    # Adjacent dossier skill items must not concatenate to form a false multi-word match.
    no_cross_skill = compute_keyword_coverage(
        "General software background.",
        must_have=("Learning Python",),
        dossier_skills=("Machine Learning", "Python"),
    )
    assert no_cross_skill.reframeable_in_dossier == ()
    assert no_cross_skill.true_gaps == ("Learning Python",)


def test_renderers_refuse_to_publish_over_limit_and_preserve_existing_output(
    tmp_path: Path,
) -> None:
    filler = (
        "Long-form quantitative research narrative covering models, data, and evaluation. " * 30
    )
    huge_cv = RenderCVData(
        name="Ada Lindholm",
        email="ada.lindholm@example.org",
        profile_summary=filler * 8,
        experiences=(
            RenderExperience(
                role="Analyst",
                organization="Fjord Systems",
                bullets=(RenderBullet(id="only", text="Single visible bullet."),),
            ),
        ),
    )
    cv_target = tmp_path / "existing_cv.pdf"
    cv_target.write_bytes(b"previous-cv")
    with pytest.raises(DocumentRenderError, match="exceeding max_pages=1"):
        render_cv_pdf(huge_cv, cv_target, max_pages=1)
    assert cv_target.read_bytes() == b"previous-cv"

    huge_cl = RenderCoverLetterData(
        name="Ada Lindholm",
        email="ada.lindholm@example.org",
        paragraphs=tuple(filler for _ in range(6)),
    )
    cl_target = tmp_path / "existing_cl.pdf"
    cl_target.write_bytes(b"previous-cl")
    with pytest.raises(DocumentRenderError, match="exceeding max_pages=1"):
        render_cover_letter_pdf(huge_cl, cl_target, max_pages=1)
    assert cl_target.read_bytes() == b"previous-cl"


def test_renderer_ignores_whitespace_only_bullets_without_dropping_visible_bullets(
    tmp_path: Path,
) -> None:
    cv = RenderCVData(
        name="Ada Lindholm",
        email="ada@example.org",
        experiences=(
            RenderExperience(
                role="Analyst",
                organization="Fjord Systems",
                dates="2025 - 2026",
                bullets=(
                    RenderBullet(id="visible", text="Shipped a pricing engine.", priority=1),
                    RenderBullet(id="blank", text="   ", priority=9),
                    RenderBullet(id="second", text="Cut query latency by 40%.", priority=3),
                ),
            ),
        ),
    )
    out_pdf = tmp_path / "whitespace_bullets.pdf"
    result = render_cv_pdf(cv, out_pdf, max_pages=1)
    assert result.page_count == 1
    assert "Shipped a pricing engine." in result.extracted_text
    assert "Cut query latency by 40%." in result.extracted_text
    # Exactly two bullet markers rendered (blank bullet filtered out by template).
    assert result.extracted_text.count("•") == 2


def test_sparse_cv_expands_typography_for_higher_vertical_fill(tmp_path: Path) -> None:
    import json

    import typst

    from job_crawler.documents import DEFAULT_CV_TEMPLATE
    from job_crawler.documents.renderer import _measure_svg_fill_ratio

    sparse_cv = _sample_cv()
    baseline_svg = typst.compile(
        str(DEFAULT_CV_TEMPLATE),
        root=str(DEFAULT_CV_TEMPLATE.parent),
        format="svg",
        sys_inputs={"data": json.dumps(sparse_cv.model_dump(mode="json")), "compact_level": "0"},
    )
    assert isinstance(baseline_svg, bytes)
    baseline_fill = _measure_svg_fill_ratio(baseline_svg, margin_y_in=0.53)

    out_pdf = tmp_path / "sparse_expanded.pdf"
    result = render_cv_pdf(sparse_cv, out_pdf, max_pages=1)

    assert result.page_count == 1
    assert result.compacted is False
    assert result.compaction_steps == ()
    assert result.font_size_pt is not None and result.font_size_pt > 10.0
    assert result.fill_ratio is not None and result.fill_ratio > baseline_fill + 0.10
    assert result.fill_ratio <= 0.96

    ats = check_pdf_ats_parseability(
        out_pdf,
        expected_name="Ada Lindholm",
        expected_email="ada.lindholm@example.org",
        expected_sections=(
            "Profile",
            "Experience",
            "Publications",
            "Education",
            "Projects",
            "Skills",
            "Additional",
        ),
        max_pages=1,
    )
    assert ats.passed is True


def test_extreme_impossible_cv_raises_without_writing_multipage_pdf(tmp_path: Path) -> None:
    many_experiences = tuple(
        RenderExperience(
            role=f"Quantitative Researcher {i}",
            organization=f"Nordic Systematic Fund {i}",
            location="Oslo",
            dates=f"200{i % 10} - 201{i % 10}",
            bullets=(
                RenderBullet(
                    id=f"exp-{i}-1",
                    text=(
                        f"Led research track {i} designing multi-horizon forecasting pipelines, "
                        "transaction-cost models, and execution simulators in Python and C++."
                    ),
                    priority=1,
                ),
                RenderBullet(
                    id=f"exp-{i}-2",
                    text=(
                        f"Deployed low-latency feature stores and automated backtesting infrastructure "
                        f"for desk {i} supporting production risk analytics across regional trading desks."
                    ),
                    priority=2,
                ),
                RenderBullet(
                    id=f"exp-{i}-3",
                    text=(
                        f"Collaborated with quantitative engineers on desk {i} to validate portfolio "
                        "optimization constraints, intraday liquidity telemetry, and real-time stress tests."
                    ),
                    priority=3,
                ),
            ),
        )
        for i in range(1, 26)
    )
    impossible_cv = RenderCVData(
        name="Ada Lindholm",
        email="ada.lindholm@example.org",
        experiences=many_experiences,
    )
    target = tmp_path / "impossible.pdf"
    with pytest.raises(DocumentRenderError, match="exceeding max_pages=1"):
        render_cv_pdf(impossible_cv, target, max_pages=1)
    assert not target.exists()


def test_cv_template_accepts_continuous_parameters_and_compact_level_fallback() -> None:
    import json

    import typst

    from job_crawler.documents import DEFAULT_CV_TEMPLATE
    from job_crawler.documents.renderer import _measure_svg_fill_ratio

    payload_json = json.dumps(_sample_cv().model_dump(mode="json"))

    legacy_0 = typst.compile(
        str(DEFAULT_CV_TEMPLATE),
        root=str(DEFAULT_CV_TEMPLATE.parent),
        format="svg",
        sys_inputs={"data": payload_json, "compact_level": "0"},
    )
    legacy_2 = typst.compile(
        str(DEFAULT_CV_TEMPLATE),
        root=str(DEFAULT_CV_TEMPLATE.parent),
        format="svg",
        sys_inputs={"data": payload_json, "compact_level": "2"},
    )
    spacious = typst.compile(
        str(DEFAULT_CV_TEMPLATE),
        root=str(DEFAULT_CV_TEMPLATE.parent),
        format="svg",
        sys_inputs={
            "data": payload_json,
            "font_size_pt": "11.0",
            "leading_em": "0.78",
            "section_gap_pt": "14.0",
            "entry_gap_pt": "10.0",
            "bullet_gap_pt": "6.0",
            "margin_y_in": "0.70",
            "margin_x_in": "0.68",
        },
    )
    tight = typst.compile(
        str(DEFAULT_CV_TEMPLATE),
        root=str(DEFAULT_CV_TEMPLATE.parent),
        format="svg",
        sys_inputs={
            "data": payload_json,
            "font_size_pt": "8.4",
            "leading_em": "0.42",
            "section_gap_pt": "5.0",
            "entry_gap_pt": "3.0",
            "bullet_gap_pt": "1.5",
            "margin_y_in": "0.38",
            "margin_x_in": "0.48",
        },
    )
    assert all(isinstance(svg, bytes) for svg in (legacy_0, legacy_2, spacious, tight))
    fill_tight = _measure_svg_fill_ratio(tight, margin_y_in=0.38)
    fill_legacy_2 = _measure_svg_fill_ratio(legacy_2, margin_y_in=0.38)
    fill_legacy_0 = _measure_svg_fill_ratio(legacy_0, margin_y_in=0.53)
    fill_spacious = _measure_svg_fill_ratio(spacious, margin_y_in=0.70)
    assert fill_tight < fill_legacy_2 < fill_legacy_0 < fill_spacious


def test_svg_fill_ratio_measures_exact_glyph_and_path_bounds_under_transforms() -> None:
    import json

    import typst

    from job_crawler.documents import DEFAULT_CV_TEMPLATE
    from job_crawler.documents.renderer import _measure_svg_fill_ratio

    # 1. Transformed & vertically scaled glyph group with descender near page bottom:
    #    margin_y = 0.5in = 36pt, viewBox height = 840pt -> printable_height = 768pt.
    #    Symbol local y in [-12, 10]; group translate(40, 700) scale(1, -2.5) -> page y in [675, 730].
    scaled_glyph_svg = (
        b'<svg viewBox="0 0 600 840" xmlns="http://www.w3.org/2000/svg" '
        b'xmlns:xlink="http://www.w3.org/1999/xlink">'
        b'<path fill="#ffffff" d="M 0 0v 840h 600v -840Z"/>'
        b'<defs><symbol id="g_desc"><path d="M 0 0m 0 -12v 22h 8v -22Z"/></symbol></defs>'
        b'<g transform="translate(40 700) scale(1 -2.5)"><use xlink:href="#g_desc" x="0" y="0"/></g>'
        b"</svg>"
    )
    expected_scaled_glyph = round((730.0 - 36.0) / 768.0, 4)
    assert _measure_svg_fill_ratio(scaled_glyph_svg, margin_y_in=0.5) == pytest.approx(
        expected_scaled_glyph, abs=1e-4
    )

    # 2. Positively scaled glyph group near page bottom (y in [0, 18] scaled 3x -> bottom at 754pt).
    pos_scaled_svg = (
        b'<svg viewBox="0 0 600 840" xmlns="http://www.w3.org/2000/svg">'
        b'<path fill="#ffffff" d="M 0 0v 840h 600v -840Z"/>'
        b'<defs><symbol id="g_tall"><path d="M 0 0L 10 0L 10 18L 0 18Z"/></symbol></defs>'
        b'<g transform="translate(40 700) scale(1 3)"><use href="#g_tall" x="0" y="0"/></g>'
        b"</svg>"
    )
    expected_pos_scaled = round((754.0 - 36.0) / 768.0, 4)
    assert _measure_svg_fill_ratio(pos_scaled_svg, margin_y_in=0.5) == pytest.approx(
        expected_pos_scaled, abs=1e-4
    )

    # 3. Non-background vertical path extending well below its group's translate origin (680 + 95 = 775pt).
    vertical_path_svg = (
        b'<svg viewBox="0 0 600 840" xmlns="http://www.w3.org/2000/svg">'
        b'<path fill="#ffffff" d="M 0 0v 840h 600v -840Z"/>'
        b'<g transform="translate(50 680)"><path fill="#000000" d="M 0 0L 100 0L 100 95L 0 95Z"/></g>'
        b"</svg>"
    )
    expected_path = round((775.0 - 36.0) / 768.0, 4)
    assert _measure_svg_fill_ratio(vertical_path_svg, margin_y_in=0.5) == pytest.approx(
        expected_path, abs=1e-4
    )

    # 4. Real Typst SVG with bottom descenders ('g', 'p', 'q', 'y') measures beyond bare glyph baseline.
    descender_cv = _sample_cv().model_copy(update={"additional": "Typography check: gypqjy."})
    real_svg = typst.compile(
        str(DEFAULT_CV_TEMPLATE),
        root=str(DEFAULT_CV_TEMPLATE.parent),
        format="svg",
        sys_inputs={"data": json.dumps(descender_cv.model_dump(mode="json")), "compact_level": "0"},
    )
    assert isinstance(real_svg, bytes)
    _, baseline_max_y = _svg_max_glyph_bounds(real_svg.decode())
    margin_y_pt = 0.53 * 72.0
    baseline_only_fill = round(
        (baseline_max_y - margin_y_pt) / (841.88976378 - 2.0 * margin_y_pt), 4
    )
    measured_fill = _measure_svg_fill_ratio(real_svg, margin_y_in=0.53)
    assert measured_fill > baseline_only_fill
    assert measured_fill == pytest.approx(baseline_only_fill, abs=0.01)


def test_ats_name_and_email_require_exact_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "placeholder.pdf"
    monkeypatch.setattr(
        "job_crawler.documents.ats_check.extract_pdf_text",
        lambda _p: ("Ada Lindholmer\nContact: old-ada.lindholm@example.org.invalid\nExperience", 1),
    )
    check = check_pdf_ats_parseability(
        pdf, expected_name="Ada Lindholm", expected_email="ada.lindholm@example.org"
    )
    assert check.found_name is False
    assert check.found_email is False
    assert check.passed is False

    monkeypatch.setattr(
        "job_crawler.documents.ats_check.extract_pdf_text",
        lambda _p: ("Ada\nLindholm\nOslo | ADA.Lindholm@example.org.\nExperience", 1),
    )
    ok = check_pdf_ats_parseability(
        pdf, expected_name="Ada Lindholm", expected_email="ada.lindholm@example.org"
    )
    assert ok.found_name is True
    assert ok.found_email is True
    assert ok.passed is True


def test_keyword_coverage_unicode_boundaries_and_alias_dedup() -> None:
    unicode_report = compute_keyword_coverage(
        "Erfaring med Rør og ventilasjon i Tromsø.",
        must_have=("R",),
        dossier_skills=("Rørlegger",),
    )
    assert unicode_report.covered_must_have == ()
    assert unicode_report.true_gaps == ("R",)
    assert unicode_report.reframeable_in_dossier == ()

    # Default alias duplicates across tiers count once, with must-have precedence.
    torch_report = compute_keyword_coverage(
        "Trained Torch models.",
        must_have=("PyTorch", "CUDA"),
        nice_to_have=("Torch",),
    )
    assert torch_report.must_have_total == 2
    assert torch_report.nice_to_have_total == 0
    assert torch_report.weighted_score == 50.0

    # Default alias duplicates within one tier count once (first spelling kept).
    within_tier = compute_keyword_coverage("Ran on K8s.", must_have=("Kubernetes", "k8s", "Docker"))
    assert within_tier.must_have_total == 2
    assert within_tier.covered_must_have == ("Kubernetes",)
    assert within_tier.missing_must_have == ("Docker",)

    # Custom alias duplicates also collapse.
    custom = compute_keyword_coverage(
        "Built services with Fast API.",
        must_have=("FastAPI",),
        nice_to_have=("Fast API", "Redis"),
        alias_map={"FastAPI": ("Fast API",)},
    )
    assert custom.must_have_total == 1
    assert custom.covered_must_have == ("FastAPI",)
    assert custom.nice_to_have_total == 1
    assert custom.missing_nice_to_have == ("Redis",)


def test_ats_identity_hyphen_apostrophe_and_combining_mark_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "placeholder.pdf"

    def _check(text: str, name: str, email: str) -> ATSParseCheck:
        monkeypatch.setattr(
            "job_crawler.documents.ats_check.extract_pdf_text", lambda _p: (text, 1)
        )
        return check_pdf_ats_parseability(pdf, expected_name=name, expected_email=email)

    impostor = _check("Ada Lindholm-Sørensen\nO'ada@example.org", "Ada Lindholm", "ada@example.org")
    assert impostor.found_name is False
    assert impostor.found_email is False

    prefixed = _check("O'Ada Lindholm\nada@example.org", "Ada Lindholm", "ada@example.org")
    assert prefixed.found_name is False
    assert prefixed.found_email is True

    apostrophe = _check(
        "Ada O'Neill-Berg\nOslo | 'ada.o'neill@example.org'",
        "Ada O'Neill-Berg",
        "ada.o'neill@example.org",
    )
    assert apostrophe.found_name is True
    assert apostrophe.found_email is True
    assert apostrophe.passed is True

    # Combining marks (e.g. Devanagari vowel signs) are part of the word in CV text and dossier entries.
    devanagari = compute_keyword_coverage(
        "\u0915\u093e", must_have=("\u0915",), dossier_skills=("\u0915\u093e",)
    )
    assert devanagari.covered_must_have == ()
    assert devanagari.true_gaps == ("\u0915",)
    decomposed = compute_keyword_coverage("Ro\u0308r", must_have=("Ro",))
    assert decomposed.covered_must_have == ()

    # Unquoted leading apostrophe in email local part is preserved (neither stripped to match another
    # address nor broken when matching itself).
    leading_ap_mismatch = _check(
        "Ada Lindholm\n'ada@example.org", "Ada Lindholm", "ada@example.org"
    )
    assert leading_ap_mismatch.found_email is False
    leading_ap_exact = _check("Ada Lindholm\n'ada@example.org", "Ada Lindholm", "'ada@example.org")
    assert leading_ap_exact.found_email is True
    assert leading_ap_exact.passed is True

    # Underscore-delimited fragments (e.g. inside an email handle) must not satisfy expected_name.
    underscore_only = _check("ada_lindholm@example.org", "Ada", "ada_lindholm@example.org")
    assert underscore_only.found_name is False
    assert underscore_only.found_email is True
    assert underscore_only.passed is False

    # Dotted email fragments must not satisfy expected_name, an email between name tokens cannot bridge a
    # name match, pipes inside email local parts are preserved, and hyphen-wrapped names still match.
    dotted_email_only = _check("ada.lindholm@example.org", "Ada", "ada.lindholm@example.org")
    assert dotted_email_only.found_name is False
    assert dotted_email_only.found_email is True
    bridged = _check("Ada ada@example.org Lindholm", "Ada Lindholm", "ada@example.org")
    assert bridged.found_name is False
    assert bridged.passed is False
    pipe_email = _check(
        "Ada Lindholm\nOslo  |  ada|jobs@example.org", "Ada Lindholm", "ada|jobs@example.org"
    )
    assert pipe_email.found_name is True
    assert pipe_email.found_email is True
    assert pipe_email.passed is True
    wrapped_name = _check(
        "Ada Nord-\nHansen\nada@example.org", "Ada Nord-Hansen", "ada@example.org"
    )
    assert wrapped_name.found_name is True
    assert wrapped_name.passed is True

    # Bracketed IP email literals require a clean token boundary and accept paired curly quotes.
    bracket_tail = _check("Ada Lindholm\nada@[192.0.2.1]draft", "Ada Lindholm", "ada@[192.0.2.1]")
    assert bracket_tail.found_email is False
    bracket_quoted = _check(
        "Ada Lindholm\n\u201cada@[192.0.2.1]\u201d", "Ada Lindholm", "ada@[192.0.2.1]"
    )
    assert bracket_quoted.found_email is True
    assert bracket_quoted.passed is True

    # Nonbreaking hyphen in both expected and extracted candidate names must match verbatim.
    nb_hyphen_name = _check(
        "Ada Lindholm\u2011Berg\nada@example.org", "Ada Lindholm\u2011Berg", "ada@example.org"
    )
    assert nb_hyphen_name.found_name is True
    assert nb_hyphen_name.passed is True


def test_keyword_compound_fragments_and_multichar_casefold() -> None:
    # Punctuated compounds (including nonbreaking hyphens) and filenames must not falsely credit standalone skills.
    compounds = compute_keyword_coverage(
        "Built Objective-C and Objective\u2011C apps for R&D teams, go-to-market planning, and config.js files.",
        must_have=("C", "R", "JavaScript", "Go"),
        dossier_skills=(
            "Objective-C",
            "Objective\u2011C",
            "R&D",
            "go-to-market planning",
            "config.js",
        ),
    )
    assert compounds.covered_must_have == ()
    assert compounds.reframeable_in_dossier == ()
    assert compounds.true_gaps == ("C", "R", "JavaScript", "Go")

    # Explicit skills (including single-char R) with descriptive suffixes match in both CV text and dossier entries.
    descriptive = compute_keyword_coverage(
        "Built R-based analysis, Python-based pipelines, and a C++-powered simulator.",
        must_have=("R", "Python", "C++", "Docker"),
        dossier_skills=("Docker-native deployments", "R-based econometrics"),
    )
    assert descriptive.covered_must_have == ("R", "Python", "C++")
    assert descriptive.reframeable_in_dossier == ("Docker",)

    # Standalone skills before sentence punctuation still match cleanly.
    standalone = compute_keyword_coverage(
        "Proficient in C, R. Also wrote JS.",
        must_have=("C", "R", "JavaScript"),
    )
    assert standalone.covered_must_have == ("C", "R", "JavaScript")
    assert standalone.weighted_score == 100.0

    # Multi-character Unicode case folding (ß <-> ss) works consistently with and without aliases.
    fold_direct = compute_keyword_coverage("Worked on Straße analytics.", must_have=("Strasse",))
    assert fold_direct.covered_must_have == ("Strasse",)
    fold_alias = compute_keyword_coverage(
        "Worked on Straße analytics.",
        must_have=("StreetNet",),
        alias_map={"StreetNet": ("Straße",)},
    )
    assert fold_alias.covered_must_have == ("StreetNet",)

    # PDF line wraps after visible hyphens (including tech symbols like C++-\nbased) preserve full
    # hyphenated keywords and block fragment false positives.
    wrapped_kw = compute_keyword_coverage(
        "Built low-\nlatency pipelines, Objective-\nC apps, and C++-\nbased engines.",
        must_have=("low-latency", "Objective-C", "C++-based", "C", "based"),
    )
    assert wrapped_kw.covered_must_have == ("low-latency", "Objective-C", "C++-based")
    assert wrapped_kw.missing_must_have == ("C", "based")

    # Dotted numeric version continuations match their version family while rejecting different versions,
    # numeric filenames (report3.1.csv, report3.1-backup.csv, report3.1..csv), and alphanumeric tails (OAuth 2.0draft).
    versions = compute_keyword_coverage(
        "Developed with Python 3.12 and OAuth 2.0, edited config.js, report3.1.csv, report3.1-backup.csv, and report3.1..csv.",
        must_have=("Python 3", "OAuth 2", "Python 2", "JavaScript", "report3"),
        dossier_skills=(
            "Python 3.11",
            "OAuth 2.0draft",
            "report3.1.csv",
            "report3.1-backup.csv",
            "report3.1..csv",
        ),
    )
    assert versions.covered_must_have == ("Python 3", "OAuth 2")
    assert versions.missing_must_have == ("Python 2", "JavaScript", "report3")
    assert versions.reframeable_in_dossier == ()
    assert versions.true_gaps == ("Python 2", "JavaScript", "report3")

    draft_only = compute_keyword_coverage(
        "Draft spec for OAuth 2.0draft.",
        must_have=("OAuth 2",),
        dossier_skills=("OAuth 2.0draft",),
    )
    assert draft_only.covered_must_have == ()
    assert draft_only.reframeable_in_dossier == ()
    assert draft_only.true_gaps == ("OAuth 2",)

    # Email addresses (including bracketed IP domains) and hyphenated filenames yield no skill credit,
    # while pipe-delimited skills after an email and "SQL-based reporting" still match.
    email_and_file = compute_keyword_coverage(
        "Contact python@example.org or python@[192.0.2.1]. Maintained sql-based.csv, sql-based_export.csv, and sql-based..csv.",
        must_have=("Python", "SQL"),
        dossier_skills=(
            "python@example.org",
            "python@[192.0.2.1]",
            "sql-based.csv",
            "sql-based_export.csv",
            "sql-based..csv",
        ),
    )
    assert email_and_file.covered_must_have == ()
    assert email_and_file.reframeable_in_dossier == ()
    assert email_and_file.true_gaps == ("Python", "SQL")

    sql_and_pipe = compute_keyword_coverage(
        "ada@example.org|Python. Built SQL-based reporting.",
        must_have=("Python", "SQL"),
    )
    assert sql_and_pipe.covered_must_have == ("Python", "SQL")

    pipe_dossier = compute_keyword_coverage(
        "General background.",
        must_have=("Python",),
        dossier_skills=("ada@example.org|Python",),
    )
    assert pipe_dossier.reframeable_in_dossier == ("Python",)

    # Sentence-ending ASCII ellipsis after a descriptive suffix still credits the skill in CV and dossier.
    ellipsis_cv = compute_keyword_coverage("Is it SQL-based...", must_have=("SQL",))
    assert ellipsis_cv.covered_must_have == ("SQL",)
    ellipsis_dossier = compute_keyword_coverage(
        "General background.",
        must_have=("SQL",),
        dossier_skills=("Is it SQL-based...",),
    )
    assert ellipsis_dossier.reframeable_in_dossier == ("SQL",)

    # Unicode hyphen variants (e.g. nonbreaking hyphen \u2011) normalize consistently across CV, aliases, and dossier.
    unicode_hyphen = compute_keyword_coverage(
        "Built scikit\u2011learn models with CI\u2011CD pipelines.",
        must_have=("scikit-learn", "scikit\u2011learn", "CI/CD", "time-series"),
        dossier_skills=("time\u2011series forecasting",),
    )
    assert unicode_hyphen.must_have_total == 3  # scikit-learn and scikit\u2011learn deduplicated
    assert unicode_hyphen.covered_must_have == ("scikit-learn", "CI/CD")
    assert unicode_hyphen.reframeable_in_dossier == ("time-series",)
    assert unicode_hyphen.true_gaps == ()


def test_public_apis_reject_bare_string_sequences(tmp_path: Path) -> None:
    cv_pdf = tmp_path / "cv.pdf"
    render_cv_pdf(_sample_cv(), cv_pdf)

    with pytest.raises(TypeError, match="expected_sections"):
        check_pdf_ats_parseability(
            cv_pdf,
            expected_name="Ada Lindholm",
            expected_email="ada.lindholm@example.org",
            expected_sections="Experience",
        )

    with pytest.raises(TypeError, match="must_have"):
        compute_keyword_coverage("Python", must_have="Python")

    with pytest.raises(TypeError, match="nice_to_have"):
        compute_keyword_coverage("Python", must_have=(), nice_to_have="Python")

    with pytest.raises(TypeError, match="dossier_skills"):
        compute_keyword_coverage("Python", must_have=("Rust",), dossier_skills="Rust")

    with pytest.raises(TypeError, match="alias_map"):
        compute_keyword_coverage("C", must_have=("Python",), alias_map={"Python": "CPython"})

    version_dossier = compute_keyword_coverage(
        "General backend engineering.",
        must_have=("Python 3", "OAuth 2"),
        dossier_skills=("Python 3.12", "OAuth 2.0"),
    )
    assert version_dossier.reframeable_in_dossier == ("Python 3", "OAuth 2")
    assert version_dossier.true_gaps == ()


def _svg_max_glyph_bounds(svg_text: str) -> tuple[float, float]:
    """Compute the maximum glyph (x, y) coordinates in page coordinates across SVG transforms and <use>."""
    import re
    import xml.etree.ElementTree as ET

    root = ET.fromstring(svg_text)
    max_x = 0.0
    max_y = 0.0

    def _walk(elem: ET.Element, ox: float, oy: float, sx: float, sy: float) -> None:
        nonlocal max_x, max_y
        transform = elem.attrib.get("transform", "")
        cx, cy, csx, csy = ox, oy, sx, sy
        for fn, args_str in re.findall(r"(translate|scale|matrix)\(([^)]+)\)", transform):
            nums = [
                float(n) for n in re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", args_str)
            ]
            if fn == "translate" and nums:
                cx += csx * nums[0]
                if len(nums) >= 2:
                    cy += csy * nums[1]
            elif fn == "scale" and nums:
                csx *= nums[0]
                csy *= nums[1] if len(nums) >= 2 else nums[0]
            elif fn == "matrix" and len(nums) >= 6:
                cx += csx * nums[4]
                cy += csy * nums[5]
                csx *= nums[0]
                csy *= nums[3]
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "use":
            gx = cx + csx * float(elem.attrib.get("x", "0"))
            gy = cy + csy * float(elem.attrib.get("y", "0"))
            if gx > max_x:
                max_x = gx
            if gy > max_y:
                max_y = gy
        for child in elem:
            _walk(child, cx, cy, csx, csy)

    _walk(root, 0.0, 0.0, 1.0, 1.0)
    return max_x, max_y


def _svg_max_glyph_x(svg_text: str) -> float:
    return _svg_max_glyph_bounds(svg_text)[0]


def test_long_unbroken_tokens_wrap_within_page_bounds_and_keep_email_intact(tmp_path: Path) -> None:
    import json

    import typst

    from job_crawler.documents import DEFAULT_COVER_LETTER_TEMPLATE, DEFAULT_CV_TEMPLATE

    unbroken = "W" * 200
    wide_short_name = "W" * 35  # wide at 18.5pt bold even though <= 35 chars
    long_date = "2020-2026 " * 10
    long_email = "a" * 200 + "@example.org"
    cv = RenderCVData(
        name=wide_short_name,
        location="Oslo, Norway (Greater Metropolitan Area)",
        phone="+47 900 00 123",
        email=long_email,
        website=unbroken,
        profile_summary=unbroken,
        experiences=(
            RenderExperience(
                role="Senior Quantitative Research Engineer " * 2,
                organization="Nordic Quantitative Systems AS",
                dates=long_date.strip(),
                bullets=(RenderBullet(id="b1", text="Delivered low-latency pricing models."),),
            ),
        ),
        skills=(RenderSkillGroup(category="Systems", items=(unbroken,)),),
    )
    cv_pdf = tmp_path / "long_token_cv.pdf"
    cv_res = render_cv_pdf(cv, cv_pdf)
    assert cv_res.page_count == 1
    assert "\u200b" not in cv_res.extracted_text
    assert "\u00ad" not in cv_res.extracted_text
    cv_ats = check_pdf_ats_parseability(
        cv_pdf, expected_name=wide_short_name, expected_email=long_email
    )
    assert cv_ats.found_name is True
    assert cv_ats.found_email is True
    assert cv_ats.passed is True

    cv_svg = typst.compile(
        str(DEFAULT_CV_TEMPLATE),
        root=str(DEFAULT_CV_TEMPLATE.parent),
        format="svg",
        sys_inputs={"data": json.dumps(cv.model_dump(mode="json")), "compact_level": "0"},
    ).decode()
    assert 0.0 < _svg_max_glyph_x(cv_svg) < 595.0
    # Oversized date moved to its own line below the title rather than overlapping it on the same row.
    title_lines = [
        idx
        for idx, ln in enumerate(cv_res.extracted_text.splitlines())
        if "Senior Quantitative Research" in ln
    ]
    date_lines = [
        idx for idx, ln in enumerate(cv_res.extracted_text.splitlines()) if "2020-2026" in ln
    ]
    assert title_lines and date_lines and min(date_lines) > max(title_lines)

    cl = RenderCoverLetterData(
        name=wide_short_name,
        location="Oslo, Norway (Greater Metropolitan Area)",
        phone="+47 900 00 123",
        email=long_email,
        recipient_company=unbroken,
        recipient_role=unbroken,
        paragraphs=(unbroken,),
        signature_name="A. L.",
    )
    cl_pdf = tmp_path / "long_token_cl.pdf"
    cl_res = render_cover_letter_pdf(cl, cl_pdf)
    assert cl_res.page_count == 1
    assert "\u200b" not in cl_res.extracted_text
    assert "\u00ad" not in cl_res.extracted_text
    cl_ats = check_pdf_ats_parseability(
        cl_pdf, expected_name=wide_short_name, expected_email=long_email
    )
    assert cl_ats.found_name is True
    assert cl_ats.found_email is True
    assert cl_ats.passed is True

    cl_svg = typst.compile(
        str(DEFAULT_COVER_LETTER_TEMPLATE),
        root=str(DEFAULT_COVER_LETTER_TEMPLATE.parent),
        format="svg",
        sys_inputs={"data": json.dumps(cl.model_dump(mode="json")), "compact_level": "0"},
    ).decode()
    assert 0.0 < _svg_max_glyph_x(cl_svg) < 595.0


def test_oversized_blocks_break_across_pages_instead_of_clipping(tmp_path: Path) -> None:
    import json

    import typst

    from job_crawler.documents import DEFAULT_COVER_LETTER_TEMPLATE, DEFAULT_CV_TEMPLATE

    huge_text = (
        "Quantitative modeling and stochastic optimization across multi-asset portfolios. " * 220
    ).strip()
    a4_height_pt = 842.0

    def _assert_all_svg_pages_within_a4(template: Path, payload: dict[str, object]) -> int:
        svgs = typst.compile(
            str(template),
            root=str(template.parent),
            format="svg",
            sys_inputs={"data": json.dumps(payload), "compact_level": "0"},
        )
        pages = svgs if isinstance(svgs, list) else [svgs]
        assert len(pages) >= 2
        for page_svg in pages:
            max_x, max_y = _svg_max_glyph_bounds(page_svg.decode())
            assert 0.0 < max_x < 595.0
            assert 0.0 < max_y < a4_height_pt
        return len(pages)

    huge_pub_cv = RenderCVData(
        name="Ada Lindholm",
        email="ada@example.org",
        publications=(RenderPublication(authors="A. Lindholm", title=huge_text),),
    )
    pub_pages = _assert_all_svg_pages_within_a4(
        DEFAULT_CV_TEMPLATE, huge_pub_cv.model_dump(mode="json")
    )
    pub_res = render_cv_pdf(huge_pub_cv, tmp_path / "pub_multi.pdf", max_pages=pub_pages)
    assert pub_res.page_count == pub_pages

    huge_skill_cv = RenderCVData(
        name="Ada Lindholm",
        email="ada@example.org",
        skills=(
            RenderSkillGroup(
                category="Systems", items=tuple(f"QuantitativeSkill-{i}" for i in range(1200))
            ),
        ),
    )
    skill_pages = _assert_all_svg_pages_within_a4(
        DEFAULT_CV_TEMPLATE, huge_skill_cv.model_dump(mode="json")
    )
    skill_res = render_cv_pdf(huge_skill_cv, tmp_path / "skill_multi.pdf", max_pages=skill_pages)
    assert skill_res.page_count == skill_pages

    huge_sig_cl = RenderCoverLetterData(
        name="Ada Lindholm",
        email="ada@example.org",
        paragraphs=("Short intro.",),
        signature_name=huge_text,
    )
    sig_pages = _assert_all_svg_pages_within_a4(
        DEFAULT_COVER_LETTER_TEMPLATE, huge_sig_cl.model_dump(mode="json")
    )
    sig_res = render_cover_letter_pdf(huge_sig_cl, tmp_path / "sig_multi.pdf", max_pages=sig_pages)
    assert sig_res.page_count == sig_pages


def test_directory_fsync_failure_reports_published_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_fsync(_directory: Path) -> None:
        raise OSError("simulated directory fsync failure")

    monkeypatch.setattr("job_crawler.documents.renderer.fsync_directory", _fail_fsync)
    target = tmp_path / "published.pdf"
    target.write_bytes(b"old-content")

    with pytest.raises(
        DocumentRenderError, match="published.*directory durability sync failed"
    ) as exc_info:
        render_cv_pdf(_sample_cv(), target)

    assert exc_info.value.published is True
    assert target.read_bytes().startswith(b"%PDF-")


def test_additional_section_punctuation_join_avoids_period_semicolon(tmp_path: Path) -> None:
    import json

    import typst

    from job_crawler.documents import DEFAULT_CV_TEMPLATE
    from job_crawler.documents.ats_check import extract_pdf_bytes_text

    # Pre-joined legacy string containing ".; " is normalized cleanly by the Typst template.
    cv = _sample_cv().model_copy(
        update={"additional": "Board member, Quant Society (2022–2024).; Member of ACM."}
    )
    res = render_cv_pdf(cv, tmp_path / "additional_str.pdf")
    normalized = " ".join(res.extracted_text.split())
    assert "Board member, Quant Society (2022–2024). Member of ACM." in normalized
    assert ".;" not in normalized

    # Array payloads join sentence-style items with " " and fragment items with "; ".
    base_payload = _sample_cv().model_dump(mode="json")

    sentence_payload = {
        **base_payload,
        "additional": [
            "Board member (2022–2024).",
            "Winner of Hackathon!",
            "Member of ACM.",
        ],
    }
    sentence_pdf = typst.compile(
        str(DEFAULT_CV_TEMPLATE),
        root=str(DEFAULT_CV_TEMPLATE.parent),
        sys_inputs={"data": json.dumps(sentence_payload), "compact_level": "0"},
    )
    sentence_text, _ = extract_pdf_bytes_text(sentence_pdf)
    sentence_norm = " ".join(sentence_text.split())
    assert "Board member (2022–2024). Winner of Hackathon! Member of ACM." in sentence_norm
    assert ".;" not in sentence_norm
    assert "!;" not in sentence_norm

    fragment_payload = {
        **base_payload,
        "additional": ["Norwegian (native)", "English (fluent)"],
    }
    fragment_pdf = typst.compile(
        str(DEFAULT_CV_TEMPLATE),
        root=str(DEFAULT_CV_TEMPLATE.parent),
        sys_inputs={"data": json.dumps(fragment_payload), "compact_level": "0"},
    )
    fragment_text, _ = extract_pdf_bytes_text(fragment_pdf)
    fragment_norm = " ".join(fragment_text.split())
    assert "Norwegian (native); English (fluent)" in fragment_norm
