"""Mocked unit tests for CV extraction, prompts, disclosure, and onboarding wizard."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import io
import json
import logging
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest
import questionary
from pydantic import BaseModel, ValidationError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from rich.console import Console

from job_crawler.config import load_profile, load_sources, resolve_paths
from job_crawler.llm import DEFAULT_OPENAI_BASE_URL, LLMResponseError, OpenAICompatClient
from job_crawler.models import LLMClient
from job_crawler.onboarding import (
    CV_ANALYSIS_SYSTEM_PROMPT,
    CVExtractionError,
    DisclosureDeclinedError,
    OnboardingCVAnalysis,
    OnboardingCancelledError,
    OnboardingError,
    build_cv_analysis_user_prompt,
    build_privacy_disclosure,
    display_privacy_disclosure,
    extract_cv,
    extract_cv_text,
    format_privacy_disclosure,
    prepare_cv_text_for_llm,
    run_onboarding_wizard,
)
import job_crawler.onboarding.wizard as wizard_mod

T = TypeVar("T", bound=BaseModel)


def _create_text_pdf(path: Path, pages: list[str], *, password: str | None = None) -> Path:
    """Create a real valid PDF file containing extractable text using pypdf."""
    writer = PdfWriter()
    for page_text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if page_text:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {
                    NameObject("/Font"): DictionaryObject(
                        {NameObject("/F1"): writer._add_object(font)}
                    )
                }
            )
            escaped = (
                page_text.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)

    if password is not None:
        writer.encrypt(password)

    with path.open("wb") as handle:
        writer.write(handle)
    return path


def _make_llm_transport(responses: list[str]) -> tuple[httpx.MockTransport, list[dict[str, Any]]]:
    queue = list(responses)
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode("utf-8")))
        content = queue.pop(0)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-onboard",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            },
            request=request,
        )

    return httpx.MockTransport(handler), calls


class _MockLLMClient:
    """In-memory mock implementing ``LLMClient`` without network calls."""

    def __init__(
        self,
        payload: dict[str, Any],
        *,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
    ) -> None:
        self._payload = payload
        self._model = model
        self._base_url = base_url
        self.calls: list[tuple[str, str, type[BaseModel]]] = []

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str | None:
        return self._base_url

    def complete_json(
        self,
        system: str,
        user: str,
        response_model: type[T],
    ) -> T:
        self.calls.append((system, user, response_model))
        return response_model.model_validate(self._payload)


def _sample_analysis_payload() -> dict[str, Any]:
    return {
        "candidate_name": "Ada Lovelace",
        "summary": "MSc AI & ML candidate specializing in PyTorch, time-series forecasting, and distributed systems.",
        "graduation_year": 2027,
        "inferred_skills": ["Python", "PyTorch", "Time Series", "CUDA", "SQL"],
        "languages": ["English", "Norwegian"],
        "suggested_seniority": ["internship", "graduate", "junior"],
        "suggested_tracks": [
            {
                "id": "ai_research",
                "name": "AI Research",
                "icon": "🔬",
                "description": "Applied ML research and scientific time-series modeling.",
                "cv_evidence": ["MSc AI & ML", "Time Series"],
                "base_points": 27,
                "title_keywords": ["research engineer", "applied scientist"],
                "body_keywords": ["pytorch", "time series", "forecasting"],
                "search_queries": ["research engineer intern", "applied scientist graduate"],
                "require_priority_employer": False,
            },
            {
                "id": "ml_engineering",
                "name": "ML Engineering",
                "icon": "🤖",
                "description": "Production ML systems, training pipelines, and foundation models.",
                "cv_evidence": ["PyTorch"],
                "base_points": 25,
                "title_keywords": ["machine learning engineer", "ai engineer"],
                "body_keywords": ["pytorch", "cuda", "distributed training"],
                "search_queries": ["machine learning engineer graduate", "ai engineer junior"],
                "require_priority_employer": False,
            },
            {
                "id": "quant_ml",
                "name": "Quant + ML",
                "icon": "📈",
                "description": "Quantitative research and ML in systematic trading.",
                "cv_evidence": ["Python", "Time Series"],
                "base_points": 26,
                "title_keywords": ["quantitative researcher", "quant developer"],
                "body_keywords": ["quantitative", "time series", "python"],
                "search_queries": ["quantitative researcher intern"],
                "require_priority_employer": False,
            },
        ],
        "suggested_skill_signals": [
            {"label": "PyTorch", "terms": ["pytorch"], "points": 5, "only_tracks": []},
            {
                "label": "Time Series",
                "terms": ["time series", "forecasting"],
                "points": 8,
                "only_tracks": ["ai_research"],
            },
        ],
    }


SAMPLE_CV_TEXT = (
    "Ada Lovelace\n"
    "MSc AI & ML\n"
    "Skills: Python, PyTorch, Time Series forecasting\n"
)


class _QueuedAnswer:
    def __init__(self, value: Any) -> None:
        self._value = value

    def ask(self) -> Any:
        if isinstance(self._value, BaseException):
            raise self._value
        return self._value


def test_cv_extract_supports_pdf_md_and_txt(tmp_path: Path) -> None:
    txt_file = tmp_path / "resume.txt"
    txt_file.write_bytes(b"\xef\xbb\xbfAda Lovelace\r\n\r\n\r\nPython & PyTorch   \r\n")
    extracted_txt = extract_cv(txt_file)
    assert extracted_txt.filename == "resume.txt"
    assert extracted_txt.extension == ".txt"
    assert extracted_txt.page_count is None
    assert extracted_txt.text == "Ada Lovelace\n\nPython & PyTorch"
    assert extracted_txt.char_count == len(extracted_txt.text)

    md_file = tmp_path / "cv.MD"
    md_file.write_text("# Ada Lovelace\n\n- MSc AI\n- Python, PyTorch\n", encoding="utf-8")
    assert "MSc AI" in extract_cv_text(md_file)

    pdf_file = _create_text_pdf(
        tmp_path / "cv.pdf",
        ["Ada Lovelace - MSc AI Candidate", "Skills: Python, PyTorch, Forecasting"],
    )
    extracted_pdf = extract_cv(pdf_file)
    assert extracted_pdf.extension == ".pdf"
    assert extracted_pdf.page_count == 2
    assert "Ada Lovelace" in extracted_pdf.text
    assert "PyTorch" in extracted_pdf.text


def test_cv_extract_rejects_missing_empty_unreadable_and_unsupported(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(CVExtractionError, match="not found"):
        extract_cv(tmp_path / "missing.pdf")

    with pytest.raises(CVExtractionError, match="regular file"):
        extract_cv(tmp_path)

    docx_file = tmp_path / "resume.docx"
    docx_file.write_text("fake docx", encoding="utf-8")
    with pytest.raises(CVExtractionError, match="Unsupported CV file extension"):
        extract_cv(docx_file)

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(CVExtractionError, match="empty"):
        extract_cv(empty_file)

    whitespace_file = tmp_path / "spaces.md"
    whitespace_file.write_text("   \n\t\n  ", encoding="utf-8")
    with pytest.raises(CVExtractionError, match="No readable text"):
        extract_cv(whitespace_file)

    bad_utf8 = tmp_path / "bad.txt"
    bad_utf8.write_bytes(b"\xff\xfe\x00not-utf8")
    with pytest.raises(CVExtractionError, match="UTF-8"):
        extract_cv(bad_utf8)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"SYNTHETIC_PDF_MARKER_99999\n%PDF-1.4\nthis is corrupted garbage")
    caplog.clear()
    caplog.set_level(logging.WARNING)
    with pytest.raises(CVExtractionError, match="Failed to parse PDF") as pdf_exc:
        extract_cv(corrupt_pdf)
    assert pdf_exc.value.__cause__ is None
    assert "SYNTH" not in str(pdf_exc.value)
    assert "SYNTH" not in caplog.text
    assert "invalid pdf header" not in caplog.text.lower()

    # Valid-signature PDF that reaches PdfReader: warnings emitted by both existing pypdf
    # loggers and dynamically created child loggers (e.g. pypdf._cmap) must be suppressed.
    import job_crawler.onboarding.cv_extract as cv_extract_mod

    valid_pdf = _create_text_pdf(tmp_path / "noisy.pdf", ["Ada Lovelace Python"])
    real_reader_cls = cv_extract_mod.PdfReader

    def _noisy_pdf_reader(handle: Any) -> Any:
        logging.getLogger("pypdf._reader").warning("SYNTHETIC_CHILD_MARKER_888 reader")
        logging.getLogger("pypdf._dynamic_child_test").warning(
            "SYNTHETIC_CHILD_MARKER_888 dynamic"
        )
        return real_reader_cls(handle)

    caplog.clear()
    caplog.set_level(logging.WARNING)
    original_reader = cv_extract_mod.PdfReader
    cv_extract_mod.PdfReader = _noisy_pdf_reader  # type: ignore[assignment]
    try:
        noisy_extracted = extract_cv(valid_pdf)
    finally:
        cv_extract_mod.PdfReader = original_reader  # type: ignore[assignment]
    assert "Ada Lovelace" in noisy_extracted.text
    assert "SYNTHETIC_CHILD_MARKER_888" not in caplog.text

    blank_pdf = _create_text_pdf(tmp_path / "blank.pdf", [""])
    with pytest.raises(CVExtractionError, match="scanned image"):
        extract_cv(blank_pdf)

    encrypted_pdf = _create_text_pdf(
        tmp_path / "locked.pdf",
        ["Secret CV text"],
        password="secret-password",
    )
    with pytest.raises(CVExtractionError, match="password-protected|encrypted"):
        extract_cv(encrypted_pdf)

    big_txt = tmp_path / "big.txt"
    big_txt.write_text("A" * 200, encoding="utf-8")
    with pytest.raises(CVExtractionError, match="too large"):
        extract_cv(big_txt, max_bytes=100)


def test_prompts_enforce_grounding_and_truthful_truncation() -> None:
    assert "JSON" in CV_ANALYSIS_SYSTEM_PROMPT
    assert "3 and 6" in CV_ANALYSIS_SYSTEM_PROMPT
    assert "NEVER invent" in CV_ANALYSIS_SYSTEM_PROMPT
    assert "cv_evidence" in CV_ANALYSIS_SYSTEM_PROMPT
    assert "<cv_text>" in CV_ANALYSIS_SYSTEM_PROMPT

    short_text, short_trunc = prepare_cv_text_for_llm("Short CV", max_chars=50)
    assert short_text == "Short CV"
    assert short_trunc is False
    short_prompt = build_cv_analysis_user_prompt("Short CV", max_chars=50)
    assert "truncated" not in short_prompt.lower()
    assert "<cv_text>\nShort CV\n</cv_text>" in short_prompt

    long_text, long_trunc = prepare_cv_text_for_llm("X" * 120, max_chars=50)
    assert len(long_text) == 50
    assert long_trunc is True
    long_prompt = build_cv_analysis_user_prompt("X" * 120, max_chars=50)
    assert "truncated to the first 50 characters" in long_prompt


def test_privacy_disclosure_details_and_decline_blocks_llm_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cv_file = tmp_path / "cv[2026].md"
    cv_file.write_text(SAMPLE_CV_TEXT, encoding="utf-8")
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    llm = _MockLLMClient(_sample_analysis_payload(), model="gpt-4o-mini", base_url=None)
    assert isinstance(llm, LLMClient)

    extracted = extract_cv(cv_file)
    disclosure = build_privacy_disclosure(extracted, llm)
    assert disclosure.cv_filename == "cv[2026].md"
    assert disclosure.char_count == extracted.char_count
    assert disclosure.endpoint == DEFAULT_OPENAI_BASE_URL
    assert disclosure.model == "gpt-4o-mini"

    rendered_plain = format_privacy_disclosure(disclosure)
    assert "cv[2026].md" in rendered_plain
    assert DEFAULT_OPENAI_BASE_URL in rendered_plain
    assert "gpt-4o-mini" in rendered_plain

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)
    display_privacy_disclosure(disclosure, console=console, plain=False)
    assert "cv[2026].md" in buf.getvalue()

    # Interactive decline via confirm_fn must NOT call the LLM even if accept_disclosure=True.
    prompt_seen: list[str] = []
    with pytest.raises(DisclosureDeclinedError):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths,
            non_interactive=False,
            accept_disclosure=True,
            console=console,
            confirm_fn=lambda msg: (prompt_seen.append(msg), False)[1],
        )
    assert len(prompt_seen) == 1
    assert "cv[2026].md" in prompt_seen[0]
    assert llm.calls == []
    assert not paths.profile_path.exists()
    assert not paths.sources_path.exists()

    # Interactive cancellation of questionary.confirm must also block LLM even with accept_disclosure=True.
    monkeypatch.setattr(
        questionary,
        "confirm",
        lambda *args, **kwargs: _QueuedAnswer(None),
    )
    with pytest.raises(DisclosureDeclinedError):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths,
            non_interactive=False,
            accept_disclosure=True,
            console=console,
        )
    assert llm.calls == []

    # Non-interactive without accept_disclosure=True must refuse before calling LLM.
    with pytest.raises(DisclosureDeclinedError):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths,
            non_interactive=True,
            yes=True,
            accept_disclosure=False,
            console=console,
        )
    assert llm.calls == []

    # Non-interactive without yes=True must refuse before calling LLM.
    with pytest.raises(OnboardingError, match="yes=True"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths,
            non_interactive=True,
            yes=False,
            accept_disclosure=True,
            console=console,
        )
    assert llm.calls == []

    # Invalid country override must fail before calling LLM.
    with pytest.raises(OnboardingError, match="Invalid primary country"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            primary_countries=["ZZ"],
            console=console,
        )
    assert llm.calls == []

    # Base URL with embedded userinfo must strip credentials from disclosure AND consent prompt.
    buf_cred = io.StringIO()
    cred_console = Console(file=buf_cred, force_terminal=False, width=120)
    cred_prompts: list[str] = []
    transport_unused, _ = _make_llm_transport([])
    with OpenAICompatClient(
        api_key="sk-test-12345678",
        base_url="https://synth-user:synth-secret-pw@proxy.example:8443/v1",
        transport=transport_unused,
    ) as cred_llm:
        with pytest.raises(DisclosureDeclinedError):
            run_onboarding_wizard(
                cv_file,
                llm_client=cred_llm,
                paths=paths,
                non_interactive=False,
                console=cred_console,
                confirm_fn=lambda msg: (cred_prompts.append(msg), False)[1],
            )
    assert len(cred_prompts) == 1
    for visible in (buf_cred.getvalue(), cred_prompts[0]):
        assert "https://proxy.example:8443/v1" in visible
        assert "synth-user" not in visible
        assert "synth-secret-pw" not in visible


def test_onboarding_enforces_three_to_six_grounded_tracks_with_retries_and_no_partial_yaml(
    tmp_path: Path,
) -> None:
    cv_file = tmp_path / "cv.txt"
    cv_file.write_text(SAMPLE_CV_TEXT, encoding="utf-8")
    console = Console(file=io.StringIO(), force_terminal=False)

    valid_track = {
        "id": "ai_research",
        "name": "AI Research",
        "description": "Applied ML research grounded in CV.",
        "cv_evidence": ["PyTorch"],
        "search_queries": ["research engineer intern"],
    }
    too_many = [
        {**valid_track, "id": f"track_{i}", "name": f"Track {i}"}
        for i in range(7)
    ]
    invalid_payloads: list[dict[str, Any]] = [
        {},
        {"suggested_tracks": [valid_track, {**valid_track, "id": "ml_eng", "name": "ML Eng"}]},
        {"suggested_tracks": too_many},
        {
            "suggested_tracks": [
                {**valid_track, "description": "   "},
                {**valid_track, "id": "t2", "name": "T2"},
                {**valid_track, "id": "t3", "name": "T3"},
            ]
        },
        {
            "suggested_tracks": [
                {**valid_track, "cv_evidence": []},
                {**valid_track, "id": "t2", "name": "T2"},
                {**valid_track, "id": "t3", "name": "T3"},
            ]
        },
        {
            "suggested_tracks": [
                {**valid_track, "search_queries": []},
                {**valid_track, "id": "t2", "name": "T2"},
                {**valid_track, "id": "t3", "name": "T3"},
            ]
        },
        {
            "suggested_tracks": [
                valid_track,
                {**valid_track, "id": "AI_RESEARCH", "name": "Duplicate"},
                {**valid_track, "id": "t3", "name": "T3"},
            ]
        },
    ]
    for bad in invalid_payloads:
        with pytest.raises(ValidationError):
            OnboardingCVAnalysis.model_validate(bad)

    # Three well-formed tracks whose cited cv_evidence does NOT appear in the CV text
    # must fail grounding validation, enter the retry loop, and succeed once grounded.
    ungrounded_payload = {
        "summary": "Hallucinated background.",
        "suggested_tracks": [
            {
                "id": "embedded_fpga",
                "name": "Embedded FPGA",
                "description": "Hardware Verilog design.",
                "cv_evidence": ["Verilog FPGA synthesis"],
                "search_queries": ["fpga engineer graduate"],
            },
            {
                "id": "ios_mobile",
                "name": "iOS Mobile",
                "description": "SwiftUI mobile engineering.",
                "cv_evidence": ["SwiftUI iOS apps"],
                "search_queries": ["ios developer junior"],
            },
            {
                "id": "biotech_wetlab",
                "name": "Biotech Wetlab",
                "description": "CRISPR molecular biology.",
                "cv_evidence": ["CRISPR wetlab assays"],
                "search_queries": ["molecular biology intern"],
            },
        ],
    }

    valid_json = json.dumps(_sample_analysis_payload())
    ungrounded_json = json.dumps(ungrounded_payload)

    # 1. Ungrounded analysis enters retry loop and recovers when retry is grounded in CV.
    transport_ok, calls_ok = _make_llm_transport([ungrounded_json, valid_json])
    paths_ok = resolve_paths(config_dir=tmp_path / "cfg_ok", state_dir=tmp_path / "state_ok")
    with OpenAICompatClient(
        api_key="sk-test-12345678",
        max_retries=2,
        backoff_base=0.0,
        transport=transport_ok,
    ) as llm_retry:
        result = run_onboarding_wizard(
            cv_file,
            llm_client=llm_retry,
            paths=paths_ok,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert len(calls_ok) == 2
    assert len(result.profile.tracks) == 3

    # 2. When retries exhaust on ungrounded tracks, LLMResponseError is raised and NO YAML is written.
    transport_fail, calls_fail = _make_llm_transport([ungrounded_json, ungrounded_json])
    paths_fail = resolve_paths(
        config_dir=tmp_path / "cfg_fail",
        state_dir=tmp_path / "state_fail",
    )
    with OpenAICompatClient(
        api_key="sk-test-12345678",
        max_retries=1,
        backoff_base=0.0,
        transport=transport_fail,
    ) as llm_exhaust:
        with pytest.raises(LLMResponseError, match="value_error"):
            run_onboarding_wizard(
                cv_file,
                llm_client=llm_exhaust,
                paths=paths_fail,
                non_interactive=True,
                yes=True,
                accept_disclosure=True,
                include_default_employers=False,
                console=console,
            )
    assert len(calls_fail) == 2
    assert not paths_fail.profile_path.exists()
    assert not paths_fail.sources_path.exists()

    # 3. Partial-word match ("Java" vs CV containing only "JavaScript") must trigger retry,
    # while line-broken whole phrase ("Time\nSeries") must pass whitespace-normalized matching.
    js_cv = tmp_path / "js_cv.txt"
    js_cv.write_text(
        "Ada Lovelace\nSkills: JavaScript, TypeScript, Time\nSeries analysis, Python\n",
        encoding="utf-8",
    )
    partial_word_payload = {
        "summary": "Web & ML engineer.",
        "suggested_tracks": [
            {
                "id": "java_backend",
                "name": "Java Backend",
                "description": "Java backend services.",
                "cv_evidence": ["Java"],
                "search_queries": ["java backend graduate"],
            },
            {
                "id": "ts_eng",
                "name": "TypeScript Engineering",
                "description": "TypeScript applications.",
                "cv_evidence": ["TypeScript"],
                "search_queries": ["typescript engineer junior"],
            },
            {
                "id": "ts_ml",
                "name": "Time Series ML",
                "description": "Time series analysis in Python.",
                "cv_evidence": ["Time Series", "Python"],
                "search_queries": ["time series python junior"],
            },
        ],
    }
    whole_word_payload = {
        "summary": "Web & ML engineer.",
        "suggested_tracks": [
            {
                "id": "js_backend",
                "name": "JavaScript Backend",
                "description": "JavaScript services.",
                "cv_evidence": ["JavaScript"],
                "search_queries": ["javascript backend graduate"],
            },
            {
                "id": "ts_eng",
                "name": "TypeScript Engineering",
                "description": "TypeScript applications.",
                "cv_evidence": ["TypeScript"],
                "search_queries": ["typescript engineer junior"],
            },
            {
                "id": "ts_ml",
                "name": "Time Series ML",
                "description": "Time series analysis in Python.",
                "cv_evidence": ["Time Series", "Python"],
                "search_queries": ["time series python junior"],
            },
        ],
    }
    transport_boundary, calls_boundary = _make_llm_transport(
        [json.dumps(partial_word_payload), json.dumps(whole_word_payload)]
    )
    paths_boundary = resolve_paths(
        config_dir=tmp_path / "cfg_boundary",
        state_dir=tmp_path / "state_boundary",
    )
    with OpenAICompatClient(
        api_key="sk-test-12345678",
        max_retries=1,
        backoff_base=0.0,
        transport=transport_boundary,
    ) as llm_boundary:
        boundary_result = run_onboarding_wizard(
            js_cv,
            llm_client=llm_boundary,
            paths=paths_boundary,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert len(calls_boundary) == 2
    assert [t.id for t in boundary_result.profile.tracks] == ["js_backend", "ts_eng", "ts_ml"]

    # 4. Precomposed ("\u00c5SQL"), decomposed ("A\u030aSQL"), and NFC-surviving combining mark
    # ("SQL\u030a") must all reject partial "SQL" evidence while standalone "C++." passes.
    for idx, (cv_term, valid_citation) in enumerate(
        (("\u00c5SQL", "\u00c5SQL"), ("A\u030aSQL", "\u00c5SQL"), ("SQL\u030a", "SQL\u030a"))
    ):
        uni_cv = tmp_path / f"uni_cv_{idx}.txt"
        uni_cv.write_text(
            f"Ada Lovelace\nSystems engineering in C++. Experience with {cv_term} and Rust.\n",
            encoding="utf-8",
        )
        bad_uni_payload = {
            "summary": "Systems engineer.",
            "suggested_tracks": [
                {
                    "id": "sql_data",
                    "name": "SQL Data",
                    "description": "SQL databases.",
                    "cv_evidence": ["SQL"],
                    "search_queries": ["sql engineer graduate"],
                },
                {
                    "id": "cpp_sys",
                    "name": "C++ Systems",
                    "description": "C++ systems programming.",
                    "cv_evidence": ["C++"],
                    "search_queries": ["c++ systems graduate"],
                },
                {
                    "id": "rust_sys",
                    "name": "Rust Systems",
                    "description": "Rust systems programming.",
                    "cv_evidence": ["Rust"],
                    "search_queries": ["rust systems graduate"],
                },
            ],
        }
        good_uni_payload = {
            "summary": "Systems engineer.",
            "suggested_tracks": [
                {
                    "id": "asql_data",
                    "name": "Special SQL Data",
                    "description": "Databases.",
                    "cv_evidence": [valid_citation],
                    "search_queries": ["database engineer graduate"],
                },
                {
                    "id": "cpp_sys",
                    "name": "C++ Systems",
                    "description": "C++ systems programming.",
                    "cv_evidence": ["C++"],
                    "search_queries": ["c++ systems graduate"],
                },
                {
                    "id": "rust_sys",
                    "name": "Rust Systems",
                    "description": "Rust systems programming.",
                    "cv_evidence": ["Rust"],
                    "search_queries": ["rust systems graduate"],
                },
            ],
        }
        transport_uni, calls_uni = _make_llm_transport(
            [json.dumps(bad_uni_payload), json.dumps(good_uni_payload)]
        )
        paths_uni = resolve_paths(
            config_dir=tmp_path / f"cfg_uni_{idx}",
            state_dir=tmp_path / f"state_uni_{idx}",
        )
        with OpenAICompatClient(
            api_key="sk-test-12345678",
            max_retries=1,
            backoff_base=0.0,
            transport=transport_uni,
        ) as llm_uni:
            uni_result = run_onboarding_wizard(
                uni_cv,
                llm_client=llm_uni,
                paths=paths_uni,
                non_interactive=True,
                yes=True,
                accept_disclosure=True,
                include_default_employers=False,
                console=console,
            )
        assert len(calls_uni) == 2
        assert [t.id for t in uni_result.profile.tracks] == ["asql_data", "cpp_sys", "rust_sys"]


def test_non_interactive_onboarding_writes_validated_yaml_and_no_secrets(
    tmp_path: Path,
) -> None:
    pdf_file = _create_text_pdf(
        tmp_path / "ada_cv.pdf",
        ["Ada Lovelace - MSc AI & ML - Python, PyTorch, Time Series"],
    )
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    llm = _MockLLMClient(
        _sample_analysis_payload(),
        model="gpt-4.1-mini",
        base_url="https://openrouter.ai/api/v1",
    )
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)

    result = run_onboarding_wizard(
        pdf_file,
        llm_client=llm,
        paths=paths,
        non_interactive=True,
        yes=True,
        accept_disclosure=True,
        primary_countries=["gb", "de"],
        secondary_countries=["nl", "gb"],
        seniority_targets=["graduate", "junior"],
        delivery_channel="telegram",
        relocation="EU/UK only",
        work_authorization=["EU/EEA"],
        plain=True,
        console=console,
    )

    assert len(llm.calls) == 1
    assert result.disclosure.endpoint == "https://openrouter.ai/api/v1"
    assert result.disclosure.model == "gpt-4.1-mini"
    assert "ada_cv.pdf" in buf.getvalue()

    loaded_profile = load_profile(paths.profile_path)
    loaded_sources = load_sources(paths.sources_path)

    assert loaded_profile.candidate.name == "Ada Lovelace"
    assert loaded_profile.candidate.graduation_year == 2027
    assert loaded_profile.candidate.languages == ("English", "Norwegian")
    assert loaded_profile.candidate.work_authorization == ("EU/EEA",)
    assert loaded_profile.candidate.relocation == "EU/UK only"
    assert loaded_profile.geography.primary_countries == ("UK", "DE")
    assert loaded_profile.geography.secondary_countries == ("NL",)
    assert loaded_profile.seniority_targets == ("graduate", "junior")
    assert loaded_profile.delivery.default_channel == "telegram"
    assert loaded_profile.coverage.mode == "warn"
    assert [t.id for t in loaded_profile.tracks] == [
        "ai_research",
        "ml_engineering",
        "quant_ml",
    ]
    assert len(loaded_profile.priority_employers) >= 40
    assert loaded_sources.bindeleddet.enabled is False
    assert loaded_sources.greenhouse.enabled is True

    profile_yaml = paths.profile_path.read_text(encoding="utf-8")
    sources_yaml = paths.sources_path.read_text(encoding="utf-8")
    for text in (profile_yaml, sources_yaml):
        assert "OPENAI_API_KEY" not in text
        assert "api_key" not in text
        assert "TELEGRAM_BOT_TOKEN" not in text


def test_interactive_wizard_supports_track_editing_custom_tracks_and_confirmations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cv_file = tmp_path / "resume.md"
    cv_file.write_text(SAMPLE_CV_TEXT, encoding="utf-8")
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    llm = _MockLLMClient(_sample_analysis_payload())
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)

    seen_styles: list[Any] = []
    custom_style = object()

    checkbox_answers = iter(
        [
            ["ai_research", "ml_engineering"],
            ["internship", "graduate"],
            ["exclude_senior_titles", "allow_phd_required"],
            ["bindeleddet", "greenhouse", "lever", "linkedin_staging"],
        ]
    )
    select_answers = iter(
        [
            "Edit a track",
            0,
            "Add a custom track",
            "Continue with selected tracks",
            "conditional",
            "conditional",
            "telegram",
        ]
    )
    text_answers = iter(
        [
            # Edit ai_research track fields:
            "AI & Scientific Research",
            "🧪",
            "Scientific ML and forecasting research.",
            "research engineer, research scientist",
            "pytorch, neural sde",
            "scientific ml intern",
            "29",
            # Add custom track fields:
            "Climate ML",
            "climate_ml",
            "🌍",
            "Machine learning for weather and climate modeling.",
            "climate ml engineer",
            "weather, climate, forecasting",
            "climate machine learning graduate",
            "26",
            # Primary countries (first invalid, then valid)
            "Norway",
            "NO, CH",
            # Secondary countries
            "UK, NL",
            # Preferred cities
            "Oslo, Zurich",
            # Relocation conditional note (first blank -> re-prompts, then non-blank note)
            "   ",
            "Open to Nordics and DACH",
            # Languages
            "English, Norwegian, German",
            # Work authorization
            "EU/EEA, CH permit",
            # Max years required hard gate
            "3",
            # Max stale days hard gate (first invalid 0, then valid 21)
            "0",
            "21",
            # Greenhouse boards
            "optiverus, deepmind",
            # Lever boards
            "apolloresearch, mistral",
        ]
    )
    confirm_answers = iter(
        [
            True,   # Edit track: require_priority_employer
            False,  # Custom track: require_priority_employer
            False,  # Remote OK
        ]
    )

    def _fake_checkbox(message: str, **kwargs: Any) -> _QueuedAnswer:
        seen_styles.append(kwargs.get("style"))
        return _QueuedAnswer(next(checkbox_answers))

    def _fake_select(message: str, **kwargs: Any) -> _QueuedAnswer:
        seen_styles.append(kwargs.get("style"))
        return _QueuedAnswer(next(select_answers))

    def _fake_text(message: str, **kwargs: Any) -> _QueuedAnswer:
        seen_styles.append(kwargs.get("style"))
        return _QueuedAnswer(next(text_answers))

    def _fake_confirm(message: str, **kwargs: Any) -> _QueuedAnswer:
        seen_styles.append(kwargs.get("style"))
        return _QueuedAnswer(next(confirm_answers))

    monkeypatch.setattr(questionary, "checkbox", _fake_checkbox)
    monkeypatch.setattr(questionary, "select", _fake_select)
    monkeypatch.setattr(questionary, "text", _fake_text)
    monkeypatch.setattr(questionary, "confirm", _fake_confirm)

    result = run_onboarding_wizard(
        cv_file,
        llm_client=llm,
        paths=paths,
        non_interactive=False,
        include_default_employers=False,
        console=console,
        questionary_style=custom_style,
        confirm_fn=lambda _: True,
    )

    assert all(style is custom_style for style in seen_styles)
    assert len(seen_styles) > 10

    profile = load_profile(paths.profile_path)
    sources = load_sources(paths.sources_path)

    assert [t.id for t in profile.tracks] == [
        "ai_research",
        "ml_engineering",
        "climate_ml",
    ]
    edited = profile.track_map()["ai_research"]
    assert edited.name == "AI & Scientific Research"
    assert edited.icon == "🧪"
    assert edited.base_points == 29
    assert edited.require_priority_employer is True

    custom = profile.track_map()["climate_ml"]
    assert custom.name == "Climate ML"
    assert custom.icon == "🌍"
    assert custom.base_points == 26

    assert profile.geography.primary_countries == ("NO", "CH")
    assert profile.geography.secondary_countries == ("UK", "NL")
    assert profile.geography.preferred_cities == ("Oslo", "Zurich")
    assert profile.geography.remote_ok is False
    assert profile.candidate.relocation == "Open to Nordics and DACH"
    assert profile.candidate.languages == ("English", "Norwegian", "German")
    assert profile.candidate.work_authorization == ("EU/EEA", "CH permit")
    assert profile.seniority_targets == ("internship", "graduate")

    assert profile.hard_gates.exclude_senior_titles is True
    assert profile.hard_gates.exclude_pure_frontend is False
    assert profile.hard_gates.exclude_nontechnical_pm is False
    assert profile.hard_gates.allow_phd_required is True
    assert profile.hard_gates.allow_security_clearance is False
    assert profile.hard_gates.max_years_required == 3
    assert profile.hard_gates.max_stale_days == 21

    assert sources.bindeleddet.enabled is True
    assert sources.greenhouse.enabled is True
    assert [b.slug for b in sources.greenhouse.boards] == ["optiverus", "deepmind"]
    assert sources.greenhouse.boards[0].company == "Optiver"
    assert sources.greenhouse.boards[0].default_country == "NL"
    assert sources.lever.enabled is True
    assert [b.slug for b in sources.lever.boards] == ["apolloresearch", "mistral"]
    assert sources.brave_search.enabled is False
    assert sources.linkedin_staging.enabled is True
    assert profile.delivery.default_channel == "telegram"
    assert result.profile_path == paths.profile_path
    assert result.sources_path == paths.sources_path


def test_interactive_declined_overwrite_and_late_appearing_second_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cv_file = tmp_path / "resume.txt"
    cv_file.write_text(SAMPLE_CV_TEXT, encoding="utf-8")
    console = Console(file=io.StringIO(), force_terminal=False)
    llm = _MockLLMClient(_sample_analysis_payload())

    # 1. Declining overwrite when both files already exist preserves both without LLM call.
    paths1 = resolve_paths(config_dir=tmp_path / "cfg1", state_dir=tmp_path / "state1")
    paths1.ensure_dirs()
    paths1.profile_path.write_text("original-profile: keep\n", encoding="utf-8")
    paths1.sources_path.write_text("original-sources: keep\n", encoding="utf-8")

    prompts1: list[str] = []

    def _decline_overwrite(message: str, **kwargs: Any) -> _QueuedAnswer:
        prompts1.append(message)
        assert kwargs.get("default") is False
        return _QueuedAnswer(False)

    monkeypatch.setattr(questionary, "confirm", _decline_overwrite)

    with pytest.raises(OnboardingCancelledError, match="not overwritten"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths1,
            non_interactive=False,
            console=console,
            confirm_fn=lambda _: True,
        )
    assert len(prompts1) == 1
    assert "profile.yaml" in prompts1[0]
    assert "sources.yaml" in prompts1[0]
    assert llm.calls == []
    assert paths1.profile_path.read_text(encoding="utf-8") == "original-profile: keep\n"
    assert paths1.sources_path.read_text(encoding="utf-8") == "original-sources: keep\n"

    # 2. Only profile.yaml exists at first prompt (approved), then sources.yaml appears
    # during onboarding -> wizard must recheck under the commit lock and request approval
    # specifically for sources.yaml before overwriting.
    paths2 = resolve_paths(config_dir=tmp_path / "cfg2", state_dir=tmp_path / "state2")
    paths2.ensure_dirs()
    paths2.profile_path.write_text("existing-profile-v1\n", encoding="utf-8")

    overwrite_prompts: list[str] = []
    checkbox_answers = iter(
        [
            ["ai_research", "ml_engineering", "quant_ml"],
            ["internship", "graduate"],
            ["exclude_senior_titles"],
            ["bindeleddet"],
        ]
    )
    select_answers = iter(["Continue with selected tracks", "yes", "terminal"])
    text_answers = iter(
        [
            "NO",      # primary countries
            "",        # secondary countries
            "",        # preferred cities
            "English", # languages
            "EU/EEA",  # work auth
            "5",       # max years
            "42",      # max stale days
        ]
    )

    def _confirm_handler(message: str, **kwargs: Any) -> _QueuedAnswer:
        if "Overwrite existing files?" in message:
            overwrite_prompts.append(message)
            # Approve first prompt (profile.yaml only); decline second prompt (newly appeared sources.yaml).
            return _QueuedAnswer(len(overwrite_prompts) == 1)
        # During the remote_ok prompt, simulate sources.yaml appearing concurrently!
        paths2.sources_path.write_text("late-arriving-sources\n", encoding="utf-8")
        return _QueuedAnswer(True)

    monkeypatch.setattr(
        questionary,
        "checkbox",
        lambda *args, **kwargs: _QueuedAnswer(next(checkbox_answers)),
    )
    monkeypatch.setattr(
        questionary,
        "select",
        lambda *args, **kwargs: _QueuedAnswer(next(select_answers)),
    )
    monkeypatch.setattr(
        questionary,
        "text",
        lambda *args, **kwargs: _QueuedAnswer(next(text_answers)),
    )
    monkeypatch.setattr(questionary, "confirm", _confirm_handler)

    with pytest.raises(OnboardingCancelledError, match="not overwritten"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths2,
            non_interactive=False,
            include_default_employers=False,
            console=console,
            confirm_fn=lambda _: True,
        )

    assert len(overwrite_prompts) == 2
    assert "profile.yaml" in overwrite_prompts[0] and "sources.yaml" not in overwrite_prompts[0]
    assert "sources.yaml" in overwrite_prompts[1] and "profile.yaml" not in overwrite_prompts[1]
    assert paths2.profile_path.read_text(encoding="utf-8") == "existing-profile-v1\n"
    assert paths2.sources_path.read_text(encoding="utf-8") == "late-arriving-sources\n"


def test_failed_second_write_cancellation_and_symlink_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cv_file = tmp_path / "resume.txt"
    cv_file.write_text(SAMPLE_CV_TEXT, encoding="utf-8")
    console = Console(file=io.StringIO(), force_terminal=False)
    llm = _MockLLMClient(_sample_analysis_payload())

    # Case 1: Directory at sources.yaml destination fails BEFORE touching original profile.yaml.
    paths_dir = resolve_paths(config_dir=tmp_path / "cfg_dir", state_dir=tmp_path / "state_dir")
    paths_dir.ensure_dirs()
    paths_dir.profile_path.write_text("original-profile-dir-case\n", encoding="utf-8")
    paths_dir.sources_path.mkdir()

    with pytest.raises(OnboardingError, match="is a directory"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_dir,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert paths_dir.profile_path.read_text(encoding="utf-8") == "original-profile-dir-case\n"
    assert paths_dir.sources_path.is_dir()
    assert list(paths_dir.config_dir.glob("*.stage")) == []

    real_replace = os.replace

    def _fail_sources_with(exc_factory: Any) -> Any:
        def _wrapper(src: Any, dst: Any) -> None:
            if Path(dst).name == "sources.yaml" and ".stage" in Path(src).name:
                raise exc_factory()
            real_replace(src, dst)

        return _wrapper

    # Case 2: OSError during second replacement restores regular profile.yaml bytes.
    paths_rb = resolve_paths(config_dir=tmp_path / "cfg_rb", state_dir=tmp_path / "state_rb")
    paths_rb.ensure_dirs()
    paths_rb.profile_path.write_text("original-profile-rollback\n", encoding="utf-8")
    paths_rb.sources_path.write_text("original-sources-rollback\n", encoding="utf-8")
    monkeypatch.setattr(
        os,
        "replace",
        _fail_sources_with(lambda: OSError("simulated disk failure committing sources.yaml")),
    )
    with pytest.raises(OnboardingError, match="simulated disk failure"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_rb,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert paths_rb.profile_path.read_text(encoding="utf-8") == "original-profile-rollback\n"
    assert paths_rb.sources_path.read_text(encoding="utf-8") == "original-sources-rollback\n"
    assert list(paths_rb.config_dir.glob("*.stage")) == []

    # Case 3: KeyboardInterrupt during second replacement rolls back profile.yaml cleanly!
    paths_ki = resolve_paths(config_dir=tmp_path / "cfg_ki", state_dir=tmp_path / "state_ki")
    paths_ki.ensure_dirs()
    paths_ki.profile_path.write_text("original-before-ctrl-c\n", encoding="utf-8")
    paths_ki.sources_path.write_text("original-sources-before-ctrl-c\n", encoding="utf-8")
    monkeypatch.setattr(os, "replace", _fail_sources_with(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_ki,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert paths_ki.profile_path.read_text(encoding="utf-8") == "original-before-ctrl-c\n"
    assert paths_ki.sources_path.read_text(encoding="utf-8") == "original-sources-before-ctrl-c\n"
    assert list(paths_ki.config_dir.glob("*.stage")) == []

    # Case 4: Working symlink at profile.yaml is restored as the EXACT original symlink on rollback.
    paths_sym = resolve_paths(config_dir=tmp_path / "cfg_sym", state_dir=tmp_path / "state_sym")
    paths_sym.ensure_dirs()
    real_target = tmp_path / "linked_profile_target.yaml"
    real_target.write_text("linked-profile-content\n", encoding="utf-8")
    paths_sym.profile_path.symlink_to(real_target)
    monkeypatch.setattr(os, "replace", _fail_sources_with(lambda: OSError("sources write failed")))
    with pytest.raises(OnboardingError, match="sources write failed"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_sym,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert os.path.islink(paths_sym.profile_path)
    assert os.readlink(paths_sym.profile_path) == str(real_target)
    assert real_target.read_text(encoding="utf-8") == "linked-profile-content\n"

    # Case 5: Dangling symlink at profile.yaml is restored as the EXACT original dangling symlink.
    paths_dang = resolve_paths(
        config_dir=tmp_path / "cfg_dang",
        state_dir=tmp_path / "state_dang",
    )
    paths_dang.ensure_dirs()
    dangling_target = str(tmp_path / "does_not_exist_yet.yaml")
    paths_dang.profile_path.symlink_to(dangling_target)
    with pytest.raises(OnboardingError, match="sources write failed"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_dang,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert os.path.islink(paths_dang.profile_path)
    assert os.readlink(paths_dang.profile_path) == dangling_target

    # Case 6: Rollback on fresh directory removes newly created profile.yaml when sources.yaml fails.
    paths_fresh = resolve_paths(
        config_dir=tmp_path / "cfg_fresh",
        state_dir=tmp_path / "state_fresh",
    )
    with pytest.raises(OnboardingError, match="sources write failed"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_fresh,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert not paths_fresh.profile_path.exists()
    assert not paths_fresh.sources_path.exists()
    assert list(paths_fresh.config_dir.glob("*.stage")) == []


def test_competing_concurrent_saves_never_leave_mismatched_config_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cv_file = tmp_path / "resume.txt"
    cv_file.write_text(SAMPLE_CV_TEXT, encoding="utf-8")
    paths = resolve_paths(config_dir=tmp_path / "cfg_race", state_dir=tmp_path / "state_race")
    llm = _MockLLMClient(_sample_analysis_payload())

    # Inject a deliberate pause right after profile.yaml is replaced and before sources.yaml
    # is replaced; without the config-directory lock, two threads would interleave into a
    # mismatched (NO profile + DE sources) or (DE profile + NO sources) pair.
    real_replace = os.replace
    first_profile_replaced = threading.Event()

    def _slow_replace(src: Any, dst: Any) -> None:
        real_replace(src, dst)
        if Path(dst).name == "profile.yaml" and ".stage" in Path(src).name:
            first_profile_replaced.set()
            time.sleep(0.08)

    monkeypatch.setattr(os, "replace", _slow_replace)

    errors: list[BaseException] = []

    def _run_save(primary: tuple[str, ...]) -> None:
        try:
            run_onboarding_wizard(
                cv_file,
                llm_client=llm,
                paths=paths,
                non_interactive=True,
                yes=True,
                accept_disclosure=True,
                primary_countries=primary,
                secondary_countries=(),
                include_default_employers=False,
                console=Console(file=io.StringIO(), force_terminal=False),
            )
        except BaseException as exc:
            errors.append(exc)

    # Run A uses NO -> bindeleddet.enabled=True; Run B uses DE -> bindeleddet.enabled=False.
    t1 = threading.Thread(target=_run_save, args=(("NO",),))
    t2 = threading.Thread(target=_run_save, args=(("DE",),))
    t1.start()
    assert first_profile_replaced.wait(timeout=5.0)
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert not errors
    final_profile = load_profile(paths.profile_path)
    final_sources = load_sources(paths.sources_path)
    expected_bindeleddet = "NO" in final_profile.geography.primary_countries
    assert final_sources.bindeleddet.enabled is expected_bindeleddet


def test_interactive_cancellation_raises_onboarding_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cv_file = tmp_path / "resume.txt"
    cv_file.write_text(SAMPLE_CV_TEXT, encoding="utf-8")
    paths = resolve_paths(config_dir=tmp_path / "cfg", state_dir=tmp_path / "state")
    llm = _MockLLMClient(_sample_analysis_payload())
    console = Console(file=io.StringIO(), force_terminal=False)

    monkeypatch.setattr(
        questionary,
        "checkbox",
        lambda *args, **kwargs: _QueuedAnswer(None),
    )

    with pytest.raises(OnboardingCancelledError):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths,
            non_interactive=False,
            console=console,
            confirm_fn=lambda _: True,
        )
    assert not paths.profile_path.exists()
    assert not paths.sources_path.exists()


def test_no_clobber_when_sources_created_during_staging_and_rollback_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cv_file = tmp_path / "resume.txt"
    cv_file.write_text(SAMPLE_CV_TEXT, encoding="utf-8")
    console = Console(file=io.StringIO(), force_terminal=False)
    llm = _MockLLMClient(_sample_analysis_payload())

    # 1. External editor creates sources.yaml DURING staging in interactive mode:
    # atomic no-clobber link detects FileExistsError, rolls back profile.yaml, and prompts
    # for sources.yaml overwrite approval instead of silently clobbering it.
    paths_noclobber = resolve_paths(
        config_dir=tmp_path / "cfg_noclobber",
        state_dir=tmp_path / "state_noclobber",
    )
    paths_noclobber.ensure_dirs()
    paths_noclobber.profile_path.write_text("original-profile-before-race\n", encoding="utf-8")

    real_save_sources = wizard_mod.save_sources
    created_during_stage = False

    def _inject_external_sources_during_staging(sources_obj: Any, target: Path) -> Path:
        nonlocal created_during_stage
        result = real_save_sources(sources_obj, target)
        if not created_during_stage:
            created_during_stage = True
            paths_noclobber.sources_path.write_text(
                "external-editor-sources\n",
                encoding="utf-8",
            )
        return result

    monkeypatch.setattr(wizard_mod, "save_sources", _inject_external_sources_during_staging)

    overwrite_prompts: list[str] = []
    checkbox_answers = iter(
        [
            ["ai_research", "ml_engineering", "quant_ml"],
            ["internship", "graduate"],
            ["exclude_senior_titles"],
            ["bindeleddet"],
        ]
    )
    select_answers = iter(["Continue with selected tracks", "yes", "terminal"])
    text_answers = iter(["NO", "", "", "English", "EU/EEA", "5", "42"])

    def _confirm_noclobber(message: str, **kwargs: Any) -> _QueuedAnswer:
        if "Overwrite existing files?" in message:
            overwrite_prompts.append(message)
            # Approve initial profile.yaml overwrite, decline late sources.yaml overwrite.
            return _QueuedAnswer(len(overwrite_prompts) == 1)
        return _QueuedAnswer(True)

    monkeypatch.setattr(
        questionary,
        "checkbox",
        lambda *args, **kwargs: _QueuedAnswer(next(checkbox_answers)),
    )
    monkeypatch.setattr(
        questionary,
        "select",
        lambda *args, **kwargs: _QueuedAnswer(next(select_answers)),
    )
    monkeypatch.setattr(
        questionary,
        "text",
        lambda *args, **kwargs: _QueuedAnswer(next(text_answers)),
    )
    monkeypatch.setattr(questionary, "confirm", _confirm_noclobber)

    with pytest.raises(OnboardingCancelledError, match="not overwritten"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_noclobber,
            non_interactive=False,
            include_default_employers=False,
            console=console,
            confirm_fn=lambda _: True,
        )

    assert len(overwrite_prompts) == 2
    assert "profile.yaml" in overwrite_prompts[0]
    assert "sources.yaml" in overwrite_prompts[1]
    assert (
        paths_noclobber.profile_path.read_text(encoding="utf-8")
        == "original-profile-before-race\n"
    )
    assert (
        paths_noclobber.sources_path.read_text(encoding="utf-8")
        == "external-editor-sources\n"
    )
    assert list(paths_noclobber.config_dir.glob("*.stage")) == []
    monkeypatch.setattr(wizard_mod, "save_sources", real_save_sources)

    # 2. Second-replace failure COMBINED with stage unlink failure must still restore
    # profile.yaml AND preserve the original failure message.
    paths_unlink = resolve_paths(
        config_dir=tmp_path / "cfg_unlink",
        state_dir=tmp_path / "state_unlink",
    )
    paths_unlink.ensure_dirs()
    paths_unlink.profile_path.write_text("must-survive-unlink-failure\n", encoding="utf-8")
    paths_unlink.sources_path.write_text("original-sources-unlink\n", encoding="utf-8")

    real_replace = os.replace
    real_unlink = Path.unlink

    def _fail_sources_replace(src: Any, dst: Any) -> None:
        if Path(dst).name == "sources.yaml" and ".stage" in Path(src).name:
            raise OSError("primary sources commit failure")
        real_replace(src, dst)

    def _fail_stage_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith(".stage"):
            raise PermissionError("simulated stage unlink failure")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(os, "replace", _fail_sources_replace)
    monkeypatch.setattr(Path, "unlink", _fail_stage_unlink)

    with pytest.raises(OnboardingError, match="primary sources commit failure"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_unlink,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert (
        paths_unlink.profile_path.read_text(encoding="utf-8")
        == "must-survive-unlink-failure\n"
    )
    assert (
        paths_unlink.sources_path.read_text(encoding="utf-8")
        == "original-sources-unlink\n"
    )
    monkeypatch.setattr(os, "replace", real_replace)
    monkeypatch.setattr(Path, "unlink", real_unlink)

    # 3. Real SIGINT delivered during staging must clean up all hidden .stage files.
    paths_sigint = resolve_paths(
        config_dir=tmp_path / "cfg_sigint",
        state_dir=tmp_path / "state_sigint",
    )

    def _deliver_sigint_during_staging(sources_obj: Any, target: Path) -> Path:
        os.kill(os.getpid(), signal.SIGINT)
        return real_save_sources(sources_obj, target)

    monkeypatch.setattr(wizard_mod, "save_sources", _deliver_sigint_during_staging)
    with pytest.raises(KeyboardInterrupt):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_sigint,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert list(paths_sigint.config_dir.glob("*.stage")) == []
    assert not paths_sigint.profile_path.exists()
    assert not paths_sigint.sources_path.exists()
    monkeypatch.setattr(wizard_mod, "save_sources", real_save_sources)

    # 4. KeyboardInterrupt during lock acquisition must release the thread lock so a
    # subsequent onboarding attempt on the same directory succeeds without deadlocking.
    paths_lock = resolve_paths(
        config_dir=tmp_path / "cfg_lock",
        state_dir=tmp_path / "state_lock",
    )
    real_flock = fcntl.flock
    flock_calls = 0

    def _interrupt_first_flock(fd: int, op: int) -> None:
        nonlocal flock_calls
        flock_calls += 1
        if flock_calls == 1 and op == fcntl.LOCK_EX:
            raise KeyboardInterrupt
        real_flock(fd, op)

    monkeypatch.setattr(fcntl, "flock", _interrupt_first_flock)
    with pytest.raises(KeyboardInterrupt):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_lock,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )

    # Subsequent attempt must acquire the same directory lock and complete cleanly.
    recovered = run_onboarding_wizard(
        cv_file,
        llm_client=llm,
        paths=paths_lock,
        non_interactive=True,
        yes=True,
        accept_disclosure=True,
        include_default_employers=False,
        console=console,
    )
    assert recovered.profile_path.is_file()
    assert recovered.sources_path.is_file()

    # 5. External editor replaces profile.yaml AFTER profile publication and BEFORE sources
    # collision -> rollback detects changed inode identity, preserves external edit, and reports conflict.
    paths_ext = resolve_paths(
        config_dir=tmp_path / "cfg_ext",
        state_dir=tmp_path / "state_ext",
    )
    paths_ext.ensure_dirs()
    real_link = os.link

    def _replace_profile_before_sources_collision(src: Any, dst: Any) -> None:
        if Path(dst).name == "sources.yaml":
            # Simulate an external editor replacing profile.yaml with a new inode AND creating sources.yaml.
            ext_tmp = paths_ext.config_dir / ".ext_edit.tmp"
            ext_tmp.write_text("external-editor-profile-edit\n", encoding="utf-8")
            os.replace(ext_tmp, paths_ext.profile_path)
            paths_ext.sources_path.write_text("external-editor-sources\n", encoding="utf-8")
        real_link(src, dst)

    monkeypatch.setattr(os, "link", _replace_profile_before_sources_collision)
    checkbox_ext = iter(
        [
            ["ai_research", "ml_engineering", "quant_ml"],
            ["internship", "graduate"],
            ["exclude_senior_titles"],
            ["bindeleddet"],
        ]
    )
    select_ext = iter(["Continue with selected tracks", "yes", "terminal"])
    text_ext = iter(["NO", "", "", "English", "EU/EEA", "5", "42"])
    monkeypatch.setattr(
        questionary,
        "checkbox",
        lambda *args, **kwargs: _QueuedAnswer(next(checkbox_ext)),
    )
    monkeypatch.setattr(
        questionary,
        "select",
        lambda *args, **kwargs: _QueuedAnswer(next(select_ext)),
    )
    monkeypatch.setattr(
        questionary,
        "text",
        lambda *args, **kwargs: _QueuedAnswer(next(text_ext)),
    )
    monkeypatch.setattr(questionary, "confirm", lambda *args, **kwargs: _QueuedAnswer(True))

    with pytest.raises(OnboardingError, match="Concurrent external modification"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_ext,
            non_interactive=False,
            include_default_employers=False,
            console=console,
            confirm_fn=lambda _: True,
        )
    assert (
        paths_ext.profile_path.read_text(encoding="utf-8")
        == "external-editor-profile-edit\n"
    )
    assert (
        paths_ext.sources_path.read_text(encoding="utf-8")
        == "external-editor-sources\n"
    )
    monkeypatch.setattr(os, "link", real_link)

    # 6. SIGINT delivered inside the protected commit block followed by a publish error must
    # preserve the original publish error instead of replacing it with KeyboardInterrupt.
    paths_sig_err = resolve_paths(
        config_dir=tmp_path / "cfg_sig_err",
        state_dir=tmp_path / "state_sig_err",
    )
    paths_sig_err.ensure_dirs()
    paths_sig_err.profile_path.write_text("orig-sig-err\n", encoding="utf-8")

    def _sigint_then_fail_sources(src: Any, dst: Any) -> None:
        if Path(dst).name == "sources.yaml" and ".stage" in Path(src).name:
            os.kill(os.getpid(), signal.SIGINT)
            raise OSError("real publish failure must win")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _sigint_then_fail_sources)
    with pytest.raises(OnboardingError, match="real publish failure must win"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_sig_err,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert paths_sig_err.profile_path.read_text(encoding="utf-8") == "orig-sig-err\n"
    monkeypatch.setattr(os, "replace", real_replace)

    # 7. Unsupported hard links on an unapproved destination fail cleanly without partial write.
    paths_nolink = resolve_paths(
        config_dir=tmp_path / "cfg_nolink",
        state_dir=tmp_path / "state_nolink",
    )
    monkeypatch.setattr(
        os,
        "link",
        lambda src, dst: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no hard links")),
    )
    checkbox_nl = iter(
        [
            ["ai_research", "ml_engineering", "quant_ml"],
            ["internship", "graduate"],
            ["exclude_senior_titles"],
            ["bindeleddet"],
        ]
    )
    select_nl = iter(["Continue with selected tracks", "yes", "terminal"])
    text_nl = iter(["NO", "", "", "English", "EU/EEA", "5", "42"])
    monkeypatch.setattr(
        questionary,
        "checkbox",
        lambda *args, **kwargs: _QueuedAnswer(next(checkbox_nl)),
    )
    monkeypatch.setattr(
        questionary,
        "select",
        lambda *args, **kwargs: _QueuedAnswer(next(select_nl)),
    )
    monkeypatch.setattr(
        questionary,
        "text",
        lambda *args, **kwargs: _QueuedAnswer(next(text_nl)),
    )
    monkeypatch.setattr(questionary, "confirm", lambda *args, **kwargs: _QueuedAnswer(True))
    with pytest.raises(OnboardingError, match="does not support hard links"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_nolink,
            non_interactive=False,
            include_default_employers=False,
            console=console,
            confirm_fn=lambda _: True,
        )
    assert not paths_nolink.profile_path.exists()
    assert not paths_nolink.sources_path.exists()
    monkeypatch.setattr(os, "link", real_link)

    # 8. SIGINT during fsync inside save_profile cleans up orphaned .tmp files via wizard finally.
    paths_fsync = resolve_paths(
        config_dir=tmp_path / "cfg_fsync",
        state_dir=tmp_path / "state_fsync",
    )
    real_fsync = os.fsync
    fsync_killed = False

    def _sigint_on_first_fsync(fd: int) -> None:
        nonlocal fsync_killed
        if not fsync_killed:
            fsync_killed = True
            os.kill(os.getpid(), signal.SIGINT)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _sigint_on_first_fsync)
    with pytest.raises(KeyboardInterrupt):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_fsync,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert list(paths_fsync.config_dir.glob("*.tmp")) == []
    assert list(paths_fsync.config_dir.glob("*.stage")) == []
    monkeypatch.setattr(os, "fsync", real_fsync)

    # 9. Special file (FIFO) appearing at unapproved profile.yaml during staging does not hang
    # in backup reading — os.link detects collision cleanly and triggers overwrite prompt.
    paths_fifo = resolve_paths(
        config_dir=tmp_path / "cfg_fifo",
        state_dir=tmp_path / "state_fifo",
    )
    paths_fifo.ensure_dirs()
    fifo_created = False

    def _create_fifo_during_staging(sources_obj: Any, target: Path) -> Path:
        nonlocal fifo_created
        res = real_save_sources(sources_obj, target)
        if not fifo_created:
            fifo_created = True
            os.mkfifo(paths_fifo.profile_path)
        return res

    monkeypatch.setattr(wizard_mod, "save_sources", _create_fifo_during_staging)
    checkbox_f = iter(
        [
            ["ai_research", "ml_engineering", "quant_ml"],
            ["internship", "graduate"],
            ["exclude_senior_titles"],
            ["bindeleddet"],
        ]
    )
    select_f = iter(["Continue with selected tracks", "yes", "terminal"])
    text_f = iter(["NO", "", "", "English", "EU/EEA", "5", "42"])
    monkeypatch.setattr(
        questionary,
        "checkbox",
        lambda *args, **kwargs: _QueuedAnswer(next(checkbox_f)),
    )
    monkeypatch.setattr(
        questionary,
        "select",
        lambda *args, **kwargs: _QueuedAnswer(next(select_f)),
    )
    monkeypatch.setattr(
        questionary,
        "text",
        lambda *args, **kwargs: _QueuedAnswer(next(text_f)),
    )
    monkeypatch.setattr(
        questionary,
        "confirm",
        lambda message, **kwargs: _QueuedAnswer(False if "Overwrite" in message else True),
    )
    with pytest.raises(OnboardingCancelledError, match="not overwritten"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_fifo,
            non_interactive=False,
            include_default_employers=False,
            console=console,
            confirm_fn=lambda _: True,
        )
    assert paths_fifo.profile_path.is_fifo()
    monkeypatch.setattr(wizard_mod, "save_sources", real_save_sources)

    # 10. Existing FIFO at sources.yaml in non-interactive --yes mode must be rejected before
    # touching profile.yaml, preserving both the FIFO and original profile.yaml.
    paths_src_fifo = resolve_paths(
        config_dir=tmp_path / "cfg_src_fifo",
        state_dir=tmp_path / "state_src_fifo",
    )
    paths_src_fifo.ensure_dirs()
    paths_src_fifo.profile_path.write_text("keep-profile-on-src-fifo\n", encoding="utf-8")
    os.mkfifo(paths_src_fifo.sources_path)
    with pytest.raises(OnboardingError, match="not a regular file or symlink"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_src_fifo,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert paths_src_fifo.sources_path.is_fifo()
    assert paths_src_fifo.profile_path.read_text(encoding="utf-8") == "keep-profile-on-src-fifo\n"

    # 11. External editor replaces profile.yaml DURING restore-file fsync -> rollback rechecks
    # inode immediately before final replace, discards restore temp, and preserves external edit.
    paths_restore_race = resolve_paths(
        config_dir=tmp_path / "cfg_restore_race",
        state_dir=tmp_path / "state_restore_race",
    )
    paths_restore_race.ensure_dirs()
    paths_restore_race.profile_path.write_text("original-before-restore-race\n", encoding="utf-8")
    paths_restore_race.sources_path.write_text("original-sources-race\n", encoding="utf-8")

    in_rollback = False

    def _fail_sources_and_arm_fsync(src: Any, dst: Any) -> None:
        nonlocal in_rollback
        if Path(dst).name == "sources.yaml" and ".stage" in Path(src).name:
            in_rollback = True
            raise OSError("sources commit failed")
        real_replace(src, dst)

    def _external_edit_during_restore_fsync(fd: int) -> None:
        nonlocal in_rollback
        real_fsync(fd)
        if in_rollback:
            in_rollback = False
            ext_tmp = paths_restore_race.config_dir / ".ext_restore_race.tmp"
            ext_tmp.write_text("external-edit-during-restore-fsync\n", encoding="utf-8")
            real_replace(ext_tmp, paths_restore_race.profile_path)

    monkeypatch.setattr(os, "replace", _fail_sources_and_arm_fsync)
    monkeypatch.setattr(os, "fsync", _external_edit_during_restore_fsync)
    with pytest.raises(OnboardingError, match="Concurrent external modification"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_restore_race,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert (
        paths_restore_race.profile_path.read_text(encoding="utf-8")
        == "external-edit-during-restore-fsync\n"
    )
    assert list(paths_restore_race.config_dir.glob("*.restore.*.tmp")) == []
    monkeypatch.setattr(os, "replace", real_replace)
    monkeypatch.setattr(os, "fsync", real_fsync)

    # 12. sources.yaml changes into a FIFO AFTER initial type validation (right after profile
    # is published) -> recheck before authorized replace rejects FIFO and rolls back profile.yaml.
    paths_late_fifo = resolve_paths(
        config_dir=tmp_path / "cfg_late_fifo",
        state_dir=tmp_path / "state_late_fifo",
    )
    paths_late_fifo.ensure_dirs()
    paths_late_fifo.profile_path.write_text("orig-before-late-fifo\n", encoding="utf-8")

    def _create_fifo_after_profile_publish(src: Any, dst: Any) -> None:
        real_replace(src, dst)
        if Path(dst).name == "profile.yaml" and ".stage" in Path(src).name:
            os.mkfifo(paths_late_fifo.sources_path)

    monkeypatch.setattr(os, "replace", _create_fifo_after_profile_publish)
    with pytest.raises(OnboardingError, match="not a regular file or symlink"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_late_fifo,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert paths_late_fifo.sources_path.is_fifo()
    assert paths_late_fifo.profile_path.read_text(encoding="utf-8") == "orig-before-late-fifo\n"
    monkeypatch.setattr(os, "replace", real_replace)

    # 13. profile.yaml swapped to a symlink between lstat and O_NOFOLLOW open in _capture_backup_entry
    # fails cleanly without following the symlink.
    paths_swap = resolve_paths(
        config_dir=tmp_path / "cfg_swap",
        state_dir=tmp_path / "state_swap",
    )
    paths_swap.ensure_dirs()
    paths_swap.profile_path.write_text("regular-before-swap\n", encoding="utf-8")
    secret_other = tmp_path / "secret_target.txt"
    secret_other.write_text("do-not-read-me\n", encoding="utf-8")

    real_open = os.open

    def _swap_to_symlink_before_open(path: Any, flags: int, *args: Any) -> int:
        if Path(path) == paths_swap.profile_path and (flags & getattr(os, "O_NOFOLLOW", 0)):
            paths_swap.profile_path.unlink()
            paths_swap.profile_path.symlink_to(secret_other)
        return real_open(path, flags, *args)

    monkeypatch.setattr(os, "open", _swap_to_symlink_before_open)
    with pytest.raises(OnboardingError, match="changed or could not be opened safely"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_swap,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    monkeypatch.setattr(os, "open", real_open)

    # 14. External editor modifies profile.yaml IN PLACE (same inode, modified bytes) after
    # profile publication and before sources save fails -> content fingerprint mismatch preserves
    # the external in-place edit and reports the conflict.
    paths_inplace = resolve_paths(
        config_dir=tmp_path / "cfg_inplace",
        state_dir=tmp_path / "state_inplace",
    )
    paths_inplace.ensure_dirs()
    paths_inplace.profile_path.write_text("original-before-inplace\n", encoding="utf-8")

    def _inplace_edit_before_sources_fail(src: Any, dst: Any) -> None:
        if Path(dst).name == "sources.yaml" and ".stage" in Path(src).name:
            # In-place write keeps st_ino identical while changing file content.
            with paths_inplace.profile_path.open("wb") as handle:
                handle.write(b"external-inplace-edit\n")
            raise OSError("sources commit failed after inplace edit")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _inplace_edit_before_sources_fail)
    with pytest.raises(OnboardingError, match="Concurrent external modification"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_inplace,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert paths_inplace.profile_path.read_text(encoding="utf-8") == "external-inplace-edit\n"
    monkeypatch.setattr(os, "replace", real_replace)

    # 15. External editor replaces profile.yaml WHILE the fingerprint is being read/hashed
    # during rollback -> post-hash lstat detects the new inode and preserves the editor's file.
    paths_hash_race = resolve_paths(
        config_dir=tmp_path / "cfg_hash_race",
        state_dir=tmp_path / "state_hash_race",
    )
    paths_hash_race.ensure_dirs()
    paths_hash_race.profile_path.write_text("original-before-hash-race\n", encoding="utf-8")

    real_sha256 = hashlib.sha256
    armed_hash_race = False

    def _fail_sources_and_arm_hash_race(src: Any, dst: Any) -> None:
        nonlocal armed_hash_race
        if Path(dst).name == "sources.yaml" and ".stage" in Path(src).name:
            armed_hash_race = True
            raise OSError("sources commit failed before hash race")
        real_replace(src, dst)

    def _replace_profile_during_hash(data: bytes = b"") -> Any:
        nonlocal armed_hash_race
        digest_obj = real_sha256(data)
        if armed_hash_race:
            armed_hash_race = False
            ext_tmp = paths_hash_race.config_dir / ".ext_hash_race.tmp"
            ext_tmp.write_text("external-edit-during-hash\n", encoding="utf-8")
            real_replace(ext_tmp, paths_hash_race.profile_path)
        return digest_obj

    monkeypatch.setattr(os, "replace", _fail_sources_and_arm_hash_race)
    monkeypatch.setattr(hashlib, "sha256", _replace_profile_during_hash)
    with pytest.raises(OnboardingError, match="Concurrent external modification"):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_hash_race,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert (
        paths_hash_race.profile_path.read_text(encoding="utf-8")
        == "external-edit-during-hash\n"
    )
    monkeypatch.setattr(os, "replace", real_replace)
    monkeypatch.setattr(hashlib, "sha256", real_sha256)

    # 16. Real SIGINT during first publish aborts before sources.yaml and rolls back profile.yaml;
    # real SIGINT during second publish (which succeeds) returns success with both files committed.
    paths_sig1 = resolve_paths(
        config_dir=tmp_path / "cfg_sig_pub1",
        state_dir=tmp_path / "state_sig_pub1",
    )
    paths_sig1.ensure_dirs()
    paths_sig1.profile_path.write_text("orig-before-sig1\n", encoding="utf-8")
    paths_sig1.sources_path.write_text("orig-sources-sig1\n", encoding="utf-8")

    def _sigint_on_first_publish(src: Any, dst: Any) -> None:
        real_replace(src, dst)
        if Path(dst).name == "profile.yaml" and ".stage" in Path(src).name:
            os.kill(os.getpid(), signal.SIGINT)

    monkeypatch.setattr(os, "replace", _sigint_on_first_publish)
    with pytest.raises(KeyboardInterrupt):
        run_onboarding_wizard(
            cv_file,
            llm_client=llm,
            paths=paths_sig1,
            non_interactive=True,
            yes=True,
            accept_disclosure=True,
            include_default_employers=False,
            console=console,
        )
    assert paths_sig1.profile_path.read_text(encoding="utf-8") == "orig-before-sig1\n"
    assert paths_sig1.sources_path.read_text(encoding="utf-8") == "orig-sources-sig1\n"

    paths_sig2 = resolve_paths(
        config_dir=tmp_path / "cfg_sig_pub2",
        state_dir=tmp_path / "state_sig_pub2",
    )

    def _sigint_on_second_publish(src: Any, dst: Any) -> None:
        real_replace(src, dst)
        if Path(dst).name == "sources.yaml" and ".stage" in Path(src).name:
            os.kill(os.getpid(), signal.SIGINT)

    monkeypatch.setattr(os, "replace", _sigint_on_second_publish)
    res_sig2 = run_onboarding_wizard(
        cv_file,
        llm_client=llm,
        paths=paths_sig2,
        non_interactive=True,
        yes=True,
        accept_disclosure=True,
        include_default_employers=False,
        console=console,
    )
    assert load_profile(res_sig2.profile_path).candidate.name == "Ada Lovelace"
    assert load_sources(res_sig2.sources_path).version == 1
    monkeypatch.setattr(os, "replace", real_replace)


def test_suppress_pypdf_logs_silences_dynamic_child_logger(capsys: pytest.CaptureFixture[str]) -> None:
    import logging
    from job_crawler.onboarding.cv_extract import _suppress_pypdf_logs

    root = logging.getLogger()
    pypdf_root = logging.getLogger("pypdf")
    mid = logging.getLogger("pypdf._reader")
    prev_root_handlers = list(root.handlers)
    prev_pypdf_handlers = list(pypdf_root.handlers)
    prev_mid_handlers = list(mid.handlers)
    prev_mid_level = mid.level
    try:
        root.handlers.clear()
        pypdf_root.handlers.clear()
        mid.handlers.clear()
        mid.setLevel(logging.WARNING)
        with _suppress_pypdf_logs():
            logging.getLogger("pypdf._reader._dynamic_child_regression").warning("noisy warning")
        assert mid.level == logging.WARNING
        assert capsys.readouterr().err == ""
    finally:
        root.handlers[:] = prev_root_handlers
        pypdf_root.handlers[:] = prev_pypdf_handlers
        mid.handlers[:] = prev_mid_handlers
        mid.setLevel(prev_mid_level)

