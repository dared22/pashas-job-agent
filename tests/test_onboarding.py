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
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest
import questionary
from pydantic import BaseModel, ValidationError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from rich.console import Console

import job_crawler.onboarding.cv_extract as cv_extract_mod
import job_crawler.onboarding.wizard as wizard_mod
from _helpers import FakeLLMClient
from job_crawler.config import AppPaths, load_profile, load_sources, resolve_paths
from job_crawler.llm import DEFAULT_OPENAI_BASE_URL, LLMResponseError, OpenAICompatClient
from job_crawler.models import LLMClient
from job_crawler.onboarding import (
    CV_ANALYSIS_SYSTEM_PROMPT,
    CVExtractionError,
    DisclosureDeclinedError,
    OnboardingCancelledError,
    OnboardingCVAnalysis,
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
from job_crawler.onboarding.cv_extract import _suppress_pypdf_logs

T = TypeVar("T", bound=BaseModel)
SAMPLE_CV_TEXT = "Ada Lovelace\nMSc AI & ML\nSkills: Python, PyTorch, Time Series forecasting\n"


class _ValidatingLLMClient(FakeLLMClient):
    """FakeLLMClient validating a payload dict against any dynamic response_model."""

    def __init__(
        self, payload: dict[str, Any], *, model: str = "gpt-4o-mini", base_url: str | None = None
    ) -> None:
        super().__init__([], model=model, base_url=base_url)
        self._payload = payload

    def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
        self.calls.append((system, user, response_model))
        return response_model.model_validate(self._payload)


class _QueuedAnswer:
    def __init__(self, value: Any) -> None:
        self._value = value

    def ask(self) -> Any:
        return self._value


def _silent_console(buf: io.StringIO | None = None, width: int = 100) -> Console:
    return Console(
        file=buf if buf is not None else io.StringIO(), force_terminal=False, width=width
    )


def _paths(
    tmp_path: Path,
    tag: str = "",
    *,
    profile: str | None = None,
    sources: str | None = None,
    ensure: bool = False,
) -> AppPaths:
    s = f"_{tag}" if tag else ""
    p = resolve_paths(config_dir=tmp_path / f"cfg{s}", state_dir=tmp_path / f"state{s}")
    if ensure or profile is not None or sources is not None:
        p.ensure_dirs()
    if profile is not None:
        p.profile_path.write_text(profile, encoding="utf-8")
    if sources is not None:
        p.sources_path.write_text(sources, encoding="utf-8")
    return p


def _write_cv(tmp_path: Path, text: str = SAMPLE_CV_TEXT, name: str = "resume.txt") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _create_text_pdf(path: Path, pages: list[str], *, password: str | None = None) -> Path:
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
            escaped = page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password is not None:
        writer.encrypt(password)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def _make_llm_transport(responses: list[str]) -> tuple[httpx.MockTransport, list[dict[str, Any]]]:
    queue, calls = list(responses), []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode("utf-8")))
        payload = {
            "id": "chatcmpl-onboard",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": queue.pop(0)},
                    "finish_reason": "stop",
                }
            ],
        }
        return httpx.Response(200, json=payload, request=request)

    return httpx.MockTransport(handler), calls


def _track(
    tid: str, name: str, cv_evidence: list[str], search_queries: list[str], **extra: Any
) -> dict[str, Any]:
    return {
        "id": tid,
        "name": name,
        "description": f"{name} grounded in CV.",
        "cv_evidence": cv_evidence,
        "search_queries": search_queries,
        **extra,
    }


def _sample_analysis_payload() -> dict[str, Any]:
    return {
        "candidate_name": "Ada Lovelace",
        "summary": "MSc AI & ML candidate specializing in PyTorch, time-series forecasting, and distributed systems.",
        "graduation_year": 2027,
        "inferred_skills": ["Python", "PyTorch", "Time Series", "CUDA", "SQL"],
        "languages": ["English", "Norwegian"],
        "suggested_seniority": ["internship", "graduate", "junior"],
        "suggested_tracks": [
            _track(
                "ai_research",
                "AI Research",
                ["MSc AI & ML", "Time Series"],
                ["research engineer intern", "applied scientist graduate"],
                icon="🔬",
                description="Applied ML research and scientific time-series modeling.",
                base_points=27,
                title_keywords=["research engineer", "applied scientist"],
                body_keywords=["pytorch", "time series", "forecasting"],
                require_priority_employer=False,
            ),
            _track(
                "ml_engineering",
                "ML Engineering",
                ["PyTorch"],
                ["machine learning engineer graduate", "ai engineer junior"],
                icon="🤖",
                description="Production ML systems, training pipelines, and foundation models.",
                base_points=25,
                title_keywords=["machine learning engineer", "ai engineer"],
                body_keywords=["pytorch", "cuda", "distributed training"],
                require_priority_employer=False,
            ),
            _track(
                "quant_ml",
                "Quant + ML",
                ["Python", "Time Series"],
                ["quantitative researcher intern"],
                icon="📈",
                description="Quantitative research and ML in systematic trading.",
                base_points=26,
                title_keywords=["quantitative researcher", "quant developer"],
                body_keywords=["quantitative", "time series", "python"],
                require_priority_employer=False,
            ),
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


def _run_auto(cv_file: Path, llm: LLMClient, paths: AppPaths, **kw: Any) -> Any:
    return run_onboarding_wizard(
        cv_file,
        llm_client=llm,
        paths=paths,
        **{
            "non_interactive": True,
            "yes": True,
            "accept_disclosure": True,
            "include_default_employers": False,
            "console": _silent_console(),
            **kw,
        },
    )


def _run_interactive(cv_file: Path, llm: LLMClient, paths: AppPaths, **kw: Any) -> Any:
    return run_onboarding_wizard(
        cv_file,
        llm_client=llm,
        paths=paths,
        **{
            "non_interactive": False,
            "include_default_employers": False,
            "console": _silent_console(),
            "confirm_fn": lambda _: True,
            **kw,
        },
    )


def _run_retry_wizard(
    cv_file: Path, responses: list[dict[str, Any]], paths: AppPaths, *, max_retries: int = 1
) -> tuple[Any, list[dict[str, Any]]]:
    transport, calls = _make_llm_transport([json.dumps(r) for r in responses])
    with OpenAICompatClient(
        api_key="sk-test-12345678", max_retries=max_retries, backoff_base=0.0, transport=transport
    ) as llm:
        return _run_auto(cv_file, llm, paths), calls


def _patch_interactive(
    monkeypatch: pytest.MonkeyPatch,
    *,
    checkbox: Iterable[Any] | None = None,
    select: Iterable[Any] | None = None,
    text: Iterable[Any] | None = None,
    confirm: Iterable[Any] | Callable[..., _QueuedAnswer] | None = None,
    seen_styles: list[Any] | None = None,
) -> None:
    cb = iter(
        checkbox
        if checkbox is not None
        else [
            ["ai_research", "ml_engineering", "quant_ml"],
            ["internship", "graduate"],
            ["exclude_senior_titles"],
            ["bindeleddet"],
        ]
    )
    sel = iter(
        select if select is not None else ["Continue with selected tracks", "yes", "terminal"]
    )
    txt = iter(text if text is not None else ["NO", "", "", "English", "EU/EEA", "5", "42"])

    def _from(it: Any) -> Callable[..., _QueuedAnswer]:
        def _handler(message: str, **kwargs: Any) -> _QueuedAnswer:
            if seen_styles is not None:
                seen_styles.append(kwargs.get("style"))
            return _QueuedAnswer(next(it))

        return _handler

    monkeypatch.setattr(questionary, "checkbox", _from(cb))
    monkeypatch.setattr(questionary, "select", _from(sel))
    monkeypatch.setattr(questionary, "text", _from(txt))
    monkeypatch.setattr(
        questionary,
        "confirm",
        confirm
        if callable(confirm)
        else (
            _from(iter(confirm)) if confirm is not None else (lambda *a, **kw: _QueuedAnswer(True))
        ),
    )


def _is_stage_replace(src: Any, dst: Any, target_name: str) -> bool:
    return Path(dst).name == target_name and ".stage" in Path(src).name


def _fail_sources_replace(
    real_replace: Callable[[Any, Any], None], exc_factory: Callable[[], BaseException]
) -> Callable[[Any, Any], None]:
    def _wrapper(src: Any, dst: Any) -> None:
        if _is_stage_replace(src, dst, "sources.yaml"):
            raise exc_factory()
        real_replace(src, dst)

    return _wrapper


def _ext_replace(
    paths: AppPaths, content: str, tmp_name: str, replace_fn: Callable[[Any, Any], None]
) -> None:
    ext_tmp = paths.config_dir / tmp_name
    ext_tmp.write_text(content, encoding="utf-8")
    replace_fn(ext_tmp, paths.profile_path)


def _after_first_save_sources(
    real_save: Callable[[Any, Path], Path], callback: Callable[[], None]
) -> Callable[[Any, Path], Path]:
    done = False

    def _wrapper(sources_obj: Any, target: Path) -> Path:
        nonlocal done
        res = real_save(sources_obj, target)
        if not done:
            done = True
            callback()
        return res

    return _wrapper


# --- CV Extraction & Prompt Tests ---


def test_cv_extract_supports_pdf_md_and_txt(tmp_path: Path) -> None:
    txt_file = tmp_path / "resume.txt"
    txt_file.write_bytes(b"\xef\xbb\xbfAda Lovelace\r\n\r\n\r\nPython & PyTorch   \r\n")
    extracted_txt = extract_cv(txt_file)
    assert extracted_txt.filename == "resume.txt" and extracted_txt.extension == ".txt"
    assert extracted_txt.page_count is None
    assert (
        extracted_txt.text == "Ada Lovelace\n\nPython & PyTorch"
        and extracted_txt.char_count == len(extracted_txt.text)
    )

    md_file = _write_cv(tmp_path, "# Ada Lovelace\n\n- MSc AI\n- Python, PyTorch\n", "cv.MD")
    assert "MSc AI" in extract_cv_text(md_file)

    pdf_file = _create_text_pdf(
        tmp_path / "cv.pdf",
        ["Ada Lovelace - MSc AI Candidate", "Skills: Python, PyTorch, Forecasting"],
    )
    extracted_pdf = extract_cv(pdf_file)
    assert extracted_pdf.extension == ".pdf" and extracted_pdf.page_count == 2
    assert "Ada Lovelace" in extracted_pdf.text and "PyTorch" in extracted_pdf.text


@pytest.mark.parametrize(
    ("setup", "match", "max_bytes"),
    [
        (lambda d: d / "missing.pdf", "not found", None),
        (lambda d: d, "regular file", None),
        (lambda d: _write_cv(d, "fake docx", "resume.docx"), "Unsupported CV file extension", None),
        (lambda d: _write_cv(d, "", "empty.txt"), "empty", None),
        (lambda d: _write_cv(d, "   \n\t\n  ", "spaces.md"), "No readable text", None),
        (
            lambda d: ((p := d / "bad.txt").write_bytes(b"\xff\xfe\x00not-utf8"), p)[1],
            "UTF-8",
            None,
        ),
        (lambda d: _create_text_pdf(d / "blank.pdf", [""]), "scanned image", None),
        (
            lambda d: _create_text_pdf(
                d / "locked.pdf", ["Secret CV text"], password="secret-password"
            ),
            "password-protected|encrypted",
            None,
        ),
        (lambda d: _write_cv(d, "A" * 200, "big.txt"), "too large", 100),
    ],
)
def test_cv_extract_rejects_invalid_inputs(
    tmp_path: Path, setup: Callable[[Path], Path], match: str, max_bytes: int | None
) -> None:
    kwargs = {"max_bytes": max_bytes} if max_bytes is not None else {}
    with pytest.raises(CVExtractionError, match=match):
        extract_cv(setup(tmp_path), **kwargs)


def test_cv_extract_suppresses_pypdf_logs_on_corrupt_and_noisy_pdfs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"SYNTHETIC_PDF_MARKER_99999\n%PDF-1.4\nthis is corrupted garbage")
    caplog.clear()
    caplog.set_level(logging.WARNING)
    with pytest.raises(CVExtractionError, match="Failed to parse PDF") as pdf_exc:
        extract_cv(corrupt_pdf)
    assert pdf_exc.value.__cause__ is None
    assert (
        "SYNTH" not in str(pdf_exc.value)
        and "SYNTH" not in caplog.text
        and "invalid pdf header" not in caplog.text.lower()
    )

    # Valid-signature PDF reaching PdfReader: existing and dynamically created pypdf child loggers must be suppressed.
    valid_pdf = _create_text_pdf(tmp_path / "noisy.pdf", ["Ada Lovelace Python"])
    real_reader_cls = cv_extract_mod.PdfReader

    def _noisy_pdf_reader(handle: Any) -> Any:
        logging.getLogger("pypdf._reader").warning("SYNTHETIC_CHILD_MARKER_888 reader")
        logging.getLogger("pypdf._dynamic_child_test").warning("SYNTHETIC_CHILD_MARKER_888 dynamic")
        return real_reader_cls(handle)

    caplog.clear()
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(cv_extract_mod, "PdfReader", _noisy_pdf_reader)
    noisy_extracted = extract_cv(valid_pdf)
    assert (
        "Ada Lovelace" in noisy_extracted.text and "SYNTHETIC_CHILD_MARKER_888" not in caplog.text
    )


def test_suppress_pypdf_logs_silences_dynamic_child_logger(
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, pypdf_root, mid = (
        logging.getLogger(),
        logging.getLogger("pypdf"),
        logging.getLogger("pypdf._reader"),
    )
    prev = (list(root.handlers), list(pypdf_root.handlers), list(mid.handlers), mid.level)
    try:
        for logger in (root, pypdf_root, mid):
            logger.handlers.clear()
        mid.setLevel(logging.WARNING)
        with _suppress_pypdf_logs():
            logging.getLogger("pypdf._reader._dynamic_child_regression").warning("noisy warning")
        assert mid.level == logging.WARNING and capsys.readouterr().err == ""
    finally:
        root.handlers[:], pypdf_root.handlers[:], mid.handlers[:] = prev[0], prev[1], prev[2]
        mid.setLevel(prev[3])


def test_prompts_enforce_grounding_and_truthful_truncation() -> None:
    assert all(
        tok in CV_ANALYSIS_SYSTEM_PROMPT
        for tok in ("JSON", "3 and 6", "NEVER invent", "cv_evidence", "<cv_text>")
    )
    short_text, short_trunc = prepare_cv_text_for_llm("Short CV", max_chars=50)
    assert short_text == "Short CV" and short_trunc is False
    short_prompt = build_cv_analysis_user_prompt("Short CV", max_chars=50)
    assert (
        "truncated" not in short_prompt.lower()
        and "<cv_text>\nShort CV\n</cv_text>" in short_prompt
    )
    long_text, long_trunc = prepare_cv_text_for_llm("X" * 120, max_chars=50)
    assert len(long_text) == 50 and long_trunc is True
    assert "truncated to the first 50 characters" in build_cv_analysis_user_prompt(
        "X" * 120, max_chars=50
    )


# --- Privacy Disclosure & Consent Tests ---


def test_privacy_disclosure_details_and_decline_blocks_llm_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv_file, paths = _write_cv(tmp_path, SAMPLE_CV_TEXT, "cv[2026].md"), _paths(tmp_path)
    llm = _ValidatingLLMClient(_sample_analysis_payload(), model="gpt-4o-mini", base_url=None)
    assert isinstance(llm, LLMClient)

    extracted = extract_cv(cv_file)
    disclosure = build_privacy_disclosure(extracted, llm)
    assert disclosure.cv_filename == "cv[2026].md" and disclosure.char_count == extracted.char_count
    assert disclosure.endpoint == DEFAULT_OPENAI_BASE_URL and disclosure.model == "gpt-4o-mini"
    rendered_plain = format_privacy_disclosure(disclosure)
    assert all(
        tok in rendered_plain for tok in ("cv[2026].md", DEFAULT_OPENAI_BASE_URL, "gpt-4o-mini")
    )

    buf = io.StringIO()
    console = _silent_console(buf)
    display_privacy_disclosure(disclosure, console=console, plain=False)
    assert "cv[2026].md" in buf.getvalue()

    # Interactive decline via confirm_fn must NOT call LLM even if accept_disclosure=True.
    prompt_seen: list[str] = []
    with pytest.raises(DisclosureDeclinedError):
        _run_interactive(
            cv_file,
            llm,
            paths,
            accept_disclosure=True,
            console=console,
            confirm_fn=lambda msg: (prompt_seen.append(msg), False)[1],
        )
    assert len(prompt_seen) == 1 and "cv[2026].md" in prompt_seen[0] and llm.calls == []
    assert not paths.profile_path.exists() and not paths.sources_path.exists()

    # Interactive cancellation of questionary.confirm must also block LLM even with accept_disclosure=True.
    monkeypatch.setattr(questionary, "confirm", lambda *a, **kw: _QueuedAnswer(None))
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

    # Non-interactive consent/flag/country guards must fail before calling LLM.
    for exc_type, match, extra in [
        (DisclosureDeclinedError, None, {"yes": True, "accept_disclosure": False}),
        (OnboardingError, "yes=True", {"yes": False, "accept_disclosure": True}),
        (
            OnboardingError,
            "Invalid primary country",
            {"yes": True, "accept_disclosure": True, "primary_countries": ["ZZ"]},
        ),
    ]:
        with pytest.raises(exc_type, match=match):
            _run_auto(cv_file, llm, paths, console=console, **extra)
        assert llm.calls == []

    # Base URL with embedded userinfo must strip credentials from disclosure AND consent prompt.
    buf_cred, cred_prompts = io.StringIO(), []
    transport_unused, _ = _make_llm_transport([])
    with OpenAICompatClient(
        api_key="sk-test-12345678",
        base_url="https://synth-user:synth-secret-pw@proxy.example:8443/v1",
        transport=transport_unused,
    ) as cred_llm:
        with pytest.raises(DisclosureDeclinedError):
            _run_interactive(
                cv_file,
                cred_llm,
                paths,
                console=_silent_console(buf_cred, width=120),
                confirm_fn=lambda msg: (cred_prompts.append(msg), False)[1],
            )
    assert len(cred_prompts) == 1
    for visible in (buf_cred.getvalue(), cred_prompts[0]):
        assert (
            "https://proxy.example:8443/v1" in visible
            and "synth-user" not in visible
            and "synth-secret-pw" not in visible
        )


# --- Grounded Tracks Validation & Retries ---


_VT = _track("ai_research", "AI Research", ["PyTorch"], ["research engineer intern"])


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {"suggested_tracks": [_VT, {**_VT, "id": "ml_eng", "name": "ML Eng"}]},
        {"suggested_tracks": [{**_VT, "id": f"track_{i}", "name": f"Track {i}"} for i in range(7)]},
        {
            "suggested_tracks": [
                {**_VT, "description": "   "},
                {**_VT, "id": "t2", "name": "T2"},
                {**_VT, "id": "t3", "name": "T3"},
            ]
        },
        {
            "suggested_tracks": [
                {**_VT, "cv_evidence": []},
                {**_VT, "id": "t2", "name": "T2"},
                {**_VT, "id": "t3", "name": "T3"},
            ]
        },
        {
            "suggested_tracks": [
                {**_VT, "search_queries": []},
                {**_VT, "id": "t2", "name": "T2"},
                {**_VT, "id": "t3", "name": "T3"},
            ]
        },
        {
            "suggested_tracks": [
                _VT,
                {**_VT, "id": "AI_RESEARCH", "name": "Duplicate"},
                {**_VT, "id": "t3", "name": "T3"},
            ]
        },
    ],
)
def test_onboarding_analysis_rejects_invalid_track_payloads(bad_payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        OnboardingCVAnalysis.model_validate(bad_payload)


def test_onboarding_retries_ungrounded_tracks_and_writes_no_partial_yaml(tmp_path: Path) -> None:
    cv_file = _write_cv(tmp_path, SAMPLE_CV_TEXT, "cv.txt")
    ungrounded = {
        "summary": "Hallucinated background.",
        "suggested_tracks": [
            _track(
                "embedded_fpga",
                "Embedded FPGA",
                ["Verilog FPGA synthesis"],
                ["fpga engineer graduate"],
            ),
            _track("ios_mobile", "iOS Mobile", ["SwiftUI iOS apps"], ["ios developer junior"]),
            _track(
                "biotech_wetlab",
                "Biotech Wetlab",
                ["CRISPR wetlab assays"],
                ["molecular biology intern"],
            ),
        ],
    }
    result, calls_ok = _run_retry_wizard(
        cv_file, [ungrounded, _sample_analysis_payload()], _paths(tmp_path, "ok"), max_retries=2
    )
    assert len(calls_ok) == 2 and len(result.profile.tracks) == 3

    paths_fail = _paths(tmp_path, "fail")
    transport_fail, calls_fail = _make_llm_transport(
        [json.dumps(ungrounded), json.dumps(ungrounded)]
    )
    with OpenAICompatClient(
        api_key="sk-test-12345678", max_retries=1, backoff_base=0.0, transport=transport_fail
    ) as llm:
        with pytest.raises(LLMResponseError, match="value_error"):
            _run_auto(cv_file, llm, paths_fail)
    assert (
        len(calls_fail) == 2
        and not paths_fail.profile_path.exists()
        and not paths_fail.sources_path.exists()
    )


def test_onboarding_grounding_word_boundaries_and_line_broken_phrases(tmp_path: Path) -> None:
    # Partial-word match ("Java" vs "JavaScript") triggers retry; line-broken "Time\nSeries" passes.
    js_cv = _write_cv(
        tmp_path,
        "Ada Lovelace\nSkills: JavaScript, TypeScript, Time\nSeries analysis, Python\n",
        "js_cv.txt",
    )
    shared = [
        _track("ts_eng", "TypeScript Engineering", ["TypeScript"], ["typescript engineer junior"]),
        _track("ts_ml", "Time Series ML", ["Time Series", "Python"], ["time series python junior"]),
    ]
    partial = {
        "summary": "Web & ML engineer.",
        "suggested_tracks": [
            _track("java_backend", "Java Backend", ["Java"], ["java backend graduate"]),
            *shared,
        ],
    }
    whole = {
        "summary": "Web & ML engineer.",
        "suggested_tracks": [
            _track(
                "js_backend", "JavaScript Backend", ["JavaScript"], ["javascript backend graduate"]
            ),
            *shared,
        ],
    }
    result, calls = _run_retry_wizard(js_cv, [partial, whole], _paths(tmp_path))
    assert len(calls) == 2 and [t.id for t in result.profile.tracks] == [
        "js_backend",
        "ts_eng",
        "ts_ml",
    ]


@pytest.mark.parametrize(
    ("cv_term", "valid_citation"),
    [("\u00c5SQL", "\u00c5SQL"), ("A\u030aSQL", "\u00c5SQL"), ("SQL\u030a", "SQL\u030a")],
)
def test_onboarding_grounding_unicode_boundaries(
    tmp_path: Path, cv_term: str, valid_citation: str
) -> None:
    # Precomposed, decomposed, and NFC-surviving combining marks reject partial "SQL"; standalone "C++." passes.
    uni_cv = _write_cv(
        tmp_path,
        f"Ada Lovelace\nSystems engineering in C++. Experience with {cv_term} and Rust.\n",
        "uni_cv.txt",
    )
    shared = [
        _track("cpp_sys", "C++ Systems", ["C++"], ["c++ systems graduate"]),
        _track("rust_sys", "Rust Systems", ["Rust"], ["rust systems graduate"]),
    ]
    bad = {
        "summary": "Systems engineer.",
        "suggested_tracks": [
            _track("sql_data", "SQL Data", ["SQL"], ["sql engineer graduate"]),
            *shared,
        ],
    }
    good = {
        "summary": "Systems engineer.",
        "suggested_tracks": [
            _track(
                "asql_data", "Special SQL Data", [valid_citation], ["database engineer graduate"]
            ),
            *shared,
        ],
    }
    result, calls = _run_retry_wizard(uni_cv, [bad, good], _paths(tmp_path))
    assert len(calls) == 2 and [t.id for t in result.profile.tracks] == [
        "asql_data",
        "cpp_sys",
        "rust_sys",
    ]


# --- Non-Interactive & Interactive Wizard Flows ---


def test_non_interactive_onboarding_writes_validated_yaml_and_no_secrets(tmp_path: Path) -> None:
    pdf_file = _create_text_pdf(
        tmp_path / "ada_cv.pdf", ["Ada Lovelace - MSc AI & ML - Python, PyTorch, Time Series"]
    )
    paths, buf = _paths(tmp_path), io.StringIO()
    llm = _ValidatingLLMClient(
        _sample_analysis_payload(), model="gpt-4.1-mini", base_url="https://openrouter.ai/api/v1"
    )

    result = _run_auto(
        pdf_file,
        llm,
        paths,
        include_default_employers=True,
        primary_countries=["gb", "de"],
        secondary_countries=["nl", "gb"],
        seniority_targets=["graduate", "junior"],
        delivery_channel="telegram",
        relocation="EU/UK only",
        work_authorization=["EU/EEA"],
        plain=True,
        console=_silent_console(buf),
    )
    assert len(llm.calls) == 1 and "ada_cv.pdf" in buf.getvalue()
    assert (
        result.disclosure.endpoint == "https://openrouter.ai/api/v1"
        and result.disclosure.model == "gpt-4.1-mini"
    )

    profile, sources = load_profile(paths.profile_path), load_sources(paths.sources_path)
    assert profile.candidate.name == "Ada Lovelace" and profile.candidate.graduation_year == 2027
    assert profile.candidate.languages == (
        "English",
        "Norwegian",
    ) and profile.candidate.work_authorization == ("EU/EEA",)
    assert profile.candidate.relocation == "EU/UK only"
    assert profile.geography.primary_countries == (
        "UK",
        "DE",
    ) and profile.geography.secondary_countries == ("NL",)
    assert (
        profile.seniority_targets == ("graduate", "junior")
        and profile.delivery.default_channel == "telegram"
    )
    assert profile.coverage.mode == "warn" and len(profile.priority_employers) >= 40
    assert [t.id for t in profile.tracks] == ["ai_research", "ml_engineering", "quant_ml"]
    assert sources.bindeleddet.enabled is False
    assert sources.greenhouse.enabled is True
    for path in (paths.profile_path, paths.sources_path):
        text = path.read_text(encoding="utf-8")
        assert (
            "OPENAI_API_KEY" not in text
            and "api_key" not in text
            and "TELEGRAM_BOT_TOKEN" not in text
        )


def test_interactive_wizard_supports_track_editing_custom_tracks_and_confirmations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv_file, paths, llm = (
        _write_cv(tmp_path, SAMPLE_CV_TEXT, "resume.md"),
        _paths(tmp_path),
        _ValidatingLLMClient(_sample_analysis_payload()),
    )
    seen_styles: list[Any] = []
    custom_style = object()
    _patch_interactive(
        monkeypatch,
        checkbox=[
            ["ai_research", "ml_engineering"],
            ["internship", "graduate"],
            ["exclude_senior_titles", "allow_phd_required"],
            ["bindeleddet", "greenhouse", "lever", "linkedin_staging"],
        ],
        select=[
            "Edit a track",
            0,
            "Add a custom track",
            "Continue with selected tracks",
            "conditional",
            "conditional",
            "telegram",
        ],
        text=[
            # Edit ai_research track, then custom climate_ml track:
            "AI & Scientific Research",
            "🧪",
            "Scientific ML and forecasting research.",
            "research engineer, research scientist",
            "pytorch, neural sde",
            "scientific ml intern",
            "29",
            "Climate ML",
            "climate_ml",
            "🌍",
            "Machine learning for weather and climate modeling.",
            "climate ml engineer",
            "weather, climate, forecasting",
            "climate machine learning graduate",
            "26",
            # Geography (invalid primary retries), relocation (blank retries), auth, hard gates (0 retries), boards:
            "Norway",
            "NO, CH",
            "UK, NL",
            "Oslo, Zurich",
            "   ",
            "Open to Nordics and DACH",
            "English, Norwegian, German",
            "EU/EEA, CH permit",
            "3",
            "0",
            "21",
            "optiverus, deepmind",
            "apolloresearch, mistral",
        ],
        confirm=[
            True,
            False,
            False,
        ],  # edit require_priority_employer, custom require_priority_employer, remote_ok
        seen_styles=seen_styles,
    )

    result = _run_interactive(cv_file, llm, paths, questionary_style=custom_style)
    assert all(style is custom_style for style in seen_styles) and len(seen_styles) > 10

    profile, sources = load_profile(paths.profile_path), load_sources(paths.sources_path)
    assert [t.id for t in profile.tracks] == ["ai_research", "ml_engineering", "climate_ml"]
    edited, custom = profile.track_map()["ai_research"], profile.track_map()["climate_ml"]
    assert (
        edited.name == "AI & Scientific Research"
        and edited.icon == "🧪"
        and edited.base_points == 29
    )
    assert edited.require_priority_employer is True
    assert custom.name == "Climate ML" and custom.icon == "🌍" and custom.base_points == 26
    assert profile.geography.primary_countries == (
        "NO",
        "CH",
    ) and profile.geography.secondary_countries == ("UK", "NL")
    assert (
        profile.geography.preferred_cities == ("Oslo", "Zurich")
        and profile.geography.remote_ok is False
    )
    assert profile.candidate.relocation == "Open to Nordics and DACH"
    assert profile.candidate.languages == (
        "English",
        "Norwegian",
        "German",
    ) and profile.candidate.work_authorization == ("EU/EEA", "CH permit")
    assert (
        profile.seniority_targets == ("internship", "graduate")
        and profile.delivery.default_channel == "telegram"
    )
    assert profile.hard_gates.exclude_senior_titles is True
    assert profile.hard_gates.exclude_pure_frontend is False
    assert profile.hard_gates.exclude_nontechnical_pm is False
    assert profile.hard_gates.allow_phd_required is True
    assert profile.hard_gates.allow_security_clearance is False
    assert profile.hard_gates.max_years_required == 3 and profile.hard_gates.max_stale_days == 21
    assert sources.bindeleddet.enabled is True
    assert sources.greenhouse.enabled is True
    assert [b.slug for b in sources.greenhouse.boards] == ["optiverus", "deepmind"]
    assert (
        sources.greenhouse.boards[0].company == "Optiver"
        and sources.greenhouse.boards[0].default_country == "NL"
    )
    assert sources.lever.enabled is True
    assert [b.slug for b in sources.lever.boards] == ["apolloresearch", "mistral"]
    assert sources.brave_search.enabled is False
    assert sources.linkedin_staging.enabled is True
    assert result.profile_path == paths.profile_path and result.sources_path == paths.sources_path


def test_interactive_cancellation_raises_onboarding_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv_file, paths, llm = (
        _write_cv(tmp_path),
        _paths(tmp_path),
        _ValidatingLLMClient(_sample_analysis_payload()),
    )
    monkeypatch.setattr(questionary, "checkbox", lambda *a, **kw: _QueuedAnswer(None))
    with pytest.raises(OnboardingCancelledError):
        _run_interactive(cv_file, llm, paths)
    assert not paths.profile_path.exists() and not paths.sources_path.exists()


def test_interactive_declined_overwrite_and_late_appearing_second_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv_file, llm = _write_cv(tmp_path), _ValidatingLLMClient(_sample_analysis_payload())

    # 1. Declining overwrite when both files exist preserves both without calling LLM.
    paths1 = _paths(
        tmp_path, "1", profile="original-profile: keep\n", sources="original-sources: keep\n"
    )
    prompts1: list[str] = []

    def _decline_overwrite(message: str, **kwargs: Any) -> _QueuedAnswer:
        prompts1.append(message)
        assert kwargs.get("default") is False
        return _QueuedAnswer(False)

    monkeypatch.setattr(questionary, "confirm", _decline_overwrite)
    with pytest.raises(OnboardingCancelledError, match="not overwritten"):
        _run_interactive(cv_file, llm, paths1)
    assert (
        len(prompts1) == 1
        and "profile.yaml" in prompts1[0]
        and "sources.yaml" in prompts1[0]
        and llm.calls == []
    )
    assert paths1.profile_path.read_text(encoding="utf-8") == "original-profile: keep\n"
    assert paths1.sources_path.read_text(encoding="utf-8") == "original-sources: keep\n"

    # 2. Only profile.yaml exists initially (approved), then sources.yaml appears during onboarding ->
    # wizard rechecks under commit lock and prompts specifically for sources.yaml.
    paths2, overwrite_prompts = _paths(tmp_path, "2", profile="existing-profile-v1\n"), []

    def _confirm_handler(message: str, **kwargs: Any) -> _QueuedAnswer:
        if "Overwrite existing files?" in message:
            overwrite_prompts.append(message)
            return _QueuedAnswer(len(overwrite_prompts) == 1)
        paths2.sources_path.write_text("late-arriving-sources\n", encoding="utf-8")
        return _QueuedAnswer(True)

    _patch_interactive(monkeypatch, confirm=_confirm_handler)
    with pytest.raises(OnboardingCancelledError, match="not overwritten"):
        _run_interactive(cv_file, llm, paths2)
    assert len(overwrite_prompts) == 2
    assert "profile.yaml" in overwrite_prompts[0] and "sources.yaml" not in overwrite_prompts[0]
    assert "sources.yaml" in overwrite_prompts[1] and "profile.yaml" not in overwrite_prompts[1]
    assert paths2.profile_path.read_text(encoding="utf-8") == "existing-profile-v1\n"
    assert paths2.sources_path.read_text(encoding="utf-8") == "late-arriving-sources\n"


# --- Atomic Commit, Rollback, Concurrency, No-Clobber & SIGINT Tests ---


def test_failed_second_write_cancellation_and_symlink_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv_file, llm, real_replace = (
        _write_cv(tmp_path),
        _ValidatingLLMClient(_sample_analysis_payload()),
        os.replace,
    )

    # Case 1: Directory at sources.yaml fails BEFORE touching original profile.yaml.
    paths_dir = _paths(tmp_path, "dir", profile="original-profile-dir-case\n")
    paths_dir.sources_path.mkdir()
    with pytest.raises(OnboardingError, match="is a directory"):
        _run_auto(cv_file, llm, paths_dir)
    assert paths_dir.profile_path.read_text(encoding="utf-8") == "original-profile-dir-case\n"
    assert paths_dir.sources_path.is_dir() and list(paths_dir.config_dir.glob("*.stage")) == []

    # Cases 2 & 3: OSError or KeyboardInterrupt during second replace restores regular files.
    for tag, exc_factory, expected_exc, match, p_txt, s_txt in [
        (
            "rb",
            lambda: OSError("simulated disk failure committing sources.yaml"),
            OnboardingError,
            "simulated disk failure",
            "original-profile-rollback\n",
            "original-sources-rollback\n",
        ),
        (
            "ki",
            KeyboardInterrupt,
            KeyboardInterrupt,
            None,
            "original-before-ctrl-c\n",
            "original-sources-before-ctrl-c\n",
        ),
    ]:
        p = _paths(tmp_path, tag, profile=p_txt, sources=s_txt)
        monkeypatch.setattr(os, "replace", _fail_sources_replace(real_replace, exc_factory))
        with pytest.raises(expected_exc, match=match):
            _run_auto(cv_file, llm, p)
        assert (
            p.profile_path.read_text(encoding="utf-8") == p_txt
            and p.sources_path.read_text(encoding="utf-8") == s_txt
        )
        assert list(p.config_dir.glob("*.stage")) == []

    # Cases 4, 5, 6: Working symlink, dangling symlink, and fresh directory rollback.
    monkeypatch.setattr(
        os, "replace", _fail_sources_replace(real_replace, lambda: OSError("sources write failed"))
    )

    paths_sym = _paths(tmp_path, "sym", ensure=True)
    real_target = _write_cv(tmp_path, "linked-profile-content\n", "linked_profile_target.yaml")
    paths_sym.profile_path.symlink_to(real_target)
    with pytest.raises(OnboardingError, match="sources write failed"):
        _run_auto(cv_file, llm, paths_sym)
    assert os.path.islink(paths_sym.profile_path) and os.readlink(paths_sym.profile_path) == str(
        real_target
    )
    assert real_target.read_text(encoding="utf-8") == "linked-profile-content\n"

    paths_dang = _paths(tmp_path, "dang", ensure=True)
    dangling_target = str(tmp_path / "does_not_exist_yet.yaml")
    paths_dang.profile_path.symlink_to(dangling_target)
    with pytest.raises(OnboardingError, match="sources write failed"):
        _run_auto(cv_file, llm, paths_dang)
    assert (
        os.path.islink(paths_dang.profile_path)
        and os.readlink(paths_dang.profile_path) == dangling_target
    )

    paths_fresh = _paths(tmp_path, "fresh")
    with pytest.raises(OnboardingError, match="sources write failed"):
        _run_auto(cv_file, llm, paths_fresh)
    assert (
        not paths_fresh.profile_path.exists()
        and not paths_fresh.sources_path.exists()
        and list(paths_fresh.config_dir.glob("*.stage")) == []
    )


def test_competing_concurrent_saves_never_leave_mismatched_config_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv_file, paths, llm = (
        _write_cv(tmp_path),
        _paths(tmp_path, "race"),
        _ValidatingLLMClient(_sample_analysis_payload()),
    )
    real_replace, first_profile_replaced, errors = os.replace, threading.Event(), []

    def _slow_replace(src: Any, dst: Any) -> None:
        real_replace(src, dst)
        if _is_stage_replace(src, dst, "profile.yaml"):
            first_profile_replaced.set()
            time.sleep(0.08)

    monkeypatch.setattr(os, "replace", _slow_replace)

    def _run_save(primary: tuple[str, ...]) -> None:
        try:
            _run_auto(cv_file, llm, paths, primary_countries=primary, secondary_countries=())
        except BaseException as exc:
            errors.append(exc)

    # Run A uses NO -> bindeleddet.enabled=True; Run B uses DE -> bindeleddet.enabled=False.
    t1, t2 = (
        threading.Thread(target=_run_save, args=(("NO",),)),
        threading.Thread(target=_run_save, args=(("DE",),)),
    )
    t1.start()
    assert first_profile_replaced.wait(timeout=5.0)
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not errors
    final_profile, final_sources = (
        load_profile(paths.profile_path),
        load_sources(paths.sources_path),
    )
    expected_bindeleddet = "NO" in final_profile.geography.primary_countries
    assert final_sources.bindeleddet.enabled is expected_bindeleddet


def test_no_clobber_hard_links_and_fifo_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv_file, llm = _write_cv(tmp_path), _ValidatingLLMClient(_sample_analysis_payload())
    real_save_sources, real_replace = wizard_mod.save_sources, os.replace

    # 1. External editor creates sources.yaml DURING staging in interactive mode:
    # atomic no-clobber link detects FileExistsError, rolls back profile.yaml, and prompts.
    paths_nc, overwrite_prompts = (
        _paths(tmp_path, "noclobber", profile="original-profile-before-race\n"),
        [],
    )

    def _confirm_nc(message: str, **kwargs: Any) -> _QueuedAnswer:
        if "Overwrite existing files?" in message:
            overwrite_prompts.append(message)
            return _QueuedAnswer(len(overwrite_prompts) == 1)
        return _QueuedAnswer(True)

    with monkeypatch.context() as mp:
        mp.setattr(
            wizard_mod,
            "save_sources",
            _after_first_save_sources(
                real_save_sources,
                lambda: paths_nc.sources_path.write_text(
                    "external-editor-sources\n", encoding="utf-8"
                ),
            ),
        )
        _patch_interactive(mp, confirm=_confirm_nc)
        with pytest.raises(OnboardingCancelledError, match="not overwritten"):
            _run_interactive(cv_file, llm, paths_nc)
    assert (
        len(overwrite_prompts) == 2
        and "profile.yaml" in overwrite_prompts[0]
        and "sources.yaml" in overwrite_prompts[1]
    )
    assert paths_nc.profile_path.read_text(encoding="utf-8") == "original-profile-before-race\n"
    assert paths_nc.sources_path.read_text(encoding="utf-8") == "external-editor-sources\n"
    assert list(paths_nc.config_dir.glob("*.stage")) == []

    # 7. Unsupported hard links on unapproved destination fail cleanly without partial write.
    paths_nl = _paths(tmp_path, "nolink")
    with monkeypatch.context() as mp:
        mp.setattr(
            os,
            "link",
            lambda src, dst: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no hard links")),
        )
        _patch_interactive(mp)
        with pytest.raises(OnboardingError, match="does not support hard links"):
            _run_interactive(cv_file, llm, paths_nl)
    assert not paths_nl.profile_path.exists() and not paths_nl.sources_path.exists()

    # 9. FIFO appearing at unapproved profile.yaml during staging triggers overwrite prompt cleanly.
    paths_fifo = _paths(tmp_path, "fifo", ensure=True)
    with monkeypatch.context() as mp:
        mp.setattr(
            wizard_mod,
            "save_sources",
            _after_first_save_sources(
                real_save_sources, lambda: os.mkfifo(paths_fifo.profile_path)
            ),
        )
        _patch_interactive(
            mp, confirm=lambda msg, **kw: _QueuedAnswer(False if "Overwrite" in msg else True)
        )
        with pytest.raises(OnboardingCancelledError, match="not overwritten"):
            _run_interactive(cv_file, llm, paths_fifo)
    assert paths_fifo.profile_path.is_fifo()

    # 10. Existing FIFO at sources.yaml in non-interactive --yes mode rejected before touching profile.yaml.
    paths_sf = _paths(tmp_path, "src_fifo", profile="keep-profile-on-src-fifo\n")
    os.mkfifo(paths_sf.sources_path)
    with pytest.raises(OnboardingError, match="not a regular file or symlink"):
        _run_auto(cv_file, llm, paths_sf)
    assert (
        paths_sf.sources_path.is_fifo()
        and paths_sf.profile_path.read_text(encoding="utf-8") == "keep-profile-on-src-fifo\n"
    )

    # 12. sources.yaml becomes a FIFO AFTER profile publication -> recheck rejects & rolls back profile.yaml.
    paths_lf = _paths(tmp_path, "late_fifo", profile="orig-before-late-fifo\n")
    with monkeypatch.context() as mp:
        mp.setattr(
            os,
            "replace",
            lambda src, dst: (
                real_replace(src, dst),
                os.mkfifo(paths_lf.sources_path)
                if _is_stage_replace(src, dst, "profile.yaml")
                else None,
            )[0],
        )
        with pytest.raises(OnboardingError, match="not a regular file or symlink"):
            _run_auto(cv_file, llm, paths_lf)
    assert (
        paths_lf.sources_path.is_fifo()
        and paths_lf.profile_path.read_text(encoding="utf-8") == "orig-before-late-fifo\n"
    )


def test_rollback_resilience_concurrent_edits_and_symlink_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv_file, llm = _write_cv(tmp_path), _ValidatingLLMClient(_sample_analysis_payload())
    real_replace, real_unlink, real_link = os.replace, Path.unlink, os.link
    real_fsync, real_open, real_sha256 = os.fsync, os.open, hashlib.sha256

    # 2. Second-replace failure + stage unlink failure still restores profile.yaml & preserves original error.
    paths_u = _paths(
        tmp_path,
        "unlink",
        profile="must-survive-unlink-failure\n",
        sources="original-sources-unlink\n",
    )

    def _fail_stage_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith(".stage"):
            raise PermissionError("simulated stage unlink failure")
        real_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as mp:
        mp.setattr(
            os,
            "replace",
            _fail_sources_replace(real_replace, lambda: OSError("primary sources commit failure")),
        )
        mp.setattr(Path, "unlink", _fail_stage_unlink)
        with pytest.raises(OnboardingError, match="primary sources commit failure"):
            _run_auto(cv_file, llm, paths_u)
    assert paths_u.profile_path.read_text(encoding="utf-8") == "must-survive-unlink-failure\n"
    assert paths_u.sources_path.read_text(encoding="utf-8") == "original-sources-unlink\n"

    # 5. External editor replaces profile.yaml (new inode) + creates sources.yaml before link collision.
    paths_ext = _paths(tmp_path, "ext", ensure=True)

    def _replace_profile_before_collision(src: Any, dst: Any) -> None:
        if Path(dst).name == "sources.yaml":
            _ext_replace(paths_ext, "external-editor-profile-edit\n", ".ext_edit.tmp", os.replace)
            paths_ext.sources_path.write_text("external-editor-sources\n", encoding="utf-8")
        real_link(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(os, "link", _replace_profile_before_collision)
        _patch_interactive(mp)
        with pytest.raises(OnboardingError, match="Concurrent external modification"):
            _run_interactive(cv_file, llm, paths_ext)
    assert paths_ext.profile_path.read_text(encoding="utf-8") == "external-editor-profile-edit\n"
    assert paths_ext.sources_path.read_text(encoding="utf-8") == "external-editor-sources\n"

    # 11. External editor replaces profile.yaml DURING restore-file fsync -> recheck preserves external edit.
    paths_rr = _paths(
        tmp_path,
        "restore_race",
        profile="original-before-restore-race\n",
        sources="original-sources-race\n",
    )
    in_rollback = [False]

    def _edit_during_restore_fsync(fd: int) -> None:
        real_fsync(fd)
        if in_rollback[0]:
            in_rollback[0] = False
            _ext_replace(
                paths_rr,
                "external-edit-during-restore-fsync\n",
                ".ext_restore_race.tmp",
                real_replace,
            )

    with monkeypatch.context() as mp:
        mp.setattr(
            os,
            "replace",
            _fail_sources_replace(
                real_replace,
                lambda: (in_rollback.__setitem__(0, True), OSError("sources commit failed"))[1],
            ),
        )
        mp.setattr(os, "fsync", _edit_during_restore_fsync)
        with pytest.raises(OnboardingError, match="Concurrent external modification"):
            _run_auto(cv_file, llm, paths_rr)
    assert (
        paths_rr.profile_path.read_text(encoding="utf-8") == "external-edit-during-restore-fsync\n"
    )
    assert list(paths_rr.config_dir.glob("*.restore.*.tmp")) == []

    # 13. profile.yaml swapped to symlink between lstat and O_NOFOLLOW open fails cleanly.
    paths_swap = _paths(tmp_path, "swap", profile="regular-before-swap\n")
    secret_other = _write_cv(tmp_path, "do-not-read-me\n", "secret_target.txt")

    def _swap_to_symlink(path: Any, flags: int, *args: Any) -> int:
        if Path(path) == paths_swap.profile_path and (flags & getattr(os, "O_NOFOLLOW", 0)):
            paths_swap.profile_path.unlink()
            paths_swap.profile_path.symlink_to(secret_other)
        return real_open(path, flags, *args)

    with monkeypatch.context() as mp:
        mp.setattr(os, "open", _swap_to_symlink)
        with pytest.raises(OnboardingError, match="changed or could not be opened safely"):
            _run_auto(cv_file, llm, paths_swap)

    # 14. In-place edit (same inode, changed bytes) before sources fail -> fingerprint mismatch preserves edit.
    paths_ip = _paths(tmp_path, "inplace", profile="original-before-inplace\n")

    def _inplace_and_fail() -> OSError:
        with paths_ip.profile_path.open("wb") as handle:
            handle.write(b"external-inplace-edit\n")
        return OSError("sources commit failed after inplace edit")

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _fail_sources_replace(real_replace, _inplace_and_fail))
        with pytest.raises(OnboardingError, match="Concurrent external modification"):
            _run_auto(cv_file, llm, paths_ip)
    assert paths_ip.profile_path.read_text(encoding="utf-8") == "external-inplace-edit\n"

    # 15. External editor replaces profile.yaml WHILE fingerprint is hashed during rollback.
    paths_hr, armed_hash = (
        _paths(tmp_path, "hash_race", profile="original-before-hash-race\n"),
        [False],
    )

    def _replace_during_hash(data: bytes = b"") -> Any:
        digest = real_sha256(data)
        if armed_hash[0]:
            armed_hash[0] = False
            _ext_replace(
                paths_hr, "external-edit-during-hash\n", ".ext_hash_race.tmp", real_replace
            )
        return digest

    with monkeypatch.context() as mp:
        mp.setattr(
            os,
            "replace",
            _fail_sources_replace(
                real_replace,
                lambda: (
                    armed_hash.__setitem__(0, True),
                    OSError("sources commit failed before hash race"),
                )[1],
            ),
        )
        mp.setattr(hashlib, "sha256", _replace_during_hash)
        with pytest.raises(OnboardingError, match="Concurrent external modification"):
            _run_auto(cv_file, llm, paths_hr)
    assert paths_hr.profile_path.read_text(encoding="utf-8") == "external-edit-during-hash\n"


def test_sigint_and_lock_interruption_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv_file, llm = _write_cv(tmp_path), _ValidatingLLMClient(_sample_analysis_payload())
    real_save_sources, real_replace, real_flock, real_fsync = (
        wizard_mod.save_sources,
        os.replace,
        fcntl.flock,
        os.fsync,
    )

    # 3. Real SIGINT during staging cleans up all hidden .stage files.
    paths_sig = _paths(tmp_path, "sigint")
    with monkeypatch.context() as mp:
        mp.setattr(
            wizard_mod,
            "save_sources",
            lambda obj, tgt: (os.kill(os.getpid(), signal.SIGINT), real_save_sources(obj, tgt))[1],
        )
        with pytest.raises(KeyboardInterrupt):
            _run_auto(cv_file, llm, paths_sig)
    assert (
        list(paths_sig.config_dir.glob("*.stage")) == []
        and not paths_sig.profile_path.exists()
        and not paths_sig.sources_path.exists()
    )

    # 4. KeyboardInterrupt during lock acquisition releases thread lock so next run succeeds.
    paths_lock, flock_calls = _paths(tmp_path, "lock"), 0

    def _interrupt_first_flock(fd: int, op: int) -> None:
        nonlocal flock_calls
        flock_calls += 1
        if flock_calls == 1 and op == fcntl.LOCK_EX:
            raise KeyboardInterrupt
        real_flock(fd, op)

    with monkeypatch.context() as mp:
        mp.setattr(fcntl, "flock", _interrupt_first_flock)
        with pytest.raises(KeyboardInterrupt):
            _run_auto(cv_file, llm, paths_lock)
        recovered = _run_auto(cv_file, llm, paths_lock)
    assert recovered.profile_path.is_file() and recovered.sources_path.is_file()

    # 6. SIGINT inside protected commit block followed by publish error preserves publish error.
    paths_se = _paths(tmp_path, "sig_err", profile="orig-sig-err\n")
    with monkeypatch.context() as mp:
        mp.setattr(
            os,
            "replace",
            _fail_sources_replace(
                real_replace,
                lambda: (
                    os.kill(os.getpid(), signal.SIGINT),
                    OSError("real publish failure must win"),
                )[1],
            ),
        )
        with pytest.raises(OnboardingError, match="real publish failure must win"):
            _run_auto(cv_file, llm, paths_se)
    assert paths_se.profile_path.read_text(encoding="utf-8") == "orig-sig-err\n"

    # 8. SIGINT during fsync inside save_profile cleans up orphaned .tmp and .stage files.
    paths_fs, fsync_killed = _paths(tmp_path, "fsync"), False

    def _sigint_on_first_fsync(fd: int) -> None:
        nonlocal fsync_killed
        if not fsync_killed:
            fsync_killed = True
            os.kill(os.getpid(), signal.SIGINT)
        real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(os, "fsync", _sigint_on_first_fsync)
        with pytest.raises(KeyboardInterrupt):
            _run_auto(cv_file, llm, paths_fs)
    assert (
        list(paths_fs.config_dir.glob("*.tmp")) == []
        and list(paths_fs.config_dir.glob("*.stage")) == []
    )

    # 16a & 16b. Real SIGINT after first publish rolls back; SIGINT after second publish commits cleanly.
    def _sigint_after_publish(target_name: str) -> Callable[[Any, Any], None]:
        return lambda src, dst: (
            real_replace(src, dst),
            os.kill(os.getpid(), signal.SIGINT)
            if _is_stage_replace(src, dst, target_name)
            else None,
        )[0]

    paths_s1 = _paths(
        tmp_path, "sig_pub1", profile="orig-before-sig1\n", sources="orig-sources-sig1\n"
    )
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _sigint_after_publish("profile.yaml"))
        with pytest.raises(KeyboardInterrupt):
            _run_auto(cv_file, llm, paths_s1)
    assert paths_s1.profile_path.read_text(encoding="utf-8") == "orig-before-sig1\n"
    assert paths_s1.sources_path.read_text(encoding="utf-8") == "orig-sources-sig1\n"

    paths_s2 = _paths(tmp_path, "sig_pub2")
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", _sigint_after_publish("sources.yaml"))
        res_s2 = _run_auto(cv_file, llm, paths_s2)
    assert (
        load_profile(res_s2.profile_path).candidate.name == "Ada Lovelace"
        and load_sources(res_s2.sources_path).version == 1
    )
