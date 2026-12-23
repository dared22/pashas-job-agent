"""Headless Textual pilot tests for Apply Review Studio, Tracker Board, and Critic Settings."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path
from typing import Any

from textual.widgets import Button, ContentSwitcher, DataTable, Input, Select, Static

from job_crawler.config.io import default_sources_config, legacy_default_profile
from job_crawler.config.io import save_profile, save_sources
from job_crawler.config.settings import AppPaths, resolve_paths
from job_crawler.config.settings import load_secrets
from job_crawler.documents.models import ATSParseCheck, KeywordCoverageReport
from job_crawler.models import PostingSnapshot
from job_crawler.models import (
    AdversarialCritique,
    ApplicationPacketResult,
    TailorRoundRecord,
    VerificationReport,
)
from job_crawler.pipeline.postings import save_posting_snapshot
from job_crawler.tracker.store import ApplicationStore
from job_crawler.tui.app import PashasJobAgentApp
from job_crawler.tui.backend import TUIBackend
from job_crawler.tui.modals import NoteModal, StatusUpdateModal


def _rendered(widget: Static) -> str:
    return str(widget.render())


def _file_mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


async def _click(pilot: Any, root: Any, btn_id: str, *, wait_workers: bool = False) -> None:
    root.query_one(btn_id, Button).press()
    if wait_workers:
        await pilot.app.workers.wait_for_complete()
    await pilot.pause()


async def _press(pilot: Any, key: str) -> None:
    await pilot.press(key)
    await pilot.pause()


def _seed_posting_and_packet(paths: AppPaths) -> tuple[PostingSnapshot, PostingSnapshot]:
    snap1 = PostingSnapshot(
        job_id="job_fjord_001",
        url="https://boards.greenhouse.io/fjordai/jobs/12345",
        apply_url="https://boards.greenhouse.io/fjordai/jobs/12345#app",
        ats_platform="greenhouse",
        title="Graduate ML Engineer",
        company="Fjord AI",
        location="Oslo, Norway",
        country="NO",
        lane="ai_engineering",
        seniority="graduate",
        score=91,
        description="Build PyTorch forecasting models and distributed inference pipelines.",
        requirements="Python, PyTorch, Docker, Kubernetes",
        skills=("Python", "PyTorch", "Docker"),
        saved_at="2026-10-15T10:00:00+00:00",
    )
    snap2 = PostingSnapshot(
        job_id="job_nordic_002",
        url="https://jobs.lever.co/nordicquant/abcde",
        apply_url="https://jobs.lever.co/nordicquant/abcde/apply",
        ats_platform="lever",
        title="Quantitative Research Intern",
        company="Nordic Quant",
        location="Stockholm, Sweden",
        country="SE",
        lane="quant",
        seniority="internship",
        score=84,
        description="Research systematic alpha signals in Python and C++.",
        requirements="Python, C++, Statistics",
        skills=("Python", "C++"),
        saved_at="2026-10-15T09:00:00+00:00",
    )
    save_posting_snapshot(snap1, paths.postings_dir)
    save_posting_snapshot(snap2, paths.postings_dir)

    packet_dir = paths.packets_dir / snap1.job_id
    packet_dir.mkdir(parents=True, exist_ok=True)
    cv_pdf = packet_dir / "Pasha_Fjord_AI_CV.pdf"
    cl_pdf = packet_dir / "Pasha_Fjord_AI_CoverLetter.pdf"
    cv_pdf.write_bytes(b"%PDF-1.4 dummy cv\n")
    cl_pdf.write_bytes(b"%PDF-1.4 dummy cover letter\n")
    (packet_dir / "cover_letter.txt").write_text(
        "Dear Fjord AI Hiring Team,\n\nI built PyTorch forecasting pipelines for Nordic energy grids.\n\nBest regards,\nPasha",
        encoding="utf-8",
    )
    (packet_dir / "cv_diff.txt").write_text(
        "--- master_dossier\n+++ tailored_cv\n@@ -1,2 +1,2 @@\n"
        "-[profile_summary] MSc AI student.\n"
        "+[profile_summary] MSc AI researcher specializing in PyTorch forecasting.\n"
        "-[b1] Built ML pipeline.\n"
        "+[b1] Built production PyTorch forecasting pipeline in Python.\n",
        encoding="utf-8",
    )
    (packet_dir / "ats_report.json").write_text(
        json.dumps(
            {
                "job_id": snap1.job_id,
                "best_round": 2,
                "ats_before": {"weighted_score": 62.5, "must_have_coverage": 50.0},
                "ats_after": {
                    "weighted_score": 88.0,
                    "must_have_coverage": 85.0,
                    "covered_must_have": ["Python", "PyTorch", "Docker"],
                    "missing_must_have": ["Kubernetes"],
                },
                "ats_parse": {"passed": True, "page_count": 1, "issues": []},
                "verification": {"passed": True, "issues": []},
            }
        ),
        encoding="utf-8",
    )
    (packet_dir / "critic_report.json").write_text(
        json.dumps(
            {
                "job_id": snap1.job_id,
                "best_round": 2,
                "critique": {
                    "human_authenticity": 8.8,
                    "voice_match": 8.6,
                    "keyword_naturalness": 9.0,
                    "claim_plausibility": 9.5,
                    "specificity": 8.9,
                    "overall_score": 8.9,
                    "verdict": "pass",
                    "summary": "Reads naturally with concrete Nordic forecasting evidence.",
                    "flagged_spans": [
                        {
                            "document": "cover_letter",
                            "quoted_text": "passionate about leveraging",
                            "tell_category": "ai_cliche",
                            "fix_instruction": "Replace with concrete project outcome.",
                        }
                    ],
                },
                "rounds": [
                    {
                        "round_number": 1,
                        "keyword_weighted_score": 74.0,
                        "critique": {"overall_score": 7.2, "verdict": "revise"},
                    },
                    {
                        "round_number": 2,
                        "keyword_weighted_score": 88.0,
                        "critique": {"overall_score": 8.9, "verdict": "pass"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (packet_dir / "qa_answers.json").write_text(
        json.dumps(
            {
                "job_id": snap1.job_id,
                "answers": [
                    {
                        "question": "Do you have EU/EEA work authorization?",
                        "answer": "Yes, Norwegian citizen with full EU/EEA work rights.",
                        "source": "qa_bank",
                        "needs_user_input": False,
                    },
                    {
                        "question": "What is your expected start date?",
                        "answer": "",
                        "source": "needs_user_input",
                        "needs_user_input": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (packet_dir / "manifest.json").write_text(
        json.dumps(
            {
                "job_id": snap1.job_id,
                "files": {
                    "cv_pdf": cv_pdf.name,
                    "cover_letter_pdf": cl_pdf.name,
                },
            }
        ),
        encoding="utf-8",
    )

    store = ApplicationStore(paths.applications_path)
    store.upsert_from_snapshot(snap1, ghost_warnings=("Reposted twice in 30 days",))
    store.record_packet(
        snap1.job_id,
        packet_dir=packet_dir,
        cv_pdf_path=cv_pdf,
        cover_letter_pdf_path=cl_pdf,
        ats_score_before=62.5,
        ats_score_after=88.0,
        critic_score=8.9,
    )
    store.upsert_from_snapshot(snap2)
    return snap1, snap2


def _make_backend(tmp_path: Path) -> TUIBackend:
    paths = resolve_paths(
        config_dir=tmp_path / "config", state_dir=tmp_path / "state", home=tmp_path
    )
    save_profile(legacy_default_profile(), paths.profile_path)
    save_sources(default_sources_config(), paths.sources_path)
    paths.dossier_path.write_text("version: 1\n", encoding="utf-8")
    return TUIBackend(
        paths=paths,
        env={"OPENAI_API_KEY": "sk-test-tui", "OPENAI_MODEL": "gpt-4o-mini"},
        home=tmp_path,
    )


def test_apply_studio_rendering_tabs_and_actions(tmp_path: Path, monkeypatch: Any) -> None:
    backend = _make_backend(tmp_path)
    snap1, snap2 = _seed_posting_and_packet(backend.paths)

    opened_urls: list[str] = []
    opened_paths: list[Path] = []
    copied_texts: list[str] = []

    monkeypatch.setattr(
        "job_crawler.tui.backend.open_url_in_browser",
        lambda url: (opened_urls.append(url), True)[1],
    )
    monkeypatch.setattr(
        "job_crawler.tui.backend.open_path_in_os",
        lambda path: (opened_paths.append(Path(path)), True)[1],
    )
    monkeypatch.setattr(
        "job_crawler.tui.backend.copy_text_to_system_clipboard",
        lambda txt: (copied_texts.append(txt), True)[1],
    )

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(130, 40)) as pilot:
            # Navigate via Home suggestion ("Open Apply Studio")
            app.query_one("#home-search-input", Input).value = "apply studio"
            await pilot.pause()
            await _press(pilot, "enter")
            assert app.current_view == "apply"
            assert app.query_one("#main-switcher", ContentSwitcher).current == "view-apply"

            table = app.query_one("#apply-table", DataTable)
            assert table.row_count == 2
            assert "dossier.yaml ready" in _rendered(app.query_one("#apply-subtitle", Static))

            # Default tab is ATS
            ats_text = _rendered(app.query_one("#apply-inspector", Static))
            assert "62.5% -> 88.0%" in ats_text
            assert "PyTorch" in ats_text and "Kubernetes" in ats_text

            # Switch to Critic tab
            await _click(pilot, app, "#btn-tab-critic")
            critic_text = _rendered(app.query_one("#apply-inspector", Static))
            assert "PASS" in critic_text and "8.9/10" in critic_text
            assert "Reads naturally" in critic_text
            assert "ai_cliche" in critic_text

            # Switch to CV Diff tab (verify bracketed [profile_summary]/[b1] lines render cleanly)
            await _click(pilot, app, "#btn-tab-diff")
            diff_text = _rendered(app.query_one("#apply-inspector", Static))
            assert "[profile_summary]" in diff_text
            assert "[b1]" in diff_text

            # Switch to Cover Letter tab
            await _click(pilot, app, "#btn-tab-letter")
            letter_text = _rendered(app.query_one("#apply-inspector", Static))
            assert "Dear Fjord AI Hiring Team" in letter_text

            # Switch to Q&A tab
            await _click(pilot, app, "#btn-tab-qa")
            qa_text = _rendered(app.query_one("#apply-inspector", Static))
            assert "EU/EEA work authorization" in qa_text
            assert "needs_user_input" in qa_text

            # Preview PDFs hotkey 'p'
            table.focus()
            await _press(pilot, "p")
            assert any(p.name.endswith("_CV.pdf") for p in opened_paths)
            assert any(p.name.endswith("_CoverLetter.pdf") for p in opened_paths)

            # Approve & Assisted Handoff hotkey 'a'
            opened_paths.clear()
            await _press(pilot, "a")
            assert opened_urls == [snap1.apply_url]
            assert backend.paths.packets_dir / snap1.job_id in opened_paths
            assert copied_texts and "EU/EEA work authorization" in copied_texts[0]
            rec1 = ApplicationStore(backend.paths.applications_path).get(snap1.job_id)
            assert rec1 is not None and rec1.status == "approved"

            # Select second posting (no packet yet) and skip via hotkey 'x'
            app._selected_apply_id = snap2.job_id
            app._render_apply_inspector()
            await pilot.pause()
            assert "No tailored packet generated yet" in _rendered(
                app.query_one("#apply-inspector", Static)
            )
            await _press(pilot, "x")
            rec2 = ApplicationStore(backend.paths.applications_path).get(snap2.job_id)
            assert rec2 is not None and rec2.status == "withdrawn"

    asyncio.run(_run())


def test_apply_studio_mocked_packet_generation_worker(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    _, snap2 = _seed_posting_and_packet(backend.paths)

    generated_ids: list[str] = []

    def _fake_generate(job_id: str, *, enable_critic: bool = True) -> ApplicationPacketResult:
        generated_ids.append(job_id)
        pdir = backend.paths.packets_dir / job_id
        pdir.mkdir(parents=True, exist_ok=True)
        cv_pdf = pdir / "Pasha_Nordic_Quant_CV.pdf"
        cl_pdf = pdir / "Pasha_Nordic_Quant_CoverLetter.pdf"
        cv_pdf.write_bytes(b"%PDF-1.4 cv\n")
        cl_pdf.write_bytes(b"%PDF-1.4 cl\n")
        qa_p = pdir / "qa_answers.json"
        ats_p = pdir / "ats_report.json"
        crit_p = pdir / "critic_report.json"
        diff_p = pdir / "cv_diff.txt"
        man_p = pdir / "manifest.json"
        qa_p.write_text(json.dumps({"job_id": job_id, "answers": []}), encoding="utf-8")
        ats_p.write_text(
            json.dumps(
                {
                    "job_id": job_id,
                    "best_round": 1,
                    "ats_before": {"weighted_score": 55.0, "must_have_coverage": 50.0},
                    "ats_after": {"weighted_score": 92.0, "must_have_coverage": 100.0},
                    "ats_parse": {"passed": True, "page_count": 1, "issues": []},
                    "verification": {"passed": True, "issues": []},
                }
            ),
            encoding="utf-8",
        )
        crit_p.write_text(
            json.dumps({"job_id": job_id, "best_round": 1, "critique": None, "rounds": []}),
            encoding="utf-8",
        )
        diff_p.write_text("# clean\n", encoding="utf-8")
        man_p.write_text(
            json.dumps(
                {
                    "job_id": job_id,
                    "files": {"cv_pdf": cv_pdf.name, "cover_letter_pdf": cl_pdf.name},
                }
            ),
            encoding="utf-8",
        )
        store = ApplicationStore(backend.paths.applications_path)
        store.record_packet(
            job_id,
            packet_dir=pdir,
            cv_pdf_path=cv_pdf,
            cover_letter_pdf_path=cl_pdf,
            ats_score_before=55.0,
            ats_score_after=92.0,
            critic_score=9.1,
        )
        ats_before = KeywordCoverageReport(
            must_have_total=2,
            nice_to_have_total=1,
            covered_must_have=("Python",),
            missing_must_have=("C++",),
            weighted_score=55.0,
            must_have_coverage=50.0,
        )
        ats_after = KeywordCoverageReport(
            must_have_total=2,
            nice_to_have_total=1,
            covered_must_have=("Python", "C++"),
            missing_must_have=(),
            weighted_score=92.0,
            must_have_coverage=100.0,
        )
        critique = AdversarialCritique(
            human_authenticity=9.0,
            voice_match=9.0,
            keyword_naturalness=9.0,
            claim_plausibility=9.5,
            specificity=9.0,
            overall_score=9.1,
            verdict="pass",
            summary="Clean quant application.",
        )
        round_rec = TailorRoundRecord(
            round_number=1,
            verification=VerificationReport(passed=True),
            ats_parse=ATSParseCheck(
                passed=True,
                page_count=1,
                found_name=True,
                found_email=True,
                found_sections=("Experience",),
                missing_sections=(),
                has_soft_hyphens=False,
                has_replacement_chars=False,
            ),
            keyword_coverage=ats_after,
            critique=critique,
        )
        return ApplicationPacketResult(
            job_id=job_id,
            packet_dir=pdir,
            cv_pdf_path=cv_pdf,
            cover_letter_pdf_path=cl_pdf,
            qa_answers_path=qa_p,
            ats_report_path=ats_p,
            critic_report_path=crit_p,
            cv_diff_path=diff_p,
            manifest_path=man_p,
            best_round=1,
            rounds=(round_rec,),
            ats_before=ats_before,
            ats_after=ats_after,
            critique=critique,
        )

    backend.generate_packet = _fake_generate  # type: ignore[method-assign]

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(130, 40)) as pilot:
            app.switch_view("apply")
            await pilot.pause()
            app._selected_apply_id = snap2.job_id
            await _click(pilot, app, "#btn-apply-generate", wait_workers=True)

            assert generated_ids == [snap2.job_id]
            assert "92%" in _rendered(app.query_one("#status-pill-box", Static))
            assert "55.0% -> 92.0%" in _rendered(app.query_one("#apply-inspector", Static))
            rec = ApplicationStore(backend.paths.applications_path).get(snap2.job_id)
            assert rec is not None and rec.status == "packet_ready"

    asyncio.run(_run())


def test_tracker_board_filters_status_modal_and_note_modal(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    snap1, snap2 = _seed_posting_and_packet(backend.paths)

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(130, 40)) as pilot:
            # Press '9' from non-input focus to jump to Tracker
            app.switch_view("discover")
            await pilot.pause()
            await _press(pilot, "9")
            assert app.current_view == "tracker"

            summary = _rendered(app.query_one("#tracker-summary", Static))
            assert "Total 2" in summary and "Packet Ready" in summary

            table = app.query_one("#tracker-table", DataTable)
            assert table.row_count == 2

            # Filter by text
            app.query_one("#tracker-filter", Input).value = "Fjord"
            await pilot.pause()
            assert table.row_count == 1
            det = _rendered(app.query_one("#tracker-detail", Static))
            assert "Fjord AI" in det and "Reposted twice in 30 days" in det

            # Open StatusUpdateModal via hotkey 'u'
            table.focus()
            await _press(pilot, "u")
            assert isinstance(app.screen, StatusUpdateModal)
            app.screen.query_one("#status-select", Select).value = "interviewing"
            app.screen.query_one("#status-note", Input).value = "Recruiter screen booked"
            await _click(pilot, app.screen, "#status-save")

            updated = ApplicationStore(backend.paths.applications_path).get(snap1.job_id)
            assert updated is not None and updated.status == "interviewing"
            assert any(tr.note == "Recruiter screen booked" for tr in updated.history)
            assert "Interviewing" in _rendered(app.query_one("#tracker-summary", Static))

            # Open NoteModal via hotkey 'n'
            table.focus()
            await _press(pilot, "n")
            assert isinstance(app.screen, NoteModal)
            app.screen.query_one("#note-input", Input).value = "Prepare PyTorch systems design"
            await _click(pilot, app.screen, "#note-save")

            updated2 = ApplicationStore(backend.paths.applications_path).get(snap1.job_id)
            assert updated2 is not None and "Prepare PyTorch systems design" in updated2.notes
            assert "Prepare PyTorch systems design" in _rendered(
                app.query_one("#tracker-detail", Static)
            )

            # Filter by status dropdown
            app.query_one("#tracker-filter", Input).value = ""
            app.query_one("#tracker-status-filter", Select).value = "queued"
            await pilot.pause()
            assert table.row_count == 1
            assert app._selected_tracker_id == snap2.job_id

    asyncio.run(_run())


def test_settings_critic_model_save_and_packet_path_safety(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)

    # Path traversal safety in load_packet_view
    assert backend.load_packet_view("../etc/passwd").exists is False
    safe_dir = backend.paths.packets_dir / "safe_job_1"
    safe_dir.mkdir(parents=True, exist_ok=True)
    (safe_dir / "manifest.json").write_text(
        json.dumps({"job_id": "safe_job_1", "files": {"cv_pdf": "../../secret.pdf"}}),
        encoding="utf-8",
    )
    pv = backend.load_packet_view("safe_job_1")
    assert pv.cv_pdf_path is None

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(130, 40)) as pilot:
            app.switch_view("doctor")
            await pilot.pause()
            app.query_one("#env-openai-model", Input).value = "deepseek/deepseek-v4.1-flash"
            app.query_one("#env-critic-model", Input).value = "anthropic/claude-sonnet-5.5"
            await _click(pilot, app, "#btn-env-save")

            ef = backend.paths.config_env_path
            assert ef.exists() and _file_mode(ef) == 0o600
            txt = ef.read_text(encoding="utf-8")
            assert "CRITIC_MODEL=anthropic/claude-sonnet-5.5" in txt

            loaded = load_secrets(paths=backend.paths, env={}, home=tmp_path)
            assert loaded.critic_model == "anthropic/claude-sonnet-5.5"
            assert loaded.has_dedicated_critic is True

            app.switch_view("apply")
            await pilot.pause()
            assert "anthropic/claude-sonnet-5.5" in _rendered(
                app.query_one("#apply-subtitle", Static)
            )

    asyncio.run(_run())


def test_apply_studio_surfaces_actionable_redacted_error_in_inspector(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    _, snap2 = _seed_posting_and_packet(backend.paths)
    fake_secret = "sk-or-v1-secret-token-value-1234567890"

    def _failing_generate(job_id: str, *, enable_critic: bool = True) -> ApplicationPacketResult:
        raise RuntimeError(
            f"LLM rejected the request for model 'deepseek/deepseek-v4.1-flash-bad' (HTTP 400) [key={fake_secret}]"
        )

    backend.generate_packet = _failing_generate  # type: ignore[method-assign]

    async def _run() -> None:
        app = PashasJobAgentApp(backend=backend)
        async with app.run_test(size=(130, 40)) as pilot:
            app.switch_view("apply")
            await pilot.pause()
            app._selected_apply_id = snap2.job_id
            app._render_apply_inspector()
            await pilot.pause()

            await _click(pilot, app, "#btn-apply-generate")
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert app._is_generating_packet is False
            assert app.query_one("#btn-apply-generate", Button).disabled is False
            inspector_text = _rendered(app.query_one("#apply-inspector", Static))
            assert "Last packet generation failed" in inspector_text
            assert "deepseek/deepseek-v4.1-flash-bad" in inspector_text
            assert "Settings (press 6)" in inspector_text
            assert fake_secret not in inspector_text
            assert "[REDACTED]" in inspector_text

    asyncio.run(_run())
