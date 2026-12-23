"""Tests for Wave 3A CLI workflows: dossier, tailor, review, apply, track, and snapshot caching."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from typer.testing import CliRunner

from job_crawler.apply import (
    AssistedApplyResult,
    format_qa_answers_for_clipboard,
    run_assisted_apply,
)
from job_crawler.cli.app import CLIServices, create_app
from job_crawler.cli.services import RuntimeFactories, build_default_services
from job_crawler.config import (
    default_sources_config,
    legacy_default_profile,
    save_profile,
    save_sources,
)
from job_crawler.documents.models import ATSParseCheck, KeywordCoverageReport
from job_crawler.dossier import load_dossier, save_dossier
from job_crawler.models import PostingSnapshot
from job_crawler.models.dossier import (
    CandidateDossier,
    EducationEntry,
    ExperienceEntry,
    IdentityInfo,
    SkillGroup,
    StyleConfig,
    VerifiedBullet,
)
from job_crawler.models import VerifiedCandidate
from job_crawler.models import SourceAttempt
from job_crawler.models import (
    AdversarialCritique,
    ApplicationPacketResult,
    TailorRoundRecord,
    VerificationReport,
)
from job_crawler.pipeline.postings import list_posting_snapshots, save_posting_snapshot
from job_crawler.tracker.store import ApplicationStore

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b")
runner = CliRunner()
FIXED_NOW = datetime(2026, 11, 1, 9, 30, 0, tzinfo=timezone.utc)


def _assert_no_ansi(text: str) -> None:
    assert not ANSI_ESCAPE_RE.search(text), f"Unexpected ANSI escape found in: {text!r}"


def _sample_dossier(*, email: str = "ada@example.com") -> CandidateDossier:
    return CandidateDossier(
        identity=IdentityInfo(
            name="Ada Lovelace",
            location="Oslo, Norway",
            email=email,
            github="https://github.com/ada",
        ),
        profile_summary="ML engineer focused on probabilistic forecasting and Python systems.",
        experiences=(
            ExperienceEntry(
                id="exp_1",
                role="ML Engineer Intern",
                organization="Nordic AI Labs",
                location="Oslo",
                start_date="2025-06",
                end_date="2025-09",
                bullets=(
                    VerifiedBullet(
                        id="exp_1_b1",
                        text="Built PyTorch forecasting pipeline cutting inference latency by 35% across 40k daily series.",
                        metrics=("35%", "40k"),
                        skills=("PyTorch", "Python"),
                        priority=1,
                    ),
                ),
            ),
        ),
        education=(
            EducationEntry(
                id="edu_1",
                degree="MSc Computer Science",
                institution="NTNU",
                location="Trondheim",
                start_date="2024-08",
                end_date="2026-06",
            ),
        ),
        skills=(SkillGroup(category="ML & Systems", items=("Python", "PyTorch", "SQL")),),
        style=StyleConfig(
            max_pages=1,
            locale="en-US",
            voice_samples=("Built PyTorch forecasting pipeline cutting inference latency by 35%.",),
        ),
    )


def _sample_snapshot(
    *,
    job_id: str = "a1b2c3d4e5f60718",
    title: str = "ML Engineer Intern",
    company: str = "Optiver",
    url: str = "https://boards.greenhouse.io/optiver/jobs/1001",
    apply_url: str | None = "https://boards.greenhouse.io/optiver/jobs/1001#app",
    score: int = 88,
) -> PostingSnapshot:
    return PostingSnapshot(
        job_id=job_id,
        url=url,
        apply_url=apply_url,
        ats_platform="greenhouse",
        title=title,
        company=company,
        location="Amsterdam",
        country="NL",
        lane="ai_research",
        seniority="internship",
        score=score,
        description="Build low-latency Python and PyTorch ML systems.",
        requirements="Python, PyTorch, C++.",
        skills=("Python", "PyTorch", "C++"),
        saved_at=FIXED_NOW.isoformat(),
    )


def _write_fake_packet(
    output_root: Path,
    snapshot: PostingSnapshot,
    *,
    critic_score: float | None = 8.9,
    true_gaps: tuple[str, ...] = ("C++",),
) -> ApplicationPacketResult:
    packet_dir = output_root / snapshot.job_id
    packet_dir.mkdir(parents=True, exist_ok=True)
    cv_pdf = packet_dir / "Ada_Lovelace_Optiver_CV.pdf"
    cl_pdf = packet_dir / "Ada_Lovelace_Optiver_CoverLetter.pdf"
    qa_path = packet_dir / "qa_answers.json"
    ats_path = packet_dir / "ats_report.json"
    critic_path = packet_dir / "critic_report.json"
    diff_path = packet_dir / "cv_diff.txt"
    manifest_path = packet_dir / "manifest.json"

    cv_pdf.write_bytes(b"%PDF-1.4\n%fake-cv\n")
    cl_pdf.write_bytes(b"%PDF-1.4\n%fake-cl\n")
    qa_path.write_text(
        json.dumps(
            {
                "job_id": snapshot.job_id,
                "answers": [
                    {
                        "question": "Are you authorized to work in the EU/EEA?",
                        "answer": "Yes, EU/EEA citizen.",
                        "source": "qa_bank",
                        "needs_user_input": False,
                    },
                    {
                        "question": "Expected graduation date?",
                        "answer": "",
                        "source": "needs_user_input",
                        "needs_user_input": True,
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ats_before = KeywordCoverageReport(
        must_have_total=3,
        must_have_matched=("Python",),
        must_have_missing=("PyTorch", "C++"),
        nice_to_have_total=0,
        nice_to_have_matched=(),
        nice_to_have_missing=(),
        must_have_coverage=33.3,
        nice_to_have_coverage=100.0,
        weighted_score=45.0,
        reframeable_in_dossier=("PyTorch",),
        true_gaps=true_gaps,
    )
    ats_after = KeywordCoverageReport(
        must_have_total=3,
        must_have_matched=("Python", "PyTorch"),
        must_have_missing=("C++",),
        nice_to_have_total=0,
        nice_to_have_matched=(),
        nice_to_have_missing=(),
        must_have_coverage=66.7,
        nice_to_have_coverage=100.0,
        weighted_score=82.5,
        reframeable_in_dossier=(),
        true_gaps=true_gaps,
    )
    ats_parse = ATSParseCheck(
        passed=True,
        page_count=1,
        found_name=True,
        found_email=True,
        found_sections=("Profile", "Experience", "Education", "Skills"),
        missing_sections=(),
        has_soft_hyphens=False,
        has_replacement_chars=False,
        issues=(),
    )
    verification = VerificationReport(passed=True, issues=())
    critique = (
        AdversarialCritique(
            human_authenticity=8.8,
            voice_match=8.7,
            keyword_naturalness=8.9,
            claim_plausibility=9.5,
            specificity=8.6,
            overall_score=critic_score,
            verdict="pass",
            summary="Reads like a grounded engineer CV with concrete numbers.",
            flagged_spans=(),
        )
        if critic_score is not None
        else None
    )
    round_rec = TailorRoundRecord(
        round_number=1,
        verification=verification,
        ats_parse=ats_parse,
        keyword_coverage=ats_after,
        critique=critique,
    )
    ats_path.write_text(
        json.dumps(
            {
                "job_id": snapshot.job_id,
                "best_round": 1,
                "match_report": {
                    "overall_fit": 78.0,
                    "true_gaps": list(true_gaps),
                    "reframeable_terms": ["PyTorch"],
                },
                "ats_before": ats_before.model_dump(mode="json"),
                "ats_after": ats_after.model_dump(mode="json"),
                "ats_parse": ats_parse.model_dump(mode="json"),
                "verification": verification.model_dump(mode="json"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    critic_path.write_text(
        json.dumps(
            {
                "job_id": snapshot.job_id,
                "best_round": 1,
                "critique": critique.model_dump(mode="json") if critique is not None else None,
                "rounds": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    diff_path.write_text(
        "--- master_dossier\n+++ tailored_cv\n@@ -1 +1 @@\n-old bullet\n+new PyTorch bullet\n",
        encoding="utf-8",
    )
    manifest_path.write_text(json.dumps({"job_id": snapshot.job_id}), encoding="utf-8")

    return ApplicationPacketResult(
        job_id=snapshot.job_id,
        packet_dir=packet_dir,
        cv_pdf_path=cv_pdf,
        cover_letter_pdf_path=cl_pdf,
        qa_answers_path=qa_path,
        ats_report_path=ats_path,
        critic_report_path=critic_path,
        cv_diff_path=diff_path,
        manifest_path=manifest_path,
        best_round=1,
        rounds=(round_rec,),
        ats_before=ats_before,
        ats_after=ats_after,
        critique=critique,
    )


class _FakeLLMClient:
    def __init__(
        self,
        response: Any,
        *,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-5-mini",
    ) -> None:
        self.response = response
        self.base_url = base_url
        self.model = model
        self.calls: list[tuple[str, str, Any]] = []

    def complete_json(self, system_prompt: str, user_prompt: str, schema: Any) -> Any:
        self.calls.append((system_prompt, user_prompt, schema))
        return self.response

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 1. Assisted apply unit tests
# ---------------------------------------------------------------------------


def test_assisted_apply_opens_reveals_copies_and_writes_receipt(tmp_path: Path) -> None:
    store = ApplicationStore(tmp_path / "applications.json")
    snap = _sample_snapshot()
    pkt = _write_fake_packet(tmp_path / "packets", snap)
    store.upsert_from_snapshot(snap, now=FIXED_NOW)
    record = store.record_packet(
        snap.job_id,
        packet_dir=pkt.packet_dir,
        cv_pdf_path=pkt.cv_pdf_path,
        cover_letter_pdf_path=pkt.cover_letter_pdf_path,
        now=FIXED_NOW,
    )

    opened_urls: list[str] = []
    revealed_dirs: list[Path] = []
    copied_texts: list[str] = []

    res = run_assisted_apply(
        record,
        store=store,
        apply_url=snap.apply_url,
        open_browser_fn=lambda u: opened_urls.append(u) or True,
        reveal_folder_fn=lambda p: revealed_dirs.append(p) or True,
        copy_clipboard_fn=lambda t: copied_texts.append(t) or True,
        mark_submitted=True,
        dry_run=False,
        now=FIXED_NOW,
    )

    assert isinstance(res, AssistedApplyResult)
    assert res.job_id == snap.job_id
    assert res.apply_url == snap.apply_url
    assert res.packet_dir == pkt.packet_dir
    assert res.opened_browser is True
    assert res.revealed_folder is True
    assert res.copied_qa is True
    assert res.marked_submitted is True
    assert res.receipt_path == pkt.packet_dir / "receipt.json"
    assert opened_urls == [snap.apply_url]
    assert revealed_dirs == [pkt.packet_dir]
    assert len(copied_texts) == 1
    assert "EU/EEA citizen" in copied_texts[0]
    assert "[NEEDS USER INPUT]" in copied_texts[0]

    updated = store.get(snap.job_id)
    assert updated is not None
    assert updated.status == "submitted"
    assert updated.submitted_at == FIXED_NOW.isoformat()

    receipt = json.loads((pkt.packet_dir / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["job_id"] == snap.job_id
    assert receipt["apply_url"] == snap.apply_url
    assert receipt["mode"] == "assisted"
    assert receipt["submitted_at"] == FIXED_NOW.isoformat()


def test_assisted_apply_dry_run_performs_no_side_effects(tmp_path: Path) -> None:
    store = ApplicationStore(tmp_path / "applications.json")
    snap = _sample_snapshot()
    pkt = _write_fake_packet(tmp_path / "packets", snap)
    store.upsert_from_snapshot(snap, now=FIXED_NOW)
    record = store.record_packet(snap.job_id, packet_dir=pkt.packet_dir, now=FIXED_NOW)

    calls: list[str] = []
    res = run_assisted_apply(
        record,
        store=store,
        open_browser_fn=lambda _: calls.append("browser") or True,
        reveal_folder_fn=lambda _: calls.append("folder") or True,
        copy_clipboard_fn=lambda _: calls.append("clipboard") or True,
        mark_submitted=True,
        dry_run=True,
        now=FIXED_NOW,
    )

    assert calls == []
    assert res.opened_browser is False
    assert res.revealed_folder is False
    assert res.copied_qa is False
    assert res.marked_submitted is False
    assert res.receipt_path is None
    assert not (pkt.packet_dir / "receipt.json").exists()
    assert store.get(snap.job_id).status == "packet_ready"


@pytest.mark.parametrize(
    "bad_url",
    [
        "javascript:alert(1)",
        "file:///etc/passwd",
        "ftp://example.com/job",
        "",
        "   ",
        "https://example.com/bad url",
    ],
)
def test_assisted_apply_rejects_invalid_apply_url(tmp_path: Path, bad_url: str) -> None:
    store = ApplicationStore(tmp_path / "applications.json")
    snap = _sample_snapshot()
    record = store.upsert_from_snapshot(snap, now=FIXED_NOW)
    with pytest.raises(ValueError, match="apply_url"):
        run_assisted_apply(record, store=store, apply_url=bad_url, dry_run=True)


def test_format_qa_answers_handles_missing_and_empty_files(tmp_path: Path) -> None:
    assert format_qa_answers_for_clipboard(tmp_path / "missing.json") is None
    empty_file = tmp_path / "qa_answers.json"
    empty_file.write_text(json.dumps({"job_id": "abc", "answers": []}), encoding="utf-8")
    assert format_qa_answers_for_clipboard(empty_file) is None


# ---------------------------------------------------------------------------
# 2. Discovery run automatically caches PostingSnapshots (non-dry-run only)
# ---------------------------------------------------------------------------


def test_run_caches_posting_snapshots_only_when_not_dry_run(tmp_path: Path) -> None:
    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    cfg_dir.mkdir()
    state_dir.mkdir()
    base_profile = legacy_default_profile()
    profile = base_profile.model_copy(
        update={"coverage": base_profile.coverage.model_copy(update={"mode": "warn"})}
    )
    save_profile(profile, cfg_dir / "profile.yaml")
    save_sources(default_sources_config(), cfg_dir / "sources.yaml")

    candidate = VerifiedCandidate(
        title="ML Research Engineer Intern",
        company="Optiver",
        location="Amsterdam",
        country="NL",
        url="https://boards.greenhouse.io/optiver/jobs/9999",
        lane="ai_research",
        seniority="internship",
        description="Work on PyTorch probabilistic forecasting and quantitative ML research.",
        requirements="Python, PyTorch, time series modeling.",
        skills=("PyTorch", "Python"),
        why="Strong ML and quant fit.",
        source="greenhouse:optiver",
        open=True,
        evidence_verified=True,
    )
    attempts = [
        SourceAttempt(
            id="greenhouse:optiver", country="NL", status="ok", fetched_count=1, new_count=1
        )
    ]
    fake_extraction = mock.Mock(candidates=[candidate], triage=None)

    factories = RuntimeFactories(
        llm_client_factory=lambda _: _FakeLLMClient(None),
        now_fn=lambda: FIXED_NOW,
    )
    app = create_app(build_default_services(factories), env={"OPENAI_API_KEY": "sk-test-key"})

    with (
        mock.patch("job_crawler.cli.services.discover_leads", return_value=([], attempts)),
        mock.patch(
            "job_crawler.cli.services.run_extraction_pipeline", return_value=fake_extraction
        ),
    ):
        # Dry run must NOT persist posting snapshots
        dry_res = runner.invoke(
            app,
            [
                "--plain",
                "--config-dir",
                str(cfg_dir),
                "--state-dir",
                str(state_dir),
                "run",
                "--dry-run",
            ],
        )
        assert dry_res.exit_code == 0, dry_res.output
        assert list_posting_snapshots(state_dir / "postings") == []

        # Real run MUST persist posting snapshots
        real_res = runner.invoke(
            app,
            [
                "--plain",
                "--config-dir",
                str(cfg_dir),
                "--state-dir",
                str(state_dir),
                "run",
                "--no-deliver",
            ],
        )
        assert real_res.exit_code == 0, real_res.output
        snaps = list_posting_snapshots(state_dir / "postings")
        assert len(snaps) == 1
        assert snaps[0].title == "ML Research Engineer Intern"
        assert snaps[0].company == "Optiver"
        assert snaps[0].ats_platform == "greenhouse"


# ---------------------------------------------------------------------------
# 3. `dossier` subcommands: init, validate, show
# ---------------------------------------------------------------------------


def test_dossier_init_validate_and_show_cli(tmp_path: Path) -> None:
    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    cv_file = tmp_path / "cv.md"
    cv_file.write_text(
        "# Ada Lovelace\nML Engineer Intern at Nordic AI Labs\nPython, PyTorch\n", encoding="utf-8"
    )

    fake_llm = _FakeLLMClient(_sample_dossier())
    factories = RuntimeFactories(llm_client_factory=lambda _: fake_llm, now_fn=lambda: FIXED_NOW)
    app = create_app(
        build_default_services(factories), env={"OPENAI_API_KEY": "sk-test-key"}, is_tty=True
    )

    # Declining disclosure aborts before calling LLM
    declined = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "dossier",
            "init",
            "--from-cv",
            str(cv_file),
        ],
        input="n\n",
    )
    assert declined.exit_code == 1
    assert "Pre-LLM Privacy Disclosure" in declined.output
    assert len(fake_llm.calls) == 0
    assert not (cfg_dir / "dossier.yaml").exists()

    # Accepting disclosure bootstraps, saves, and validates dossier.yaml
    ok = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "dossier",
            "init",
            "--from-cv",
            str(cv_file),
            "--accept-disclosure",
        ],
    )
    assert ok.exit_code == 0, ok.output
    _assert_no_ansi(ok.output)
    assert "Pre-LLM Privacy Disclosure" in ok.output
    assert "Dossier Initialized" in ok.output
    assert "VALID" in ok.output
    assert (cfg_dir / "dossier.yaml").is_file()
    assert load_dossier(cfg_dir / "dossier.yaml").identity.name == "Ada Lovelace"

    # Overwrite without --yes is blocked when declined
    blocked_overwrite = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "dossier",
            "init",
            "--from-cv",
            str(cv_file),
            "--accept-disclosure",
        ],
        input="n\n",
    )
    assert blocked_overwrite.exit_code == 1
    assert "Refusing to overwrite" in blocked_overwrite.output

    # `dossier validate` passes
    val_ok = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "dossier",
            "validate",
        ],
    )
    assert val_ok.exit_code == 0, val_ok.output
    _assert_no_ansi(val_ok.output)
    assert "VALID" in val_ok.output

    # `dossier show` displays identity and sections
    show_ok = runner.invoke(
        app,
        ["--plain", "--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "dossier", "show"],
    )
    assert show_ok.exit_code == 0, show_ok.output
    _assert_no_ansi(show_ok.output)
    assert "Ada Lovelace" in show_ok.output
    assert "Nordic AI Labs" in show_ok.output
    assert "NTNU" in show_ok.output

    # Invalid dossier fails `dossier validate` with exit code 1
    save_dossier(_sample_dossier(email="not-an-email"), cfg_dir / "dossier.yaml")
    val_bad = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "dossier",
            "validate",
        ],
    )
    assert val_bad.exit_code == 1
    assert "INVALID" in val_bad.output


# ---------------------------------------------------------------------------
# 4. `tailor` command
# ---------------------------------------------------------------------------


def test_tailor_cli_by_job_id_and_top_n_with_and_without_critic(tmp_path: Path) -> None:
    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    save_dossier(_sample_dossier(), cfg_dir / "dossier.yaml")
    snap_high = _sample_snapshot(
        job_id="aaaa111122223333",
        title="Quant ML Intern",
        company="Jane Street",
        url="https://jobs.lever.co/janestreet/1",
        score=95,
    )
    snap_low = _sample_snapshot(
        job_id="bbbb444455556666",
        title="Junior Data Engineer",
        company="Acme",
        url="https://jobs.lever.co/acme/2",
        score=72,
    )
    save_posting_snapshot(snap_low, state_dir / "postings")
    save_posting_snapshot(snap_high, state_dir / "postings")

    critic_factory_calls = 0
    seen_calls: list[dict[str, Any]] = []

    def _critic_factory(_secrets: Any) -> _FakeLLMClient:
        nonlocal critic_factory_calls
        critic_factory_calls += 1
        return _FakeLLMClient(None, model="critic-model")

    def _fake_tailor(
        dossier: Any, snapshot: PostingSnapshot, llm_client: Any, **kwargs: Any
    ) -> ApplicationPacketResult:
        seen_calls.append({"job_id": snapshot.job_id, **kwargs})
        pkt = _write_fake_packet(
            kwargs["output_root"],
            snapshot,
            critic_score=8.9 if kwargs["enable_critic"] else None,
            true_gaps=("C++",),
        )
        store: ApplicationStore = kwargs["tracker_store"]
        store.upsert_from_snapshot(snapshot, now=FIXED_NOW)
        store.record_packet(
            snapshot.job_id,
            packet_dir=pkt.packet_dir,
            cv_pdf_path=pkt.cv_pdf_path,
            cover_letter_pdf_path=pkt.cover_letter_pdf_path,
            ats_score_before=pkt.ats_before.weighted_score,
            ats_score_after=pkt.ats_after.weighted_score,
            critic_score=pkt.critique.overall_score if pkt.critique else None,
            now=FIXED_NOW,
        )
        return pkt

    factories = RuntimeFactories(
        llm_client_factory=lambda _: _FakeLLMClient(None),
        critic_client_factory=_critic_factory,
        panel_client_factory=lambda _, model: _FakeLLMClient(None, model=model),
        now_fn=lambda: FIXED_NOW,
    )
    app = create_app(build_default_services(factories), env={"OPENAI_API_KEY": "sk-test-key"})

    with mock.patch("job_crawler.cli.services.tailor_application_packet", side_effect=_fake_tailor):
        # Tailor specific job_id with critic enabled
        notes = tmp_path / "notes.txt"
        notes.write_text("Explain the trade-off.", encoding="utf-8")
        ambiguous = runner.invoke(app, ["tailor", "--top", "2", "--feedback-file", str(notes)])
        assert ambiguous.exit_code == 2
        res1 = runner.invoke(
            app,
            [
                "--plain",
                "--config-dir",
                str(cfg_dir),
                "--state-dir",
                str(state_dir),
                "tailor",
                snap_low.job_id,
                "--max-rounds",
                "2",
                "--feedback-file",
                str(notes),
            ],
        )
        assert res1.exit_code == 0, res1.output
        _assert_no_ansi(res1.output)
        assert "45.0% -> 82.5%" in res1.output
        assert "8.9/10 (pass)" in res1.output
        assert "C++" in res1.output
        assert critic_factory_calls == 1
        assert seen_calls[-1]["max_rounds"] == 2
        assert seen_calls[-1]["review_notes"] == "Explain the trade-off."
        assert seen_calls[-1]["enable_critic"] is True
        assert seen_calls[-1]["critic_client"] is not None

        by_id = [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "tailor",
            snap_low.job_id,
        ]
        models = ["--review-model", "alpha", "--review-model", "beta"]
        assert runner.invoke(app, by_id + models[:2]).exit_code == 2
        assert runner.invoke(app, by_id + models + ["--no-critic"]).exit_code == 2
        panel = runner.invoke(
            app,
            by_id
            + models
            + [
                "--case-answer-file",
                str(notes),
                "--target-score",
                "9.5",
                "--letter-model",
                "editor",
            ],
        )
        assert panel.exit_code == 0, panel.output
        assert seen_calls[-1]["letter_client"].model == "editor"
        assert seen_calls[-1]["case_response"] == "Explain the trade-off."
        assert seen_calls[-1]["target_score"] == 9.5
        assert seen_calls[-1]["critic_client"] is None
        assert [c.model for c in seen_calls[-1]["reviewers"]] == ["alpha", "beta"]

        # Tailor --top 1 --no-critic picks highest score and skips critic client
        res2 = runner.invoke(
            app,
            [
                "--plain",
                "--config-dir",
                str(cfg_dir),
                "--state-dir",
                str(state_dir),
                "tailor",
                "--top",
                "1",
                "--no-critic",
            ],
        )
        assert res2.exit_code == 0, res2.output
        assert "Quant ML Intern" in res2.output
        assert "disabled" in res2.output
        assert critic_factory_calls == 1  # NOT incremented
        assert seen_calls[-1]["job_id"] == snap_high.job_id
        assert seen_calls[-1]["review_notes"] == ""
        assert seen_calls[-1]["enable_critic"] is False
        assert seen_calls[-1]["critic_client"] is None

        # Passing both job_id and --top fails with exit code 2
        res_both = runner.invoke(
            app,
            [
                "--plain",
                "--config-dir",
                str(cfg_dir),
                "--state-dir",
                str(state_dir),
                "tailor",
                snap_low.job_id,
                "--top",
                "2",
            ],
        )
        assert res_both.exit_code == 2

    store = ApplicationStore(state_dir / "applications.json")
    assert store.get(snap_high.job_id).status == "packet_ready"
    assert store.get(snap_low.job_id).status == "packet_ready"


# ---------------------------------------------------------------------------
# 5. `review` command
# ---------------------------------------------------------------------------


def test_review_cli_displays_artifacts_and_handles_approve_skip_quit(tmp_path: Path) -> None:
    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    store = ApplicationStore(state_dir / "applications.json")
    snap = _sample_snapshot()
    pkt = _write_fake_packet(state_dir / "packets", snap)
    store.upsert_from_snapshot(snap, now=FIXED_NOW)
    store.record_packet(
        snap.job_id,
        packet_dir=pkt.packet_dir,
        cv_pdf_path=pkt.cv_pdf_path,
        cover_letter_pdf_path=pkt.cover_letter_pdf_path,
        ats_score_before=45.0,
        ats_score_after=82.5,
        critic_score=8.9,
        now=FIXED_NOW,
    )

    app = create_app(CLIServices())

    # --no-prompt displays artifacts without modifying status
    no_prompt = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "review",
            snap.job_id,
            "--no-prompt",
        ],
    )
    assert no_prompt.exit_code == 0, no_prompt.output
    _assert_no_ansi(no_prompt.output)
    assert "45.0% -> 82.5%" in no_prompt.output
    assert "8.9/10 (pass)" in no_prompt.output
    assert "+new PyTorch bullet" in no_prompt.output
    assert "EU/EEA citizen" in no_prompt.output
    assert store.get(snap.job_id).status == "packet_ready"

    # Interactive Quit leaves status unchanged
    quit_res = runner.invoke(
        app,
        ["--plain", "--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "review"],
        input="q\n",
    )
    assert quit_res.exit_code == 0, quit_res.output
    assert store.get(snap.job_id).status == "packet_ready"

    # Interactive Approve transitions to approved
    approve_res = runner.invoke(
        app,
        ["--plain", "--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "review"],
        input="a\n",
    )
    assert approve_res.exit_code == 0, approve_res.output
    assert store.get(snap.job_id).status == "approved"

    # Interactive Skip transitions to withdrawn
    skip_res = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "review",
            snap.job_id,
        ],
        input="s\n",
    )
    assert skip_res.exit_code == 0, skip_res.output
    assert store.get(snap.job_id).status == "withdrawn"


# ---------------------------------------------------------------------------
# 6. `apply` command
# ---------------------------------------------------------------------------


def test_apply_cli_assisted_and_dry_run(tmp_path: Path) -> None:
    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    snap = _sample_snapshot()
    save_posting_snapshot(snap, state_dir / "postings")
    pkt = _write_fake_packet(state_dir / "packets", snap)
    store = ApplicationStore(state_dir / "applications.json")
    store.upsert_from_snapshot(snap, now=FIXED_NOW)
    store.record_packet(snap.job_id, packet_dir=pkt.packet_dir, now=FIXED_NOW)

    opened: list[str] = []
    revealed: list[Path] = []
    copied: list[str] = []

    factories = RuntimeFactories(
        open_browser_fn=lambda u: opened.append(u) or True,
        reveal_folder_fn=lambda p: revealed.append(p) or True,
        copy_clipboard_fn=lambda t: copied.append(t) or True,
        now_fn=lambda: FIXED_NOW,
    )
    app = create_app(build_default_services(factories))

    # Dry run
    dry = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "apply",
            snap.job_id,
            "--assisted",
            "--mark-submitted",
            "--dry-run",
        ],
    )
    assert dry.exit_code == 0, dry.output
    assert "Dry Run" in dry.output
    assert opened == []
    assert store.get(snap.job_id).status == "packet_ready"

    # Real assisted handoff with --mark-submitted
    real = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "apply",
            snap.job_id,
            "--assisted",
            "--mark-submitted",
        ],
    )
    assert real.exit_code == 0, real.output
    _assert_no_ansi(real.output)
    assert opened == [snap.apply_url]
    assert revealed == [pkt.packet_dir]
    assert len(copied) == 1
    assert store.get(snap.job_id).status == "submitted"
    assert (pkt.packet_dir / "receipt.json").is_file()

    # --no-assisted rejected
    bad_mode = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "apply",
            snap.job_id,
            "--no-assisted",
        ],
    )
    assert bad_mode.exit_code == 2


# ---------------------------------------------------------------------------
# 7. `track` subcommands: list, set, stats & plain help
# ---------------------------------------------------------------------------


def test_track_list_set_and_stats_cli(tmp_path: Path) -> None:
    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    store = ApplicationStore(state_dir / "applications.json")
    s1 = _sample_snapshot(
        job_id="1111222233334444",
        title="ML Intern",
        company="Optiver",
        url="https://boards.greenhouse.io/optiver/1",
        score=90,
    )
    s2 = _sample_snapshot(
        job_id="5555666677778888",
        title="Quant Dev",
        company="IMC",
        url="https://boards.greenhouse.io/imc/2",
        score=84,
    )
    store.upsert_from_snapshot(s1, now=FIXED_NOW)
    store.upsert_from_snapshot(s2, now=FIXED_NOW)
    store.record_packet(
        s1.job_id,
        packet_dir=state_dir / "packets" / s1.job_id,
        ats_score_before=40.0,
        ats_score_after=80.0,
        critic_score=8.5,
        now=FIXED_NOW,
    )

    app = create_app(CLIServices())

    # track set with --note
    set_res = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "track",
            "set",
            s1.job_id,
            "interviewing",
            "--note",
            "Technical screen Friday",
        ],
    )
    assert set_res.exit_code == 0, set_res.output
    _assert_no_ansi(set_res.output)
    updated = store.get(s1.job_id)
    assert updated is not None
    assert updated.status == "interviewing"
    assert "Technical screen Friday" in updated.notes

    # track list filtered by status
    list_res = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "track",
            "list",
            "--status",
            "interviewing",
        ],
    )
    assert list_res.exit_code == 0, list_res.output
    _assert_no_ansi(list_res.output)
    assert "Optiver" in list_res.output
    assert "IMC" not in list_res.output

    # track list invalid status fails
    bad_status = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "track",
            "list",
            "--status",
            "bogus",
        ],
    )
    assert bad_status.exit_code == 2

    # track stats
    stats_res = runner.invoke(
        app,
        ["--plain", "--config-dir", str(cfg_dir), "--state-dir", str(state_dir), "track", "stats"],
    )
    assert stats_res.exit_code == 0, stats_res.output
    _assert_no_ansi(stats_res.output)
    assert "Total Tracked: 2" in stats_res.output
    assert "interviewing: 1" in stats_res.output
    assert "queued: 1" in stats_res.output
    assert "80.0%" in stats_res.output
    assert "8.5/10" in stats_res.output


@pytest.mark.parametrize(
    "argv",
    [
        ["--plain", "dossier", "--help"],
        ["--plain", "tailor", "--help"],
        ["--plain", "review", "--help"],
        ["--plain", "apply", "--help"],
        ["--plain", "track", "--help"],
    ],
)
def test_new_subcommand_help_honors_plain_flag_on_tty(argv: list[str]) -> None:
    app = create_app(CLIServices(), is_tty=True)
    res = runner.invoke(app, argv)
    assert res.exit_code == 0, res.output
    _assert_no_ansi(res.output)


def test_tailor_failure_redacts_critic_api_key_and_base_url_credentials(tmp_path: Path) -> None:
    cfg_dir, state_dir = tmp_path / "cfg", tmp_path / "state"
    critic_key = "sk-critic-super-secret-999"
    critic_user = "criticuser"
    critic_pass = "criticpass42"
    critic_tok = "tok-critic-xyz"
    critic_url = f"https://{critic_user}:{critic_pass}@critic.example.com/v1?api_key={critic_tok}"

    def _boom(_ctx: Any, _opts: Any) -> list[Any]:
        raise RuntimeError(f"Critic call failed with key={critic_key} at {critic_url}")

    app = create_app(
        CLIServices(tailor_handler=_boom),
        env={
            "OPENAI_API_KEY": "sk-main-key",
            "CRITIC_API_KEY": critic_key,
            "CRITIC_BASE_URL": critic_url,
        },
    )
    res = runner.invoke(
        app,
        [
            "--plain",
            "--config-dir",
            str(cfg_dir),
            "--state-dir",
            str(state_dir),
            "tailor",
            "a1b2c3d4e5f60718",
        ],
    )
    assert res.exit_code == 1
    assert "[REDACTED]" in res.output
    for leaked in (critic_key, critic_user, critic_pass, critic_tok):
        assert leaked not in res.output
