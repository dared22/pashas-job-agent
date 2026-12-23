"""Read and write persisted application packet artifacts."""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from job_crawler._common import atomic_write_bytes, atomic_write_text, ensure_utc, fsync_directory
from job_crawler.documents.ats_check import extract_pdf_text
from job_crawler.documents.models import KeywordCoverageReport
from job_crawler.models import (
    ApplicationPacketResult,
    JobRequirements,
    MatchReport,
    PostingSnapshot,
    QAAnswer,
    TailoredCVPlan,
    TailorRoundRecord,
)
from job_crawler.models.dossier import CandidateDossier

_MANIFEST_FILE = "manifest.json"
_ATS_REPORT_FILE = "ats_report.json"
_CRITIC_REPORT_FILE = "critic_report.json"
_CV_DIFF_FILE = "cv_diff.txt"
_QA_ANSWERS_FILE = "qa_answers.json"
_COVER_LETTER_TEXT_FILE = "cover_letter.txt"

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9]+")
_NORDIC_TRANSLIT = str.maketrans(
    {
        "ø": "o",
        "Ø": "O",
        "æ": "ae",
        "Æ": "Ae",
        "å": "a",
        "Å": "A",
        "ß": "ss",
        "ð": "d",
        "Ð": "D",
        "þ": "th",
        "Þ": "Th",
    }
)


def safe_filename_segment(value: str, *, fallback: str = "Unknown", max_len: int = 40) -> str:
    """Convert an arbitrary name/company string into a clean filesystem-safe ASCII filename segment."""
    ascii_text = (
        unicodedata.normalize("NFKD", value.strip().translate(_NORDIC_TRANSLIT))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    cleaned = _SAFE_SEGMENT_RE.sub("_", ascii_text).strip("_")
    return (cleaned[:max_len].rstrip("_") or fallback) if cleaned else fallback


def build_cv_diff(dossier: CandidateDossier, plan: TailoredCVPlan) -> str:
    """Build a unified diff of tailored profile summary and bullet edits vs the master dossier."""
    before, after = [], []
    if dossier.profile_summary or plan.profile_summary:
        before.append(f"[profile_summary] {dossier.profile_summary}")
        after.append(f"[profile_summary] {plan.profile_summary or dossier.profile_summary}")
    edit_map = {e.bullet_id: e.text for e in plan.bullet_edits}
    for entry in (*dossier.experiences, *dossier.projects):
        for b in entry.bullets:
            before.append(f"[{b.id}] {b.text}")
            after.append(f"[{b.id}] {edit_map.get(b.id, b.text)}")
    diff = list(
        difflib.unified_diff(
            before, after, fromfile="master_dossier", tofile="tailored_cv", lineterm=""
        )
    )
    return (
        ("\n".join(diff) + "\n")
        if diff
        else "# No profile summary or bullet edits (verbatim master dossier).\n"
    )


def _write_json(path: Path, payload: object) -> Path:
    return atomic_write_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        on_replaced=fsync_directory,
    )


def write_application_packet(
    *,
    output_root: Path,
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    reqs: JobRequirements,
    match_report: MatchReport,
    winning_plan: TailoredCVPlan,
    cv_pdf_bytes: bytes,
    cover_letter_pdf_bytes: bytes,
    qa_answers: Sequence[QAAnswer],
    best_round: int,
    rounds: Sequence[TailorRoundRecord],
    writers: dict[str, str] | None = None,
    ats_before: KeywordCoverageReport,
    ats_after: KeywordCoverageReport,
    now: datetime | None = None,
) -> ApplicationPacketResult:
    """Write each packet artifact atomically under ``output_root / job_id``."""
    packet_dir = Path(output_root) / snapshot.job_id
    packet_dir.mkdir(parents=True, exist_ok=True)
    candidate_name = safe_filename_segment(dossier.identity.name, fallback="Candidate")
    company_name = safe_filename_segment(snapshot.company, fallback="Company")
    cv_path = packet_dir / f"{candidate_name}_{company_name}_CV.pdf"
    cover_letter_path = packet_dir / f"{candidate_name}_{company_name}_CoverLetter.pdf"
    qa_path = packet_dir / _QA_ANSWERS_FILE
    ats_report_path = packet_dir / _ATS_REPORT_FILE
    critic_report_path = packet_dir / _CRITIC_REPORT_FILE
    cv_diff_path = packet_dir / _CV_DIFF_FILE
    manifest_path = packet_dir / _MANIFEST_FILE

    atomic_write_bytes(cv_path, cv_pdf_bytes)
    atomic_write_bytes(cover_letter_path, cover_letter_pdf_bytes)
    _write_json(
        qa_path,
        {"job_id": snapshot.job_id, "answers": [a.model_dump(mode="json") for a in qa_answers]},
    )
    winning_round = next((r for r in rounds if r.round_number == best_round), rounds[-1])
    critique = winning_round.critique
    _write_json(
        ats_report_path,
        {
            "job_id": snapshot.job_id,
            "best_round": best_round,
            "requirements": reqs.model_dump(mode="json"),
            "match_report": match_report.model_dump(mode="json"),
            "ats_before": ats_before.model_dump(mode="json"),
            "ats_after": ats_after.model_dump(mode="json"),
            "ats_parse": winning_round.ats_parse.model_dump(mode="json"),
            "verification": winning_round.verification.model_dump(mode="json"),
        },
    )
    _write_json(
        critic_report_path,
        {
            "job_id": snapshot.job_id,
            "best_round": best_round,
            "critique": critique.model_dump(mode="json") if critique is not None else None,
            "reviews": {m: rev.model_dump(mode="json") for m, rev in winning_round.reviews.items()},
            "rounds": [
                {
                    "round_number": r.round_number,
                    "reviews": {m: rev.model_dump(mode="json") for m, rev in r.reviews.items()},
                    "verification_passed": r.verification.passed,
                    "verification_issues": [
                        i.model_dump(mode="json") for i in r.verification.issues
                    ],
                    "ats_parse_passed": r.ats_parse.passed,
                    "ats_parse_issues": list(r.ats_parse.issues),
                    "keyword_weighted_score": r.keyword_coverage.weighted_score,
                    "critique": r.critique.model_dump(mode="json")
                    if r.critique is not None
                    else None,
                }
                for r in rounds
            ],
        },
    )
    atomic_write_text(
        cv_diff_path, build_cv_diff(dossier, winning_plan), on_replaced=fsync_directory
    )
    _write_json(
        manifest_path,
        {
            "job_id": snapshot.job_id,
            "url": snapshot.url,
            "title": snapshot.title,
            "company": snapshot.company,
            "generated_at": ensure_utc(now).isoformat(),
            "best_round": best_round,
            "total_rounds": len(rounds),
            "writers": writers or {},
            "files": {
                "cv_pdf": cv_path.name,
                "cover_letter_pdf": cover_letter_path.name,
                "qa_answers": qa_path.name,
                "ats_report": ats_report_path.name,
                "critic_report": critic_report_path.name,
                "cv_diff": cv_diff_path.name,
            },
            "scores": {
                "ats_before": ats_before.weighted_score,
                "ats_after": ats_after.weighted_score,
                "must_have_coverage_before": ats_before.must_have_coverage,
                "must_have_coverage_after": ats_after.must_have_coverage,
                "critic_overall": critique.overall_score if critique is not None else None,
                "critic_verdict": critique.verdict if critique is not None else None,
            },
            "verification_passed": winning_round.verification.passed,
            "ats_parse_passed": winning_round.ats_parse.passed,
        },
    )
    return ApplicationPacketResult(
        job_id=snapshot.job_id,
        packet_dir=packet_dir,
        cv_pdf_path=cv_path,
        cover_letter_pdf_path=cover_letter_path,
        qa_answers_path=qa_path,
        ats_report_path=ats_report_path,
        critic_report_path=critic_report_path,
        cv_diff_path=cv_diff_path,
        manifest_path=manifest_path,
        best_round=best_round,
        rounds=tuple(rounds),
        ats_before=ats_before,
        ats_after=ats_after,
        critique=critique,
    )


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8") if path.is_file() else ""
    except (OSError, UnicodeDecodeError):
        return ""


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(_read_text(path))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _manifest_file(packet_dir: Path, relative_path: object) -> Path | None:
    if not isinstance(relative_path, str) or not relative_path:
        return None
    candidate = (packet_dir / relative_path).resolve()
    if candidate.is_relative_to(packet_dir) and candidate.is_file():
        return candidate
    return None


def read_packet_files(
    packet_dir: Path, *, cover_letter_override: Path | None = None
) -> dict[str, Any]:
    """Read the artifacts used by packet review, including pre-manifest PDFs."""
    resolved_dir = packet_dir.resolve()
    manifest = _read_json_object(packet_dir / _MANIFEST_FILE)
    ats_report = _read_json_object(packet_dir / _ATS_REPORT_FILE)
    critic_report = _read_json_object(packet_dir / _CRITIC_REPORT_FILE)
    cv_diff = _read_text(packet_dir / _CV_DIFF_FILE)
    qa_report = _read_json_object(packet_dir / _QA_ANSWERS_FILE) or {}
    answers = qa_report.get("answers")
    qa_answers = (
        tuple(answer for answer in answers if isinstance(answer, dict))
        if isinstance(answers, list)
        else ()
    )

    files = manifest.get("files") if manifest is not None else None
    if not isinstance(files, dict):
        files = {}
    cv_pdf = _manifest_file(resolved_dir, files.get("cv_pdf")) or min(
        packet_dir.glob("*_CV.pdf"), default=None
    )

    if cover_letter_override is not None and cover_letter_override.is_file():
        cover_letter_pdf = cover_letter_override
    else:
        cover_letter_pdf = _manifest_file(resolved_dir, files.get("cover_letter_pdf")) or min(
            packet_dir.glob("*_CoverLetter.pdf"), default=None
        )

    cover_letter_text = _read_text(packet_dir / _COVER_LETTER_TEXT_FILE).strip()
    if not cover_letter_text and cover_letter_pdf is not None:
        try:
            cover_letter_text = extract_pdf_text(cover_letter_pdf)[0].strip()
        except Exception:
            pass

    return {
        "manifest": manifest,
        "ats_report": ats_report,
        "critic_report": critic_report,
        "cv_diff": cv_diff,
        "qa_answers": qa_answers,
        "cover_letter_text": cover_letter_text,
        "cv_pdf_path": cv_pdf,
        "cover_letter_pdf_path": cover_letter_pdf,
    }
