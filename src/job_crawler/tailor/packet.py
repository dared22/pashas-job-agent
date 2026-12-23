"""Atomic application packet writer and unified CV diff builder."""

from __future__ import annotations

import difflib
import json
import os
import re
import tempfile
import unicodedata
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from job_crawler._common import atomic_write_text, ensure_utc, fsync_directory
from job_crawler.documents.models import KeywordCoverageReport
from job_crawler.models.application import PostingSnapshot
from job_crawler.models.dossier import CandidateDossier
from job_crawler.models.tailor import (
    ApplicationPacketResult,
    JobRequirements,
    MatchReport,
    QAAnswer,
    TailorRoundRecord,
    TailoredCVPlan,
)

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9]+")
_NORDIC_TRANSLIT = str.maketrans(
    {
        "ø": "o", "Ø": "O",
        "æ": "ae", "Æ": "Ae",
        "å": "a", "Å": "A",
        "ß": "ss", "ð": "d", "Ð": "D", "þ": "th", "Þ": "Th",
    }
)


def safe_filename_segment(value: str, *, fallback: str = "Unknown", max_len: int = 40) -> str:
    """Convert an arbitrary name/company string into a clean filesystem-safe ASCII filename segment."""
    translit = value.strip().translate(_NORDIC_TRANSLIT)
    ascii_text = unicodedata.normalize("NFKD", translit).encode("ascii", "ignore").decode("ascii")
    cleaned = _SAFE_SEGMENT_RE.sub("_", ascii_text).strip("_")
    if not cleaned:
        return fallback
    return cleaned[:max_len].rstrip("_") or fallback


def _atomic_write_bytes(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved_parent = path.parent.resolve()
    target = resolved_parent / path.name
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=resolved_parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        fsync_directory(resolved_parent)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _write_json(path: Path, payload: object) -> Path:
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    return atomic_write_text(path, serialized, on_replaced=fsync_directory)


def build_cv_diff(dossier: CandidateDossier, plan: TailoredCVPlan) -> str:
    """Build a unified diff of tailored profile summary and bullet edits vs the master dossier."""
    before_lines: list[str] = []
    after_lines: list[str] = []

    if dossier.profile_summary or plan.profile_summary:
        before_lines.append(f"[profile_summary] {dossier.profile_summary}")
        after_lines.append(f"[profile_summary] {plan.profile_summary or dossier.profile_summary}")

    edit_map = {edit.bullet_id: edit.text for edit in plan.bullet_edits}
    for entry in (*dossier.experiences, *dossier.projects):
        for bullet in entry.bullets:
            before_lines.append(f"[{bullet.id}] {bullet.text}")
            after_lines.append(f"[{bullet.id}] {edit_map.get(bullet.id, bullet.text)}")

    diff_lines = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile="master_dossier",
            tofile="tailored_cv",
            lineterm="",
        )
    )
    if not diff_lines:
        return "# No profile summary or bullet edits (verbatim master dossier).\n"
    return "\n".join(diff_lines) + "\n"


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
    """Atomically write all packet PDFs, reports, diffs, and manifest under ``output_root / job_id``."""
    packet_dir = Path(output_root) / snapshot.job_id
    packet_dir.mkdir(parents=True, exist_ok=True)

    safe_name = safe_filename_segment(dossier.identity.name, fallback="Candidate")
    safe_company = safe_filename_segment(snapshot.company, fallback="Company")

    cv_pdf_path = packet_dir / f"{safe_name}_{safe_company}_CV.pdf"
    cover_letter_pdf_path = packet_dir / f"{safe_name}_{safe_company}_CoverLetter.pdf"
    qa_answers_path = packet_dir / "qa_answers.json"
    ats_report_path = packet_dir / "ats_report.json"
    critic_report_path = packet_dir / "critic_report.json"
    cv_diff_path = packet_dir / "cv_diff.txt"
    manifest_path = packet_dir / "manifest.json"

    _atomic_write_bytes(cv_pdf_path, cv_pdf_bytes)
    _atomic_write_bytes(cover_letter_pdf_path, cover_letter_pdf_bytes)

    _write_json(
        qa_answers_path,
        {
            "job_id": snapshot.job_id,
            "answers": [a.model_dump(mode="json") for a in qa_answers],
        },
    )

    winning_record = next((r for r in rounds if r.round_number == best_round), rounds[-1])
    winning_critique = winning_record.critique

    _write_json(
        ats_report_path,
        {
            "job_id": snapshot.job_id,
            "best_round": best_round,
            "requirements": reqs.model_dump(mode="json"),
            "match_report": match_report.model_dump(mode="json"),
            "ats_before": ats_before.model_dump(mode="json"),
            "ats_after": ats_after.model_dump(mode="json"),
            "ats_parse": winning_record.ats_parse.model_dump(mode="json"),
            "verification": winning_record.verification.model_dump(mode="json"),
        },
    )

    _write_json(
        critic_report_path,
        {
            "job_id": snapshot.job_id,
            "best_round": best_round,
            "critique": winning_critique.model_dump(mode="json") if winning_critique is not None else None,
            "reviews": {model: review.model_dump(mode="json") for model, review in winning_record.reviews.items()},
            "rounds": [
                {
                    "round_number": r.round_number,
                    "reviews": {model: review.model_dump(mode="json") for model, review in r.reviews.items()},
                    "verification_passed": r.verification.passed,
                    "verification_issues": [issue.model_dump(mode="json") for issue in r.verification.issues],
                    "ats_parse_passed": r.ats_parse.passed,
                    "ats_parse_issues": list(r.ats_parse.issues),
                    "keyword_weighted_score": r.keyword_coverage.weighted_score,
                    "critique": r.critique.model_dump(mode="json") if r.critique is not None else None,
                }
                for r in rounds
            ],
        },
    )

    atomic_write_text(
        cv_diff_path,
        build_cv_diff(dossier, winning_plan),
        on_replaced=fsync_directory,
    )

    ts = ensure_utc(now).isoformat()
    _write_json(
        manifest_path,
        {
            "job_id": snapshot.job_id,
            "url": snapshot.url,
            "title": snapshot.title,
            "company": snapshot.company,
            "generated_at": ts,
            "best_round": best_round,
            "total_rounds": len(rounds),
            "writers": writers or {},
            "files": {
                "cv_pdf": cv_pdf_path.name,
                "cover_letter_pdf": cover_letter_pdf_path.name,
                "qa_answers": qa_answers_path.name,
                "ats_report": ats_report_path.name,
                "critic_report": critic_report_path.name,
                "cv_diff": cv_diff_path.name,
            },
            "scores": {
                "ats_before": ats_before.weighted_score,
                "ats_after": ats_after.weighted_score,
                "must_have_coverage_before": ats_before.must_have_coverage,
                "must_have_coverage_after": ats_after.must_have_coverage,
                "critic_overall": winning_critique.overall_score if winning_critique is not None else None,
                "critic_verdict": winning_critique.verdict if winning_critique is not None else None,
            },
            "verification_passed": winning_record.verification.passed,
            "ats_parse_passed": winning_record.ats_parse.passed,
        },
    )

    return ApplicationPacketResult(
        job_id=snapshot.job_id,
        packet_dir=packet_dir,
        cv_pdf_path=cv_pdf_path,
        cover_letter_pdf_path=cover_letter_pdf_path,
        qa_answers_path=qa_answers_path,
        ats_report_path=ats_report_path,
        critic_report_path=critic_report_path,
        cv_diff_path=cv_diff_path,
        manifest_path=manifest_path,
        best_round=best_round,
        rounds=tuple(rounds),
        ats_before=ats_before,
        ats_after=ats_after,
        critique=winning_critique,
    )


__all__ = [
    "build_cv_diff",
    "safe_filename_segment",
    "write_application_packet",
]
