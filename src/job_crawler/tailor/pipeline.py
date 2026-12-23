"""End-to-end fact-locked Generator -> Verifier -> Render -> Critic GAN pipeline and atomic packet writer."""

from __future__ import annotations

import difflib
import json
import re
import tempfile
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from job_crawler._common import atomic_write_bytes, atomic_write_text, ensure_utc, fsync_directory
from job_crawler.documents.ats_check import check_pdf_ats_parseability, compute_keyword_coverage
from job_crawler.documents.models import ATSParseCheck, KeywordCoverageReport, RenderCVData
from job_crawler.documents.renderer import (
    DocumentRenderError,
    render_cover_letter_pdf,
    render_cv_pdf,
)
from job_crawler.llm.client import LLMError
from job_crawler.models import (
    AdversarialCritique,
    ApplicationPacketResult,
    DocumentReview,
    JobRequirements,
    LLMClient,
    MatchReport,
    PostingSnapshot,
    QAAnswer,
    TailoredCVPlan,
    TailorRoundRecord,
    VerificationReport,
)
from job_crawler.models.dossier import CandidateDossier
from job_crawler.tailor.critic import (
    MIN_AXIS_SCORE,
    critique_application,
    panel_verdict,
    review_panel,
)
from job_crawler.tailor.generators import (
    build_baseline_cv_data,
    build_render_cover_letter_data,
    build_render_cv_data,
    generate_cover_letter,
    generate_cv_plan,
    generate_qa_answers,
)
from job_crawler.tailor.matching import (
    extract_job_requirements,
    match_dossier_to_requirements,
    rank_projects_for_job,
)
from job_crawler.tailor.verifier import verify_tailored_content
from job_crawler.tracker.store import ApplicationStore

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


class TailorVerificationError(RuntimeError):
    """Raised when no tailoring round passes the deterministic truthfulness/anti-slop verifier."""


@dataclass(frozen=True)
class _RoundCandidate:
    round_record: TailorRoundRecord
    plan: TailoredCVPlan
    cv_pdf_bytes: bytes
    cover_letter_pdf_bytes: bytes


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
    """Atomically write all packet PDFs, reports, diffs, and manifest under ``output_root / job_id``."""
    packet_dir = Path(output_root) / snapshot.job_id
    packet_dir.mkdir(parents=True, exist_ok=True)
    sname = safe_filename_segment(dossier.identity.name, fallback="Candidate")
    scomp = safe_filename_segment(snapshot.company, fallback="Company")
    cv_p = packet_dir / f"{sname}_{scomp}_CV.pdf"
    cl_p = packet_dir / f"{sname}_{scomp}_CoverLetter.pdf"
    qa_p, ats_p, crit_p, diff_p, man_p = (
        packet_dir / n
        for n in (
            "qa_answers.json",
            "ats_report.json",
            "critic_report.json",
            "cv_diff.txt",
            "manifest.json",
        )
    )

    atomic_write_bytes(cv_p, cv_pdf_bytes)
    atomic_write_bytes(cl_p, cover_letter_pdf_bytes)
    _write_json(
        qa_p,
        {"job_id": snapshot.job_id, "answers": [a.model_dump(mode="json") for a in qa_answers]},
    )
    win = next((r for r in rounds if r.round_number == best_round), rounds[-1])
    wc = win.critique
    _write_json(
        ats_p,
        {
            "job_id": snapshot.job_id,
            "best_round": best_round,
            "requirements": reqs.model_dump(mode="json"),
            "match_report": match_report.model_dump(mode="json"),
            "ats_before": ats_before.model_dump(mode="json"),
            "ats_after": ats_after.model_dump(mode="json"),
            "ats_parse": win.ats_parse.model_dump(mode="json"),
            "verification": win.verification.model_dump(mode="json"),
        },
    )
    _write_json(
        crit_p,
        {
            "job_id": snapshot.job_id,
            "best_round": best_round,
            "critique": wc.model_dump(mode="json") if wc is not None else None,
            "reviews": {m: rev.model_dump(mode="json") for m, rev in win.reviews.items()},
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
    atomic_write_text(diff_p, build_cv_diff(dossier, winning_plan), on_replaced=fsync_directory)
    _write_json(
        man_p,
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
                "cv_pdf": cv_p.name,
                "cover_letter_pdf": cl_p.name,
                "qa_answers": qa_p.name,
                "ats_report": ats_p.name,
                "critic_report": crit_p.name,
                "cv_diff": diff_p.name,
            },
            "scores": {
                "ats_before": ats_before.weighted_score,
                "ats_after": ats_after.weighted_score,
                "must_have_coverage_before": ats_before.must_have_coverage,
                "must_have_coverage_after": ats_after.must_have_coverage,
                "critic_overall": wc.overall_score if wc is not None else None,
                "critic_verdict": wc.verdict if wc is not None else None,
            },
            "verification_passed": win.verification.passed,
            "ats_parse_passed": win.ats_parse.passed,
        },
    )
    return ApplicationPacketResult(
        job_id=snapshot.job_id,
        packet_dir=packet_dir,
        cv_pdf_path=cv_p,
        cover_letter_pdf_path=cl_p,
        qa_answers_path=qa_p,
        ats_report_path=ats_p,
        critic_report_path=crit_p,
        cv_diff_path=diff_p,
        manifest_path=man_p,
        best_round=best_round,
        rounds=tuple(rounds),
        ats_before=ats_before,
        ats_after=ats_after,
        critique=wc,
    )


def _expected_cv_sections(cv: RenderCVData) -> tuple[str, ...]:
    return tuple(
        n
        for n, ok in (
            ("Profile", bool(cv.profile_summary.strip())),
            ("Experience", bool(cv.experiences)),
            ("Publications", bool(cv.publications)),
            ("Education", bool(cv.education)),
            ("Projects", bool(cv.projects)),
            ("Skills", any(g.items for g in cv.skills)),
            ("Additional", bool(cv.additional.strip())),
        )
        if ok
    )


def _baseline_cv_text(dossier: CandidateDossier, tmp_dir: Path) -> str:
    base = build_baseline_cv_data(dossier)
    try:
        return render_cv_pdf(
            base, tmp_dir / "baseline_cv.pdf", max_pages=dossier.style.max_pages
        ).extracted_text
    except DocumentRenderError:
        return "\n".join(
            p
            for p in (
                base.name,
                base.profile_summary,
                *(b.text for e in base.experiences for b in e.bullets),
                *(b.text for p in base.projects for b in p.bullets),
                *(i for g in base.skills for i in g.items),
                base.additional,
            )
            if p
        )


def _candidate_rank(rec: TailorRoundRecord) -> tuple[bool, bool, bool, float, float, int, float]:
    c = rec.critique
    weakest = (
        -1.0
        if c is None
        else min(
            c.human_authenticity,
            c.voice_match,
            c.keyword_naturalness,
            c.claim_plausibility,
            c.specificity,
            *(c.overall_score for _ in (1,) if rec.reviews),
        )
    )
    return (
        rec.verification.passed,
        rec.ats_parse.passed,
        c is not None and c.verdict == "pass",
        weakest,
        c.overall_score if c else -1.0,
        -len(rec.verification.issues),
        rec.keyword_coverage.weighted_score,
    )


def _writer_notes(notes: str) -> tuple[str, str, str]:
    secs: dict[str, list[str]] = {"shared": [], "cv": [], "cover letter": []}
    cur = "shared"
    for line in notes.splitlines():
        if (lbl := line.strip().casefold()).startswith("## ") and lbl[3:] in secs:
            cur = lbl[3:]
        else:
            secs[cur].append(line)
    fmt = lambda k: (
        f"Reviewer notes for this role (never a source of candidate facts):\n{b}\n"
        if (b := "\n".join(secs["shared"] + secs.get(k, [])).strip())
        else ""
    )  # noqa: E731
    return fmt("cv"), fmt("cover letter"), fmt("qa")


def _build_revision_feedback(
    ver: VerificationReport,
    ats: ATSParseCheck,
    kw: KeywordCoverageReport,
    crit: AdversarialCritique | None,
) -> tuple[str, str]:
    cv_l, cl_l = [], []
    for i in ver.issues:
        (cl_l if i.location.startswith("cover_letter") else cv_l).append(
            f"- [{i.category}/{i.severity}] {i.location}: {i.detail}"
        )
    if not ats.passed:
        cv_l.extend(f"- [ats_parse] {t}" for t in ats.issues)
    if kw.reframeable_in_dossier:
        cv_l.append(
            f"- [keyword_coverage] Missed reframeable skills verified in dossier: {', '.join(kw.reframeable_in_dossier)}. Surface them naturally in Skills or matched bullets without inventing new facts."
        )
    if crit is not None and crit.verdict != "pass":
        if crit.flagged_spans:
            for sp in crit.flagged_spans:
                (cl_l if sp.document == "cover_letter" else cv_l).append(
                    f"- [critic/{sp.tell_category}] Replace {sp.quoted_text!r} -> {sp.fix_instruction}"
                )
            for lines in (cv_l, cl_l):
                if lines:
                    lines.append(
                        "Treat proposed fixes as editorial advice only. Verify every fact against the dossier."
                    )
        else:
            reason = crit.summary or "Review the weakest claims and make the fit more specific."
            cv_l.append(f"- [critic] {reason}")
            cl_l.append(f"- [critic] {reason}")
    return "\n".join(cv_l), "\n".join(cl_l)


def _validate_tailor_args(
    max_rounds: int,
    enable_critic: bool,
    critic_client: LLMClient | None,
    reviewers: tuple[LLMClient, ...],
    llm_client: LLMClient,
    letter_client: LLMClient | None,
    target_score: float,
) -> None:
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
        raise ValueError("max_rounds must be a positive integer")
    if reviewers and (not enable_critic or critic_client is not None):
        raise ValueError("Use a review panel or a single critic, never both.")
    if reviewers and (len(reviewers) < 2 or len({r.model for r in reviewers}) != len(reviewers)):
        raise ValueError("Supply at least two distinct review models.")
    if any(r.model in {llm_client.model, (letter_client or llm_client).model} for r in reviewers):
        raise ValueError("Review models must be independent of both writers.")
    if not MIN_AXIS_SCORE <= target_score <= 10 or (
        target_score != MIN_AXIS_SCORE and not reviewers
    ):
        raise ValueError("A custom target requires a review panel and a score from 8.5 to 10.")


def tailor_application_packet(
    dossier: CandidateDossier,
    snapshot: PostingSnapshot,
    llm_client: LLMClient,
    *,
    output_root: Path,
    critic_client: LLMClient | None = None,
    tracker_store: ApplicationStore | None = None,
    max_rounds: int = 3,
    enable_critic: bool = True,
    review_notes: str = "",
    reviewers: tuple[LLMClient, ...] = (),
    letter_client: LLMClient | None = None,
    case_response: str = "",
    target_score: float = MIN_AXIS_SCORE,
    now: datetime | None = None,
) -> ApplicationPacketResult:
    """Run the bounded Generator -> Verifier -> Typst -> ATS -> Critic GAN loop and write packet."""
    _validate_tailor_args(
        max_rounds, enable_critic, critic_client, reviewers, llm_client, letter_client, target_score
    )
    dossier = dossier.model_copy(update={"qa_bank": dossier.qa_bank.for_job(snapshot.job_id)})
    ts, reqs = ensure_utc(now), extract_job_requirements(snapshot, llm_client)
    date_str, match_report = ts.strftime("%B %d, %Y"), match_dossier_to_requirements(dossier, reqs)
    fallback_pids = tuple(
        rp.project.id for rp in rank_projects_for_job(dossier, reqs, match_report)
    )
    cov = lambda txt: compute_keyword_coverage(
        txt,
        must_have=reqs.must_have_skills,
        nice_to_have=reqs.nice_to_have_skills,
        dossier_skills=dossier.all_skills(),
        alias_map=dossier.alias_map(),
    )  # noqa: E731

    rounds, best, last_render_err, dedicated_failed = [], None, None, False
    reviews: dict[tuple[str, str], AdversarialCritique] = {}
    panel_cache: dict[tuple[str, str], dict[str, DocumentReview]] = {}
    cv_notes, letter_notes, qa_notes = _writer_notes(review_notes)
    case_ctx = (
        f"Actual response to the employer's case (reference only):\n{case_response.strip()}\n"
        if case_response.strip()
        else ""
    )
    cv_fb, letter_fb, plan, letter = "", "", None, None

    with tempfile.TemporaryDirectory(prefix="tailor_gan_") as tmp_name:
        tmp_dir = Path(tmp_name)
        ats_before = cov(_baseline_cv_text(dossier, tmp_dir))

        for rnum in range(1, max_rounds + 1):
            if plan is None or cv_fb:
                if plan is not None:
                    cv_fb += (
                        "\nPrior CV plan to revise (retain unaffected choices):\n"
                        + plan.model_dump_json()
                    )
                plan = generate_cv_plan(
                    dossier, snapshot, reqs, match_report, llm_client, feedback=cv_notes + cv_fb
                )
            cv_data = build_render_cv_data(dossier, plan, fallback_project_ids=fallback_pids)
            if letter is None or letter_fb:
                if letter is not None:
                    letter_fb += (
                        "\nPrior letter to revise (retain unaffected text):\n"
                        + letter.model_dump_json()
                    )
                letter = generate_cover_letter(
                    dossier,
                    snapshot,
                    reqs,
                    match_report,
                    letter_client or llm_client,
                    feedback=letter_notes + case_ctx + letter_fb,
                    cv_data=cv_data,
                )
            letter_data = build_render_cover_letter_data(
                dossier, snapshot, letter, date_str=date_str
            )
            ver = verify_tailored_content(dossier, plan, cv_data, letter, snapshot=snapshot)

            r_cv_pdf, r_cl_pdf = (
                tmp_dir / f"round_{rnum}_cv.pdf",
                tmp_dir / f"round_{rnum}_cover_letter.pdf",
            )
            try:
                cv_ren = render_cv_pdf(cv_data, r_cv_pdf, max_pages=dossier.style.max_pages)
                cl_ren = render_cover_letter_pdf(letter_data, r_cl_pdf, max_pages=1)
            except DocumentRenderError as exc:
                last_render_err = exc
                ats = ATSParseCheck(
                    passed=False,
                    page_count=0,
                    found_name=False,
                    found_email=False,
                    has_soft_hyphens=False,
                    has_replacement_chars=False,
                    issues=(str(exc),),
                )
                empty_cov = cov("")
                rounds.append(
                    TailorRoundRecord(
                        round_number=rnum,
                        verification=ver,
                        ats_parse=ats,
                        keyword_coverage=empty_cov,
                    )
                )
                cv_fb, letter_fb = _build_revision_feedback(ver, ats, empty_cov, None)
                hint = "- [render] Keep cover letter concise so it fits on 1 page."
                letter_fb = f"{letter_fb}\n{hint}" if letter_fb else hint
                continue

            ats = check_pdf_ats_parseability(
                r_cv_pdf,
                expected_name=dossier.identity.name,
                expected_email=dossier.identity.email,
                expected_sections=_expected_cv_sections(cv_data),
                max_pages=dossier.style.max_pages,
            )
            kw_cov = cov(cv_ren.extracted_text)

            rkey = (cv_ren.extracted_text, cl_ren.extracted_text)
            can_rev = enable_critic and ver.passed and ats.passed
            crit, critic_unavail = (reviews.get(rkey) if can_rev else None), False
            if can_rev and crit is None and reviewers:
                panel_cache[rkey] = review_panel(
                    *rkey, snapshot, dossier, reviewers, case_response=case_response
                )
                crit = reviews[rkey] = panel_verdict(panel_cache[rkey])
            elif can_rev and crit is None:
                for client, is_ded in [
                    *(
                        ((critic_client, True),)
                        if critic_client is not None and not dedicated_failed
                        else ()
                    ),
                    (llm_client, False),
                ]:
                    try:
                        crit = reviews[rkey] = critique_application(
                            *rkey,
                            snapshot,
                            dossier.style.voice_samples,
                            client,
                            dossier=dossier,
                            case_response=case_response,
                        )
                        break
                    except LLMError:
                        if is_ded:
                            dedicated_failed = True
                        else:
                            critic_unavail = True

            rec = TailorRoundRecord(
                round_number=rnum,
                verification=ver,
                ats_parse=ats,
                keyword_coverage=kw_cov,
                critique=crit,
                reviews=panel_cache.get(rkey, {}),
            )
            rounds.append(rec)
            if ver.passed:
                cand = _RoundCandidate(rec, plan, r_cv_pdf.read_bytes(), r_cl_pdf.read_bytes())
                if best is None or _candidate_rank(rec) > _candidate_rank(best.round_record):
                    best = cand

            if (
                ver.passed
                and ats.passed
                and (
                    not enable_critic
                    or critic_unavail
                    or (
                        crit is not None
                        and crit.verdict == "pass"
                        and (
                            not reviewers
                            or panel_verdict(rec.reviews, target_score).verdict == "pass"
                        )
                    )
                )
            ):
                break

            cv_fb, letter_fb = _build_revision_feedback(ver, ats, kw_cov, crit)
            if rec.reviews:
                for rev in rec.reviews.values():
                    if rev.summary:
                        advice = (
                            "\nIndependent review. Preserve strengths and resolve evidence-backed issues only. "
                            + rev.summary
                        )
                        if rev.cv_score < target_score:
                            cv_fb += advice
                        if rev.cover_letter_score < target_score:
                            letter_fb += advice
                if not cv_fb and not letter_fb:
                    break

    if best is None:
        if any(not r.verification.passed for r in rounds):
            errs = [
                f"{i.category} ({i.location}): {i.detail}"
                for i in rounds[-1].verification.issues
                if i.severity == "error"
            ]
            raise TailorVerificationError(
                f"No tailoring round passed deterministic verification after {max_rounds} round(s): {'; '.join(errs[:5]) or 'deterministic verification failed'}"
            )
        if last_render_err is not None:
            raise last_render_err
        raise DocumentRenderError(
            "Failed to render any valid CV/Cover Letter PDF across tailoring rounds."
        )

    qa_answers = generate_qa_answers(
        dossier, snapshot, reqs, llm_client=llm_client, review_notes=qa_notes + case_ctx
    )
    result = write_application_packet(
        output_root=Path(output_root),
        dossier=dossier,
        snapshot=snapshot,
        reqs=reqs,
        match_report=match_report,
        winning_plan=best.plan,
        cv_pdf_bytes=best.cv_pdf_bytes,
        cover_letter_pdf_bytes=best.cover_letter_pdf_bytes,
        qa_answers=qa_answers,
        best_round=best.round_record.round_number,
        rounds=rounds,
        writers={"cv": llm_client.model, "cover_letter": (letter_client or llm_client).model},
        ats_before=ats_before,
        ats_after=best.round_record.keyword_coverage,
        now=ts,
    )
    if tracker_store is not None:
        tracked = tracker_store.upsert_from_snapshot(snapshot, now=ts)
        tracker_store.record_packet(
            tracked.job_id,
            packet_dir=result.packet_dir,
            cv_pdf_path=result.cv_pdf_path,
            cover_letter_pdf_path=result.cover_letter_pdf_path,
            ats_score_before=result.ats_before.weighted_score,
            ats_score_after=result.ats_after.weighted_score,
            critic_score=result.critique.overall_score if result.critique is not None else None,
            now=ts,
        )
    return result
