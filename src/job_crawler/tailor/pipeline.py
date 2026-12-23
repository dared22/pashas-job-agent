"""End-to-end fact-locked Generator -> Verifier -> Render -> Critic GAN tailoring pipeline."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from job_crawler._common import ensure_utc
from job_crawler.documents.ats_check import check_pdf_ats_parseability, compute_keyword_coverage
from job_crawler.documents.models import ATSParseCheck, KeywordCoverageReport, RenderCVData
from job_crawler.documents.renderer import (
    DocumentRenderError,
    render_cover_letter_pdf,
    render_cv_pdf,
)
from job_crawler.llm.openai_client import LLMError
from job_crawler.models.application import PostingSnapshot
from job_crawler.models.dossier import CandidateDossier
from job_crawler.models.llm import LLMClient
from job_crawler.models.tailor import (
    AdversarialCritique,
    ApplicationPacketResult,
    JobRequirements,
    TailorRoundRecord,
    TailoredCVPlan,
    VerificationReport,
)
from job_crawler.tailor.cover_letter import (
    build_render_cover_letter_data,
    generate_cover_letter,
    humanize_cover_letter,
)
from job_crawler.tailor.critic import critique_application
from job_crawler.tailor.cv_tailor import (
    build_baseline_cv_data,
    build_render_cv_data,
    generate_cv_plan,
    rank_projects_for_job,
)
from job_crawler.tailor.matcher import match_dossier_to_requirements
from job_crawler.tailor.packet import write_application_packet
from job_crawler.tailor.qa_filler import generate_qa_answers
from job_crawler.tailor.requirements import extract_job_requirements
from job_crawler.tailor.verifier import (
    verify_humanizer_fact_preservation,
    verify_tailored_content,
)
from job_crawler.tracker.store import ApplicationStore


class TailorVerificationError(RuntimeError):
    """Raised when no tailoring round passes the deterministic truthfulness/anti-slop verifier."""


@dataclass(frozen=True)
class _RoundCandidate:
    round_record: TailorRoundRecord
    plan: TailoredCVPlan
    cv_pdf_bytes: bytes
    cover_letter_pdf_bytes: bytes


def _expected_cv_sections(cv_data: RenderCVData) -> tuple[str, ...]:
    sections: list[str] = []
    if cv_data.profile_summary.strip():
        sections.append("Profile")
    if cv_data.experiences:
        sections.append("Experience")
    if cv_data.publications:
        sections.append("Publications")
    if cv_data.education:
        sections.append("Education")
    if cv_data.projects:
        sections.append("Projects")
    if any(g.items for g in cv_data.skills):
        sections.append("Skills")
    if cv_data.additional.strip():
        sections.append("Additional")
    return tuple(sections)


def _baseline_cv_text(dossier: CandidateDossier, tmp_dir: Path) -> str:
    baseline_data = build_baseline_cv_data(dossier)
    baseline_pdf = tmp_dir / "baseline_cv.pdf"
    try:
        rendered = render_cv_pdf(
            baseline_data,
            baseline_pdf,
            max_pages=dossier.style.max_pages,
        )
        return rendered.extracted_text
    except DocumentRenderError:
        parts: list[str] = [
            baseline_data.name,
            baseline_data.profile_summary,
            *(b.text for exp in baseline_data.experiences for b in exp.bullets),
            *(b.text for proj in baseline_data.projects for b in proj.bullets),
            *(item for grp in baseline_data.skills for item in grp.items),
            baseline_data.additional,
        ]
        return "\n".join(p for p in parts if p)


def _candidate_rank(record: TailorRoundRecord) -> tuple[bool, bool, bool, float, float, int]:
    error_count = sum(1 for issue in record.verification.issues if issue.severity == "error")
    critic_passed = record.critique is not None and record.critique.verdict == "pass"
    critic_score = record.critique.overall_score if record.critique is not None else -1.0
    return (
        record.verification.passed,
        record.ats_parse.passed,
        critic_passed,
        critic_score,
        record.keyword_coverage.weighted_score,
        -error_count,
    )


def _build_revision_feedback(
    verification: VerificationReport,
    ats_parse: ATSParseCheck,
    keyword_coverage: KeywordCoverageReport,
    critique: AdversarialCritique | None,
) -> tuple[str, str]:
    """Build targeted feedback strings for (cv_feedback, cover_letter_feedback)."""
    cv_lines: list[str] = []
    letter_lines: list[str] = []

    for issue in verification.issues:
        line = f"- [{issue.category}/{issue.severity}] {issue.location}: {issue.detail}"
        if issue.location.startswith("cover_letter"):
            letter_lines.append(line)
        else:
            cv_lines.append(line)

    if not ats_parse.passed:
        for issue_text in ats_parse.issues:
            cv_lines.append(f"- [ats_parse] {issue_text}")

    if keyword_coverage.reframeable_in_dossier:
        missed = ", ".join(keyword_coverage.reframeable_in_dossier)
        cv_lines.append(
            f"- [keyword_coverage] Missed reframeable skills verified in dossier: {missed}. "
            "Surface them naturally in Skills or matched bullets without inventing new facts."
        )

    if critique is not None and critique.verdict != "pass":
        for span in critique.flagged_spans:
            line = (
                f"- [critic/{span.tell_category}] Replace {span.quoted_text!r} -> {span.fix_instruction}"
            )
            if span.document == "cover_letter":
                letter_lines.append(line)
            else:
                cv_lines.append(line)
        if critique.has_unverified_company_claim is True:
            letter_lines.append(
                "- [critic/unverified_company_claim] Remove any company fact or metric not explicitly stated in the posting."
            )
        if critique.sounds_like_ai_slop is True:
            letter_lines.append(
                "- [critic/ai_slop] Strip remaining AI tells (colon aphorisms, staging contrasts, hype phrasing, uniform sentence cadence)."
            )
        if critique.voice_matches_samples is False:
            letter_lines.append(
                "- [critic/voice_mismatch] Rewrite in the calm, plain declarative Nordic engineering voice of <voice_samples>."
            )
        if not critique.flagged_spans and critique.summary:
            cv_lines.append(f"- [critic] {critique.summary}")
            letter_lines.append(f"- [critic] {critique.summary}")

    return "\n".join(cv_lines), "\n".join(letter_lines)


def _render_failure_ats_check(message: str) -> ATSParseCheck:
    return ATSParseCheck(
        passed=False,
        page_count=0,
        found_name=False,
        found_email=False,
        found_sections=(),
        missing_sections=(),
        has_soft_hyphens=False,
        has_replacement_chars=False,
        issues=(message,),
    )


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
    enable_humanizer: bool = True,
    now: datetime | None = None,
) -> ApplicationPacketResult:
    """Run the bounded Generator -> Humanizer -> Verifier -> Typst -> ATS -> Critic GAN loop and write packet."""
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
        raise ValueError("max_rounds must be a positive integer")

    ts = ensure_utc(now)
    date_str = ts.strftime("%d.%m.%Y")

    reqs: JobRequirements = extract_job_requirements(snapshot, llm_client)
    match_report = match_dossier_to_requirements(dossier, reqs)
    fallback_project_ids = tuple(
        rp.project.id for rp in rank_projects_for_job(dossier, reqs, match_report)
    )

    rounds: list[TailorRoundRecord] = []
    best_candidate: _RoundCandidate | None = None
    last_render_error: DocumentRenderError | None = None
    dedicated_critic_failed = False

    cv_feedback = ""
    letter_feedback = ""

    with tempfile.TemporaryDirectory(prefix="tailor_gan_") as tmp_name:
        tmp_dir = Path(tmp_name)

        baseline_text = _baseline_cv_text(dossier, tmp_dir)
        ats_before = compute_keyword_coverage(
            baseline_text,
            must_have=reqs.must_have_skills,
            nice_to_have=reqs.nice_to_have_skills,
            dossier_skills=dossier.all_skills(),
            alias_map=dossier.alias_map(),
        )

        for round_num in range(1, max_rounds + 1):
            plan = generate_cv_plan(
                dossier,
                snapshot,
                reqs,
                match_report,
                llm_client,
                feedback=cv_feedback,
            )
            cv_data = build_render_cv_data(
                dossier,
                plan,
                fallback_project_ids=fallback_project_ids,
            )
            draft_letter = generate_cover_letter(
                dossier,
                snapshot,
                reqs,
                match_report,
                llm_client,
                feedback=letter_feedback,
                current_date=date_str,
            )
            letter = draft_letter
            used_humanizer = False
            draft_check: VerificationReport | None = None
            # Gate Stage 2 humanizer on critic verification so uncritiqued rewrites are
            # never published without an explicit passing critique.
            if enable_humanizer and enable_critic:
                draft_check = verify_tailored_content(
                    dossier,
                    plan,
                    cv_data,
                    draft_letter,
                    snapshot=snapshot,
                )
                draft_cl_issues = tuple(
                    i for i in draft_check.issues if i.location.startswith("cover_letter")
                )
                try:
                    polished = humanize_cover_letter(
                        dossier,
                        snapshot,
                        reqs,
                        draft_letter,
                        llm_client,
                        feedback=letter_feedback,
                        verifier_issues=draft_cl_issues,
                        true_gaps=match_report.true_gaps,
                    )
                except LLMError:
                    polished = None
                if polished is not None:
                    polished_check = verify_tailored_content(
                        dossier,
                        plan,
                        cv_data,
                        polished,
                        snapshot=snapshot,
                    )
                    draft_cl_errors = sum(
                        1
                        for i in draft_check.issues
                        if i.severity == "error" and i.location.startswith("cover_letter")
                    )
                    polished_cl_errors = sum(
                        1
                        for i in polished_check.issues
                        if i.severity == "error" and i.location.startswith("cover_letter")
                    )
                    fact_drift_issues = verify_humanizer_fact_preservation(
                        draft_letter,
                        polished,
                        dossier,
                        match_report,
                        snapshot=snapshot,
                    )
                    if polished_cl_errors <= draft_cl_errors and not fact_drift_issues:
                        letter = polished
                        used_humanizer = True

            letter_data = build_render_cover_letter_data(
                dossier,
                snapshot,
                letter,
                date_str=date_str,
                posting_language=reqs.posting_language,
            )

            verification = verify_tailored_content(
                dossier,
                plan,
                cv_data,
                letter,
                snapshot=snapshot,
            )

            round_cv_pdf = tmp_dir / f"round_{round_num}_cv.pdf"
            round_letter_pdf = tmp_dir / f"round_{round_num}_cover_letter.pdf"

            try:
                cv_render = render_cv_pdf(
                    cv_data,
                    round_cv_pdf,
                    max_pages=dossier.style.max_pages,
                )
                letter_render = render_cover_letter_pdf(
                    letter_data,
                    round_letter_pdf,
                    max_pages=1,
                )
            except DocumentRenderError as exc:
                last_render_error = exc
                ats_parse = _render_failure_ats_check(str(exc))
                empty_coverage = compute_keyword_coverage(
                    "",
                    must_have=reqs.must_have_skills,
                    nice_to_have=reqs.nice_to_have_skills,
                    dossier_skills=dossier.all_skills(),
                    alias_map=dossier.alias_map(),
                )
                round_record = TailorRoundRecord(
                    round_number=round_num,
                    verification=verification,
                    ats_parse=ats_parse,
                    keyword_coverage=empty_coverage,
                    critique=None,
                )
                rounds.append(round_record)
                cv_feedback, letter_feedback = _build_revision_feedback(
                    verification, ats_parse, empty_coverage, None
                )
                letter_feedback = (
                    f"{letter_feedback}\n- [render] Keep cover letter concise so it fits on 1 page."
                    if letter_feedback
                    else "- [render] Keep cover letter concise so it fits on 1 page."
                )
                continue

            ats_parse = check_pdf_ats_parseability(
                round_cv_pdf,
                expected_name=dossier.identity.name,
                expected_email=dossier.identity.email,
                expected_sections=_expected_cv_sections(cv_data),
                max_pages=dossier.style.max_pages,
            )
            keyword_coverage = compute_keyword_coverage(
                cv_render.extracted_text,
                must_have=reqs.must_have_skills,
                nice_to_have=reqs.nice_to_have_skills,
                dossier_skills=dossier.all_skills(),
                alias_map=dossier.alias_map(),
            )

            critique: AdversarialCritique | None = None
            critic_unavailable = False
            if enable_critic and verification.passed and ats_parse.passed:
                if critic_client is not None and not dedicated_critic_failed:
                    try:
                        critique = critique_application(
                            cv_render.extracted_text,
                            letter_render.extracted_text,
                            snapshot,
                            dossier.style.voice_samples,
                            critic_client,
                            reqs=reqs,
                        )
                    except LLMError:
                        dedicated_critic_failed = True
                if critique is None:
                    try:
                        critique = critique_application(
                            cv_render.extracted_text,
                            letter_render.extracted_text,
                            snapshot,
                            dossier.style.voice_samples,
                            llm_client,
                            reqs=reqs,
                        )
                    except LLMError:
                        critic_unavailable = True

            round_record = TailorRoundRecord(
                round_number=round_num,
                verification=verification,
                ats_parse=ats_parse,
                keyword_coverage=keyword_coverage,
                critique=critique,
            )
            rounds.append(round_record)

            if verification.passed:
                publish_letter_bytes: bytes | None = round_letter_pdf.read_bytes()
                publish_record = round_record
                # Never retain an unapproved humanized rewrite as a publishable candidate:
                # if critic did not explicitly pass, fall back to the verified Stage 1 draft PDF.
                if used_humanizer and not (critique is not None and critique.verdict == "pass"):
                    publish_letter_bytes = None
                    if draft_check is not None and draft_check.passed:
                        fallback_letter_data = build_render_cover_letter_data(
                            dossier,
                            snapshot,
                            draft_letter,
                            date_str=date_str,
                            posting_language=reqs.posting_language,
                        )
                        fallback_letter_pdf = tmp_dir / f"round_{round_num}_draft_cover_letter.pdf"
                        try:
                            render_cover_letter_pdf(
                                fallback_letter_data,
                                fallback_letter_pdf,
                                max_pages=1,
                            )
                            publish_letter_bytes = fallback_letter_pdf.read_bytes()
                            publish_record = round_record.model_copy(
                                update={"verification": draft_check}
                            )
                        except DocumentRenderError:
                            publish_letter_bytes = None

                if publish_letter_bytes is not None:
                    candidate = _RoundCandidate(
                        round_record=publish_record,
                        plan=plan,
                        cv_pdf_bytes=round_cv_pdf.read_bytes(),
                        cover_letter_pdf_bytes=publish_letter_bytes,
                    )
                    if best_candidate is None or _candidate_rank(publish_record) > _candidate_rank(best_candidate.round_record):
                        best_candidate = candidate

            if verification.passed and ats_parse.passed:
                if not enable_critic or critic_unavailable:
                    break
                if critique is not None and critique.verdict == "pass":
                    break

            cv_feedback, letter_feedback = _build_revision_feedback(
                verification,
                ats_parse,
                keyword_coverage,
                critique,
            )

    if best_candidate is None:
        if any(not r.verification.passed for r in rounds):
            last_errors = [
                f"{issue.category} ({issue.location}): {issue.detail}"
                for issue in rounds[-1].verification.issues
                if issue.severity == "error"
            ]
            summary = "; ".join(last_errors[:5]) or "deterministic verification failed"
            raise TailorVerificationError(
                f"No tailoring round passed deterministic verification after {max_rounds} round(s): {summary}"
            )
        if last_render_error is not None:
            raise last_render_error
        raise DocumentRenderError("Failed to render any valid CV/Cover Letter PDF across tailoring rounds.")

    qa_answers = generate_qa_answers(dossier, snapshot, reqs, llm_client=llm_client)

    result = write_application_packet(
        output_root=Path(output_root),
        dossier=dossier,
        snapshot=snapshot,
        reqs=reqs,
        match_report=match_report,
        winning_plan=best_candidate.plan,
        cv_pdf_bytes=best_candidate.cv_pdf_bytes,
        cover_letter_pdf_bytes=best_candidate.cover_letter_pdf_bytes,
        qa_answers=qa_answers,
        best_round=best_candidate.round_record.round_number,
        rounds=rounds,
        ats_before=ats_before,
        ats_after=best_candidate.round_record.keyword_coverage,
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


__all__ = ["TailorVerificationError", "tailor_application_packet"]
