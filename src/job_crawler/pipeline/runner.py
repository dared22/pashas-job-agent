"""Version-2 job ledger, plain-Unicode digest rendering, and deterministic pipeline runner."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from job_crawler._common import atomic_write_text, ensure_utc
from job_crawler.models import (
    CandidateProfile,
    DigestArtifact,
    SelectedJob,
    SourceAttempt,
    SourceStatus,
    VerifiedCandidate,
)
from job_crawler.pipeline.normalize import (
    candidate_to_dict,
    canonicalize_date_value,
    canonicalize_url,
    clean_text,
    content_hash,
    country_flag,
    infer_lane,
    infer_seniority,
    legacy_content_hashes,
    normalize_job_country,
    parse_datetime,
    record_urls,
    safe_country,
)
from job_crawler.pipeline.postings import persist_posting_snapshots, save_posting_snapshot
from job_crawler.pipeline.rank import hard_gate, score_job, select_diverse, validate_coverage

LEDGER_VERSION = 2
SUPPRESSED_STATUSES = frozenset({"reported", "legacy_seen", "pending_delivery"})
DEFAULT_MAX_DIGEST_CHARS = 12000
_STATUS_PRIORITY = {
    "pending_delivery": 0,
    "reported": 1,
    "legacy_seen": 2,
    "eligible_unreported": 3,
    "rejected": 4,
}
_LINKEDIN_URL_RE = re.compile(r"https?://(?:[^/]+\.)?linkedin\.com/")
_BANNED_PREAMBLES = ("now let me", "here is", "i found", "based on")
_MATCH_COUNT_RE = re.compile(r"^(\d+) fresh matches", re.MULTILINE)
_VALID_SOURCE_STATUSES = frozenset({"ok", "nothing_new", "blocked", "stale", "error", "skipped"})


@dataclass(frozen=True)
class PipelineRunResult:
    artifact: DigestArtifact
    eligible: tuple[dict[str, Any], ...]
    processed: tuple[dict[str, Any], ...]
    selected: tuple[dict[str, Any], ...]
    coverage_warnings: tuple[str, ...]


def load_ledger(path: Path, legacy_path: Path | None = None) -> dict[str, Any]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("jobs"), dict):
                data.setdefault("version", LEDGER_VERSION)
                return data
        except (json.JSONDecodeError, OSError):
            pass
    jobs: dict[str, dict[str, Any]] = {}
    if legacy_path is not None and legacy_path.exists():
        try:
            legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            legacy = []
        if isinstance(legacy, list):
            jobs = {
                fp: {
                    "url": str(raw),
                    "status": "legacy_seen",
                    "first_seen": None,
                    "last_seen": None,
                }
                for raw in legacy
                if (fp := canonicalize_url(str(raw)))
            }
    return {"version": LEDGER_VERSION, "jobs": jobs}


def save_ledger(path: Path, ledger: dict[str, Any]) -> Path:
    return atomic_write_text(
        path, json.dumps(ledger, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )


def coalesce_candidates(
    candidates: Sequence[VerifiedCandidate | Mapping[str, Any]], ledger: Mapping[str, Any]
) -> list[dict[str, Any]]:
    ledger_jobs = ledger.get("jobs") if isinstance(ledger.get("jobs"), Mapping) else {}
    known_entries = [
        (k, record_urls({**rec, "url": k}))
        for k, rec in ledger_jobs.items()
        if isinstance(rec, Mapping)
    ]
    groups: list[dict[str, Any]] = []
    for raw_item in candidates:
        if not isinstance(raw_item, (VerifiedCandidate, Mapping)):
            continue
        raw = candidate_to_dict(raw_item)
        urls = record_urls(raw)
        while True:
            before = len(urls)
            for _, known in known_entries:
                if urls & known:
                    urls |= known
            if len(urls) == before:
                break
        matching = [g for g in groups if urls & g["urls"]]
        rows = [raw]
        for g in matching:
            urls |= g["urls"]
            rows.extend(g["rows"])
            groups.remove(g)
        groups.append({"urls": urls, "rows": rows})

    result: list[dict[str, Any]] = []
    for g in groups:
        rows = sorted(
            g["rows"],
            key=lambda r: (
                not bool(canonicalize_url(clean_text(r.get("url")))),
                bool(_LINKEDIN_URL_RE.match(str(r.get("url", "")))),
                -len(clean_text(r.get("description"))),
                clean_text(r.get("url")),
            ),
        )
        job = dict(rows[0])
        job["url"] = canonicalize_url(clean_text(job.get("url")))
        job["alternate_urls"] = sorted(g["urls"] - {job["url"]})
        job["_previous_keys"] = [k for k, known in known_entries if known & g["urls"]]
        result.append(job)
    return result


def previous_record(job: Mapping[str, Any], ledger: Mapping[str, Any]) -> dict[str, Any]:
    ledger_jobs = ledger.get("jobs") if isinstance(ledger.get("jobs"), Mapping) else {}
    records = [
        ledger_jobs[k]
        for k in job.get("_previous_keys", ())
        if k in ledger_jobs and isinstance(ledger_jobs[k], Mapping)
    ]
    if not records:
        return {}
    prev = dict(
        min(
            records,
            key=lambda r: (
                _STATUS_PRIORITY.get(str(r.get("status") or ""), 99),
                r.get("content_hash") is None,
            ),
        )
    )
    if fs := [r["first_seen"] for r in records if r.get("first_seen")]:
        prev["first_seen"] = min(
            fs, key=lambda s: parse_datetime(s) or datetime.max.replace(tzinfo=timezone.utc)
        )
    if rep := [r["reported_at"] for r in records if r.get("reported_at")]:
        prev["reported_at"] = max(
            rep, key=lambda s: parse_datetime(s) or datetime.min.replace(tzinfo=timezone.utc)
        )
    return prev


def update_ledger(
    ledger: dict[str, Any],
    processed: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    now: datetime,
    *,
    selected_status: Literal["reported", "pending_delivery"] = "reported",
) -> None:
    ledger.setdefault("version", LEDGER_VERSION)
    jobs, selected_urls, ts = (
        ledger.setdefault("jobs", {}),
        {j["url"] for j in selected if j.get("url")},
        ensure_utc(now).isoformat(),
    )
    for job in processed:
        if not (fp := job.get("url")):
            continue
        prev = previous_record(job, ledger)
        for key in job.get("_previous_keys", ()):
            jobs.pop(key, None)
        is_sel = fp in selected_urls
        status = selected_status if is_sel else job["status"]
        score = (
            prev.get("score")
            if (job.get("score") is None and status in SUPPRESSED_STATUSES)
            else job.get("score")
        )
        entry: dict[str, Any] = {
            "url": fp,
            "alternate_urls": list(job.get("alternate_urls", ())),
            "title": clean_text(job.get("title")),
            "company": clean_text(job.get("company")),
            "country": job.get("country"),
            "lane": job.get("lane"),
            "score": score,
            "status": status,
            "rejection_reason": job.get("rejection_reason"),
            "content_hash": job.get("content_hash"),
            "first_seen": prev.get("first_seen") or ts,
            "last_seen": ts,
            "reported_at": ts
            if (is_sel and selected_status == "reported")
            else prev.get("reported_at"),
        }
        src_hash = (
            (prev.get("source_content_hash") or job.get("source_content_hash"))
            if (status == "pending_delivery" and prev.get("status") == "pending_delivery")
            else (job.get("source_content_hash") or prev.get("source_content_hash"))
        )
        if src_hash:
            entry["source_content_hash"] = src_hash
        jobs[fp] = entry


def promote_pending_delivery(
    ledger: dict[str, Any], urls: Iterable[str], now: datetime | None = None
) -> list[str]:
    jobs, targets = ledger.get("jobs"), {c for raw in urls if (c := canonicalize_url(raw))}
    if not isinstance(jobs, dict) or not targets:
        return []
    ts, promoted = ensure_utc(now).isoformat(), []
    for key, rec in jobs.items():
        if (
            isinstance(rec, dict)
            and rec.get("status") == "pending_delivery"
            and (key in targets or (record_urls({**rec, "url": key}) & targets))
        ):
            rec["status"], rec["reported_at"], rec["last_seen"] = "reported", ts, ts
            promoted.append(key)
    return promoted


def compensation_label(job: Mapping[str, Any], profile: CandidateProfile | None = None) -> str:
    summary, source, basis = (
        clean_text(job.get("compensation"), 160),
        clean_text(job.get("compensation_source_url")),
        job.get("compensation_basis"),
    )
    if summary and source.startswith("https://") and basis in {"employer_disclosed", "estimate"}:
        return f"💰 {'Published pay' if basis == 'employer_disclosed' else 'Estimated pay'}: {summary} · {source}"
    lane = job.get("lane")
    track = (
        profile.track_map().get(lane) if (profile is not None and isinstance(lane, str)) else None
    )
    if (track is not None and track.require_priority_employer) or (
        profile is None and lane == "data_science"
    ):
        return "💰 Pay not disclosed · priority employer; role-specific pay unverified"
    return ""


def seniority_label(value: str) -> str:
    low = clean_text(value).lower()
    if "intern" in low or "student" in low:
        return "🧪 Internship"
    if low in {"graduate", "new_grad", "new-grad", "trainee", "entry level", "entry-level"}:
        return "🎓 Graduate"
    if low in {"mid", "mid-level", "mid_level"}:
        return "🌿 Mid-level"
    return (
        f"🚀 {low.title()}"
        if low in {"senior", "staff", "principal", "lead", "director", "head"}
        else "🌱 Junior"
    )


def deadline_label(job: Mapping[str, Any]) -> str:
    if dl := parse_datetime(job.get("deadline")):
        return f"Apply by {dl.day} {dl.strftime('%b')}"
    if job.get("rolling"):
        return "Rolling — open"
    if posted := parse_datetime(job.get("posted_at")):
        return f"Posted {posted.day} {posted.strftime('%b')} · deadline unknown"
    return "Deadline unknown"


def source_footer(
    sources_or_payload: Sequence[SourceAttempt | Mapping[str, Any]] | Mapping[str, Any],
) -> str:
    raw = (
        sources_or_payload.get("sources") or ()
        if isinstance(sources_or_payload, Mapping)
        else sources_or_payload
    )
    items = [
        x
        for x in (raw if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else ())
        if isinstance(x, (SourceAttempt, Mapping))
    ]
    countries: list[str] = []
    warnings = 0
    for src in items:
        ctry = normalize_job_country(
            src.country if isinstance(src, SourceAttempt) else src.get("country"), default=""
        )
        status = (
            src.status if isinstance(src, SourceAttempt) else clean_text(src.get("status")).lower()
        )
        if ctry and ctry not in countries:
            countries.append(ctry)
        warnings += int(status in {"error", "blocked", "stale"})
    flags = " ".join(country_flag(c) for c in countries) or "🌍"
    suffix = (
        f" · ⚠️ {warnings} source {'warning' if warnings == 1 else 'warnings'}" if warnings else ""
    )
    return f"🌍 Checked: {flags} · {len(items)} sources{suffix}"


def render_digest(
    selected: Sequence[SelectedJob | Mapping[str, Any]],
    sources_or_payload: Sequence[SourceAttempt | Mapping[str, Any]] | Mapping[str, Any],
    now: datetime,
    profile: CandidateProfile,
) -> str:
    jobs = [item.model_dump() if isinstance(item, SelectedJob) else item for item in selected]
    if not jobs:
        return "💼 No new job matches this week.\n" + source_footer(sources_or_payload)
    track_map, counts = profile.track_map(), Counter(j["lane"] for j in jobs)
    summary_bits = [
        f"{clean_text(t.icon) or '🎯'} {clean_text(t.name) or t.id.replace('_', ' ')} {c}"
        for t in profile.tracks
        if (c := counts.get(t.id, 0))
    ]
    summary_bits += [
        f"🎯 {clean_text(str(lane).replace('_', ' '))} {c}"
        for lane, c in counts.items()
        if lane not in track_map and c
    ]
    lines = [
        f"💼 JOB RADAR · {now.day} {now.strftime('%b').upper()}",
        f"{len(jobs)} fresh matches · " + " · ".join(summary_bits),
        "",
    ]
    medals = ("🥇", "🥈", "🥉")
    for idx, job in enumerate(jobs):
        lane = str(job["lane"])
        track = track_map.get(lane)
        icon = (clean_text(track.icon) if track else "🎯") or "🎯"
        lname = clean_text(track.name) if track else clean_text(lane.replace("_", " "))
        tags = [c for s in list(job.get("signals", ()))[:3] if (c := clean_text(s))]
        caveats = (f" · 🛂 {el}" if (el := clean_text(job.get("work_authorization"))) else "") + (
            f" · 🗣 {lg}" if (lg := clean_text(job.get("language_requirement"))) else ""
        )
        comp = compensation_label(job, profile)
        lines.extend(
            [
                f"{medals[idx] if idx < 3 else f'{idx + 1}.'} {icon} {clean_text(job.get('title'), 100)}",
                f"🏢 {clean_text(job.get('company'), 55)} · 📍 {clean_text(job.get('location'), 70)} {country_flag(job.get('country'))}",
                f"{seniority_label(str(job.get('seniority', 'junior')))} · {icon} {lname} · 🎯 {job['score']}/100{f' · {" · ".join(tags)}' if tags else ''}{caveats}",
                f"💡 {clean_text(job.get('why') or job.get('fit_reason') or f'Strong {lname} match for the target profile', 180)}",
                *([comp] if comp else []),
                f"⏳ {deadline_label(job)}",
                f"🔗 {job['url']}",
                "",
            ]
        )
    lines.append(source_footer(sources_or_payload))
    message = "\n".join(lines).strip()
    if len(message) > (limit := profile.limits.max_digest_chars):
        raise ValueError(f"rendered digest is {len(message)} chars; limit is {limit}")
    return message


def validate_digest(message: str, max_chars: int = DEFAULT_MAX_DIGEST_CHARS) -> None:
    errors = [
        *(["message must start with 💼"] if not message.startswith("💼") else []),
        *(["message contains forbidden Markdown"] if ("*" in message or "```" in message) else []),
        *([f"message exceeds {max_chars} characters"] if len(message) > max_chars else []),
    ]
    lines = message.splitlines()
    cards = sum(ln.startswith("🔗 ") for ln in lines)
    if (mc := _MATCH_COUNT_RE.search(message)) and cards != int(mc.group(1)):
        errors.append(f"digest declares {mc.group(1)} matches but contains {cards} links")
    has_preamble = bool(lines) and any(b in lines[0].lower() for b in _BANNED_PREAMBLES)
    if not has_preamble and len(lines) > 1:
        summary_idx = next(
            (i for i in range(1, len(lines)) if _MATCH_COUNT_RE.match(lines[i])), None
        )
        intro_end = (
            summary_idx
            if summary_idx is not None
            else next(
                (i for i in range(len(lines) - 1, 0, -1) if lines[i].startswith("🌍 Checked: ")),
                len(lines),
            )
        )
        has_preamble = any(
            (s := ln.strip().lower()) and any(b in s for b in _BANNED_PREAMBLES)
            for ln in lines[1:intro_end]
        )
    if has_preamble:
        errors.append("message contains a reasoning preamble")
    if errors:
        raise ValueError("; ".join(errors))


def prepare_candidates(
    candidates_or_payload: Sequence[VerifiedCandidate | Mapping[str, Any]] | Mapping[str, Any],
    ledger: Mapping[str, Any],
    now: datetime,
    profile: CandidateProfile,
    *,
    minimum_score: int | None = None,
    legacy_mode: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if isinstance(candidates_or_payload, Mapping):
        raw_cands = candidates_or_payload.get("candidates") or ()
        min_score = (
            int(candidates_or_payload.get("minimum_score", profile.limits.minimum_score))
            if minimum_score is None
            else minimum_score
        )
    else:
        raw_cands, min_score = (
            candidates_or_payload,
            (profile.limits.minimum_score if minimum_score is None else minimum_score),
        )
    raw_cands = (
        raw_cands
        if (isinstance(raw_cands, Sequence) and not isinstance(raw_cands, (str, bytes)))
        else ()
    )

    eligible, processed = [], []
    for job in coalesce_candidates(raw_cands, ledger):
        job.update(
            url=canonicalize_url(clean_text(job.get("url"))),
            country=normalize_job_country(job.get("country"), default="EU"),
            lane=infer_lane(job, profile),
            seniority=infer_seniority(job),
        )
        prev, cur_hash = previous_record(job, ledger), content_hash(job)
        if prev and prev.get("status") == "pending_delivery":
            job["status"], job["content_hash"] = (
                "pending_delivery",
                prev.get("content_hash") or cur_hash,
            )
        elif (
            prev
            and prev.get("status") in {"reported", "legacy_seen"}
            and (
                prev.get("content_hash") in {None, cur_hash}
                or prev.get("content_hash") in legacy_content_hashes(job)
            )
        ):
            job["status"], job["content_hash"] = prev["status"], cur_hash
        elif rej := hard_gate(job, now, profile, legacy_mode=legacy_mode):
            job["status"], job["rejection_reason"], job["content_hash"] = "rejected", rej, cur_hash
        else:
            score, signals = score_job(job, now, profile, legacy_mode=legacy_mode)
            job.update(
                score=score, signals=signals, content_hash=cur_hash, status="eligible_unreported"
            )
            if score >= min_score:
                eligible.append(job)
        processed.append(job)
    eligible.sort(
        key=lambda i: (-i["score"], canonicalize_date_value(i.get("deadline")) or "9999", i["url"])
    )
    return eligible, processed


def fit_digest_to_limit(
    selected: list[dict[str, Any]],
    sources_or_payload: Sequence[SourceAttempt | Mapping[str, Any]] | Mapping[str, Any],
    now: datetime,
    profile: CandidateProfile,
) -> tuple[list[dict[str, Any]], str]:
    def _try(indices: Sequence[int]) -> str | None:
        try:
            return render_digest([selected[i] for i in indices], sources_or_payload, now, profile)
        except ValueError as exc:
            if "chars; limit" in str(exc):
                return None
            raise

    if (initial := _try(range(len(selected)))) is not None:
        return list(selected), initial
    if len(selected) <= 1:
        render_digest(selected, sources_or_payload, now, profile)
    unconstrained = profile.model_copy(
        update={"limits": profile.limits.model_copy(update={"max_digest_chars": 10_000_000})}
    )
    card_len = [
        len(render_digest([job], sources_or_payload, now, unconstrained)) for job in selected
    ]
    by_track: dict[str, list[int]] = {}
    for i, job in enumerate(selected):
        by_track.setdefault(str(job["lane"]), []).append(i)
    tracks = list(by_track)
    best_per, short_per = (
        sorted(by_track[t][0] for t in tracks),
        {t: min(by_track[t], key=lambda i: (card_len[i], i)) for t in tracks},
    )
    if _try(best_per) is not None:
        chosen = best_per
    else:
        all_short = sorted(short_per[t] for t in tracks)
        if _try(all_short) is not None:
            chosen = all_short
        else:
            chosen = []
            for t in sorted(tracks, key=lambda l: (card_len[short_per[l]], by_track[l][0])):
                if _try(trial := sorted([*chosen, short_per[t]])) is not None:
                    chosen = trial
        if not chosen:
            render_digest(
                [selected[min(range(len(selected)), key=lambda i: (card_len[i], i))]],
                sources_or_payload,
                now,
                profile,
            )
        for t in tracks:
            if (cur := next((i for i in chosen if selected[i]["lane"] == t), None)) is not None:
                for better in by_track[t]:
                    if better >= cur:
                        break
                    if _try(trial := sorted(better if i == cur else i for i in chosen)) is not None:
                        chosen = trial
                        break
    chosen_set = set(chosen)
    for idx in range(len(selected)):
        if idx not in chosen_set and _try(trial := sorted([*chosen, idx])) is not None:
            chosen = trial
            chosen_set.add(idx)
    final_sel = [selected[i] for i in chosen]
    return final_sel, render_digest(final_sel, sources_or_payload, now, profile)


def _to_selected_job(job: Mapping[str, Any]) -> SelectedJob:
    basis = job.get("compensation_basis")
    return SelectedJob(
        title=clean_text(job.get("title")),
        company=clean_text(job.get("company")),
        location=clean_text(job.get("location")),
        country=safe_country(job.get("country")),
        url=str(job["url"]),
        alternate_urls=tuple(job.get("alternate_urls", ())),
        lane=str(job["lane"]),
        seniority=str(job.get("seniority") or "junior"),
        score=int(job["score"]),
        signals=tuple(job.get("signals", ())),
        why=job.get("why") or job.get("fit_reason"),
        posted_at=canonicalize_date_value(job.get("posted_at")) or None,
        deadline=canonicalize_date_value(job.get("deadline")) or None,
        rolling=job.get("rolling"),
        work_authorization=job.get("work_authorization"),
        language_requirement=job.get("language_requirement"),
        compensation=job.get("compensation"),
        compensation_basis=basis if basis in {"employer_disclosed", "estimate"} else None,
        compensation_source_url=job.get("compensation_source_url"),
        source=job.get("source"),
        ml_quant=v if isinstance(v := job.get("ml_quant"), bool) else None,
    )


def _to_source_attempt(source: SourceAttempt | Mapping[str, Any]) -> SourceAttempt | None:
    if isinstance(source, SourceAttempt):
        return source
    if not isinstance(source, Mapping) or not (sid := clean_text(source.get("id"))):
        return None
    raw_st = clean_text(source.get("status")).lower()
    status: SourceStatus = raw_st if raw_st in _VALID_SOURCE_STATUSES else "ok"  # type: ignore[assignment]
    nonneg = lambda k: (
        max(0, int(v)) if isinstance(v := source.get(k, 0), int) and not isinstance(v, bool) else 0
    )
    return SourceAttempt(
        id=sid,
        country=safe_country(source.get("country")),
        status=status,
        fetched_count=nonneg("fetched_count"),
        new_count=nonneg("new_count"),
        warning=clean_text(source.get("warning")) or None,
    )


def run_pipeline(
    candidates: Sequence[VerifiedCandidate | Mapping[str, Any]],
    sources: Sequence[SourceAttempt | Mapping[str, Any]],
    profile: CandidateProfile,
    ledger: dict[str, Any],
    *,
    now: datetime | None = None,
    strict_coverage: bool = False,
    max_results: int | None = None,
    minimum_score: int | None = None,
    commit_ledger: bool = False,
    selected_status: Literal["reported", "pending_delivery"] = "pending_delivery",
    legacy_mode: bool = False,
    postings_dir: Path | None = None,
) -> PipelineRunResult:
    run_now = ensure_utc(now)
    cov_warnings = validate_coverage(
        sources, profile, mode="error" if strict_coverage else profile.coverage.mode
    )
    eligible, processed = prepare_candidates(
        candidates, ledger, run_now, profile, minimum_score=minimum_score, legacy_mode=legacy_mode
    )
    cap = (
        profile.limits.max_results
        if max_results is None
        else min(profile.limits.max_results, max_results)
    )
    selected, message = fit_digest_to_limit(
        select_diverse(eligible, profile, limit=cap), sources, run_now, profile
    )
    validate_digest(message, max_chars=profile.limits.max_digest_chars)
    artifact = DigestArtifact(
        generated_at=run_now.isoformat(),
        message=message,
        selected_urls=tuple(j["url"] for j in selected),
        selected_jobs=tuple(_to_selected_job(j) for j in selected),
        sources=tuple(a for raw in sources if (a := _to_source_attempt(raw)) is not None),
        coverage_warnings=tuple(cov_warnings),
        digest_hash=hashlib.sha256(message.encode("utf-8")).hexdigest(),
    )
    if commit_ledger:
        update_ledger(ledger, processed, selected, run_now, selected_status=selected_status)
    if postings_dir is not None:
        persist_posting_snapshots(
            eligible,
            processed,
            ledger,
            Path(postings_dir),
            run_now,
            raw_candidates=candidates,
            save_fn=save_posting_snapshot,
            previous_record_fn=previous_record,
        )
    return PipelineRunResult(
        artifact=artifact,
        eligible=tuple(eligible),
        processed=tuple(processed),
        selected=tuple(selected),
        coverage_warnings=tuple(cov_warnings),
    )
