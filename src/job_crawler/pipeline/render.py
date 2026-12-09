"""Plain-Unicode digest rendering and validation with dynamic track metadata."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from job_crawler.models.job import SelectedJob
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import SourceAttempt
from job_crawler.pipeline.normalize import clean_text, country_flag, normalize_job_country, parse_datetime

DEFAULT_MAX_DIGEST_CHARS = 12000
_BANNED_PREAMBLES = ("now let me", "here is", "i found", "based on")
_MATCH_COUNT_RE = re.compile(r"^(\d+) fresh matches", re.MULTILINE)


def compensation_label(job: Mapping[str, Any], profile: CandidateProfile | None = None) -> str:
    summary, source, basis = clean_text(job.get("compensation"), 160), clean_text(job.get("compensation_source_url")), job.get("compensation_basis")
    if summary and source.startswith("https://") and basis in {"employer_disclosed", "estimate"}:
        return f"💰 {'Published pay' if basis == 'employer_disclosed' else 'Estimated pay'}: {summary} · {source}"
    lane = job.get("lane")
    track = profile.track_map().get(lane) if (profile is not None and isinstance(lane, str)) else None
    if (track is not None and track.require_priority_employer) or (profile is None and lane == "data_science"):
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
    if low in {"senior", "staff", "principal", "lead", "director", "head"}:
        return f"🚀 {low.title()}"
    return "🌱 Junior"


def deadline_label(job: Mapping[str, Any]) -> str:
    if dl := parse_datetime(job.get("deadline")):
        return f"Apply by {dl.day} {dl.strftime('%b')}"
    if job.get("rolling"):
        return "Rolling — open"
    if posted := parse_datetime(job.get("posted_at")):
        return f"Posted {posted.day} {posted.strftime('%b')} · deadline unknown"
    return "Deadline unknown"


def source_footer(sources_or_payload: Sequence[SourceAttempt | Mapping[str, Any]] | Mapping[str, Any]) -> str:
    raw = sources_or_payload.get("sources") or () if isinstance(sources_or_payload, Mapping) else sources_or_payload
    items = [x for x in (raw if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else ()) if isinstance(x, (SourceAttempt, Mapping))]
    countries: list[str] = []
    warnings = 0
    for src in items:
        ctry = normalize_job_country(src.country if isinstance(src, SourceAttempt) else src.get("country"), default="")
        status = src.status if isinstance(src, SourceAttempt) else clean_text(src.get("status")).lower()
        if ctry and ctry not in countries:
            countries.append(ctry)
        warnings += int(status in {"error", "blocked", "stale"})
    flags = " ".join(country_flag(c) for c in countries) or "🌍"
    suffix = f" · ⚠️ {warnings} source {'warning' if warnings == 1 else 'warnings'}" if warnings else ""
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

    track_map = profile.track_map()
    counts = Counter(j["lane"] for j in jobs)
    summary_bits: list[str] = []
    seen_lanes: set[str] = set()
    for t in profile.tracks:
        if c := counts.get(t.id, 0):
            summary_bits.append(f"{clean_text(t.icon) or '🎯'} {clean_text(t.name) or t.id.replace('_', ' ')} {c}")
            seen_lanes.add(t.id)
    for lane, c in counts.items():
        if lane not in seen_lanes and c:
            summary_bits.append(f"🎯 {clean_text(str(lane).replace('_', ' '))} {c}")

    lines = [f"💼 JOB RADAR · {now.day} {now.strftime('%b').upper()}", f"{len(jobs)} fresh matches · " + " · ".join(summary_bits), ""]
    medals = ("🥇", "🥈", "🥉")
    for idx, job in enumerate(jobs):
        lane = str(job["lane"])
        track = track_map.get(lane)
        icon = (clean_text(track.icon) if track else "🎯") or "🎯"
        lname = clean_text(track.name) if track else clean_text(lane.replace("_", " "))
        prefix = medals[idx] if idx < len(medals) else f"{idx + 1}."
        tags = [c for s in list(job.get("signals", ()))[:3] if (c := clean_text(s))]
        tag_seg = f" · {' · '.join(tags)}" if tags else ""
        why = clean_text(job.get("why") or job.get("fit_reason") or f"Strong {lname} match for the target profile", 180)
        caveats = (f" · 🛂 {el}" if (el := clean_text(job.get("work_authorization"))) else "") + (f" · 🗣 {lg}" if (lg := clean_text(job.get("language_requirement"))) else "")
        comp = compensation_label(job, profile)
        lines.extend([
            f"{prefix} {icon} {clean_text(job.get('title'), 100)}",
            f"🏢 {clean_text(job.get('company'), 55)} · 📍 {clean_text(job.get('location'), 70)} {country_flag(job.get('country'))}",
            f"{seniority_label(str(job.get('seniority', 'junior')))} · {icon} {lname} · 🎯 {job['score']}/100{tag_seg}{caveats}",
            f"💡 {why}",
            *([comp] if comp else []),
            f"⏳ {deadline_label(job)}",
            f"🔗 {job['url']}",
            "",
        ])

    lines.append(source_footer(sources_or_payload))
    message = "\n".join(lines).strip()
    if len(message) > (limit := profile.limits.max_digest_chars):
        raise ValueError(f"rendered digest is {len(message)} chars; limit is {limit}")
    return message


def validate_digest(message: str, max_chars: int = DEFAULT_MAX_DIGEST_CHARS) -> None:
    errors: list[str] = []
    if not message.startswith("💼"):
        errors.append("message must start with 💼")
    if "*" in message or "```" in message:
        errors.append("message contains forbidden Markdown")
    if len(message) > max_chars:
        errors.append(f"message exceeds {max_chars} characters")
    lines = message.splitlines()
    cards = sum(1 for ln in lines if ln.startswith("🔗 "))
    if (mc := _MATCH_COUNT_RE.search(message)) and cards != int(mc.group(1)):
        errors.append(f"digest declares {mc.group(1)} matches but contains {cards} links")

    has_preamble = bool(lines) and any(b in lines[0].lower() for b in _BANNED_PREAMBLES)
    if not has_preamble and len(lines) > 1:
        summary_idx = next((i for i in range(1, len(lines)) if _MATCH_COUNT_RE.match(lines[i])), None)
        intro_end = summary_idx if summary_idx is not None else next((i for i in range(len(lines) - 1, 0, -1) if lines[i].startswith("🌍 Checked: ")), len(lines))
        has_preamble = any((s := ln.strip().lower()) and any(b in s for b in _BANNED_PREAMBLES) for ln in lines[1:intro_end])
    if has_preamble:
        errors.append("message contains a reasoning preamble")
    if errors:
        raise ValueError("; ".join(errors))
