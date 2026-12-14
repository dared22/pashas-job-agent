"""Deterministic job ID derivation, ATS platform detection, and full JD snapshot cache."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import ValidationError

from job_crawler._common import atomic_write_text, ensure_utc, fsync_directory, interprocess_lock
from job_crawler.models.application import ATSPlatform, PostingSnapshot, SAFE_JOB_ID_RE
from job_crawler.models.job import VerifiedCandidate
from job_crawler.models.profile import normalize_country_code
from job_crawler.pipeline.normalize import (
    candidate_to_dict,
    canonicalize_date_value,
    canonicalize_url,
    clean_text,
    parse_datetime,
)

_MIN_UTC = datetime.min.replace(tzinfo=timezone.utc)

_GREENHOUSE_EXACT_HOSTS = frozenset({
    "boards.greenhouse.io",
    "job-boards.greenhouse.io",
    "boards.eu.greenhouse.io",
    "job-boards.eu.greenhouse.io",
})
_LEVER_EXACT_HOSTS = frozenset({"jobs.lever.co", "jobs.eu.lever.co"})
_ASHBY_EXACT_HOSTS = frozenset({"jobs.ashbyhq.com", "jobs.eu.ashbyhq.com"})
_DIRECT_ATS_PLATFORMS = frozenset({"greenhouse", "lever", "ashby", "workday"})


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def _extract_http_host(raw_url: str | None) -> str:
    if not raw_url or not isinstance(raw_url, str):
        return ""
    try:
        parts = urlsplit(raw_url.strip())
    except ValueError:
        return ""
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        return ""
    return parts.hostname.lower().rstrip(".")


def _platform_for_url(raw_url: str | None) -> ATSPlatform:
    host = _extract_http_host(raw_url)
    if not host:
        return "custom"
    if (
        host in _GREENHOUSE_EXACT_HOSTS
        or host.endswith(".boards.greenhouse.io")
        or host.endswith(".job-boards.greenhouse.io")
    ):
        return "greenhouse"
    if host in _LEVER_EXACT_HOSTS:
        return "lever"
    if host in _ASHBY_EXACT_HOSTS:
        return "ashby"
    if _host_matches(host, "myworkdayjobs.com") or _host_matches(host, "myworkdaysite.com"):
        return "workday"
    if _host_matches(host, "finn.no"):
        return "finn"
    if _host_matches(host, "bindeleddet.no"):
        return "bindeleddet"
    return "custom"


def job_id_for_url(url: str) -> str:
    """Derive a deterministic, filesystem-safe 16-char hex ID from a canonicalized URL."""
    canonical = canonicalize_url(url)
    if not canonical:
        raise ValueError(f"cannot derive job_id from invalid URL: {url!r}")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def detect_ats_platform(url: str, apply_url: str | None = None) -> ATSPlatform:
    """Detect the target ATS platform via strict hostname matching (preferring apply_url)."""
    for candidate_url in (apply_url, url):
        if candidate_url and (platform := _platform_for_url(candidate_url)) != "custom":
            return platform
    return "custom"


def _safe_country(value: object) -> str:
    if not (raw := clean_text(value)):
        return "EU"
    try:
        return normalize_country_code(raw, strict=True)
    except ValueError:
        return "EU"


def _clean_skills(raw_skills: object) -> tuple[str, ...]:
    if not isinstance(raw_skills, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(cleaned for item in raw_skills if (cleaned := clean_text(item))))


def _validate_http_url(raw_url: object) -> str | None:
    if not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    try:
        parts = urlsplit(cleaned)
        _ = parts.port
    except ValueError:
        return None
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        return None
    return cleaned


def _clean_alternate_urls(raw_urls: object, primary_url: str) -> tuple[tuple[str, ...], dict[str, str]]:
    if not isinstance(raw_urls, (list, tuple, set)):
        return (), {}
    raw_by_canonical: dict[str, str] = {}
    for item in raw_urls:
        if (validated := _validate_http_url(item)) and (canonical := canonicalize_url(validated)) and canonical != primary_url:
            existing = raw_by_canonical.get(canonical)
            if existing is None or (not _has_routing_info(existing, canonical) and _has_routing_info(validated, canonical)):
                raw_by_canonical[canonical] = validated
    return tuple(sorted(raw_by_canonical)), raw_by_canonical


def _is_linkedin_url(raw_url: str) -> bool:
    host = _extract_http_host(raw_url)
    return bool(host) and _host_matches(host, "linkedin.com")


def _is_apply_path(raw_url: str) -> bool:
    try:
        path = urlsplit(raw_url).path.rstrip("/").lower()
    except ValueError:
        return False
    return path.endswith("/apply")


def _resolve_apply_url(
    primary_url: str,
    explicit_apply_url: str | None,
    alternate_urls: tuple[str, ...],
) -> str | None:
    if explicit_apply_url:
        return explicit_apply_url
    if not alternate_urls:
        return None
    primary_platform = _platform_for_url(primary_url)

    # 1. Explicit /apply links (e.g. Lever's applyUrl stored in alternate_urls)
    apply_links = [alt for alt in alternate_urls if _is_apply_path(alt)]
    if apply_links:
        ats_apply = [alt for alt in apply_links if _platform_for_url(alt) in _DIRECT_ATS_PLATFORMS]
        return ats_apply[0] if ats_apply else apply_links[0]

    # 2. Direct ATS board link when primary URL is a board/aggregator/custom page
    if primary_platform not in _DIRECT_ATS_PLATFORMS:
        for alt in alternate_urls:
            if _platform_for_url(alt) in _DIRECT_ATS_PLATFORMS:
                return alt

    # 3. LinkedIn staging stores employer's external application link in alternate_urls
    if _is_linkedin_url(primary_url):
        for alt in alternate_urls:
            if not _is_linkedin_url(alt):
                return alt

    return None


def snapshot_from_candidate(
    candidate: VerifiedCandidate | Mapping[str, Any],
    *,
    now: datetime | None = None,
    current_alternate_urls: Sequence[str] | None = None,
) -> PostingSnapshot:
    """Build a frozen PostingSnapshot from a VerifiedCandidate or normalized pipeline dict."""
    raw = candidate_to_dict(candidate)
    canonical_url = canonicalize_url(clean_text(raw.get("url")))
    if not canonical_url:
        raise ValueError(f"candidate is missing a valid HTTP(S) URL: {raw.get('url')!r}")

    title = clean_text(raw.get("title"))
    if not title:
        raise ValueError(f"candidate is missing a non-empty title for {canonical_url!r}")

    alternate_urls, raw_alt_by_canonical = _clean_alternate_urls(raw.get("alternate_urls"), canonical_url)
    explicit_apply = _validate_http_url(raw.get("apply_url"))
    if current_alternate_urls is not None:
        infer_alts, infer_raw_map = _clean_alternate_urls(current_alternate_urls, canonical_url)
        inferred_apply = _resolve_apply_url(canonical_url, None, infer_alts)
        apply_url = explicit_apply or (infer_raw_map.get(inferred_apply, inferred_apply) if inferred_apply else None)
    else:
        inferred_apply = _resolve_apply_url(canonical_url, None, alternate_urls)
        apply_url = explicit_apply or (raw_alt_by_canonical.get(inferred_apply, inferred_apply) if inferred_apply else None)

    raw_score = raw.get("score")
    score = int(raw_score) if isinstance(raw_score, int) and not isinstance(raw_score, bool) else None
    basis = raw.get("compensation_basis")

    return PostingSnapshot(
        job_id=job_id_for_url(canonical_url),
        url=canonical_url,
        alternate_urls=alternate_urls,
        apply_url=apply_url,
        apply_url_explicit=bool(explicit_apply and apply_url),
        ats_platform=detect_ats_platform(canonical_url, apply_url),
        title=title,
        company=clean_text(raw.get("company")),
        location=clean_text(raw.get("location")),
        country=_safe_country(raw.get("country")),
        lane=clean_text(raw.get("lane")) or None,
        seniority=clean_text(raw.get("seniority")) or None,
        score=score,
        description=str(raw.get("description") or "").strip(),
        requirements=str(raw.get("requirements") or "").strip(),
        skills=_clean_skills(raw.get("skills")),
        posted_at=canonicalize_date_value(raw.get("posted_at")) or None,
        deadline=canonicalize_date_value(raw.get("deadline")) or None,
        rolling=raw.get("rolling") if isinstance(raw.get("rolling"), bool) else None,
        work_authorization=clean_text(raw.get("work_authorization")) or None,
        language_requirement=clean_text(raw.get("language_requirement")) or None,
        compensation=clean_text(raw.get("compensation")) or None,
        compensation_basis=basis if isinstance(basis, str) and basis in {"employer_disclosed", "estimate"} else None,
        why=clean_text(raw.get("why") or raw.get("fit_reason")) or None,
        source=clean_text(raw.get("source")) or None,
        source_id=clean_text(raw.get("source_id")) or None,
        saved_at=ensure_utc(now).isoformat(),
    )


def _snapshot_path(job_id: str, postings_dir: Path) -> Path | None:
    cleaned = job_id.strip() if isinstance(job_id, str) else ""
    if not SAFE_JOB_ID_RE.fullmatch(cleaned):
        return None
    return Path(postings_dir) / f"{cleaned}.json"


def _lock_path(postings_dir: Path) -> Path:
    return Path(postings_dir) / ".postings.lock"


def _meta_path(postings_dir: Path) -> Path:
    return Path(postings_dir) / ".cache_meta.json"


@dataclass
class _PendingCommit:
    job_id: str
    staged_name: str
    superseded: tuple[str, ...] = ()


@dataclass
class _CacheMeta:
    aliases: dict[str, str] = field(default_factory=dict)
    insert_order: dict[str, int] = field(default_factory=dict)
    apply_updated_at: dict[str, str] = field(default_factory=dict)
    next_seq: int = 1
    pending_commit: _PendingCommit | None = None


def _has_routing_info(raw_url: str, canonical_url: str) -> bool:
    if raw_url == canonical_url:
        return False
    try:
        raw_parts, can_parts = urlsplit(raw_url), urlsplit(canonical_url)
        raw_port = raw_parts.port
    except ValueError:
        return False
    return bool(raw_parts.fragment) or raw_port is not None or raw_parts.query != can_parts.query


def _prefer_routed_url(canonical_target: str | None, sources: Sequence[PostingSnapshot]) -> str | None:
    if not canonical_target:
        return None
    fallback: str | None = None
    for snap in sources:
        if snap.apply_url and canonicalize_url(snap.apply_url) == canonical_target:
            if _has_routing_info(snap.apply_url, canonical_target):
                return snap.apply_url
            if fallback is None:
                fallback = snap.apply_url
    return fallback or canonical_target


def _load_meta_unlocked(postings_dir: Path, *, strict: bool = True) -> _CacheMeta:
    path = _meta_path(postings_dir)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return _CacheMeta()
    except (OSError, UnicodeDecodeError):
        if strict:
            raise
        return _CacheMeta()
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        if strict:
            raise
        return _CacheMeta()
    if not isinstance(data, dict):
        if strict:
            raise ValueError(f"corrupt cache metadata in {path}")
        return _CacheMeta()

    meta = _CacheMeta()
    raw_aliases = data.get("aliases")
    if isinstance(raw_aliases, dict):
        for raw_key, raw_target in raw_aliases.items():
            if (
                isinstance(raw_key, str)
                and isinstance(raw_target, str)
                and SAFE_JOB_ID_RE.fullmatch(raw_key)
                and SAFE_JOB_ID_RE.fullmatch(raw_target)
                and raw_key != raw_target
            ):
                meta.aliases[raw_key] = raw_target

    raw_order = data.get("insert_order")
    if isinstance(raw_order, dict):
        for raw_key, raw_seq in raw_order.items():
            if (
                isinstance(raw_key, str)
                and isinstance(raw_seq, int)
                and not isinstance(raw_seq, bool)
                and raw_seq > 0
                and SAFE_JOB_ID_RE.fullmatch(raw_key)
            ):
                meta.insert_order[raw_key] = raw_seq

    raw_next = data.get("next_seq")
    max_order = max(meta.insert_order.values(), default=0)
    if isinstance(raw_next, int) and not isinstance(raw_next, bool) and raw_next > max_order:
        meta.next_seq = raw_next
    else:
        meta.next_seq = max_order + 1

    raw_apply_ts = data.get("apply_updated_at")
    if isinstance(raw_apply_ts, dict):
        for raw_key, raw_ts in raw_apply_ts.items():
            if isinstance(raw_key, str) and isinstance(raw_ts, str) and SAFE_JOB_ID_RE.fullmatch(raw_key) and raw_ts.strip():
                meta.apply_updated_at[raw_key] = raw_ts.strip()

    raw_pending = data.get("pending_commit")
    if isinstance(raw_pending, dict):
        p_id = raw_pending.get("job_id")
        p_staged = raw_pending.get("staged_name")
        p_sup = raw_pending.get("superseded", [])
        if (
            isinstance(p_id, str)
            and SAFE_JOB_ID_RE.fullmatch(p_id)
            and isinstance(p_staged, str)
            and p_staged == f".{p_id}.staged.json"
            and isinstance(p_sup, list)
        ):
            sup_ids = tuple(
                s for s in p_sup if isinstance(s, str) and SAFE_JOB_ID_RE.fullmatch(s) and s != p_id
            )
            meta.pending_commit = _PendingCommit(job_id=p_id, staged_name=p_staged, superseded=sup_ids)
    return meta


def _save_meta_unlocked(postings_dir: Path, meta: _CacheMeta) -> None:
    payload: dict[str, Any] = {
        "aliases": dict(sorted(meta.aliases.items())),
        "insert_order": dict(sorted(meta.insert_order.items())),
        "next_seq": meta.next_seq,
    }
    if meta.apply_updated_at:
        payload["apply_updated_at"] = dict(sorted(meta.apply_updated_at.items()))
    if meta.pending_commit is not None:
        payload["pending_commit"] = {
            "job_id": meta.pending_commit.job_id,
            "staged_name": meta.pending_commit.staged_name,
            "superseded": list(meta.pending_commit.superseded),
        }
    atomic_write_text(
        _meta_path(postings_dir),
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        on_replaced=fsync_directory,
    )


def _finish_pending_commit_unlocked(directory: Path, meta: _CacheMeta) -> None:
    """Replay any committed-but-unfinalized staged payload replace and superseded-file cleanup."""
    pending = meta.pending_commit
    if pending is None:
        return
    staged_path = directory / pending.staged_name
    target_path = _snapshot_path(pending.job_id, directory)
    if target_path is not None:
        try:
            os.replace(staged_path, target_path)
        except FileNotFoundError:
            pass
        else:
            fsync_directory(directory.resolve())
    for old_id in set(pending.superseded) | set(meta.aliases):
        if old_id != pending.job_id and (stale_path := _snapshot_path(old_id, directory)):
            stale_path.unlink(missing_ok=True)
    meta.pending_commit = None
    _save_meta_unlocked(directory, meta)


def _list_snapshots_unlocked(directory: Path, meta: _CacheMeta | None = None) -> list[PostingSnapshot]:
    if not directory.is_dir():
        return []
    effective_meta = meta if meta is not None else _load_meta_unlocked(directory)
    _finish_pending_commit_unlocked(directory, effective_meta)
    snapshots: list[PostingSnapshot] = []
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith(".") or path.stem in effective_meta.aliases:
            continue
        if snap := _read_snapshot_file(path):
            snapshots.append(snap)
    snapshots.sort(key=lambda s: (parse_datetime(s.saved_at) or _MIN_UTC, s.job_id), reverse=True)
    return snapshots


def _snapshot_urls(snapshot: PostingSnapshot) -> set[str]:
    urls = {canonical for raw in (snapshot.url, *snapshot.alternate_urls) if (canonical := canonicalize_url(raw))}
    if snapshot.url:
        urls.add(snapshot.url)
    return urls


def _select_apply_target(
    incoming: PostingSnapshot,
    existing_snapshots: Sequence[PostingSnapshot],
    base_url: str,
    merged_alternates: tuple[str, ...],
    meta: _CacheMeta,
) -> tuple[str | None, bool, str | None]:
    """Select (apply_url, apply_url_explicit, apply_updated_at) independently of JD freshness."""
    existing_targets: list[tuple[datetime, bool, bool, str, str, bool, str]] = []
    for snap in existing_snapshots:
        if not snap.apply_url:
            continue
        ts_str = meta.apply_updated_at.get(snap.job_id) or snap.saved_at
        ts_dt = parse_datetime(ts_str) or _MIN_UTC
        existing_targets.append((
            ts_dt,
            snap.apply_url_explicit,
            _platform_for_url(snap.apply_url) in _DIRECT_ATS_PLATFORMS,
            snap.job_id,
            snap.apply_url,
            snap.apply_url_explicit,
            ts_str,
        ))
    existing_targets.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    if existing_targets:
        best_ts_dt, _, _, _, best_url, best_explicit, best_ts_str = existing_targets[0]
    else:
        best_ts_dt, best_url, best_explicit, best_ts_str = _MIN_UTC, None, False, None

    all_sources = (incoming, *existing_snapshots)
    incoming_ts_dt = parse_datetime(incoming.saved_at) or _MIN_UTC

    if best_url is None:
        if incoming.apply_url:
            return incoming.apply_url, incoming.apply_url_explicit, incoming.saved_at
        inferred = _prefer_routed_url(_resolve_apply_url(base_url, None, merged_alternates), all_sources)
        return inferred, False, (incoming.saved_at if inferred else None)

    # Targetless refresh: preserve last selected target and its observation timestamp (never resurrect stale aliases).
    if not incoming.apply_url:
        return best_url, best_explicit, best_ts_str

    # Delayed older observation: preserve fresher cached target and its observation timestamp.
    if incoming_ts_dt < best_ts_dt:
        return best_url, best_explicit, best_ts_str

    # Fresher or same-timestamp observation with a target:
    if incoming.apply_url_explicit:
        return incoming.apply_url, True, incoming.saved_at

    incoming_can = canonicalize_url(incoming.apply_url)
    best_can = canonicalize_url(best_url)
    if incoming_can and incoming_can == best_can:
        # Same target reconfirmed: keep routed form and advance observation timestamp.
        return _prefer_routed_url(incoming_can, all_sources), best_explicit, incoming.saved_at

    if _platform_for_url(incoming.apply_url) in _DIRECT_ATS_PLATFORMS and not best_explicit:
        return _prefer_routed_url(incoming_can, all_sources), False, incoming.saved_at

    if best_explicit or _platform_for_url(best_url) in _DIRECT_ATS_PLATFORMS:
        return best_url, best_explicit, best_ts_str

    return _prefer_routed_url(incoming_can, all_sources), False, incoming.saved_at


def _save_snapshot_unlocked(
    snapshot: PostingSnapshot,
    directory: Path,
    *,
    extra_alias_ids: tuple[str, ...] = (),
    apply_observed_at: str | None = None,
    preserve_target_override: tuple[str | None, bool, str | None] | None = None,
) -> Path:
    meta = _load_meta_unlocked(directory)
    _finish_pending_commit_unlocked(directory, meta)
    prev_meta = _CacheMeta(
        aliases=dict(meta.aliases),
        insert_order=dict(meta.insert_order),
        apply_updated_at=dict(meta.apply_updated_at),
        next_seq=meta.next_seq,
    )
    existing_snapshots = _list_snapshots_unlocked(directory, meta=meta)
    incoming_urls = _snapshot_urls(snapshot)
    aliased_target = meta.aliases.get(snapshot.job_id)

    overlapping = [
        existing
        for existing in existing_snapshots
        if (
            existing.job_id == snapshot.job_id
            or (aliased_target is not None and existing.job_id == aliased_target)
            or bool(_snapshot_urls(existing) & incoming_urls)
        )
    ]

    effective_job_id = snapshot.job_id
    merged_urls = set(incoming_urls)
    incoming_ts = parse_datetime(snapshot.saved_at) or _MIN_UTC

    if overlapping:
        for existing in overlapping:
            merged_urls |= _snapshot_urls(existing)
        # Choose surviving ID by earliest cache insertion order (immune to saved_at clock skew / refreshes).
        fallback_order = meta.next_seq
        overlapping_by_insert = sorted(
            overlapping,
            key=lambda s: (meta.insert_order.get(s.job_id, fallback_order), s.job_id),
        )
        effective_job_id = overlapping_by_insert[0].job_id
        # overlapping is sorted newest saved_at first; retain newest JD payload on out-of-order writes.
        freshest_existing = overlapping[0]
        existing_ts = parse_datetime(freshest_existing.saved_at) or _MIN_UTC
        base_snapshot = freshest_existing if incoming_ts < existing_ts else snapshot
    else:
        base_snapshot = snapshot

    merged_alternates = tuple(sorted(merged_urls - {base_snapshot.url}))
    if preserve_target_override is not None:
        effective_apply_url, effective_explicit, selected_apply_ts = preserve_target_override
    else:
        effective_apply_url, effective_explicit, selected_apply_ts = _select_apply_target(
            snapshot,
            overlapping,
            base_snapshot.url,
            merged_alternates,
            meta,
        )
    if apply_observed_at is not None:
        selected_apply_ts = apply_observed_at

    effective_ats = detect_ats_platform(base_snapshot.url, effective_apply_url)
    effective_snapshot = base_snapshot.model_copy(
        update={
            "job_id": effective_job_id,
            "alternate_urls": merged_alternates,
            "apply_url": effective_apply_url,
            "apply_url_explicit": bool(effective_apply_url and effective_explicit),
            "ats_platform": effective_ats,
        }
    )

    path = _snapshot_path(effective_snapshot.job_id, directory)
    if path is None:
        raise ValueError(f"invalid snapshot job_id: {effective_snapshot.job_id!r}")
    payload = (
        json.dumps(effective_snapshot.model_dump(mode="json"), indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )

    superseded_ids = {existing.job_id for existing in overlapping if existing.job_id != effective_job_id}
    alias_ids = set(superseded_ids)
    for extra_id in (snapshot.job_id, *extra_alias_ids):
        if extra_id != effective_job_id and SAFE_JOB_ID_RE.fullmatch(extra_id):
            alias_ids.add(extra_id)

    if effective_job_id not in meta.insert_order:
        meta.insert_order[effective_job_id] = meta.next_seq
        meta.next_seq += 1
    if selected_apply_ts is not None:
        meta.apply_updated_at[effective_job_id] = selected_apply_ts
    meta.aliases.pop(effective_job_id, None)
    for old_id in alias_ids:
        meta.aliases[old_id] = effective_job_id
    for old_id in superseded_ids:
        meta.insert_order.pop(old_id, None)
        meta.apply_updated_at.pop(old_id, None)
    for key, target in list(meta.aliases.items()):
        if target in superseded_ids or target == key:
            if key == effective_job_id:
                meta.aliases.pop(key, None)
            else:
                meta.aliases[key] = effective_job_id

    meta_changed = (
        meta.aliases != prev_meta.aliases
        or meta.insert_order != prev_meta.insert_order
        or meta.apply_updated_at != prev_meta.apply_updated_at
        or meta.next_seq != prev_meta.next_seq
    )
    if not meta_changed and not superseded_ids:
        return atomic_write_text(path, payload, on_replaced=fsync_directory)

    # Single-commit-point recoverable merge: stage payload durably, commit via .cache_meta.json, then finalize.
    staged_name = f".{effective_job_id}.staged.json"
    staged_path = directory / staged_name
    atomic_write_text(staged_path, payload, on_replaced=fsync_directory)
    meta.pending_commit = _PendingCommit(
        job_id=effective_job_id,
        staged_name=staged_name,
        superseded=tuple(sorted(superseded_ids)),
    )
    try:
        _save_meta_unlocked(directory, meta)
    except BaseException:
        # Only remove the staged payload if we can confirm the journal commit did NOT land on disk.
        try:
            committed = _load_meta_unlocked(directory, strict=True).pending_commit
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            committed = meta.pending_commit
        if committed is None or committed.staged_name != staged_name:
            staged_path.unlink(missing_ok=True)
        raise

    _finish_pending_commit_unlocked(directory, meta)
    return path


def save_posting_snapshot(snapshot: PostingSnapshot, postings_dir: Path) -> Path:
    """Atomically write a PostingSnapshot JSON file, reusing earliest-cached job_id and newest payload."""
    directory = Path(postings_dir)
    if _snapshot_path(snapshot.job_id, directory) is None:
        raise ValueError(f"invalid snapshot job_id: {snapshot.job_id!r}")

    with interprocess_lock(_lock_path(directory)):
        return _save_snapshot_unlocked(snapshot, directory)


def reconcile_or_backfill_snapshot(snapshot: PostingSnapshot, postings_dir: Path) -> PostingSnapshot | None:
    """Under one lock: backfill if uncached, else merge aliases/apply target/missing score without clobbering payload."""
    directory = Path(postings_dir)
    if _snapshot_path(snapshot.job_id, directory) is None:
        raise ValueError(f"invalid snapshot job_id: {snapshot.job_id!r}")
    incoming_urls = _snapshot_urls(snapshot)

    with interprocess_lock(_lock_path(directory)):
        meta = _load_meta_unlocked(directory)
        _finish_pending_commit_unlocked(directory, meta)
        existing_snapshots = _list_snapshots_unlocked(directory, meta=meta)
        matches = [snap for snap in existing_snapshots if _snapshot_urls(snap) & incoming_urls]
        if not matches:
            _save_snapshot_unlocked(snapshot, directory)
            return _load_snapshot_unlocked(snapshot.job_id, directory)

        # Retain freshest cached JD payload and score; select application target independently by freshness.
        freshest = matches[0]
        merged_urls = set(incoming_urls)
        for snap in matches:
            merged_urls |= _snapshot_urls(snap)
        merged_alternates = tuple(sorted(merged_urls - {freshest.url}))

        effective_apply, effective_explicit, selected_apply_ts = _select_apply_target(
            snapshot,
            matches,
            freshest.url,
            merged_alternates,
            meta,
        )
        effective_ats = detect_ats_platform(freshest.url, effective_apply)
        effective_score = freshest.score if freshest.score is not None else snapshot.score
        needs_alias = snapshot.job_id != freshest.job_id and meta.aliases.get(snapshot.job_id) != freshest.job_id
        prev_apply_ts = meta.apply_updated_at.get(freshest.job_id)
        needs_apply_ts = selected_apply_ts is not None and selected_apply_ts != prev_apply_ts

        if (
            len(matches) == 1
            and not needs_alias
            and not needs_apply_ts
            and merged_alternates == freshest.alternate_urls
            and effective_apply == freshest.apply_url
            and effective_explicit == freshest.apply_url_explicit
            and effective_ats == freshest.ats_platform
            and effective_score == freshest.score
        ):
            return freshest

        updated = freshest.model_copy(
            update={
                "alternate_urls": merged_alternates,
                "apply_url": effective_apply,
                "apply_url_explicit": bool(effective_apply and effective_explicit),
                "ats_platform": effective_ats,
                "score": effective_score,
            }
        )
        _save_snapshot_unlocked(
            updated,
            directory,
            extra_alias_ids=(snapshot.job_id,),
            preserve_target_override=(effective_apply, effective_explicit, selected_apply_ts),
        )
        return _load_snapshot_unlocked(updated.job_id, directory)


def _read_snapshot_file(path: Path) -> PostingSnapshot | None:
    if not path.is_file():
        return None
    try:
        return PostingSnapshot.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError):
        return None


def _load_snapshot_unlocked(
    cleaned_job_id: str,
    directory: Path,
    meta: _CacheMeta | None = None,
) -> PostingSnapshot | None:
    effective_meta = meta if meta is not None else _load_meta_unlocked(directory)
    _finish_pending_commit_unlocked(directory, effective_meta)
    # Follow committed alias redirects first so a leftover superseded file is never returned.
    target_id = effective_meta.aliases.get(cleaned_job_id)
    if target_id and target_id != cleaned_job_id:
        target_path = _snapshot_path(target_id, directory)
        if target_path is not None:
            redirected = _read_snapshot_file(target_path)
            if redirected is not None and redirected.job_id == target_id:
                return redirected
    path = _snapshot_path(cleaned_job_id, directory)
    if path is None:
        return None
    snap = _read_snapshot_file(path)
    if snap is not None and snap.job_id == cleaned_job_id:
        return snap
    return None


def load_posting_snapshot(job_id: str, postings_dir: Path) -> PostingSnapshot | None:
    """Load a cached PostingSnapshot by job_id (following alias redirects under lock), returning None if absent."""
    cleaned = job_id.strip() if isinstance(job_id, str) else ""
    if not SAFE_JOB_ID_RE.fullmatch(cleaned):
        return None
    directory = Path(postings_dir)
    if not directory.is_dir():
        return None
    with interprocess_lock(_lock_path(directory)):
        return _load_snapshot_unlocked(cleaned, directory)


def list_posting_snapshots(postings_dir: Path) -> list[PostingSnapshot]:
    """Return all valid PostingSnapshot records in postings_dir, newest saved_at first."""
    directory = Path(postings_dir)
    if not directory.is_dir():
        return []
    with interprocess_lock(_lock_path(directory)):
        return _list_snapshots_unlocked(directory)


def load_posting_by_url(url: str, postings_dir: Path) -> PostingSnapshot | None:
    """Load the freshest cached PostingSnapshot matching canonical URL or alternate_urls."""
    canonical = canonicalize_url(url)
    if not canonical:
        return None
    directory = Path(postings_dir)
    if not directory.is_dir():
        return None
    with interprocess_lock(_lock_path(directory)):
        matches = [
            snap
            for snap in _list_snapshots_unlocked(directory)
            if canonical in _snapshot_urls(snap)
        ]
        if matches:
            return matches[0]
        return _load_snapshot_unlocked(job_id_for_url(canonical), directory)
