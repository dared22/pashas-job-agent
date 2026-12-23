"""Deterministic job ID derivation, ATS platform detection, and crash-safe JD snapshot cache."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import ValidationError

from job_crawler._common import atomic_write_text, ensure_utc, fsync_directory, interprocess_lock
from job_crawler.models import SAFE_JOB_ID_RE, ATSPlatform, PostingSnapshot, VerifiedCandidate
from job_crawler.pipeline.normalize import (
    candidate_to_dict,
    canonicalize_date_value,
    canonicalize_url,
    clean_text,
    parse_datetime,
    safe_country,
    validate_http_url,
)

_LOGGER = logging.getLogger(__name__)
_MIN_UTC = datetime.min.replace(tzinfo=timezone.utc)
_GREENHOUSE_HOSTS = frozenset(
    {
        "boards.greenhouse.io",
        "job-boards.greenhouse.io",
        "boards.eu.greenhouse.io",
        "job-boards.eu.greenhouse.io",
    }
)
_DIRECT_ATS_PLATFORMS = frozenset({"greenhouse", "lever", "ashby", "workday"})


def _extract_http_host(raw_url: str | None) -> str:
    if not raw_url or not isinstance(raw_url, str):
        return ""
    try:
        p = urlsplit(raw_url.strip())
    except ValueError:
        return ""
    return (p.hostname or "").lower().rstrip(".") if p.scheme.lower() in {"http", "https"} else ""


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def _platform_for_url(raw_url: str | None) -> ATSPlatform:
    if not (host := _extract_http_host(raw_url)):
        return "custom"
    if host in _GREENHOUSE_HOSTS or host.endswith(
        (".boards.greenhouse.io", ".job-boards.greenhouse.io")
    ):
        return "greenhouse"
    if host in {"jobs.lever.co", "jobs.eu.lever.co"}:
        return "lever"
    if host in {"jobs.ashbyhq.com", "jobs.eu.ashbyhq.com"}:
        return "ashby"
    if _host_matches(host, "myworkdayjobs.com") or _host_matches(host, "myworkdaysite.com"):
        return "workday"
    if _host_matches(host, "finn.no"):
        return "finn"
    return "bindeleddet" if _host_matches(host, "bindeleddet.no") else "custom"


def job_id_for_url(url: str) -> str:
    if not (canonical := canonicalize_url(url)):
        raise ValueError(f"cannot derive job_id from invalid URL: {url!r}")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def detect_ats_platform(url: str, apply_url: str | None = None) -> ATSPlatform:
    return next(
        (p for u in (apply_url, url) if u and (p := _platform_for_url(u)) != "custom"), "custom"
    )


def _has_routing_info(raw_url: str, canonical_url: str) -> bool:
    if raw_url == canonical_url:
        return False
    try:
        rp, cp = urlsplit(raw_url), urlsplit(canonical_url)
        return bool(rp.fragment) or rp.port is not None or rp.query != cp.query
    except ValueError:
        return False


def _clean_alternate_urls(
    raw_urls: object, primary_url: str
) -> tuple[tuple[str, ...], dict[str, str]]:
    if not isinstance(raw_urls, (list, tuple, set)):
        return (), {}
    raw_by_can: dict[str, str] = {}
    for item in raw_urls:
        if (
            (val := validate_http_url(item))
            and (can := canonicalize_url(val))
            and can != primary_url
        ):
            if (prev := raw_by_can.get(can)) is None or (
                not _has_routing_info(prev, can) and _has_routing_info(val, can)
            ):
                raw_by_can[can] = val
    return tuple(sorted(raw_by_can)), raw_by_can


def _resolve_apply_url(primary_url: str, alternate_urls: tuple[str, ...]) -> str | None:
    if not alternate_urls:
        return None
    if apply_links := [
        a for a in alternate_urls if urlsplit(a).path.rstrip("/").lower().endswith("/apply")
    ]:
        return next(
            (a for a in apply_links if _platform_for_url(a) in _DIRECT_ATS_PLATFORMS),
            apply_links[0],
        )
    if _platform_for_url(primary_url) not in _DIRECT_ATS_PLATFORMS:
        if direct := next(
            (a for a in alternate_urls if _platform_for_url(a) in _DIRECT_ATS_PLATFORMS), None
        ):
            return direct
    if _host_matches(_extract_http_host(primary_url), "linkedin.com"):
        return next(
            (a for a in alternate_urls if not _host_matches(_extract_http_host(a), "linkedin.com")),
            None,
        )
    return None


def snapshot_from_candidate(
    candidate: VerifiedCandidate | Mapping[str, Any],
    *,
    now: datetime | None = None,
    current_alternate_urls: Sequence[str] | None = None,
) -> PostingSnapshot:
    raw = candidate_to_dict(candidate)
    if not (canonical_url := canonicalize_url(clean_text(raw.get("url")))):
        raise ValueError(f"candidate is missing a valid HTTP(S) URL: {raw.get('url')!r}")
    if not (title := clean_text(raw.get("title"))):
        raise ValueError(f"candidate is missing a non-empty title for {canonical_url!r}")
    alt_urls, raw_alt_map = _clean_alternate_urls(raw.get("alternate_urls"), canonical_url)
    explicit_apply = validate_http_url(raw.get("apply_url"))
    infer_alts, infer_map = (
        _clean_alternate_urls(current_alternate_urls, canonical_url)
        if current_alternate_urls is not None
        else (alt_urls, raw_alt_map)
    )
    inferred = _resolve_apply_url(canonical_url, infer_alts)
    apply_url = explicit_apply or (infer_map.get(inferred, inferred) if inferred else None)
    raw_score, raw_skills, basis = (
        raw.get("score"),
        raw.get("skills"),
        raw.get("compensation_basis"),
    )
    return PostingSnapshot(
        job_id=job_id_for_url(canonical_url),
        url=canonical_url,
        alternate_urls=alt_urls,
        apply_url=apply_url,
        apply_url_explicit=bool(explicit_apply and apply_url),
        ats_platform=detect_ats_platform(canonical_url, apply_url),
        title=title,
        company=clean_text(raw.get("company")),
        location=clean_text(raw.get("location")),
        country=safe_country(raw.get("country")),
        lane=clean_text(raw.get("lane")) or None,
        seniority=clean_text(raw.get("seniority")) or None,
        score=int(raw_score)
        if isinstance(raw_score, int) and not isinstance(raw_score, bool)
        else None,
        description=str(raw.get("description") or "").strip(),
        requirements=str(raw.get("requirements") or "").strip(),
        skills=tuple(dict.fromkeys(c for x in raw_skills if (c := clean_text(x))))
        if isinstance(raw_skills, (list, tuple))
        else (),
        posted_at=canonicalize_date_value(raw.get("posted_at")) or None,
        deadline=canonicalize_date_value(raw.get("deadline")) or None,
        rolling=raw.get("rolling") if isinstance(raw.get("rolling"), bool) else None,
        work_authorization=clean_text(raw.get("work_authorization")) or None,
        language_requirement=clean_text(raw.get("language_requirement")) or None,
        compensation=clean_text(raw.get("compensation")) or None,
        compensation_basis=basis
        if isinstance(basis, str) and basis in {"employer_disclosed", "estimate"}
        else None,
        why=clean_text(raw.get("why") or raw.get("fit_reason")) or None,
        source=clean_text(raw.get("source")) or None,
        source_id=clean_text(raw.get("source_id")) or None,
        saved_at=ensure_utc(now).isoformat(),
    )


def _is_safe_id(val: object) -> bool:
    return isinstance(val, str) and bool(SAFE_JOB_ID_RE.fullmatch(val))


def _snapshot_path(job_id: str, postings_dir: Path) -> Path | None:
    cleaned = job_id.strip() if isinstance(job_id, str) else ""
    return Path(postings_dir) / f"{cleaned}.json" if SAFE_JOB_ID_RE.fullmatch(cleaned) else None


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


def _prefer_routed_url(
    canonical_target: str | None, sources: Sequence[PostingSnapshot]
) -> str | None:
    if not canonical_target:
        return None
    fallback: str | None = None
    for s in sources:
        if s.apply_url and canonicalize_url(s.apply_url) == canonical_target:
            if _has_routing_info(s.apply_url, canonical_target):
                return s.apply_url
            fallback = fallback or s.apply_url
    return fallback or canonical_target


def _load_meta_unlocked(postings_dir: Path, *, strict: bool = True) -> _CacheMeta:
    path = Path(postings_dir) / ".cache_meta.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _CacheMeta()
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        if strict:
            raise
        return _CacheMeta()
    if not isinstance(data, dict):
        if strict:
            raise ValueError(f"corrupt cache metadata in {path}")
        return _CacheMeta()
    meta = _CacheMeta()
    if isinstance(raw := data.get("aliases"), dict):
        meta.aliases = {
            k: v for k, v in raw.items() if _is_safe_id(k) and _is_safe_id(v) and k != v
        }
    if isinstance(raw := data.get("insert_order"), dict):
        meta.insert_order = {
            k: v
            for k, v in raw.items()
            if _is_safe_id(k) and isinstance(v, int) and not isinstance(v, bool) and v > 0
        }
    max_order, raw_next = max(meta.insert_order.values(), default=0), data.get("next_seq")
    meta.next_seq = (
        raw_next
        if (isinstance(raw_next, int) and not isinstance(raw_next, bool) and raw_next > max_order)
        else max_order + 1
    )
    if isinstance(raw := data.get("apply_updated_at"), dict):
        meta.apply_updated_at = {
            k: v.strip()
            for k, v in raw.items()
            if _is_safe_id(k) and isinstance(v, str) and v.strip()
        }
    if isinstance(rp := data.get("pending_commit"), dict):
        p_id, p_staged, p_sup = rp.get("job_id"), rp.get("staged_name"), rp.get("superseded", [])
        if _is_safe_id(p_id) and p_staged == f".{p_id}.staged.json" and isinstance(p_sup, list):
            meta.pending_commit = _PendingCommit(
                p_id, p_staged, tuple(s for s in p_sup if _is_safe_id(s) and s != p_id)
            )
    return meta


def _save_meta_unlocked(postings_dir: Path, meta: _CacheMeta) -> None:
    payload: dict[str, Any] = {
        "aliases": dict(sorted(meta.aliases.items())),
        "insert_order": dict(sorted(meta.insert_order.items())),
        "next_seq": meta.next_seq,
    }
    if meta.apply_updated_at:
        payload["apply_updated_at"] = dict(sorted(meta.apply_updated_at.items()))
    if (pc := meta.pending_commit) is not None:
        payload["pending_commit"] = {
            "job_id": pc.job_id,
            "staged_name": pc.staged_name,
            "superseded": list(pc.superseded),
        }
    atomic_write_text(
        Path(postings_dir) / ".cache_meta.json",
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        on_replaced=fsync_directory,
    )


def _finish_pending_commit_unlocked(directory: Path, meta: _CacheMeta) -> None:
    if (pending := meta.pending_commit) is None:
        return
    if (target_path := _snapshot_path(pending.job_id, directory)) is not None:
        try:
            os.replace(directory / pending.staged_name, target_path)
        except FileNotFoundError:
            pass
        else:
            fsync_directory(directory.resolve())
    for old_id in set(pending.superseded) | set(meta.aliases):
        if old_id != pending.job_id and (stale_path := _snapshot_path(old_id, directory)):
            stale_path.unlink(missing_ok=True)
    meta.pending_commit = None
    _save_meta_unlocked(directory, meta)


def _read_snapshot_file(path: Path) -> PostingSnapshot | None:
    if not path.is_file():
        return None
    try:
        return PostingSnapshot.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError):
        return None


def _snapshot_urls(snapshot: PostingSnapshot) -> set[str]:
    return {
        c for raw in (snapshot.url, *snapshot.alternate_urls) if (c := canonicalize_url(raw))
    } | ({snapshot.url} if snapshot.url else set())


def _list_snapshots_unlocked(
    directory: Path, meta: _CacheMeta | None = None
) -> list[PostingSnapshot]:
    if not directory.is_dir():
        return []
    eff_meta = meta if meta is not None else _load_meta_unlocked(directory)
    _finish_pending_commit_unlocked(directory, eff_meta)
    snaps = [
        s
        for p in sorted(directory.glob("*.json"))
        if not p.name.startswith(".")
        and p.stem not in eff_meta.aliases
        and (s := _read_snapshot_file(p))
    ]
    snaps.sort(key=lambda s: (parse_datetime(s.saved_at) or _MIN_UTC, s.job_id), reverse=True)
    return snaps


def _select_apply_target(
    incoming: PostingSnapshot,
    existing: Sequence[PostingSnapshot],
    base_url: str,
    merged_alts: tuple[str, ...],
    meta: _CacheMeta,
) -> tuple[str | None, bool, str | None]:
    targets = sorted(
        (
            (
                parse_datetime(ts := (meta.apply_updated_at.get(s.job_id) or s.saved_at))
                or _MIN_UTC,
                s.apply_url_explicit,
                _platform_for_url(s.apply_url) in _DIRECT_ATS_PLATFORMS,
                s.job_id,
                s.apply_url,
                ts,
            )
            for s in existing
            if s.apply_url
        ),
        key=lambda x: x[:4],
        reverse=True,
    )
    all_sources = (incoming, *existing)
    if not targets:
        if incoming.apply_url:
            return incoming.apply_url, incoming.apply_url_explicit, incoming.saved_at
        inferred = _prefer_routed_url(_resolve_apply_url(base_url, merged_alts), all_sources)
        return inferred, False, (incoming.saved_at if inferred else None)
    best_ts, best_exp, best_ats, _, best_url, best_ts_str = targets[0]
    if not incoming.apply_url or (parse_datetime(incoming.saved_at) or _MIN_UTC) < best_ts:
        return best_url, best_exp, best_ts_str
    if incoming.apply_url_explicit:
        return incoming.apply_url, True, incoming.saved_at
    inc_can, best_can = canonicalize_url(incoming.apply_url), canonicalize_url(best_url)
    if inc_can and inc_can == best_can:
        return _prefer_routed_url(inc_can, all_sources), best_exp, incoming.saved_at
    if _platform_for_url(incoming.apply_url) in _DIRECT_ATS_PLATFORMS and not best_exp:
        return _prefer_routed_url(inc_can, all_sources), False, incoming.saved_at
    if best_exp or best_ats:
        return best_url, best_exp, best_ts_str
    return _prefer_routed_url(inc_can, all_sources), False, incoming.saved_at


def _save_snapshot_unlocked(
    snapshot: PostingSnapshot,
    directory: Path,
    *,
    extra_alias_ids: tuple[str, ...] = (),
    preserve_target_override: tuple[str | None, bool, str | None] | None = None,
) -> Path:
    meta = _load_meta_unlocked(directory)
    _finish_pending_commit_unlocked(directory, meta)
    prev_state = (
        dict(meta.aliases),
        dict(meta.insert_order),
        dict(meta.apply_updated_at),
        meta.next_seq,
    )
    incoming_urls, aliased_target = _snapshot_urls(snapshot), meta.aliases.get(snapshot.job_id)
    overlapping = [
        s
        for s in _list_snapshots_unlocked(directory, meta=meta)
        if s.job_id in {snapshot.job_id, aliased_target} or bool(_snapshot_urls(s) & incoming_urls)
    ]
    merged_urls = set(incoming_urls).union(*(_snapshot_urls(s) for s in overlapping))
    if overlapping:
        eff_id = min(
            overlapping, key=lambda s: (meta.insert_order.get(s.job_id, meta.next_seq), s.job_id)
        ).job_id
        freshest = overlapping[0]
        base = (
            freshest
            if (parse_datetime(snapshot.saved_at) or _MIN_UTC)
            < (parse_datetime(freshest.saved_at) or _MIN_UTC)
            else snapshot
        )
    else:
        eff_id, base = snapshot.job_id, snapshot

    merged_alts = tuple(sorted(merged_urls - {base.url}))
    eff_apply, eff_exp, sel_ts = preserve_target_override or _select_apply_target(
        snapshot, overlapping, base.url, merged_alts, meta
    )
    eff_snap = base.model_copy(
        update={
            "job_id": eff_id,
            "alternate_urls": merged_alts,
            "apply_url": eff_apply,
            "apply_url_explicit": bool(eff_apply and eff_exp),
            "ats_platform": detect_ats_platform(base.url, eff_apply),
        }
    )
    if (path := _snapshot_path(eff_snap.job_id, directory)) is None:
        raise ValueError(f"invalid snapshot job_id: {eff_snap.job_id!r}")
    payload = (
        json.dumps(eff_snap.model_dump(mode="json"), indent=2, ensure_ascii=False, sort_keys=True)
        + "\n"
    )

    superseded = {s.job_id for s in overlapping if s.job_id != eff_id}
    if eff_id not in meta.insert_order:
        meta.insert_order[eff_id] = meta.next_seq
        meta.next_seq += 1
    if sel_ts is not None:
        meta.apply_updated_at[eff_id] = sel_ts
    meta.aliases.pop(eff_id, None)
    for old_id in superseded | {
        i for i in (snapshot.job_id, *extra_alias_ids) if i != eff_id and _is_safe_id(i)
    }:
        meta.aliases[old_id] = eff_id
    for old_id in superseded:
        meta.insert_order.pop(old_id, None)
        meta.apply_updated_at.pop(old_id, None)
    for k, target in list(meta.aliases.items()):
        if target in superseded or target == k:
            meta.aliases.pop(k, None) if k == eff_id else meta.aliases.__setitem__(k, eff_id)

    if (
        meta.aliases,
        meta.insert_order,
        meta.apply_updated_at,
        meta.next_seq,
    ) == prev_state and not superseded:
        return atomic_write_text(path, payload, on_replaced=fsync_directory)

    staged_name = f".{eff_id}.staged.json"
    staged_path = directory / staged_name
    atomic_write_text(staged_path, payload, on_replaced=fsync_directory)
    meta.pending_commit = _PendingCommit(eff_id, staged_name, tuple(sorted(superseded)))
    try:
        _save_meta_unlocked(directory, meta)
    except BaseException:
        try:
            committed = _load_meta_unlocked(directory, strict=True).pending_commit
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            committed = meta.pending_commit
        if committed is None or committed.staged_name != staged_name:
            staged_path.unlink(missing_ok=True)
        raise
    _finish_pending_commit_unlocked(directory, meta)
    return path


def _load_snapshot_unlocked(
    cleaned_job_id: str, directory: Path, meta: _CacheMeta | None = None
) -> PostingSnapshot | None:
    eff_meta = meta if meta is not None else _load_meta_unlocked(directory)
    _finish_pending_commit_unlocked(directory, eff_meta)
    for cid in (eff_meta.aliases.get(cleaned_job_id), cleaned_job_id):
        if (
            cid
            and (path := _snapshot_path(cid, directory))
            and (snap := _read_snapshot_file(path)) is not None
            and snap.job_id == cid
        ):
            return snap
    return None


def save_posting_snapshot(snapshot: PostingSnapshot, postings_dir: Path) -> Path:
    directory = Path(postings_dir)
    if _snapshot_path(snapshot.job_id, directory) is None:
        raise ValueError(f"invalid snapshot job_id: {snapshot.job_id!r}")
    with interprocess_lock(directory / ".postings.lock"):
        return _save_snapshot_unlocked(snapshot, directory)


def reconcile_or_backfill_snapshot(
    snapshot: PostingSnapshot, postings_dir: Path
) -> PostingSnapshot | None:
    directory = Path(postings_dir)
    if _snapshot_path(snapshot.job_id, directory) is None:
        raise ValueError(f"invalid snapshot job_id: {snapshot.job_id!r}")
    incoming_urls = _snapshot_urls(snapshot)
    with interprocess_lock(directory / ".postings.lock"):
        meta = _load_meta_unlocked(directory)
        _finish_pending_commit_unlocked(directory, meta)
        matches = [
            s
            for s in _list_snapshots_unlocked(directory, meta=meta)
            if _snapshot_urls(s) & incoming_urls
        ]
        if not matches:
            _save_snapshot_unlocked(snapshot, directory)
            return _load_snapshot_unlocked(snapshot.job_id, directory)
        freshest = matches[0]
        merged_alts = tuple(
            sorted(set(incoming_urls).union(*(_snapshot_urls(s) for s in matches)) - {freshest.url})
        )
        eff_apply, eff_exp, sel_ts = _select_apply_target(
            snapshot, matches, freshest.url, merged_alts, meta
        )
        eff_ats, eff_score = (
            detect_ats_platform(freshest.url, eff_apply),
            (freshest.score if freshest.score is not None else snapshot.score),
        )
        if (
            len(matches) == 1
            and (
                snapshot.job_id == freshest.job_id
                or meta.aliases.get(snapshot.job_id) == freshest.job_id
            )
            and (sel_ts is None or sel_ts == meta.apply_updated_at.get(freshest.job_id))
            and (merged_alts, eff_apply, eff_exp, eff_ats, eff_score)
            == (
                freshest.alternate_urls,
                freshest.apply_url,
                freshest.apply_url_explicit,
                freshest.ats_platform,
                freshest.score,
            )
        ):
            return freshest
        updated = freshest.model_copy(
            update={
                "alternate_urls": merged_alts,
                "apply_url": eff_apply,
                "apply_url_explicit": bool(eff_apply and eff_exp),
                "ats_platform": eff_ats,
                "score": eff_score,
            }
        )
        _save_snapshot_unlocked(
            updated,
            directory,
            extra_alias_ids=(snapshot.job_id,),
            preserve_target_override=(eff_apply, eff_exp, sel_ts),
        )
        return _load_snapshot_unlocked(updated.job_id, directory)


def load_posting_snapshot(job_id: str, postings_dir: Path) -> PostingSnapshot | None:
    cleaned, directory = (job_id.strip() if isinstance(job_id, str) else ""), Path(postings_dir)
    if not SAFE_JOB_ID_RE.fullmatch(cleaned) or not directory.is_dir():
        return None
    with interprocess_lock(directory / ".postings.lock"):
        return _load_snapshot_unlocked(cleaned, directory)


def list_posting_snapshots(postings_dir: Path) -> list[PostingSnapshot]:
    directory = Path(postings_dir)
    if not directory.is_dir():
        return []
    with interprocess_lock(directory / ".postings.lock"):
        return _list_snapshots_unlocked(directory)


def load_posting_by_url(url: str, postings_dir: Path) -> PostingSnapshot | None:
    canonical, directory = canonicalize_url(url), Path(postings_dir)
    if not canonical or not directory.is_dir():
        return None
    with interprocess_lock(directory / ".postings.lock"):
        matches = [s for s in _list_snapshots_unlocked(directory) if canonical in _snapshot_urls(s)]
        return (
            matches[0] if matches else _load_snapshot_unlocked(job_id_for_url(canonical), directory)
        )


def persist_posting_snapshots(
    eligible: Sequence[Mapping[str, Any]],
    processed: Sequence[Mapping[str, Any]],
    ledger: Mapping[str, Any],
    postings_dir: Path,
    now: datetime,
    *,
    raw_candidates: Sequence[VerifiedCandidate | Mapping[str, Any]] = (),
    save_fn: Callable[[PostingSnapshot, Path], Path] = save_posting_snapshot,
    previous_record_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]]
    | None = None,
) -> None:
    """Best-effort snapshot cache update for eligible and ledger-suppressed candidates."""
    raw_by_can: dict[str, str] = {}
    explicit_apply_by_url: dict[str, tuple[int, int, str]] = {}
    observed_by_url: dict[str, list[str]] = {}
    for item in raw_candidates:
        if isinstance(item, VerifiedCandidate):
            urls, raw_apply, desc_len = (
                [item.url, *item.alternate_urls],
                None,
                len(item.description),
            )
        elif isinstance(item, Mapping):
            alts = item.get("alternate_urls")
            urls, raw_apply, desc_len = (
                [item.get("url"), *(alts if isinstance(alts, (list, tuple)) else ())],
                item.get("apply_url"),
                len(clean_text(item.get("description"))),
            )
        else:
            continue
        item_cans, item_vals = [], []
        for raw in urls:
            if (val := validate_http_url(raw)) and (can := canonicalize_url(val)):
                item_cans.append(can)
                item_vals.append(val)
                if (prev := raw_by_can.get(can)) is None or (
                    not _has_routing_info(prev, can) and _has_routing_info(val, can)
                ):
                    raw_by_can[can] = val
        for can in item_cans:
            observed_by_url.setdefault(can, []).extend(item_vals)
        if val_apply := validate_http_url(raw_apply):
            entry = (
                int(_platform_for_url(val_apply) in _DIRECT_ATS_PLATFORMS),
                desc_len,
                val_apply,
            )
            for can in item_cans:
                if (prev_e := explicit_apply_by_url.get(can)) is None or entry[:2] > prev_e[:2]:
                    explicit_apply_by_url[can] = entry

    def _restore_and_write(
        cand: Mapping[str, Any],
        writer: Callable[[PostingSnapshot, Path], Any],
        *,
        backfill_score: bool = False,
    ) -> None:
        try:
            enriched = dict(cand)
            cans = [c] if (c := canonicalize_url(str(cand.get("url") or ""))) else []
            if isinstance(raw_alts := cand.get("alternate_urls"), (list, tuple)):
                restored = []
                for u in raw_alts:
                    if isinstance(u, str) and (c := canonicalize_url(u)):
                        cans.append(c)
                        restored.append(raw_by_can.get(c, u))
                    else:
                        restored.append(u)
                enriched["alternate_urls"] = restored
            if not validate_http_url(enriched.get("apply_url")) and (
                ms := [explicit_apply_by_url[c] for c in cans if c in explicit_apply_by_url]
            ):
                enriched["apply_url"] = max(ms, key=lambda e: e[:2])[2]
            if backfill_score and not (
                isinstance(cand.get("score"), int) and not isinstance(cand.get("score"), bool)
            ):
                ledger_jobs = ledger.get("jobs") if isinstance(ledger.get("jobs"), Mapping) else {}
                for rec in (
                    ledger_jobs.get(str(cand.get("url") or "")),
                    previous_record_fn(cand, ledger) if previous_record_fn else None,
                ):
                    if (
                        isinstance(rec, Mapping)
                        and isinstance(ps := rec.get("score"), int)
                        and not isinstance(ps, bool)
                    ):
                        enriched["score"] = ps
                        break
            observed = [u for c in cans for u in observed_by_url.get(c, ())]
            writer(
                snapshot_from_candidate(enriched, now=now, current_alternate_urls=observed),
                postings_dir,
            )
        except (ValueError, TypeError, OSError, ValidationError) as exc:
            _LOGGER.warning("failed to persist posting snapshot for %r: %s", cand.get("url"), exc)

    attempted: set[str] = set()
    for cand in eligible:
        if raw_url := str(cand.get("url") or ""):
            attempted.add(raw_url)
        _restore_and_write(cand, save_fn)
    for cand in processed:
        raw_url = str(cand.get("url") or "")
        if (
            cand.get("status") in {"pending_delivery", "reported"}
            and cand.get("evidence_verified") is not False
            and cand.get("open") is not False
            and raw_url
            and raw_url not in attempted
        ):
            _restore_and_write(cand, reconcile_or_backfill_snapshot, backfill_score=True)
