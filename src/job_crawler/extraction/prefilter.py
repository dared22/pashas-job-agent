"""Stage A deterministic pre-filtering, URL canonicalization, and ledger suppression."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

from job_crawler._common import ensure_utc
from job_crawler.models.profile import CandidateProfile, _FrozenModel
from job_crawler.models.source import RawLead
from job_crawler.sources._utils import TRACKING_QUERY_PARAMS, clean_text, infer_country, parse_iso_datetime, try_normalize_country

SUPPRESSED_LEDGER_STATUSES = frozenset({"reported", "legacy_seen", "pending_delivery"})
_TRANSIENT_REJECTION_REASONS = frozenset({"unverified_evidence"})
_STATUS_PRIO = {"pending_delivery": 3, "reported": 2, "legacy_seen": 1, "rejected": 0}
_DATE_ONLY_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_FINN_TZ = ZoneInfo("Europe/Oslo")
_SENIOR_TITLE_RE = re.compile(r"(?<!\w)(?:senior|sr\.?|staff|principal|lead|director|head|vp|vice\s+president|chief)(?!\w)", re.IGNORECASE)
_EMPLOYER_SUFFIX_RE = re.compile(r"\s+(?:inc|ltd|limited|llc|plc|ag|asa|as|bv|b v|sa|s a)$")


class LedgerEntryState(_FrozenModel):
    status: str
    content_hash: str | None = None
    source_content_hash: str | None = None
    rejection_reason: str | None = None


class PrefilterResult(_FrozenModel):
    shortlist: tuple[RawLead, ...] = ()
    input_count: int = 0
    invalid_url_count: int = 0
    deduplicated_count: int = 0
    suppressed_count: int = 0
    filtered_stale_count: int = 0
    filtered_country_count: int = 0
    filtered_senior_count: int = 0
    filtered_keyword_count: int = 0
    relaxed_keyword_count: int = 0
    truncated_count: int = 0


def effective_extraction_limit(profile: CandidateProfile, max_extractions: int | None = None) -> int:
    ceiling = max(0, profile.limits.max_llm_extractions)
    return ceiling if max_extractions is None else min(ceiling, max(0, max_extractions))


def canonicalize_url(raw_url: str) -> str:
    """Canonicalize an http/https job URL for deduplication and ledger lookup."""
    if not isinstance(raw_url, str) or not (stripped := raw_url.strip()) or any(ch.isspace() or ord(ch) < 32 for ch in stripped):
        return ""
    try:
        parts = urlsplit(stripped)
        port = parts.port
    except ValueError:
        return ""
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not (host := (parts.hostname or "").lower()):
        return ""
    host = host[4:] if host.startswith("www.") else host
    base_host = f"[{host}]" if ":" in host else host
    netloc = f"{base_host}:{port}" if port is not None and (scheme, port) not in {("http", 80), ("https", 443)} else base_host
    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/") or "/"

    if host == "finn.no":
        m = re.search(r"/(?:job/ad|fulltime/ad\.html)/(\d+)", path)
        if job_id := (m.group(1) if m else dict(parse_qsl(parts.query)).get("finnkode")):
            return f"https://finn.no/job/ad/{job_id}"
    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        if m := re.fullmatch(r"/jobs/view/(?:[^/]+-)?(\d+)", path):
            return f"https://linkedin.com/jobs/view/{m.group(1)}"

    q_pairs = sorted(
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_PARAMS and not k.lower().startswith("utm_")
    )
    return urlunsplit(("https", netloc, path, urlencode(q_pairs), ""))


def dedupe_alternate_urls(primary_url: str, raw_urls: Sequence[str]) -> tuple[str, ...]:
    seen = {c} if (c := canonicalize_url(primary_url)) else set()
    out: list[str] = []
    for raw in raw_urls:
        if (canon := canonicalize_url(raw)) and canon not in seen:
            seen.add(canon)
            out.append(raw)
    return tuple(out)


def compute_lead_content_hash(lead: RawLead) -> str:
    from job_crawler.pipeline.normalize import content_hash as pipeline_content_hash
    return pipeline_content_hash({
        "title": lead.title, "company": lead.company, "location": lead.location,
        "description": lead.description, "deadline": lead.deadline, "requirements": "",
    })


def load_ledger_states(
    ledger_path: Path | None = None,
    *,
    ledger: Mapping[str, Any] | None = None,
    legacy_seen_path: Path | None = None,
    include_rejected: bool = False,
) -> dict[str, LedgerEntryState]:
    """Load canonical URL -> LedgerEntryState for suppressed statuses with content hashes."""
    allowed_statuses = SUPPRESSED_LEDGER_STATUSES | {"rejected"} if include_rejected else SUPPRESSED_LEDGER_STATUSES
    states: dict[str, LedgerEntryState] = {}
    data: Mapping[str, Any] | None = ledger
    if data is None and ledger_path is not None and ledger_path.exists():
        try:
            loaded = json.loads(ledger_path.read_text(encoding="utf-8"))
            data = loaded if isinstance(loaded, Mapping) else None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            data = None

    if data is not None and isinstance(jobs := data.get("jobs"), Mapping):
        for key, rec in jobs.items():
            if not isinstance(rec, Mapping) or not isinstance(status := rec.get("status"), str) or status not in allowed_statuses:
                continue
            ch = r.strip() if isinstance(r := rec.get("content_hash"), str) and r.strip() else None
            sh = r.strip() if isinstance(r := rec.get("source_content_hash"), str) and r.strip() else None
            rr = r.strip() if isinstance(r := rec.get("rejection_reason"), str) and r.strip() else None
            entry = LedgerEntryState(status=status, content_hash=ch, source_content_hash=sh, rejection_reason=rr)
            for raw in (key, rec.get("url"), *(rec.get("alternate_urls") or ())):
                if isinstance(raw, str) and (canon := canonicalize_url(raw)):
                    if canon not in states or _STATUS_PRIO.get(entry.status, -1) > _STATUS_PRIO.get(states[canon].status, -1):
                        states[canon] = entry
        return states

    if legacy_seen_path is not None and legacy_seen_path.exists():
        try:
            legacy = json.loads(legacy_seen_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            legacy = None
        if isinstance(legacy, list):
            for raw in legacy:
                if isinstance(raw, str) and (canon := canonicalize_url(raw)):
                    states[canon] = LedgerEntryState(status="legacy_seen")
    return states


def load_suppressed_urls(
    ledger_path: Path | None = None, *, ledger: Mapping[str, Any] | None = None, legacy_seen_path: Path | None = None,
) -> set[str]:
    return set(load_ledger_states(ledger_path=ledger_path, ledger=ledger, legacy_seen_path=legacy_seen_path))


def _should_suppress_lead(lead: RawLead, lead_canons: set[str], ledger_states: Mapping[str, LedgerEntryState]) -> bool:
    matched = [ledger_states[c] for c in lead_canons if c in ledger_states]
    if not matched:
        return False
    if any(e.status == "pending_delivery" for e in matched):
        return True
    has_full = (not lead.needs_page_fetch) and bool((lead.description or "").strip())
    lead_hash = compute_lead_content_hash(lead) if has_full else None
    for e in matched:
        if e.status == "rejected":
            if e.rejection_reason and e.rejection_reason not in _TRANSIENT_REJECTION_REASONS and has_full and lead_hash in (e.source_content_hash, e.content_hash):
                return True
            continue
        if e.content_hash is None and e.source_content_hash is None:
            return True
        if has_full and lead_hash in (e.source_content_hash, e.content_hash):
            return True
    return False


def _is_stale_or_expired_lead(lead: RawLead, now_utc: datetime, max_stale_days: int) -> bool:
    raw_dl = lead.deadline
    if raw_dl and (dl := parse_iso_datetime(raw_dl)):
        is_finn_date = lead.source_id == "finn" and bool(_DATE_ONLY_RE.fullmatch(raw_dl.strip()))
        ref_date = now_utc.astimezone(_FINN_TZ).date() if is_finn_date else now_utc.date()
        return dl.date() < ref_date
    if lead.rolling is True:
        return False
    if lead.posted_at and (posted := parse_iso_datetime(lead.posted_at)):
        return (now_utc - posted).days > max_stale_days
    return False


def is_obvious_senior_title(title: str) -> bool:
    return bool(_SENIOR_TITLE_RE.search(title or ""))


def _term_matches(term: str, haystack: str) -> bool:
    if not (cleaned := term.strip().lower()) or not haystack:
        return False
    pre = r"(?<!\w)" if cleaned[0].isalnum() or cleaned[0] == "_" else ""
    suf = r"(?!\w)" if cleaned[-1].isalnum() or cleaned[-1] == "_" else ""
    return re.search(f"{pre}{re.escape(cleaned)}{suf}", haystack) is not None


def _normalize_employer(name: str) -> str:
    return _EMPLOYER_SUFFIX_RE.sub("", re.sub(r"[^a-z0-9]+", " ", clean_text(name).lower()).strip()).strip()


def _priority_employer_keys(profile: CandidateProfile) -> set[str]:
    return {n for emp in profile.priority_employers for c in (emp.name, *emp.aliases) if (n := _normalize_employer(c))}


def _merge_duplicate_leads(existing: RawLead, incoming: RawLead) -> RawLead:
    score = lambda l: (int(not l.needs_page_fetch), len(l.description or ""), int(bool(l.company)), int(bool(l.country)))
    primary, secondary = (incoming, existing) if score(incoming) > score(existing) else (existing, incoming)
    return primary.model_copy(update={
        "company": primary.company or secondary.company,
        "location": primary.location or secondary.location,
        "country": primary.country or secondary.country,
        "description": primary.description or secondary.description,
        "posted_at": primary.posted_at or secondary.posted_at,
        "deadline": primary.deadline or secondary.deadline,
        "rolling": primary.rolling if primary.rolling is not None else secondary.rolling,
        "alternate_urls": dedupe_alternate_urls(primary.url, (*primary.alternate_urls, secondary.url, *secondary.alternate_urls)),
    })


def _compute_keyword_overlap(
    lead: RawLead, track_terms: list[tuple[tuple[str, ...], tuple[str, ...]]], skill_terms: tuple[str, ...],
) -> tuple[int, int, int]:
    title_text = clean_text(lead.title).lower()
    full_text = f"{title_text} {clean_text(lead.description or '').lower()}".strip()
    title_hits = total_hits = 0
    for t_kws, b_kws in track_terms:
        matched: set[str] = set()
        for kw in t_kws:
            if _term_matches(kw, title_text):
                title_hits += 1
                matched.add(kw)
            elif _term_matches(kw, full_text):
                matched.add(kw)
        for kw in b_kws:
            if kw not in matched and _term_matches(kw, full_text):
                matched.add(kw)
        total_hits += len(matched)
    return title_hits, total_hits, sum(1 for t in skill_terms if _term_matches(t, full_text))


def prefilter_leads_detailed(
    leads: Sequence[RawLead],
    profile: CandidateProfile,
    *,
    ledger_path: Path | None = None,
    ledger: Mapping[str, Any] | None = None,
    legacy_seen_path: Path | None = None,
    suppressed_urls: set[str] | frozenset[str] | None = None,
    max_extractions: int | None = None,
    broad_recall: bool = False,
    shortlist_limit: int | None = None,
    now: datetime | None = None,
) -> PrefilterResult:
    """Run Stage A deterministic pre-filtering with detailed rejection statistics."""
    now_utc = ensure_utc(now)
    ledger_states: dict[str, LedgerEntryState] = {
        c: LedgerEntryState(status="legacy_seen")
        for raw in (suppressed_urls or ()) if (c := canonicalize_url(raw))
    }
    if ledger_path is not None or ledger is not None or legacy_seen_path is not None:
        for canon, st in load_ledger_states(ledger_path=ledger_path, ledger=ledger, legacy_seen_path=legacy_seen_path, include_rejected=True).items():
            if canon not in ledger_states or _STATUS_PRIO.get(st.status, -1) >= _STATUS_PRIO.get(ledger_states[canon].status, -1):
                ledger_states[canon] = st

    deduped: dict[str, RawLead] = {}
    alias_to_key: dict[str, str] = {}
    invalid_url = deduped_cnt = 0
    for lead in leads:
        if not (canon_url := canonicalize_url(lead.url)):
            invalid_url += 1
            continue
        all_canons = list(dict.fromkeys([canon_url, *(c for alt in lead.alternate_urls if (c := canonicalize_url(alt)))]))
        matching = list(dict.fromkeys(alias_to_key[c] for c in all_canons if c in alias_to_key))
        if matching:
            pk = matching[0]
            merged = deduped[pk]
            for extra in matching[1:]:
                merged = _merge_duplicate_leads(merged, deduped.pop(extra))
                for alias, owner in list(alias_to_key.items()):
                    if owner == extra:
                        alias_to_key[alias] = pk
            deduped[pk] = _merge_duplicate_leads(merged, lead)
            for c in all_canons:
                alias_to_key[c] = pk
            deduped_cnt += len(matching)
        else:
            deduped[canon_url] = lead
            for c in all_canons:
                alias_to_key[c] = canon_url

    primary_countries, target_countries = set(profile.geography.primary_countries), set(profile.all_target_countries())
    priority_emps = _priority_employer_keys(profile)
    track_terms: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for t in profile.tracks:
        tk = tuple(x.strip().lower() for x in t.title_keywords if x.strip())
        bk = tuple(x.strip().lower() for x in t.body_keywords if x.strip())
        if not tk and not bk:
            tk = bk = tuple(x.strip().lower() for x in (t.name, *t.search_queries) if x.strip())
        track_terms.append((tk, bk))
    skill_terms = tuple(dict.fromkeys(x.strip().lower() for s in profile.skill_signals for x in s.terms if x.strip()))

    suppressed = filt_stale = filt_country = filt_senior = filt_kw = relaxed_kw = 0
    tiers: dict[tuple[int, int], dict[str, list[tuple[tuple[int, int, int, int, int], str, RawLead]]]] = {}
    for canon_url, lead in deduped.items():
        lead_canons = {c for raw in (canon_url, lead.url, *lead.alternate_urls) if (c := canonicalize_url(raw))}
        if _should_suppress_lead(lead, lead_canons, ledger_states):
            suppressed += 1
            continue
        if _is_stale_or_expired_lead(lead, now_utc, profile.hard_gates.max_stale_days):
            filt_stale += 1
            continue
        eff_country = try_normalize_country(lead.country) or infer_country(lead.location, preferred_countries=profile.all_target_countries())
        if target_countries and not lead.needs_page_fetch:
            if eff_country is not None:
                if eff_country not in target_countries and not (eff_country == "EU" and profile.geography.remote_ok):
                    filt_country += 1
                    continue
            elif not profile.geography.remote_ok:
                filt_country += 1
                continue
        if profile.hard_gates.exclude_senior_titles and is_obvious_senior_title(lead.title):
            filt_senior += 1
            continue
        t_hits, tot_hits, s_hits = _compute_keyword_overlap(lead, track_terms, skill_terms)
        if tot_hits == 0:
            if broad_recall:
                relaxed_kw += 1
            else:
                filt_kw += 1
                continue
        norm_lead = lead.model_copy(update={"country": eff_country}) if eff_country and eff_country != lead.country else lead
        tier_key = (int(eff_country in primary_countries), int(tot_hits > 0))
        lead_score = (int(_normalize_employer(lead.company) in priority_emps), t_hits, tot_hits, s_hits, int(not lead.needs_page_fetch))
        tiers.setdefault(tier_key, {}).setdefault(lead.source_id, []).append((lead_score, canon_url, norm_lead))

    ordered_leads: list[RawLead] = []
    for tier_key in sorted(tiers, reverse=True):
        buckets = tiers[tier_key]
        for items in buckets.values():
            items.sort(key=lambda item: (tuple(-x for x in item[0]), item[1]))
        bucket_order = sorted(buckets, key=lambda sid: (tuple(-x for x in buckets[sid][0][0]), buckets[sid][0][1]))
        max_len = max(len(buckets[sid]) for sid in bucket_order)
        for idx in range(max_len):
            for sid in bucket_order:
                if idx < len(buckets[sid]):
                    ordered_leads.append(buckets[sid][idx][2])

    limit = max(0, int(shortlist_limit)) if shortlist_limit is not None else effective_extraction_limit(profile, max_extractions)
    shortlist = tuple(ordered_leads[:limit])
    return PrefilterResult(
        shortlist=shortlist, input_count=len(leads), invalid_url_count=invalid_url,
        deduplicated_count=deduped_cnt, suppressed_count=suppressed, filtered_stale_count=filt_stale,
        filtered_country_count=filt_country, filtered_senior_count=filt_senior, filtered_keyword_count=filt_kw,
        relaxed_keyword_count=relaxed_kw, truncated_count=max(0, len(ordered_leads) - len(shortlist)),
    )


def prefilter_leads(leads: Sequence[RawLead], profile: CandidateProfile, **kwargs: Any) -> list[RawLead]:
    return list(prefilter_leads_detailed(leads, profile, **kwargs).shortlist)
