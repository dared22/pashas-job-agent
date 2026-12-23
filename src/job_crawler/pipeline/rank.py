"""Hard-eligibility gates, coverage validation, scoring, and diversity selection."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any, Literal

from job_crawler._common import ensure_utc
from job_crawler.models import CandidateProfile, SourceAttempt
from job_crawler.pipeline.normalize import (
    FINN_TZ,
    canonicalize_url,
    clean_text,
    combined_text,
    employer_key,
    infer_lane,
    infer_seniority,
    is_date_only,
    is_finn_job,
    normalize_job_country,
    parse_datetime,
    priority_employer,
    term_matches,
)

CLOSED_PHRASES = ("no longer accepting applications", "position closed", "vacancy closed")
SENIOR_LEVELS = frozenset({"senior", "staff", "principal", "lead", "director", "head"})
_PHD_REQUIRED_RE = re.compile(r"\b(ph\.?d|doctorate)\s+(is\s+)?required\b")
_YEARS_TEXT_RE = re.compile(r"\b(\d+)\+?\s+years?\b")
_INTERN_SYN = frozenset({"internship", "intern", "summer placement", "working student"})
_GRAD_SYN = frozenset({"graduate", "new_grad", "new-grad", "trainee", "entry level", "entry-level"})
_MAX_RANK_NODES = 20_000


def hard_gate(
    job: Mapping[str, Any], now: datetime, profile: CandidateProfile, *, legacy_mode: bool = False
) -> str | None:
    """Return a rejection reason if the candidate fails any configured gate, else None."""
    now_utc, text, gates = ensure_utc(now), combined_text(job), profile.hard_gates
    if job.get("evidence_verified") is False:
        return "unverified_evidence"
    if job.get("open") is False or any(p in text for p in CLOSED_PHRASES):
        return "closed"
    raw_dl = job.get("deadline")
    if deadline := parse_datetime(raw_dl):
        ref_date = (
            now_utc.astimezone(FINN_TZ).date()
            if (not legacy_mode and is_date_only(raw_dl) and is_finn_job(job))
            else now_utc.date()
        )
        if deadline.date() < ref_date:
            return "deadline_passed"
    if (
        not deadline
        and not job.get("rolling")
        and (posted := parse_datetime(job.get("posted_at")))
        and (now_utc - posted).days > gates.max_stale_days
    ):
        return "stale_undated"
    if not gates.allow_phd_required and (
        job.get("phd_required") is True or _PHD_REQUIRED_RE.search(text)
    ):
        return "phd_required"
    if not gates.allow_security_clearance and (
        job.get("security_clearance") is True or "security clearance required" in text
    ):
        return "security_clearance"

    max_years, years_raw, parsed_years = gates.max_years_required, job.get("years_required"), False
    if years_raw is not None and not isinstance(years_raw, bool):
        try:
            yval: float | None = float(years_raw)
        except (OverflowError, TypeError, ValueError):
            yval = None
        if yval is not None and (legacy_mode or (math.isfinite(yval) and yval >= 0)):
            if (max_years == 0 and yval > 0) or (max_years > 0 and yval >= max_years):
                return f"experience_{max_years}_plus"
            parsed_years = not legacy_mode
    jev_exc = (
        job.get("jev_exceeds_max_years")
        if (not legacy_mode and isinstance(job.get("jev_exceeds_max_years"), bool))
        else None
    )
    if (jev_exc is True and not parsed_years) or (
        jev_exc is not False
        and "preferred" not in text
        and any(
            (1 if max_years == 0 else max_years) <= int(m.group(1)) <= 19
            for m in _YEARS_TEXT_RE.finditer(text)
        )
    ):
        return f"experience_{max_years}_plus"

    track = profile.track_map().get(infer_lane(job, profile))
    if track and track.require_priority_employer and not priority_employer(job, profile):
        return f"{track.id}_employer_not_priority"
    if gates.exclude_senior_titles and infer_seniority(job) in SENIOR_LEVELS:
        return "senior_role"
    if gates.exclude_pure_frontend and job.get("pure_frontend") is True:
        return "pure_frontend"
    if gates.exclude_nontechnical_pm and job.get("nontechnical_pm") is True:
        return "nontechnical_pm"
    return "missing_url" if not canonicalize_url(clean_text(job.get("url"))) else None


def validate_coverage(
    sources_or_payload: Sequence[SourceAttempt | Mapping[str, Any]] | Mapping[str, Any],
    profile: CandidateProfile,
    *,
    mode: Literal["warn", "error"] | None = None,
) -> list[str]:
    raw = (
        sources_or_payload.get("sources") or ()
        if isinstance(sources_or_payload, Mapping)
        else sources_or_payload
    )
    items = raw if (isinstance(raw, Sequence) and not isinstance(raw, (str, bytes))) else ()
    attempted: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    for src in items:
        if isinstance(src, SourceAttempt):
            sid, ctry, status = src.id, normalize_job_country(src.country, default=""), src.status
        elif isinstance(src, Mapping):
            sid, ctry, status = (
                clean_text(src.get("id")),
                normalize_job_country(src.get("country"), default=""),
                clean_text(src.get("status")).lower(),
            )
        else:
            continue
        if status != "skipped" and ctry and sid and (ctry, sid) not in seen:
            attempted[ctry] += 1
            seen.add((ctry, sid))
    reqs = (
        dict(profile.coverage.minimum_per_country)
        if profile.coverage.minimum_per_country
        else {c: 1 for c in profile.geography.primary_countries}
    )
    missing = [f"{c} {attempted[c]}/{m}" for c, m in reqs.items() if attempted[c] < m]
    if not missing:
        return []
    eff_mode = profile.coverage.mode if mode is None else mode
    if eff_mode not in {"warn", "error"}:
        raise ValueError(f"unsupported coverage mode: {eff_mode!r}")
    if eff_mode == "error":
        raise ValueError("insufficient source coverage: " + ", ".join(missing))
    return [f"insufficient source coverage: {item}" for item in missing]


def _seniority_points(seniority: str, targets: tuple[str, ...]) -> int:
    norm = {t.strip().lower() for t in targets if t.strip()}
    if not norm:
        return 18 if seniority in (_INTERN_SYN | _GRAD_SYN) else 8
    if (seniority in _INTERN_SYN and norm & _INTERN_SYN) or (
        seniority in _GRAD_SYN and norm & _GRAD_SYN
    ):
        return 18
    if seniority == "junior":
        return 18 if ("junior" in norm and not (norm & (_INTERN_SYN | _GRAD_SYN))) else 8
    return 18 if seniority in norm else 8


def score_job_details(
    job: Mapping[str, Any],
    now: datetime,
    profile: CandidateProfile,
    *,
    legacy_mode: bool = False,
) -> tuple[int, list[str], dict[str, bool]]:
    """Compute score (0-100), top matched signals, and triggered cross-bonus flags."""
    text, lane, seniority = combined_text(job), infer_lane(job, profile), infer_seniority(job)
    track = profile.track_map().get(lane)
    score = (
        22
        + (track.base_points if track is not None else 24)
        + _seniority_points(seniority, profile.seniority_targets)
    )
    signals: list[str] = []
    flags: dict[str, bool] = {}

    def add_sig(label: str) -> None:
        if label not in signals:
            signals.append(label)

    for b in profile.cross_bonuses:
        if any(term_matches(t, text) for t in b.group_a_terms) and any(
            term_matches(t, text) for t in b.group_b_terms
        ):
            score += b.points
            add_sig(b.label)
            if b.flag_name:
                flags[b.flag_name] = True
    for s in profile.skill_signals:
        if not s.only_tracks and any(term_matches(t, text) for t in s.terms):
            score += s.points
            add_sig(s.label)
    if priority_employer(job, profile):
        score += 6
        add_sig("priority employer")
    for s in profile.skill_signals:
        if s.only_tracks and lane in s.only_tracks and any(term_matches(t, text) for t in s.terms):
            score += s.points
            add_sig(s.label)

    loc_str = f"{job.get('location', '')} {job.get('country', '')}".lower()
    if any(c.strip().lower() in loc_str for c in profile.geography.preferred_cities if c.strip()):
        score += 4
    if normalize_job_country(job.get("country")) in set(profile.geography.primary_countries):
        score += 6
        add_sig("priority country")
    if posted := parse_datetime(job.get("posted_at")):
        age = max(0, (ensure_utc(now) - posted).days)
        score += 5 if age <= 14 else (3 if age <= 28 else 0)

    if (
        not legacy_mode
        and isinstance(raw_fit := job.get("jev_fit_score"), (int, float))
        and not isinstance(raw_fit, bool)
    ):
        try:
            fval = float(raw_fit)
        except (OverflowError, ValueError):
            fval = math.nan
        if math.isfinite(fval) and 1.0 <= fval <= 5.0:
            delta = fval - 3.0
            adj = (
                round((delta / 2.0) * profile.jev.scoring_bonus_max)
                if delta > 0
                else (
                    -round(((-delta) / 2.0) * profile.jev.scoring_penalty_max) if delta < 0 else 0
                )
            )
            score += adj
            if adj > 0 and fval >= 3.8:
                add_sig(f"semantic fit {fval:.1f}/5")
    try:
        raw_adj = job.get("manual_score_adjustment", 0)
        score += 0 if isinstance(raw_adj, bool) else max(-10, min(10, int(raw_adj)))
    except (TypeError, ValueError):
        pass
    return max(0, min(100, score)), signals[:5], flags


def score_job(
    job: Mapping[str, Any], now: datetime, profile: CandidateProfile, *, legacy_mode: bool = False
) -> tuple[int, list[str]]:
    score, signals, flags = score_job_details(job, now, profile, legacy_mode=legacy_mode)
    if flags and isinstance(job, dict):
        job["cross_bonus_flags"] = {
            **(existing if isinstance(existing := job.get("cross_bonus_flags"), Mapping) else {}),
            **flags,
        }
        if legacy_mode and flags.get("ml_quant"):
            job["ml_quant"] = True
    return score, signals


def _deadline_sort_key(job: Mapping[str, Any]) -> str:
    raw = job.get("deadline")
    return raw.isoformat() if isinstance(raw, (datetime, date)) else (str(raw) if raw else "9999")


def _has_capacitated_matching(
    adj: list[tuple[str, ...]], cap_of: dict[str, int], target: int
) -> bool:
    if target <= 0:
        return True
    if len(adj) < target:
        return False
    assigned: dict[str, list[int]] = {}
    matched = 0

    def augment(left: int, visited: set[str]) -> bool:
        for right in adj[left]:
            if right in visited or cap_of.get(right, 0) <= 0:
                continue
            visited.add(right)
            holders = assigned.setdefault(right, [])
            if len(holders) < cap_of[right]:
                holders.append(left)
                return True
            for i, prev in enumerate(holders):
                if augment(prev, visited):
                    holders[i] = left
                    return True
        return False

    for left in range(len(adj)):
        if matched + (len(adj) - left) < target:
            return False
        if augment(left, set()):
            matched += 1
            if matched >= target:
                return True
    return matched >= target


def _maximize_track_representation(
    ordered: list[dict[str, Any]],
    track_ids: list[str],
    *,
    effective_limit: int,
    max_c: int,
    max_e: int,
    primary_set: set[str],
    profile: CandidateProfile,
) -> list[dict[str, Any]]:
    rank_of = {j["url"]: idx for idx, j in enumerate(ordered)}
    c_of = {j["url"]: normalize_job_country(j.get("country"), default="EU") for j in ordered}
    e_of = {j["url"]: employer_key(j, profile) for j in ordered}
    pools: list[list[dict[str, Any]]] = []
    for tid in track_ids:
        seen_p: set[tuple[str, str]] = set()
        if pool := [
            j
            for j in ordered
            if j["lane"] == tid
            and not ((p := (c_of[j["url"]], e_of[j["url"]])) in seen_p or seen_p.add(p))
        ]:
            pools.append(pool)
    if not pools or effective_limit <= 0:
        return []
    pool_c = [frozenset(c_of[j["url"]] for j in p) for p in pools]
    pool_e = [frozenset(e_of[j["url"]] for j in p) for p in pools]

    def _feasible(
        rem: tuple[int, ...], cc: Counter[str], ec: Counter[str], needed: int
    ) -> list[tuple[int, list[dict[str, Any]]]] | None:
        feas, c_adj, e_adj, act_c, act_e = [], [], [], set(), set()
        for pi in rem:
            if opts := [
                j for j in pools[pi] if cc[c_of[j["url"]]] < max_c and ec[e_of[j["url"]]] < max_e
            ]:
                feas.append((pi, opts))
                tc, te = (
                    tuple(dict.fromkeys(c_of[j["url"]] for j in opts)),
                    tuple(dict.fromkeys(e_of[j["url"]] for j in opts)),
                )
                c_adj.append(tc)
                e_adj.append(te)
                act_c.update(tc)
                act_e.update(te)
        if len(feas) < needed:
            return None
        rc, re_cap = {c: max_c - cc[c] for c in act_c}, {e: max_e - ec[e] for e in act_e}
        if sum(rc.values()) < needed or sum(re_cap.values()) < needed:
            return None
        return (
            feas
            if (
                _has_capacitated_matching(c_adj, rc, needed)
                and _has_capacitated_matching(e_adj, re_cap, needed)
            )
            else None
        )

    def _mrv(
        feas: list[tuple[int, list[dict[str, Any]]]],
    ) -> tuple[int, list[dict[str, Any]], tuple[int, ...]]:
        pos = min(range(len(feas)), key=lambda i: len(feas[i][1]))
        return pos, feas[pos][1], tuple(pi for i, (pi, _) in enumerate(feas) if i != pos)

    def _find_witness(target_k: int) -> list[dict[str, Any]] | None:
        cc, ec, cur, failed = Counter(), Counter(), [], set()

        def dfs(rem: tuple[int, ...]) -> list[dict[str, Any]] | None:
            needed = target_k - len(cur)
            if needed == 0:
                return list(cur)
            if len(rem) < needed:
                return None
            mkey = (
                rem,
                needed,
                tuple(sorted((c, cc[c]) for c in set().union(*(pool_c[i] for i in rem)) if cc[c])),
                tuple(sorted((e, ec[e]) for e in set().union(*(pool_e[i] for i in rem)) if ec[e])),
            )
            if mkey in failed or (feas := _feasible(rem, cc, ec, needed)) is None:
                failed.add(mkey)
                return None
            pos, opts, next_rem = _mrv(feas)
            if len(opts) > 1 and next_rem:
                oc, oe = Counter(), Counter()
                for i, (_, o) in enumerate(feas):
                    if i != pos:
                        oc.update({c_of[j["url"]] for j in o})
                        oe.update({e_of[j["url"]] for j in o})
                opts = sorted(
                    opts,
                    key=lambda j: (
                        (oc[c_of[j["url"]]] if max_c - cc[c_of[j["url"]]] == 1 else 0)
                        + (oe[e_of[j["url"]]] if max_e - ec[e_of[j["url"]]] == 1 else 0),
                        rank_of[j["url"]],
                    ),
                )
            for job in opts:
                c, e = c_of[job["url"]], e_of[job["url"]]
                cc[c] += 1
                ec[e] += 1
                cur.append(job)
                if (found := dfs(next_rem)) is not None:
                    return found
                cur.pop()
                cc[c] -= 1
                ec[e] -= 1
            if len(next_rem) >= needed and (found := dfs(next_rem)) is not None:
                return found
            failed.add(mkey)
            return None

        return dfs(tuple(range(len(pools))))

    if not (
        witness := next(
            (
                f
                for k in range(min(len(pools), effective_limit), 0, -1)
                if (f := _find_witness(k)) is not None
            ),
            None,
        )
    ):
        return []
    max_k, best_picks = len(witness), list(witness)
    best_key = (
        max_k,
        sum(c_of[j["url"]] in primary_set for j in best_picks),
        sum(int(j["score"]) for j in best_picks),
        -sum(rank_of[j["url"]] for j in best_picks),
    )
    cc, ec, cur, nodes = Counter(), Counter(), [], 0

    def optimize(rem: tuple[int, ...], cp: int, cs: int, cr: int) -> None:
        nonlocal best_picks, best_key, nodes
        if nodes >= _MAX_RANK_NODES:
            return
        nodes += 1
        needed = max_k - len(cur)
        if needed == 0:
            if (k := (max_k, cp, cs, -cr)) > best_key:
                best_key, best_picks = k, list(cur)
            return
        if (feas := _feasible(rem, cc, ec, needed)) is None:
            return
        up_p = cp + sum(
            sorted(
                (int(any(c_of[j["url"]] in primary_set for j in o)) for _, o in feas), reverse=True
            )[:needed]
        )
        if up_p < best_key[1] or (
            up_p == best_key[1]
            and cs
            + sum(sorted((max(int(j["score"]) for j in o) for _, o in feas), reverse=True)[:needed])
            < best_key[2]
        ):
            return
        _, opts, next_rem = _mrv(feas)
        for job in opts:
            u = job["url"]
            c, e = c_of[u], e_of[u]
            cc[c] += 1
            ec[e] += 1
            cur.append(job)
            optimize(next_rem, cp + int(c in primary_set), cs + int(job["score"]), cr + rank_of[u])
            cur.pop()
            cc[c] -= 1
            ec[e] -= 1
        if len(next_rem) >= needed:
            optimize(next_rem, cp, cs, cr)

    optimize(tuple(range(len(pools))), 0, 0, 0)
    return best_picks


def select_diverse(
    candidates: Sequence[Mapping[str, Any]], profile: CandidateProfile, limit: int | None = None
) -> list[dict[str, Any]]:
    eff_limit = profile.limits.max_results if limit is None else limit
    if eff_limit <= 0:
        return []
    max_c, max_e = profile.limits.max_per_country, profile.limits.max_per_employer
    primaries, primary_set = (
        profile.geography.primary_countries,
        set(profile.geography.primary_countries),
    )
    j_ctry = lambda j: normalize_job_country(j.get("country"), default="EU")
    seen: set[str] = set()
    deduped = [
        item
        for raw in sorted(
            candidates,
            key=lambda j: (
                j_ctry(j) not in primary_set,
                -j["score"],
                _deadline_sort_key(j),
                j["url"],
            ),
        )
        if (item := (raw if isinstance(raw, dict) else dict(raw)))["url"] not in seen
        and not seen.add(item["url"])
    ]
    selected, sel_urls, cc, ec = [], set(), Counter(), Counter()
    can_add = lambda j: cc[j_ctry(j)] < max_c and ec[employer_key(j, profile)] < max_e

    def add(j: dict[str, Any]) -> None:
        selected.append(j)
        sel_urls.add(j["url"])
        cc[j_ctry(j)] += 1
        ec[employer_key(j, profile)] += 1

    for job in _maximize_track_representation(
        deduped,
        [t.id for t in profile.tracks],
        effective_limit=eff_limit,
        max_c=max_c,
        max_e=max_e,
        primary_set=primary_set,
        profile=profile,
    ):
        add(job)
    for c in primaries:
        if (
            len(selected) < eff_limit
            and not cc[c]
            and (
                m := next(
                    (
                        j
                        for j in deduped
                        if j_ctry(j) == c and j["url"] not in sel_urls and can_add(j)
                    ),
                    None,
                )
            )
        ):
            add(m)
    for job in deduped:
        if len(selected) >= eff_limit:
            break
        if job["url"] not in sel_urls and can_add(job):
            add(job)
    selected.sort(key=lambda i: (-i["score"], _deadline_sort_key(i), i["url"]))
    return selected
