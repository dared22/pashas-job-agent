"""Profile-driven diversity selection across tracks, countries, and employers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any

from job_crawler.models.profile import CandidateProfile
from job_crawler.pipeline.normalize import employer_key, normalize_job_country

_MAX_RANK_NODES = 20_000


def _deadline_sort_key(job: Mapping[str, Any]) -> str:
    raw = job.get("deadline")
    return raw.isoformat() if isinstance(raw, (datetime, date)) else (str(raw) if raw else "9999")


def _has_capacitated_matching(adj: list[tuple[str, ...]], cap_of: dict[str, int], target: int) -> bool:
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
    ordered: list[dict[str, Any]], track_ids: list[str], *, effective_limit: int,
    max_per_country: int, max_per_employer: int, primary_set: set[str], profile: CandidateProfile,
) -> list[dict[str, Any]]:
    rank_of = {j["url"]: idx for idx, j in enumerate(ordered)}
    country_of = {j["url"]: normalize_job_country(j.get("country"), default="EU") for j in ordered}
    employer_of = {j["url"]: employer_key(j, profile) for j in ordered}

    pools: list[list[dict[str, Any]]] = []
    for tid in track_ids:
        seen_pairs: set[tuple[str, str]] = set()
        pool = [
            j for j in ordered if j["lane"] == tid
            and not ((p := (country_of[j["url"]], employer_of[j["url"]])) in seen_pairs or seen_pairs.add(p))
        ]
        if pool:
            pools.append(pool)
    if not pools or effective_limit <= 0:
        return []

    pool_c = [frozenset(country_of[j["url"]] for j in p) for p in pools]
    pool_e = [frozenset(employer_of[j["url"]] for j in p) for p in pools]

    def _feasible_state(rem: tuple[int, ...], cc: Counter[str], ec: Counter[str], needed: int) -> list[tuple[int, list[dict[str, Any]]]] | None:
        feasible: list[tuple[int, list[dict[str, Any]]]] = []
        c_adj, e_adj, act_c, act_e = [], [], set(), set()
        for pi in rem:
            opts = [j for j in pools[pi] if cc[country_of[j["url"]]] < max_per_country and ec[employer_of[j["url"]]] < max_per_employer]
            if not opts:
                continue
            feasible.append((pi, opts))
            tc, te = tuple(dict.fromkeys(country_of[j["url"]] for j in opts)), tuple(dict.fromkeys(employer_of[j["url"]] for j in opts))
            c_adj.append(tc)
            e_adj.append(te)
            act_c.update(tc)
            act_e.update(te)
        if len(feasible) < needed:
            return None
        rc = {c: max_per_country - cc[c] for c in act_c}
        re_cap = {e: max_per_employer - ec[e] for e in act_e}
        if sum(rc.values()) < needed or sum(re_cap.values()) < needed:
            return None
        if not _has_capacitated_matching(c_adj, rc, needed) or not _has_capacitated_matching(e_adj, re_cap, needed):
            return None
        return feasible

    def _mrv_split(feasible: list[tuple[int, list[dict[str, Any]]]]) -> tuple[int, list[dict[str, Any]], tuple[int, ...]]:
        pos = min(range(len(feasible)), key=lambda i: len(feasible[i][1]))
        return pos, feasible[pos][1], tuple(pi for i, (pi, _) in enumerate(feasible) if i != pos)

    def _find_feasible(target_k: int) -> list[dict[str, Any]] | None:
        cc: Counter[str] = Counter()
        ec: Counter[str] = Counter()
        cur: list[dict[str, Any]] = []
        failed: set[tuple[Any, ...]] = set()

        def dfs(rem: tuple[int, ...]) -> list[dict[str, Any]] | None:
            needed = target_k - len(cur)
            if needed == 0:
                return list(cur)
            if len(rem) < needed:
                return None
            rel_c = set().union(*(pool_c[i] for i in rem))
            rel_e = set().union(*(pool_e[i] for i in rem))
            mkey = (rem, needed, tuple(sorted((c, cc[c]) for c in rel_c if cc[c])), tuple(sorted((e, ec[e]) for e in rel_e if ec[e])))
            if mkey in failed:
                return None
            if (feasible := _feasible_state(rem, cc, ec, needed)) is None:
                failed.add(mkey)
                return None
            pos, opts, next_rem = _mrv_split(feasible)
            if len(opts) > 1 and next_rem:
                oc: Counter[str] = Counter()
                oe: Counter[str] = Counter()
                for i, (_, o) in enumerate(feasible):
                    if i != pos:
                        oc.update({country_of[j["url"]] for j in o})
                        oe.update({employer_of[j["url"]] for j in o})
                opts = sorted(opts, key=lambda j: (
                    (oc[country_of[j["url"]]] if max_per_country - cc[country_of[j["url"]]] == 1 else 0)
                    + (oe[employer_of[j["url"]]] if max_per_employer - ec[employer_of[j["url"]]] == 1 else 0),
                    rank_of[j["url"]],
                ))
            for job in opts:
                c, e = country_of[job["url"]], employer_of[job["url"]]
                cc[c] += 1; ec[e] += 1; cur.append(job)
                if (found := dfs(next_rem)) is not None:
                    return found
                cur.pop(); cc[c] -= 1; ec[e] -= 1
            if len(next_rem) >= needed and (found := dfs(next_rem)) is not None:
                return found
            failed.add(mkey)
            return None

        return dfs(tuple(range(len(pools))))

    witness = next((f for k in range(min(len(pools), effective_limit), 0, -1) if (f := _find_feasible(k)) is not None), None)
    if not witness:
        return []

    max_k = len(witness)
    best_picks = list(witness)
    best_key = (max_k, sum(1 for j in best_picks if country_of[j["url"]] in primary_set), sum(int(j["score"]) for j in best_picks), -sum(rank_of[j["url"]] for j in best_picks))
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
        if (feasible := _feasible_state(rem, cc, ec, needed)) is None:
            return
        up_p = cp + sum(sorted((1 if any(country_of[j["url"]] in primary_set for j in o) else 0 for _, o in feasible), reverse=True)[:needed])
        if up_p < best_key[1]:
            return
        if up_p == best_key[1] and cs + sum(sorted((max(int(j["score"]) for j in o) for _, o in feasible), reverse=True)[:needed]) < best_key[2]:
            return
        _, opts, next_rem = _mrv_split(feasible)
        for job in opts:
            u = job["url"]
            c, e = country_of[u], employer_of[u]
            cc[c] += 1; ec[e] += 1; cur.append(job)
            optimize(next_rem, cp + int(c in primary_set), cs + int(job["score"]), cr + rank_of[u])
            cur.pop(); cc[c] -= 1; ec[e] -= 1
        if len(next_rem) >= needed:
            optimize(next_rem, cp, cs, cr)

    optimize(tuple(range(len(pools))), 0, 0, 0)
    return best_picks


def select_diverse(candidates: Sequence[Mapping[str, Any]], profile: CandidateProfile, limit: int | None = None) -> list[dict[str, Any]]:
    eff_limit = profile.limits.max_results if limit is None else limit
    if eff_limit <= 0:
        return []
    max_c, max_e = profile.limits.max_per_country, profile.limits.max_per_employer
    primaries, primary_set = profile.geography.primary_countries, set(profile.geography.primary_countries)
    j_ctry = lambda j: normalize_job_country(j.get("country"), default="EU")

    seen: set[str] = set()
    deduped = [
        item for raw in sorted(candidates, key=lambda j: (j_ctry(j) not in primary_set, -j["score"], _deadline_sort_key(j), j["url"]))
        if (item := (raw if isinstance(raw, dict) else dict(raw)))["url"] not in seen and not seen.add(item["url"])
    ]
    selected: list[dict[str, Any]] = []
    sel_urls: set[str] = set()
    cc: Counter[str] = Counter()
    ec: Counter[str] = Counter()

    can_add = lambda j: cc[j_ctry(j)] < max_c and ec[employer_key(j, profile)] < max_e
    def add(j: dict[str, Any]) -> None:
        selected.append(j); sel_urls.add(j["url"]); cc[j_ctry(j)] += 1; ec[employer_key(j, profile)] += 1

    for job in _maximize_track_representation(
        deduped, [t.id for t in profile.tracks], effective_limit=eff_limit,
        max_per_country=max_c, max_per_employer=max_e, primary_set=primary_set, profile=profile,
    ):
        add(job)
    for c in primaries:
        if len(selected) >= eff_limit:
            break
        if not cc[c] and (m := next((j for j in deduped if j_ctry(j) == c and j["url"] not in sel_urls and can_add(j)), None)):
            add(m)
    for j in deduped:
        if len(selected) >= eff_limit:
            break
        if j["url"] not in sel_urls and can_add(j):
            add(j)

    selected.sort(key=lambda i: (-i["score"], _deadline_sort_key(i), i["url"]))
    return selected
