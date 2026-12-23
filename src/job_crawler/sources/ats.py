"""Greenhouse and Lever ATS job-board discovery adapters."""

from __future__ import annotations

from typing import Any

import httpx

from job_crawler.models.config import (
    ATSBoardsConfig,
    BoardTarget,
    CandidateProfile,
    RawLead,
    SourceAttempt,
)
from job_crawler.sources._utils import (
    DEFAULT_HTTP_TIMEOUT,
    clean_text,
    fallback_attempt_country,
    fetch_json,
    http_client_cm,
    infer_country,
    is_safe_board_slug,
    is_safe_http_url,
    parse_epoch_timestamp,
    parse_iso_datetime,
    strip_html,
    strip_tracking_params,
    try_normalize_country,
)

GREENHOUSE_API_URL_TMPL = "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
LEVER_API_URL_TMPL = "https://api.lever.co/v0/postings/{slug}?mode=json"
_PLACEHOLDER_LOCS = frozenset({"n/a", "na", "location", "none", "tbd", "unknown", "-"})


class BaseATSBoardsAdapter:
    source_id: str = ""
    provider_label: str = ""
    api_url_tmpl: str = ""

    def __init__(
        self,
        config: ATSBoardsConfig,
        *,
        client: httpx.Client | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT,
    ) -> None:
        self.config, self._client, self._timeout = config, client, timeout

    def _extract_items(self, payload: Any) -> list[Any] | None:
        raise NotImplementedError

    def _parse_item(
        self, item: dict[str, Any], board: BoardTarget, profile: CandidateProfile
    ) -> RawLead | None:
        raise NotImplementedError

    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
        if not self.config.enabled:
            return [], []
        leads, attempts = [], []
        with http_client_cm(self._client, self._timeout) as client:
            for board in self.config.boards:
                if not board.enabled:
                    continue
                aid, country = (
                    f"{self.source_id}:{board.slug}",
                    fallback_attempt_country(profile, board.default_country),
                )
                if not is_safe_board_slug(board.slug):
                    attempts.append(
                        SourceAttempt(
                            id=aid,
                            country=country,
                            status="error",
                            warning=f"Invalid {self.provider_label} board slug: {board.slug!r}",
                        )
                    )
                    continue
                payload, err_st, err_msg, _ = fetch_json(
                    client,
                    self.api_url_tmpl.format(slug=board.slug),
                    label=f"{self.provider_label} board {board.slug}",
                )
                if err_st is not None:
                    attempts.append(
                        SourceAttempt(id=aid, country=country, status=err_st, warning=err_msg)
                    )
                    continue
                if (items := self._extract_items(payload)) is None:
                    attempts.append(
                        SourceAttempt(
                            id=aid,
                            country=country,
                            status="error",
                            warning=f"Unexpected {self.provider_label} response shape for {board.slug}",
                        )
                    )
                    continue
                b_leads = [
                    lead
                    for it in items
                    if isinstance(it, dict)
                    and (lead := self._parse_item(it, board, profile)) is not None
                ]
                leads.extend(b_leads)
                attempts.append(
                    SourceAttempt(
                        id=aid,
                        country=country,
                        status="ok" if b_leads else "nothing_new",
                        fetched_count=len(items),
                        new_count=len(b_leads),
                    )
                )
        return leads, attempts


def _clean_gh_loc(raw: object) -> str:
    return "" if (val := clean_text(raw)).lower() in _PLACEHOLDER_LOCS else val


class GreenhouseAdapter(BaseATSBoardsAdapter):
    source_id, provider_label, api_url_tmpl = "greenhouse", "Greenhouse", GREENHOUSE_API_URL_TMPL

    def _extract_items(self, payload: Any) -> list[Any] | None:
        return (
            payload["jobs"]
            if isinstance(payload, dict) and isinstance(payload.get("jobs"), list)
            else None
        )

    def _parse_item(
        self, item: dict[str, Any], board: BoardTarget, profile: CandidateProfile
    ) -> RawLead | None:
        title, raw_url = clean_text(item.get("title")), item.get("absolute_url")
        if not title or not isinstance(raw_url, str) or not is_safe_http_url(raw_url):
            return None
        loc_obj = item.get("location")
        loc = _clean_gh_loc(
            loc_obj.get("name")
            if isinstance(loc_obj, dict)
            else loc_obj
            if isinstance(loc_obj, str)
            else ""
        )
        if not loc and isinstance(offices := item.get("offices"), list):
            loc = "; ".join(
                dict.fromkeys(
                    p
                    for o in offices
                    if isinstance(o, dict)
                    and (p := _clean_gh_loc(o.get("location") or o.get("name")))
                )
            )
        desc = (
            strip_html(raw, unescape_first=True)
            if isinstance(raw := item.get("content"), str) and raw.strip()
            else ""
        )
        posted = parse_iso_datetime(item.get("first_published") or item.get("updated_at"))
        return RawLead(
            title=title,
            company=clean_text(board.company or item.get("company_name") or board.slug),
            location=loc,
            country=infer_country(
                loc,
                default_country=board.default_country if loc else None,
                preferred_countries=profile.all_target_countries(),
            ),
            url=strip_tracking_params(raw_url),
            source_id=f"greenhouse:{board.slug}",
            description=desc or None,
            posted_at=posted.isoformat() if posted else None,
            needs_page_fetch=not bool(desc),
            evidence_verified=False,
        )


def _plain_or_html(posting: dict[str, Any], plain_k: str, html_k: str) -> str:
    if isinstance(p := posting.get(plain_k), str) and p.strip():
        return clean_text(p)
    return strip_html(h) if isinstance(h := posting.get(html_k), str) and h.strip() else ""


def _parse_lever_posting(
    posting: dict[str, Any], board: BoardTarget, profile: CandidateProfile
) -> RawLead | None:
    title, raw_url = (
        clean_text(posting.get("text")),
        posting.get("hostedUrl") or posting.get("applyUrl"),
    )
    if not title or not isinstance(raw_url, str) or not is_safe_http_url(raw_url):
        return None
    url, apply_url = strip_tracking_params(raw_url), posting.get("applyUrl")
    alt = (
        (c,)
        if isinstance(apply_url, str)
        and is_safe_http_url(apply_url)
        and (c := strip_tracking_params(apply_url)) != url
        else ()
    )
    cats = posting.get("categories")
    if isinstance(cats, dict):
        primary = clean_text(cats.get("location"))
        parts = list(
            dict.fromkeys(
                p
                for x in (
                    [primary]
                    + (
                        cats.get("allLocations")
                        if isinstance(cats.get("allLocations"), list)
                        else []
                    )
                )
                if (p := clean_text(x))
            )
        )
        loc, inf_text = primary or "; ".join(parts), "; ".join(parts)
    else:
        loc = inf_text = ""
    sections = [s for s in (_plain_or_html(posting, "descriptionPlain", "description"),) if s]
    if isinstance(lists := posting.get("lists"), list):
        for e in lists:
            if isinstance(e, dict) and (
                t := ": ".join(
                    p
                    for p in (
                        clean_text(e.get("text")),
                        strip_html(e.get("content")) if isinstance(e.get("content"), str) else "",
                    )
                    if p
                )
            ):
                sections.append(t)
    if extra := _plain_or_html(posting, "additionalPlain", "additional"):
        sections.append(extra)
    desc, posted = "\n\n".join(sections).strip(), parse_epoch_timestamp(posting.get("createdAt"))
    return RawLead(
        title=title,
        company=clean_text(board.company or board.slug),
        location=loc,
        country=try_normalize_country(posting.get("country"))
        or infer_country(
            inf_text,
            default_country=board.default_country,
            preferred_countries=profile.all_target_countries(),
        ),
        url=url,
        alternate_urls=alt,
        source_id=f"lever:{board.slug}",
        description=desc or None,
        posted_at=posted.isoformat() if posted else None,
        needs_page_fetch=not bool(desc),
        evidence_verified=False,
    )


class LeverAdapter(BaseATSBoardsAdapter):
    source_id, provider_label, api_url_tmpl = "lever", "Lever", LEVER_API_URL_TMPL

    def _extract_items(self, payload: Any) -> list[Any] | None:
        return payload if isinstance(payload, list) else None

    def _parse_item(
        self, item: dict[str, Any], board: BoardTarget, profile: CandidateProfile
    ) -> RawLead | None:
        return _parse_lever_posting(item, board, profile)
