"""Lever Postings API discovery adapter."""

from __future__ import annotations

from typing import Any

from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import BoardTarget, RawLead
from job_crawler.sources._utils import (
    BaseATSBoardsAdapter,
    clean_text,
    infer_country,
    is_safe_http_url,
    parse_epoch_timestamp,
    strip_html,
    strip_tracking_params,
    try_normalize_country,
)

LEVER_API_URL_TMPL = "https://api.lever.co/v0/postings/{slug}?mode=json"


def _plain_or_html(posting: dict[str, Any], plain_key: str, html_key: str) -> str:
    if isinstance(p := posting.get(plain_key), str) and p.strip():
        return clean_text(p)
    if isinstance(h := posting.get(html_key), str) and h.strip():
        return strip_html(h)
    return ""


def _extract_lever_description(posting: dict[str, Any]) -> str:
    sections: list[str] = [s for s in (_plain_or_html(posting, "descriptionPlain", "description"),) if s]
    if isinstance(lists := posting.get("lists"), list):
        for entry in lists:
            if not isinstance(entry, dict):
                continue
            heading = clean_text(entry.get("text"))
            body = strip_html(entry.get("content")) if isinstance(entry.get("content"), str) else ""
            if text := ": ".join(p for p in (heading, body) if p):
                sections.append(text)
    if extra := _plain_or_html(posting, "additionalPlain", "additional"):
        sections.append(extra)
    return "\n\n".join(sections).strip()


def _extract_lever_location(posting: dict[str, Any]) -> tuple[str, str]:
    cats = posting.get("categories")
    if not isinstance(cats, dict):
        return "", ""
    primary = clean_text(cats.get("location"))
    parts = list(dict.fromkeys(
        p for x in ([primary] + (cats.get("allLocations") if isinstance(cats.get("allLocations"), list) else []))
        if (p := clean_text(x))
    ))
    return primary or "; ".join(parts), "; ".join(parts)


def _parse_lever_posting(posting: dict[str, Any], board: BoardTarget, profile: CandidateProfile) -> RawLead | None:
    title, raw_url = clean_text(posting.get("text")), posting.get("hostedUrl") or posting.get("applyUrl")
    if not title or not isinstance(raw_url, str) or not is_safe_http_url(raw_url):
        return None
    url = strip_tracking_params(raw_url)
    apply_url = posting.get("applyUrl")
    alt = (cleaned,) if isinstance(apply_url, str) and is_safe_http_url(apply_url) and (cleaned := strip_tracking_params(apply_url)) != url else ()
    loc, inf_text = _extract_lever_location(posting)
    country = try_normalize_country(posting.get("country")) or infer_country(
        inf_text, default_country=board.default_country, preferred_countries=profile.all_target_countries()
    )
    desc = _extract_lever_description(posting)
    posted = parse_epoch_timestamp(posting.get("createdAt"))
    return RawLead(
        title=title, company=clean_text(board.company or board.slug), location=loc, country=country,
        url=url, alternate_urls=alt, source_id=f"lever:{board.slug}", description=desc or None,
        posted_at=posted.isoformat() if posted else None, needs_page_fetch=not bool(desc), evidence_verified=False,
    )


class LeverAdapter(BaseATSBoardsAdapter):
    """Failure-isolated adapter for Lever public postings APIs."""

    source_id: str = "lever"
    provider_label: str = "Lever"
    api_url_tmpl: str = LEVER_API_URL_TMPL

    def _extract_items(self, payload: Any) -> list[Any] | None:
        return payload if isinstance(payload, list) else None

    def _parse_item(self, item: dict[str, Any], board: BoardTarget, profile: CandidateProfile) -> RawLead | None:
        return _parse_lever_posting(item, board, profile)
