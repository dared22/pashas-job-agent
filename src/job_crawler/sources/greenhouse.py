"""Greenhouse Job Board API discovery adapter."""

from __future__ import annotations

from typing import Any

from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import BoardTarget, RawLead
from job_crawler.sources._utils import (
    BaseATSBoardsAdapter,
    clean_text,
    infer_country,
    is_safe_http_url,
    parse_iso_datetime,
    strip_html,
    strip_tracking_params,
)

GREENHOUSE_API_URL_TMPL = "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"


_PLACEHOLDER_LOCATIONS = frozenset({"n/a", "na", "location", "none", "tbd", "unknown", "-"})


def _clean_location(raw: object) -> str:
    val = clean_text(raw)
    return "" if val.lower() in _PLACEHOLDER_LOCATIONS else val


def _extract_location(job: dict[str, Any]) -> str:
    loc = job.get("location")
    if name := _clean_location(loc.get("name") if isinstance(loc, dict) else loc if isinstance(loc, str) else ""):
        return name
    if isinstance(offices := job.get("offices"), list):
        parts = list(dict.fromkeys(
            p for o in offices if isinstance(o, dict) and (p := _clean_location(o.get("location") or o.get("name")))
        ))
        return "; ".join(parts)
    return ""


def _parse_greenhouse_job(job: dict[str, Any], board: BoardTarget, profile: CandidateProfile) -> RawLead | None:
    title, raw_url = clean_text(job.get("title")), job.get("absolute_url")
    if not title or not isinstance(raw_url, str) or not is_safe_http_url(raw_url):
        return None
    loc = _extract_location(job)
    raw_content = job.get("content")
    desc = strip_html(raw_content, unescape_first=True) if isinstance(raw_content, str) and raw_content.strip() else ""
    posted = parse_iso_datetime(job.get("first_published") or job.get("updated_at"))
    return RawLead(
        title=title, company=clean_text(board.company or job.get("company_name") or board.slug),
        location=loc,
        country=infer_country(loc, default_country=board.default_country if loc else None, preferred_countries=profile.all_target_countries()),
        url=strip_tracking_params(raw_url), source_id=f"greenhouse:{board.slug}",
        description=desc or None, posted_at=posted.isoformat() if posted else None,
        needs_page_fetch=not bool(desc), evidence_verified=False,
    )


class GreenhouseAdapter(BaseATSBoardsAdapter):
    """Failure-isolated adapter for Greenhouse public job board APIs."""

    source_id: str = "greenhouse"
    provider_label: str = "Greenhouse"
    api_url_tmpl: str = GREENHOUSE_API_URL_TMPL

    def _extract_items(self, payload: Any) -> list[Any] | None:
        return payload["jobs"] if isinstance(payload, dict) and isinstance(payload.get("jobs"), list) else None

    def _parse_item(self, item: dict[str, Any], board: BoardTarget, profile: CandidateProfile) -> RawLead | None:
        return _parse_greenhouse_job(item, board, profile)
