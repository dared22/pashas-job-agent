"""Protocols for discovery source adapters and search providers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from job_crawler.models.profile import CandidateProfile, _FrozenModel
from job_crawler.models.source import RawLead, SourceAttempt


class SearchHit(_FrozenModel):
    title: str
    url: str
    snippet: str = ""
    published_at: str | None = None


@runtime_checkable
class SearchProvider(Protocol):
    def search(self, query: str, count: int = 10) -> list[SearchHit]: ...


@runtime_checkable
class SourceAdapter(Protocol):
    source_id: str
    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]: ...
