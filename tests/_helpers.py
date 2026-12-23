"""Shared factories and HTTP/LLM test doubles used across the test suite."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from job_crawler.models import RawLead

T = TypeVar("T", bound=BaseModel)


class FakeLLMClient:
    """Deterministic fake LLMClient recording prompts and returning canned responses."""

    def __init__(
        self,
        responses: list[Any],
        *,
        model: str = "fake-gpt",
        base_url: str | None = None,
    ) -> None:
        self._responses = list(responses)
        self._model = model
        self._base_url = base_url
        self.calls: list[tuple[str, str, type[BaseModel]]] = []

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str | None:
        return self._base_url

    def complete_json(self, system: str, user: str, response_model: type[T]) -> T:
        self.calls.append((system, user, response_model))
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        assert isinstance(next_item, response_model)
        return next_item


def make_http_client(
    handler: Callable[[httpx.Request], httpx.Response],
    **kwargs: Any,
) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), **kwargs)


def html_response(body: str) -> httpx.Response:
    return httpx.Response(200, text=body, headers={"content-type": "text/html; charset=utf-8"})


def json_response(data: Any) -> httpx.Response:
    return httpx.Response(200, json=data)


def make_lead(**overrides: Any) -> RawLead:
    defaults: dict[str, Any] = {
        "title": "ML Engineer Graduate",
        "company": "Nordic AI",
        "location": "Oslo, Norway",
        "country": "NO",
        "url": "https://example.com/jobs/1",
        "source_id": "test",
    }
    defaults.update(overrides)
    return RawLead(**defaults)


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
