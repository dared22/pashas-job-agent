"""Unit tests for OpenRouter Jev Decisions client, JevConfig, and secrets resolution."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from job_crawler.config.secrets import (
    DEFAULT_JEV_MODEL,
    OPENROUTER_BASE_URL,
    OPENROUTER_DECISIONS_URL,
    SecretsConfig,
    load_secrets,
)
from job_crawler.llm import (
    NO_TRACK_MATCH,
    JevAuthenticationError,
    JevError,
    LLMResponseError,
    OpenRouterJevClient,
    build_full_text_questions,
    looks_non_english,
)
from job_crawler.models import (
    CandidateInfo,
    CandidateProfile,
    HardGatesConfig,
    JevConfig,
    RawLead,
    TrackConfig,
    TriageClient,
    VerifiedCandidate,
)


def _sample_profile() -> CandidateProfile:
    return CandidateProfile(
        candidate=CandidateInfo(
            summary="MSc ML student targeting early-career AI research and ML engineering."
        ),
        tracks=(
            TrackConfig(
                id="ai_research",
                name="AI Research",
                description="Research engineering and time-series ML",
                title_keywords=("research engineer", "applied scientist"),
            ),
            TrackConfig(
                id="ai_engineering",
                name="AI Engineering",
                description="Applied ML systems and PyTorch",
                title_keywords=("ml engineer", "ai engineer"),
            ),
        ),
        hard_gates=HardGatesConfig(max_years_required=5),
    )


def _sample_lead(*, title: str = "Junior ML Engineer", desc: str = "PyTorch role") -> RawLead:
    return RawLead(
        title=title,
        company="Nordic AI",
        location="Oslo, Norway",
        country="NO",
        url="https://example.com/jobs/123",
        source_id="greenhouse",
        description=desc,
    )


def test_secrets_jev_key_resolution_and_isolation(tmp_path) -> None:
    # Plain OpenAI key must NOT be used for OpenRouter Decisions API,
    # even when OPENAI_MODEL contains a slash without an explicit OpenRouter base URL.
    openai_only = load_secrets(
        cwd=tmp_path,
        env={"OPENAI_API_KEY": "sk-openai-only", "OPENAI_MODEL": "deepseek/deepseek-v4"},
        home=tmp_path,
    )
    assert openai_only.has_jev is False
    assert openai_only.effective_jev_api_key() is None
    assert openai_only.effective_jev_api_url() == OPENROUTER_DECISIONS_URL
    assert openai_only.effective_jev_model() == DEFAULT_JEV_MODEL

    # Dedicated OPENROUTER_API_KEY enables Jev directly.
    or_secrets = load_secrets(
        cwd=tmp_path,
        env={
            "OPENROUTER_API_KEY": "sk-or-secret-123",
            "JEV_MODEL": "typesafe/jev-latest",
            "JEV_API_URL": "https://openrouter.ai/api/alpha/decisions",
        },
        home=tmp_path,
    )
    assert or_secrets.has_jev is True
    assert or_secrets.effective_jev_api_key() == "sk-or-secret-123"
    assert or_secrets.effective_jev_model("typesafe/jev-1.14") == "typesafe/jev-latest"

    # When OPENAI_BASE_URL points to OpenRouter, OPENAI_API_KEY also works for Jev.
    via_base = SecretsConfig(
        openai_api_key="sk-or-via-openai",  # type: ignore[arg-type]
        openai_base_url=OPENROUTER_BASE_URL,
    )
    assert via_base.has_jev is True
    assert via_base.effective_jev_api_key() == "sk-or-via-openai"


def test_jev_config_and_candidate_validation() -> None:
    cfg = JevConfig()
    assert cfg.enabled is False
    assert cfg.model == DEFAULT_JEV_MODEL
    assert cfg.broad_recall is False
    assert cfg.reject_threshold == 0.88
    assert cfg.non_english_reject_threshold == 0.95

    with pytest.raises(ValidationError):
        JevConfig(model="   ")
    with pytest.raises(ValidationError):
        JevConfig(reject_threshold=math.nan)
    with pytest.raises(ValidationError):
        VerifiedCandidate(title="Role", url="https://example.com/1", jev_fit_score=5.5)

    cand = VerifiedCandidate(
        title="Role",
        url="https://example.com/1",
        jev_fit_score=4.25,
        jev_exceeds_max_years=False,
    )
    assert cand.jev_fit_score == 4.25
    assert cand.jev_exceeds_max_years is False


def test_looks_non_english_detection() -> None:
    assert looks_non_english(
        "Vi søker en dyktig utvikler. Arbeidsoppgaver inkluderer maskinlæring. Søknadsfrist 15. mars."
    ) is True
    assert looks_non_english(
        "We are hiring a Junior Machine Learning Engineer in Oslo to build PyTorch forecasting models."
    ) is False


def test_triage_metadata_wire_format_and_parsing() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == OPENROUTER_DECISIONS_URL
        assert request.headers["Authorization"] == "Bearer sk-or-test"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "id": "dec-1",
                "model": "typesafe/jev-1.14",
                "answers": {
                    "is_plausible_match": {"type": "noul", "noul": 0.91},
                    "is_senior_or_irrelevant": {"type": "noul", "noul": 0.08},
                    "coarse_track": {
                        "type": "choice",
                        "choice": "ai_engineering",
                        "probabilities": {"ai_engineering": 0.84, "ai_research": 0.12, "none": 0.04},
                    },
                },
            },
        )

    with OpenRouterJevClient(
        api_key="sk-or-test",
        transport=httpx.MockTransport(handler),
    ) as client:
        assert isinstance(client, TriageClient)
        result = client.triage_metadata(_sample_lead(), _sample_profile())

    assert len(captured) == 1
    assert captured[0]["model"] == DEFAULT_JEV_MODEL
    assert set(captured[0]["questions"].keys()) == {
        "is_plausible_match",
        "is_senior_or_irrelevant",
        "coarse_track",
    }
    assert result.is_plausible_match_prob == pytest.approx(0.91)
    assert result.is_senior_or_irrelevant_prob == pytest.approx(0.08)
    assert result.coarse_track == "ai_engineering"
    assert result.coarse_track_confidence == pytest.approx(0.84)
    assert result.detected_non_english is False


def test_triage_full_text_score_normalization_and_refusal() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {
                    "is_valid_single_posting": {"type": "noul", "noul": 0.99},
                    "is_open": {"type": "noul", "noul": 0.97},
                    "is_rolling": {"type": "refusal"},
                    "phd_required": {"type": "noul", "noul": 0.02},
                    "security_clearance": {"type": "noul", "noul": 0.01},
                    "exceeds_max_years": {"type": "noul", "noul": 0.05},
                    "pure_frontend": {"type": "noul", "noul": 0.03},
                    "nontechnical_pm": {"type": "noul", "noul": 0.01},
                    "track": {"type": "choice", "choice": "ai_research", "confidence": 0.9},
                    "seniority": {"type": "choice", "choice": "junior", "confidence": 0.87},
                    "profile_fit": {
                        "type": "score",
                        "score": 3.5,
                        "confidence": 0.82,
                        "legend": {
                            "0": "Unrelated",
                            "1": "Weak",
                            "2": "Plausible",
                            "3": "Strong",
                            "4": "Ideal",
                        },
                    },
                },
            },
        )

    with OpenRouterJevClient(
        api_key="sk-or-test",
        transport=httpx.MockTransport(handler),
    ) as client:
        res = client.triage_full_text(
            _sample_lead(),
            "We are looking for a Junior Research Engineer to work on forecasting models in PyTorch.",
            _sample_profile(),
        )

    assert res.is_valid_single_posting_prob == pytest.approx(0.99)
    assert res.is_open_prob == pytest.approx(0.97)
    assert res.is_rolling_prob is None  # refusal fails open
    assert res.phd_required_prob == pytest.approx(0.02)
    assert res.exceeds_max_years_prob == pytest.approx(0.05)
    assert res.track == "ai_research"
    assert res.seniority == "junior"
    # 0-indexed 3.5 on [0..4] normalizes to 4.5 on [1.0..5.0].
    assert res.profile_fit_score == pytest.approx(4.5)
    assert res.profile_fit_confidence == pytest.approx(0.82)


def test_triage_full_text_handles_one_indexed_score_legend() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {
                    "profile_fit": {
                        "type": "score",
                        "score": 4.2,
                        "legend": {"1": "a", "2": "b", "3": "c", "4": "d", "5": "e"},
                    }
                },
            },
        )

    with OpenRouterJevClient(
        api_key="sk-or-test",
        transport=httpx.MockTransport(handler),
    ) as client:
        res = client.triage_full_text(_sample_lead(), "Full posting text", _sample_profile())

    assert res.profile_fit_score == pytest.approx(4.2)


def test_jev_retries_on_429_and_529_and_blocks_redirects() -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "1.2"})
        if calls == 2:
            return httpx.Response(529, text="Overloaded")
        return httpx.Response(200, json={"answers": {"is_plausible_match": {"type": "noul", "noul": 0.8}}})

    with OpenRouterJevClient(
        api_key="sk-or-test",
        max_retries=2,
        sleep_fn=sleeps.append,
        transport=httpx.MockTransport(handler),
    ) as client:
        res = client.triage_metadata(_sample_lead(), _sample_profile())

    assert calls == 3
    assert sleeps[0] == pytest.approx(1.2)
    assert res.is_plausible_match_prob == pytest.approx(0.8)

    # Redirect must be blocked immediately without following.
    with OpenRouterJevClient(
        api_key="sk-or-test",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(302, headers={"Location": "https://evil.example/steal"})
        ),
    ) as client:
        with pytest.raises(JevError, match="redirect"):
            client.triage_metadata(_sample_lead(), _sample_profile())


def test_jev_auth_and_invalid_json_errors_never_leak_secret() -> None:
    secret = "sk-or-super-secret-value"
    with OpenRouterJevClient(
        api_key=secret,
        transport=httpx.MockTransport(lambda _r: httpx.Response(401, text="Unauthorized")),
    ) as client:
        assert secret not in repr(client)
        with pytest.raises(JevAuthenticationError) as exc_info:
            client.triage_metadata(_sample_lead(), _sample_profile())
        assert secret not in str(exc_info.value)

    with OpenRouterJevClient(
        api_key=secret,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text='{"answers": NaN}')),
    ) as client:
        with pytest.raises(LLMResponseError):
            client.triage_metadata(_sample_lead(), _sample_profile())


def test_jev_rejects_remote_http_and_userinfo_endpoints_before_sending() -> None:
    called = False

    def fail_if_called(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"answers": {}})

    with pytest.raises(JevError, match="HTTPS"):
        OpenRouterJevClient(
            api_key="sk-or-test",
            api_url="http://openrouter.ai/api/alpha/decisions",
            transport=httpx.MockTransport(fail_if_called),
        )
    with pytest.raises(JevError, match="userinfo"):
        OpenRouterJevClient(
            api_key="sk-or-test",
            api_url="https://user:pass@openrouter.ai/api/alpha/decisions",
            transport=httpx.MockTransport(fail_if_called),
        )
    assert called is False

    # Loopback HTTP remains permitted for local mocks/proxies.
    with OpenRouterJevClient(
        api_key="sk-or-test",
        api_url="http://127.0.0.1:8080/decisions",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"answers": {}})),
    ) as client:
        assert client.endpoint == "http://127.0.0.1:8080/decisions"


def test_jev_retries_remote_protocol_error_and_wraps_proxy_error() -> None:
    attempts = 0

    def disconnect_then_ok(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return httpx.Response(200, json={"answers": {"is_plausible_match": {"type": "noul", "noul": 0.7}}})

    with OpenRouterJevClient(
        api_key="sk-or-test",
        max_retries=2,
        sleep_fn=lambda _s: None,
        transport=httpx.MockTransport(disconnect_then_ok),
    ) as client:
        res = client.triage_metadata(_sample_lead(), _sample_profile())
    assert attempts == 2
    assert res.is_plausible_match_prob == pytest.approx(0.7)

    # Exhausted RemoteProtocolError raises JevError.
    def always_disconnect(_request: httpx.Request) -> httpx.Response:
        raise httpx.RemoteProtocolError("Server disconnected")

    with OpenRouterJevClient(
        api_key="sk-or-test",
        max_retries=1,
        sleep_fn=lambda _s: None,
        transport=httpx.MockTransport(always_disconnect),
    ) as client:
        with pytest.raises(JevError, match="RemoteProtocolError"):
            client.triage_metadata(_sample_lead(), _sample_profile())

    # ProxyError is wrapped cleanly into JevError.
    def proxy_fail(_request: httpx.Request) -> httpx.Response:
        raise httpx.ProxyError("Proxy tunnel failed")

    with OpenRouterJevClient(
        api_key="sk-or-test",
        max_retries=0,
        transport=httpx.MockTransport(proxy_fail),
    ) as client:
        with pytest.raises(JevError, match="ProxyError"):
            client.triage_metadata(_sample_lead(), _sample_profile())


def test_jev_treats_out_of_range_and_oversized_numbers_as_missing() -> None:
    huge_int = "9" * 400
    raw_body = (
        '{"answers": {'
        '"is_open": {"type": "noul", "noul": 1.2},'
        '"phd_required": {"type": "noul", "noul": -0.1},'
        f'"pure_frontend": {{"type": "noul", "noul": {huge_int}}},'
        '"profile_fit": {"type": "score", "score": 6.5, "legend": {"0": "a", "1": "b", "2": "c", "3": "d", "4": "e"}},'
        f'"track": {{"type": "choice", "choice": "ai_research", "confidence": {huge_int}}}'
        "}}"
    )

    with OpenRouterJevClient(
        api_key="sk-or-test",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=raw_body)),
    ) as client:
        res = client.triage_full_text(_sample_lead(), "Full text", _sample_profile())

    assert res.is_open_prob is None
    assert res.phd_required_prob is None
    assert res.pure_frontend_prob is None
    assert res.profile_fit_score is None
    assert res.track == "ai_research"
    assert res.track_confidence is None


def test_jev_track_named_none_does_not_collide_with_no_match_sentinel() -> None:
    profile = CandidateProfile(
        tracks=(
            TrackConfig(id="none", name="None Track", description="Explicit track named none"),
            TrackConfig(id="ai_research", name="AI Research"),
        ),
    )
    captured_criteria: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        q = body["questions"].get("coarse_track") or body["questions"]["track"]
        captured_criteria.append(q["criteria"])
        return httpx.Response(
            200,
            json={
                "answers": {
                    "coarse_track": {"type": "choice", "choice": "none", "confidence": 0.9},
                    "track": {"type": "choice", "choice": NO_TRACK_MATCH, "confidence": 0.92},
                }
            },
        )

    with OpenRouterJevClient(
        api_key="sk-or-test",
        transport=httpx.MockTransport(handler),
    ) as client:
        meta = client.triage_metadata(_sample_lead(), profile)
        full = client.triage_full_text(_sample_lead(), "Full text", profile)

    assert "none" in captured_criteria[0]
    assert NO_TRACK_MATCH in captured_criteria[0]
    assert meta.coarse_track == "none"
    assert full.track == NO_TRACK_MATCH


def test_jev_zero_max_years_criteria_aligns_with_months_requirement() -> None:
    profile = CandidateProfile(
        tracks=(TrackConfig(id="ai_research", name="AI Research"),),
        hard_gates=HardGatesConfig(max_years_required=0),
    )
    questions = build_full_text_questions(profile)
    years_q = questions["exceeds_max_years"]
    assert "months" in years_q["instructions"].lower()
    assert "months" in years_q["criteria"]["true"].lower()
    assert "at least 1" not in years_q["criteria"]["true"].lower()


def test_jev_loopback_http_ignores_env_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.evil.example:8888")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.evil.example:8888")
    with OpenRouterJevClient(
        api_key="sk-or-test",
        api_url="http://127.0.0.1:8080/decisions",
    ) as client:
        assert client._http_client._trust_env is False
        assert client._http_client._mounts == {}


def test_jev_suppresses_child_httpcore_debug_only_during_request() -> None:
    import logging

    captured: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record.getMessage())

    root_logger = logging.getLogger()
    child_logger = logging.getLogger("httpcore.http11")
    prev_root_level = root_logger.level
    prev_child_level = child_logger.level
    handler = _ListHandler()
    handler.setLevel(logging.DEBUG)
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.DEBUG)
    child_logger.setLevel(logging.DEBUG)

    try:
        def handler_fn(_request: httpx.Request) -> httpx.Response:
            child_logger.debug("inside-jev-sensitive-header")
            return httpx.Response(200, json={"answers": {}})

        child_logger.debug("before-jev-visible")
        with OpenRouterJevClient(
            api_key="sk-or-test",
            transport=httpx.MockTransport(handler_fn),
        ) as client:
            client.triage_metadata(_sample_lead(), _sample_profile())
        child_logger.debug("after-jev-visible")
    finally:
        root_logger.removeHandler(handler)
        root_logger.setLevel(prev_root_level)
        child_logger.setLevel(prev_child_level)

    assert "before-jev-visible" in captured
    assert "after-jev-visible" in captured
    assert "inside-jev-sensitive-header" not in captured


def test_jev_rejects_oversized_score_legend() -> None:
    oversized_legend = {str(i): f"level {i}" for i in range(8)}
    with OpenRouterJevClient(
        api_key="sk-or-test",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "answers": {
                        "profile_fit": {
                            "type": "score",
                            "score": 6.5,
                            "legend": oversized_legend,
                        }
                    }
                },
            )
        ),
    ) as client:
        res = client.triage_full_text(_sample_lead(), "Full text", _sample_profile())

    assert res.profile_fit_score is None
