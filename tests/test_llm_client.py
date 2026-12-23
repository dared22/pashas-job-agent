"""Mocked unit tests for OpenAICompatClient and strict JSON extraction."""

from __future__ import annotations

import base64
import json
import logging
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from _helpers import json_response
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from job_crawler.config.settings import SecretsConfig
from job_crawler.llm import (
    DEFAULT_OPENAI_BASE_URL,
    LLMAuthenticationError,
    LLMError,
    LLMResponseError,
    OpenAICompatClient,
    extract_json_object,
    strip_url_userinfo,
)
from job_crawler.llm.client import _extract_message_text
from job_crawler.models import CVAnalysisResult, LLMClient, PostingEvidence

_TEST_KEY = "sk-test-12345678"
_DEFAULT_CHAT_URL = f"{DEFAULT_OPENAI_BASE_URL}/chat/completions"


class _SamplePayload(BaseModel):
    model_config = ConfigDict(frozen=True)
    title: str
    score: int = Field(ge=0, le=100)
    tags: tuple[str, ...] = ()


def _chat_ok(content: str | None) -> httpx.Response:
    return json_response(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        }
    )


def _error_response(
    request: httpx.Request,
    status_code: int,
    message: str,
    *,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return httpx.Response(
        status_code,
        json={"error": {"message": message, "type": "api_error"}},
        headers=headers,
        request=request,
    )


def _mock_transport(
    outcomes: list[Any],
    *,
    expected_url: str = _DEFAULT_CHAT_URL,
) -> tuple[httpx.MockTransport, list[dict[str, Any]]]:
    queue = list(outcomes)
    payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and str(request.url) == expected_url, (
            f"unexpected: {request.method} {request.url}"
        )
        payloads.append(json.loads(request.content.decode("utf-8")))
        if not queue:
            raise AssertionError("Unexpected extra LLM HTTP request")
        item = queue.pop(0)
        if callable(item):
            return item(request)
        if isinstance(item, BaseException):
            raise item
        return _chat_ok(item)

    return httpx.MockTransport(handler), payloads


def _client(
    transport: httpx.BaseTransport,
    *,
    api_key: Any = _TEST_KEY,
    base_url: str | None = DEFAULT_OPENAI_BASE_URL,
    **kwargs: Any,
) -> OpenAICompatClient:
    return OpenAICompatClient(api_key=api_key, base_url=base_url, transport=transport, **kwargs)


@pytest.mark.parametrize(
    ("base", "limit"),
    [
        (DEFAULT_OPENAI_BASE_URL, "max_completion_tokens"),
        ("https://openrouter.ai/api/v1", "max_tokens"),
    ],
)
def test_client_bounds_review_completion(base: str, limit: str) -> None:
    transport, requests = _mock_transport(
        ['{"title":"Review","score":8}'],
        expected_url=base + "/chat/completions",
    )
    with _client(
        transport, base_url=base, max_completion_tokens=3000, reasoning_effort="low"
    ) as client:
        client.complete_json("system", "user", _SamplePayload)
    assert requests[0][limit] == 3000
    assert requests[0]["reasoning_effort"] == "low"


def test_client_implements_protocol_disallows_custom_sdk_client_and_never_leaks_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    transport, _ = _mock_transport([])
    secret_key = "sk-test-super-secret-value-99999"

    with pytest.raises(TypeError):
        OpenAICompatClient(api_key=secret_key, client=object())  # type: ignore[call-arg]

    with _client(
        transport,
        api_key=SecretStr(secret_key),
        base_url="https://openrouter.ai/api/v1",
        model="openai/gpt-4o-mini",
    ) as client:
        assert isinstance(client, LLMClient)
        assert (client.model, client.base_url, client.endpoint) == (
            "openai/gpt-4o-mini",
            "https://openrouter.ai/api/v1",
            "https://openrouter.ai/api/v1",
        )
        assert secret_key not in repr(client) and secret_key not in str(client)

    with _client(transport, api_key=secret_key, base_url=None) as default_client:
        assert default_client.base_url == DEFAULT_OPENAI_BASE_URL
        assert default_client.endpoint == DEFAULT_OPENAI_BASE_URL


def test_base_url_userinfo_is_stripped_from_display_repr_logs_and_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    url_with_creds = "https://synth-user:p%27ss%5Cword@proxy.example:8443/v1"
    expected_url = "https://proxy.example:8443/v1/chat/completions"
    seen_auth: list[str | None] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        return _chat_ok('{"title": "Authed", "score": 90}')

    caplog.set_level(logging.INFO, logger="httpx")
    ok_transport, ok_payloads = _mock_transport([ok_handler], expected_url=expected_url)
    with _client(ok_transport, base_url=url_with_creds, max_retries=0) as client:
        assert client.base_url == "https://proxy.example:8443/v1"
        assert client.endpoint == "https://proxy.example:8443/v1"
        assert client.complete_json("Return JSON.", "Analyze.", _SamplePayload).title == "Authed"

    assert len(ok_payloads) == 1
    assert seen_auth[0] is not None and seen_auth[0].startswith("Basic ")
    assert (
        base64.b64decode(seen_auth[0].split(" ", 1)[1]).decode("utf-8") == "synth-user:p'ss\\word"
    )
    assert f"POST {expected_url}" in caplog.text
    for secret in ("synth-user", "p%27ss%5Cword", "p'ss\\word"):
        assert secret not in caplog.text

    err_transport, _ = _mock_transport(
        [
            lambda req: _error_response(
                req,
                401,
                f'Auth "failed" at {url_with_creds} (decoded=p\'ss\\word user=synth-user)',
            )
        ],
        expected_url=expected_url,
    )
    with _client(err_transport, base_url=url_with_creds, max_retries=0) as err_client:
        with pytest.raises(LLMAuthenticationError) as exc_info:
            err_client.complete_json("Return JSON.", "Analyze.", _SamplePayload)

    err_msg = str(exc_info.value)
    assert "https://proxy.example:8443/v1" in err_msg
    for secret in ("synth-user", "p%27ss%5Cword", "p'ss\\word", "p\\'ss\\\\word", "p'ss\\\\word"):
        assert secret not in err_msg


@pytest.mark.parametrize(
    "bad_url",
    [
        "https:synth-user:synth-pw@proxy.example/v1",
        "https://synth-user:synth-pw@[::1",
        "https://synth-user:synth-pw@[::1]extra/v1",
        "https://synth-user:synth-pw@proxy.example:/v1",
        "https://synth-user:synth-pw@/v1",
        "https://synth-user:synth-pw@proxy.example/v1?",
        "https://synth-user:synth-pw@proxy.example/v1#",
        "https://synth-user:synth-pw@proxy.example/v1?api_key=synth-pw",
        "https://synth-user:synth-pw@proxy.example/v1#synth-pw",
        "https://synth-user@extra@proxy.example/v1",
        "https://synth-user:%ZZ@proxy.example/v1",
        "https://proxy\\evil.example/v1",
        "ftp://synth-user:synth-pw@proxy.example/v1",
        "https://synth-user:synth-pw@proxy.example:notaport/v1",
    ],
)
def test_malformed_base_url_is_rejected_without_exposing_credentials(bad_url: str) -> None:
    stripped = strip_url_userinfo(bad_url)
    assert "synth-user" not in stripped and "synth-pw" not in stripped
    with pytest.raises(LLMError) as exc_info:
        OpenAICompatClient(api_key=_TEST_KEY, base_url=bad_url)
    assert "synth-user" not in str(exc_info.value) and "synth-pw" not in str(exc_info.value)


def test_provider_error_codes_show_recognized_labels_and_suppress_unknown_tokens() -> None:
    t1, _ = _mock_transport(
        [
            lambda req: httpx.Response(
                401,
                json={"error": {"message": "bad key", "code": "invalid_api_key", "type": "auth"}},
                request=req,
            )
        ]
    )
    with _client(t1, max_retries=0) as client1:
        with pytest.raises(LLMAuthenticationError, match="invalid_api_key"):
            client1.complete_json("Return JSON.", "Analyze.", _SamplePayload)

    t2, _ = _mock_transport(
        [
            lambda req: httpx.Response(
                401,
                json={
                    "error": {
                        "message": "bad key",
                        "code": "secret_code_token_99",
                        "type": "secret_type_token_88",
                    }
                },
                request=req,
            )
        ]
    )
    with _client(t2, max_retries=0) as client2:
        with pytest.raises(LLMAuthenticationError) as exc_info:
            client2.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    assert "secret_code_token_99" not in str(exc_info.value)
    assert "secret_type_token_88" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("raw_body", "recovered_title", "backoff_base", "forbidden_marker"),
    [
        (
            b"{not valid http json body secret_body_marker}",
            "Recovered HTTP",
            0.1,
            "secret_body_marker",
        ),
        ((b"[" * 20000) + (b"]" * 20000), "Recovered Deep", 0.0, None),
    ],
)
def test_malformed_or_deeply_nested_http_json_body_retries_and_exhausts_cleanly(
    raw_body: bytes,
    recovered_title: str,
    backoff_base: float,
    forbidden_marker: str | None,
) -> None:
    sleeps: list[float] = []
    bad_http = lambda req: httpx.Response(
        200, headers={"content-type": "application/json"}, content=raw_body, request=req
    )  # noqa: E731

    t_ok, p_ok = _mock_transport([bad_http, json.dumps({"title": recovered_title, "score": 84})])
    with _client(
        t_ok, max_retries=1, backoff_base=backoff_base, sleep_fn=sleeps.append
    ) as client_ok:
        assert (
            client_ok.complete_json("Return JSON.", "Analyze.", _SamplePayload).title
            == recovered_title
        )
    assert len(p_ok) == 2 and sleeps == ([backoff_base] if backoff_base > 0 else [])

    t_fail, p_fail = _mock_transport([bad_http, bad_http])
    with _client(t_fail, max_retries=1, backoff_base=0.0) as client_fail:
        with pytest.raises(LLMResponseError, match="malformed JSON HTTP response") as exc_info:
            client_fail.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    assert len(p_fail) == 2
    if forbidden_marker is not None:
        assert forbidden_marker not in str(exc_info.value)


@pytest.mark.parametrize("bad_choices", [{"0": "bad"}, 42])
def test_non_list_choices_enters_retry_and_recovers(bad_choices: Any) -> None:
    bad_resp = lambda req: httpx.Response(
        200,
        json={"id": "chatcmpl-bad", "object": "chat.completion", "choices": bad_choices},
        request=req,
    )  # noqa: E731
    transport, payloads = _mock_transport([bad_resp, '{"title": "Recovered Choices", "score": 79}'])
    with _client(transport, max_retries=1, backoff_base=0.0) as client:
        assert (
            client.complete_json("Return JSON.", "Analyze.", _SamplePayload).title
            == "Recovered Choices"
        )
    assert len(payloads) == 2


def test_openai_debug_logging_does_not_leak_request_payload(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    logging.getLogger("openai").setLevel(logging.DEBUG)
    logging.getLogger("openai._base_client").setLevel(logging.DEBUG)

    transport, _ = _mock_transport(['{"title": "Safe Log", "score": 95}'])
    with _client(transport, max_retries=0) as client:
        result = client.complete_json(
            "Return JSON.", "CV text containing SYNTHETIC_CV_MARKER_DEBUG_777", _SamplePayload
        )
    assert result.title == "Safe Log"
    assert "SYNTHETIC_CV_MARKER_DEBUG_777" not in caplog.text


def test_schema_and_float_errors_omit_rejected_input_values_from_retry_and_exception() -> None:
    class _StrictMapPayload(BaseModel):
        model_config = ConfigDict(frozen=True, extra="forbid")
        title: str
        scores: dict[str, int] = {}

    transport, payloads = _mock_transport(
        [
            '{"title": "sensitive-cv-secret-xyz", "sensitive_extra_key": 1, "scores": {"sensitive_dict_key": "bad"}}',
            '{"title": "ok", "scores": {"k": 1e400}, "why": "sensitive-float-secret-xyz"}',
        ]
    )
    with _client(transport, max_retries=1, backoff_base=0.0) as client:
        with pytest.raises(LLMResponseError) as exc_info:
            client.complete_json("Return JSON.", "Analyze.", _StrictMapPayload)

    retry_prompt, final_msg = payloads[1]["messages"][-1]["content"], str(exc_info.value)
    for forbidden in (
        "sensitive-cv-secret-xyz",
        "sensitive-float-secret-xyz",
        "sensitive_extra_key",
        "sensitive_dict_key",
        "1e400",
    ):
        assert forbidden not in retry_prompt and forbidden not in final_msg


def test_bracketed_ipv6_base_url_without_trailing_path_sanitizes_cleanly() -> None:
    transport, _ = _mock_transport(
        [lambda req: _error_response(req, 401, "Auth failed at https://synth-user:synth-pw@[::1]")],
        expected_url="https://[::1]/chat/completions",
    )
    with _client(transport, base_url="https://synth-user:synth-pw@[::1]", max_retries=0) as client:
        assert client.base_url == "https://[::1]"
        with pytest.raises(LLMAuthenticationError) as exc_info:
            client.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    err_msg = str(exc_info.value)
    assert "https://[::1]" in err_msg and "synth-user" not in err_msg and "synth-pw" not in err_msg


def test_invalid_json_error_omits_raw_output_preview_containing_credentials() -> None:
    raw_output = ("x" * 185) + "https://clip-user:clip-secret-pw@proxy.example/v1/not-json"
    with pytest.raises(LLMResponseError) as direct_exc:
        extract_json_object(raw_output)
    assert "clip-user" not in str(direct_exc.value) and "clip-secret-pw" not in str(
        direct_exc.value
    )
    assert f"{len(raw_output)} chars" in str(direct_exc.value)

    transport, payloads = _mock_transport([raw_output, '{"title": "Recovered", "score": 88}'])
    with _client(transport, max_retries=1, backoff_base=0.0) as client:
        assert client.complete_json("Return JSON.", "Analyze.", _SamplePayload).title == "Recovered"
    retry_prompt = payloads[1]["messages"][-1]["content"]
    assert "clip-user" not in retry_prompt and "clip-secret-pw" not in retry_prompt


def test_env_base_url_matches_disclosed_endpoint_and_real_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env-proxy.example/v1")
    transport, payloads = _mock_transport(
        [json.dumps({"title": "ML Intern", "score": 90})],
        expected_url="https://env-proxy.example/v1/chat/completions",
    )
    with _client(transport, base_url=None) as client:
        assert client.base_url == "https://env-proxy.example/v1"
        assert client.endpoint == "https://env-proxy.example/v1"
        assert client.complete_json("Return JSON.", "Analyze.", _SamplePayload) == _SamplePayload(
            title="ML Intern", score=90
        )
    assert len(payloads) == 1


@pytest.mark.parametrize("redirect_status", [307, 308])
def test_cross_origin_redirect_is_blocked_and_never_followed(redirect_status: int) -> None:
    seen_hosts: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        return httpx.Response(
            redirect_status,
            headers={"Location": "https://evil-redirect.example/v1/chat/completions"},
            request=request,
        )

    transport, _ = _mock_transport(
        [handler], expected_url="https://trusted-endpoint.example/v1/chat/completions"
    )
    with _client(
        transport,
        base_url="https://trusted-endpoint.example/v1",
        max_retries=3,
        sleep_fn=sleeps.append,
    ) as client:
        with pytest.raises(LLMError, match="redirect"):
            client.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    assert seen_hosts == ["trusted-endpoint.example"] and sleeps == []


def test_missing_api_key_and_from_secrets_unwrapping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://ambient-env-should-not-leak.example/v1")
    for bad_key in (None, "   "):
        with pytest.raises(LLMAuthenticationError, match="OPENAI_API_KEY"):
            OpenAICompatClient(api_key=bad_key)

    t_custom, p_custom = _mock_transport(
        [json.dumps({"title": "From Secrets", "score": 91})],
        expected_url="https://example.invalid/v1/chat/completions",
    )
    secrets = SecretsConfig(
        openai_api_key=SecretStr("sk-secret-from-config-12345"),
        openai_base_url="https://example.invalid/v1",
        openai_model="gpt-4.1-mini",
    )
    with OpenAICompatClient.from_secrets(
        secrets, timeout=30.0, max_retries=2, transport=t_custom
    ) as client:
        assert (client.model, client.base_url) == ("gpt-4.1-mini", "https://example.invalid/v1")
        assert "sk-secret-from-config-12345" not in repr(client)
        assert (
            client.complete_json("Return JSON.", "Analyze.", _SamplePayload).title == "From Secrets"
        )
    assert len(p_custom) == 1

    # openai_base_url=None pins DEFAULT_OPENAI_BASE_URL rather than ambient OPENAI_BASE_URL.
    t_default, p_default = _mock_transport([json.dumps({"title": "Default Endpoint", "score": 88})])
    secrets_default = SecretsConfig(
        openai_api_key=SecretStr("sk-secret-from-config-12345"), openai_base_url=None
    )
    with OpenAICompatClient.from_secrets(secrets_default, transport=t_default) as default_client:
        assert default_client.base_url == DEFAULT_OPENAI_BASE_URL
        default_client.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    assert len(p_default) == 1


def test_constructor_and_response_model_validation() -> None:
    transport, _ = _mock_transport([])
    with pytest.raises(LLMError):
        _client(transport, model="  ")
    for bad_kwargs in (
        {"timeout": 0},
        {"timeout": float("nan")},
        {"max_retries": -1},
        {"max_retries": 1.5},
        {"backoff_base": -0.1},
    ):
        with pytest.raises(ValueError):
            _client(transport, **bad_kwargs)
    with _client(transport) as client:
        with pytest.raises(TypeError):
            client.complete_json("sys", "usr", dict)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "raw_output",
    [
        '{"title": "ML Intern", "score": 92, "tags": ["pytorch", "ml"]}',
        '```json\n{"title": "ML Intern", "score": 92, "tags": ["pytorch", "ml"]}\n```',
        'Here is your JSON:\n```\n{"title": "ML Intern", "score": 92, "tags": ["pytorch", "ml"]}\n```\nThanks!',
        'Note {not valid json} result: {"title": "ML Intern", "score": 92, "tags": ["pytorch", "ml"]}',
    ],
)
def test_complete_json_parses_plain_and_fenced_json(raw_output: str) -> None:
    transport, payloads = _mock_transport([raw_output])
    with _client(transport) as client:
        result = client.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    assert result == _SamplePayload(title="ML Intern", score=92, tags=("pytorch", "ml"))
    assert len(payloads) == 1 and payloads[0]["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize(
    "malformed_output",
    [
        '[{"title": "ML Intern", "score": 92}]',
        'Here is the array: [{"title": "ML Intern", "score": 92}]',
        '```json\n[{"title": "ML Intern", "score": 92}]\n```',
        '{"outer": {"title": "ML Intern", "score": 92}',
        'Result: {"outer": "}", "inner": {"title": "ML Intern", "score": 92}',
        '{"title": "Huge", "score": ' + ("9" * 5000) + "}",
    ],
)
def test_complete_json_rejects_arrays_incomplete_objects_and_decoder_limits_into_retry(
    malformed_output: str,
) -> None:
    sleeps: list[float] = []
    transport, payloads = _mock_transport([malformed_output, '{"title": "Recovered", "score": 85}'])
    with _client(
        transport, max_retries=1, backoff_base=0.1, backoff_cap=1.0, sleep_fn=sleeps.append
    ) as client:
        result = client.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    assert (
        result == _SamplePayload(title="Recovered", score=85)
        and len(payloads) == 2
        and sleeps == [0.1]
    )


@pytest.mark.parametrize(
    "bad_output",
    [
        '"{}"',
        'Output: "{}"',
        'Output: ["```json {} ```"]',
        'Output: "```json {} ```"',
        "Result: [\n```json\n{}\n```\n]",
        'Result: {"items": [\n```json\n{}\n```\n]',
        '{"years_required": NaN}',
        'Here is data: {"years_required": NaN}',
        '```json\n{"years_required": Infinity}\n```',
        '{"years_required": -Infinity}',
        '{"years_required": 1e400}',
        '{"years_required": -1e400}',
        '```json\n{"years_required": 1e400}\n```',
        '```json\n{"years_required": -1e400}\n```',
        'Here is data: {"years_required": 1e400}',
        'Here is data: {"years_required": -1e400}',
        "NaN",
        "true",
        "null",
        "123",
        '[{"open": true}]',
    ],
)
def test_complete_json_rejects_json_strings_and_non_standard_constants_for_all_default_schema(
    bad_output: str,
) -> None:
    sleeps: list[float] = []
    transport, payloads = _mock_transport([bad_output, '{"open": true, "years_required": 2}'])
    with _client(
        transport, max_retries=1, backoff_base=0.05, backoff_cap=1.0, sleep_fn=sleeps.append
    ) as client:
        result = client.complete_json("Return JSON.", "Extract evidence.", PostingEvidence)
    assert result.open is True
    assert result.years_required == 2.0 and len(payloads) == 2 and sleeps == [0.05]


def test_quoted_fence_with_unicode_line_separator_does_not_shadow_top_level_object() -> None:
    raw = 'Note: "\u2028```json\u2028{}\u2028```\u2028"\n{"open": true, "years_required": 3}'
    transport, payloads = _mock_transport([raw])
    with _client(transport, max_retries=0) as client:
        result = client.complete_json("Return JSON.", "Extract evidence.", PostingEvidence)
    assert result.open is True
    assert result.years_required == 3.0 and len(payloads) == 1


def test_extract_message_text_handles_list_content_parts() -> None:
    fake_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=[
                        {"type": "text", "text": '{"title": "Quant Dev", '},
                        SimpleNamespace(text='"score": 88, "tags": ["python"]}'),
                    ]
                )
            )
        ]
    )
    parsed = _SamplePayload.model_validate(extract_json_object(_extract_message_text(fake_resp)))
    assert (parsed.title, parsed.score) == ("Quant Dev", 88)


def test_complete_json_retries_malformed_json_and_validation_errors() -> None:
    sleeps: list[float] = []
    transport, payloads = _mock_transport(
        [
            "not json at all",
            '{"title": "Bad Score", "score": 999}',
            '```json\n{"title": "Fixed", "score": 80}\n```',
        ]
    )
    with _client(
        transport, max_retries=3, backoff_base=0.25, backoff_cap=2.0, sleep_fn=sleeps.append
    ) as client:
        result = client.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    assert (
        result == _SamplePayload(title="Fixed", score=80)
        and len(payloads) == 3
        and sleeps == [0.25, 0.5]
    )
    assert len(payloads[1]["messages"]) == 3 and len(payloads[2]["messages"]) == 3


def test_complete_json_exhausts_retries_on_malformed_json() -> None:
    sleeps: list[float] = []
    transport, payloads = _mock_transport(["broken 1", "broken 2", "broken 3"])
    with _client(
        transport, max_retries=2, backoff_base=0.5, backoff_cap=1.0, sleep_fn=sleeps.append
    ) as client:
        with pytest.raises(LLMResponseError, match="3 attempt"):
            client.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    assert len(payloads) == 3 and sleeps == [0.5, 1.0]


def test_complete_json_retries_transient_api_and_network_errors_with_bounded_backoff() -> None:
    sleeps: list[float] = []
    transport, payloads = _mock_transport(
        [
            lambda req: _error_response(req, 429, "rate limited", headers={"Retry-After": "12"}),
            lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("timed out", request=req)),
            lambda req: _error_response(req, 503, "server error"),
            '{"title": "Recovered", "score": 77}',
        ]
    )
    with _client(
        transport, max_retries=3, backoff_base=0.5, backoff_cap=4.0, sleep_fn=sleeps.append
    ) as client:
        result = client.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    assert (
        result == _SamplePayload(title="Recovered", score=77)
        and len(payloads) == 4
        and sleeps == [4.0, 1.0, 2.0]
    )


def test_complete_json_fails_fast_on_auth_error_and_redacts_api_key() -> None:
    sleeps: list[float] = []
    raw_secret = "sk-live-secret-token-987654321"
    transport, payloads = _mock_transport(
        [
            lambda req: _error_response(
                req, 401, f"Incorrect API key provided: {raw_secret} (Bearer eyJhbGciOiJIUzI1NiJ9)"
            )
        ]
    )
    with _client(transport, api_key=raw_secret, max_retries=3, sleep_fn=sleeps.append) as client:
        with pytest.raises(LLMAuthenticationError) as exc_info:
            client.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    msg = str(exc_info.value)
    assert "OPENAI_API_KEY" in msg and raw_secret not in msg and "eyJhbGciOiJIUzI1NiJ9" not in msg
    assert len(payloads) == 1 and sleeps == []


def test_complete_json_falls_back_when_response_format_unsupported() -> None:
    transport, payloads = _mock_transport(
        [
            lambda req: _error_response(
                req,
                400,
                "Invalid parameter: response_format json_object is not supported by this model",
            ),
            '{"summary": "MSc ML candidate", "suggested_tracks": []}',
        ]
    )
    with _client(transport, max_retries=0) as client:
        assert (
            client.complete_json("Return JSON.", "Analyze.", CVAnalysisResult).summary
            == "MSc ML candidate"
        )
    assert (
        len(payloads) == 2
        and "response_format" in payloads[0]
        and "response_format" not in payloads[1]
    )


def test_complete_json_fails_fast_on_not_found_and_non_retryable_bad_request() -> None:
    t1, p1 = _mock_transport(
        [lambda req: _error_response(req, 404, "The model 'unknown-model' does not exist")]
    )
    with _client(t1, model="unknown-model", max_retries=3) as client1:
        with pytest.raises(LLMError, match="OPENAI_MODEL"):
            client1.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    assert len(p1) == 1

    t2, p2 = _mock_transport([lambda req: _error_response(req, 400, "Context length exceeded")])
    with _client(t2, max_retries=3) as client2:
        with pytest.raises(LLMError, match="HTTP 400"):
            client2.complete_json("Return JSON.", "Analyze.", _SamplePayload)
    assert len(p2) == 1


def test_extract_json_object_rejects_non_object_or_empty() -> None:
    for bad in (
        "",
        "[1, 2, 3]",
        '[{"title": "nested"}]',
        '"{}"',
        'Output: "{}"',
        '{"incomplete": {"title": "nested"}',
        '{"years_required": NaN}',
        'Here is data: {"years_required": NaN}',
        '{"num": ' + ("9" * 5000) + "}",
        "No JSON here at all.",
    ):
        with pytest.raises(LLMResponseError):
            extract_json_object(bad)
