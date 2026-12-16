"""Tests for the OpenAI-compatible client, with no real provider involved."""

from __future__ import annotations

import json

import httpx
import pytest

from sensor_triage.agent.llm import OpenAICompatibleLLM
from sensor_triage.errors import LLMError


def chat_response(content: str) -> httpx.Response:
    """The smallest body an OpenAI-shaped endpoint can return."""
    return httpx.Response(
        200, json={"choices": [{"message": {"role": "assistant", "content": content}}]}
    )


def build(handler, **kwargs) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(
        base_url="https://llm.test/v1",
        model="test-model",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


async def test_classify_sends_a_json_request_and_parses_it() -> None:
    seen: dict = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return chat_response('{"intent": "device_stats", "device_id": "DEV-001"}')

    llm = build(handler)
    async with llm:
        classification = await llm.classify("stats for DEV-001?")

    assert seen["url"] == "https://llm.test/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["temperature"] == 0
    assert classification.intent == "device_stats"
    assert classification.device_id == "DEV-001"


async def test_summarise_returns_the_model_text() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "response_format" not in body, "a summary is free text, not JSON"
        assert "31.89" in body["messages"][1]["content"], "the data goes into the prompt"
        return chat_response("  DEV-001 averaged 31.89 degrees.  ")

    llm = build(handler)
    async with llm:
        answer = await llm.summarise("mean temp?", "get_device_stats", {"mean": 31.89})

    assert answer == "DEV-001 averaged 31.89 degrees."


async def test_provider_error_becomes_a_typed_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="slow down")

    llm = build(handler)
    async with llm:
        with pytest.raises(LLMError) as excinfo:
            await llm.classify("anything")

    assert excinfo.value.status == 429
    assert excinfo.value.code == "llm_error"


async def test_non_json_classification_is_a_typed_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return chat_response("Sure! The answer is 42.")

    llm = build(handler)
    async with llm:
        with pytest.raises(LLMError) as excinfo:
            await llm.classify("anything")

    assert "did not return JSON" in excinfo.value.message


async def test_missing_key_is_refused_before_any_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no request should be made")

    with pytest.raises(LLMError) as excinfo:
        OpenAICompatibleLLM(
            base_url="https://llm.test/v1",
            model="test-model",
            api_key=None,
            transport=httpx.MockTransport(handler),
        )

    assert excinfo.value.details["variable"] == "LLM_API_KEY"
