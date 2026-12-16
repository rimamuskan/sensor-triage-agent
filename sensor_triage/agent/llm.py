"""The model side of the agent, behind a two-method protocol.

Only two steps need a model: reading the question, and writing the answer.
Everything else is deterministic code, which is why most of this project can be
tested without any model at all.

``OpenAICompatibleLLM`` posts to any OpenAI-shaped ``/chat/completions``
endpoint, so OpenAI, Groq, OpenRouter, Together, Ollama and vLLM are a config
change rather than a code change. The trade-off: it is a small httpx client
instead of LangChain's chat model wrapper, so the only framework in the project
is LangGraph itself, and tests swap a stub in without patching a framework.
"""

from __future__ import annotations

import json
from typing import Any, Protocol, Sequence

import httpx

from sensor_triage.agent.state import Classification
from sensor_triage.config import Settings, get_settings
from sensor_triage.errors import LLMError

CLASSIFY_PROMPT = """You turn one question about IoT sensor data into a JSON request.

Return ONLY a JSON object with these keys:
  intent: "anomalies" for flagged readings, "quality_score" for the data
          quality of an ingestion job, "device_stats" for statistics about one
          device, "docs" for questions about how the platform or its methods
          work (definitions, formulas, thresholds, endpoints), or "unknown"
          when none of those can answer it
  device_id: a device such as "DEV-001", or null
  metric: "temperature", "vibration" or "humidity", or null
  from_ts: ISO 8601 window start, or null
  to_ts: ISO 8601 window end, or null
  job_id: integer, or null
"""

DOCS_PROMPT = """You answer one question using only the documentation passages below.

Rules:
- Use only what the passages say. If they do not answer it, say so.
- Name the document you took the answer from, in the form (see anomaly-methods.md).
- Two or three sentences, plain text, no markdown, no preamble.
"""

SUMMARY_PROMPT = """You answer one question about IoT sensor data using only the tool result below.

Rules:
- Use only numbers and facts that appear in the JSON. Never invent a number.
- If the result has no rows, say so plainly.
- Two or three sentences, plain text, no markdown, no preamble.
"""


class LLM(Protocol):
    """What the agent needs from a model. Two methods, nothing else."""

    async def classify(self, question: str) -> Classification:
        """Read the question and decide which tool it needs."""
        ...

    async def summarise(
        self, question: str, tool_name: str, data: dict[str, Any]
    ) -> str:
        """Write the answer from the tool's data."""
        ...

    async def answer_from_docs(
        self, question: str, passages: Sequence[tuple[str, str]]
    ) -> str:
        """Answer from documentation passages, each as (source, text)."""
        ...


class OpenAICompatibleLLM:
    """Minimal client for an OpenAI-shaped chat completions endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise LLMError(
                "LLM_API_KEY is not set; export it, or run with the stub model",
                details={"variable": "LLM_API_KEY"},
            )
        self._model = model
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    @classmethod
    def from_settings(
        cls, settings: Settings | None = None, **kwargs: Any
    ) -> "OpenAICompatibleLLM":
        """Build from environment settings. Any OpenAI-compatible base URL works."""
        config = settings or get_settings()
        base_url = config.llm_base_url or "https://api.openai.com/v1"
        return cls(
            base_url=base_url, model=config.llm_model, api_key=config.llm_api_key, **kwargs
        )

    async def __aenter__(self) -> "OpenAICompatibleLLM":
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Release the connection pool."""
        await self._http.aclose()

    async def classify(self, question: str) -> Classification:
        """Ask the model for a JSON request, then validate it."""
        content = await self._complete(
            system=CLASSIFY_PROMPT, user=question, json_object=True
        )
        try:
            payload = json.loads(content)
        except ValueError as exc:
            raise LLMError(
                "the model did not return JSON for the classification",
                details={"preview": content[:200]},
            ) from exc
        try:
            return Classification.model_validate(payload)
        except ValueError as exc:
            raise LLMError(
                "the model returned a classification in the wrong shape",
                details={"preview": content[:200]},
            ) from exc

    async def summarise(
        self, question: str, tool_name: str, data: dict[str, Any]
    ) -> str:
        """Ask the model to answer the question from the tool's data."""
        payload = json.dumps(data, default=str)
        if len(payload) > 6000:
            payload = payload[:6000] + "... (truncated)"
        user = f"Question: {question}\nTool: {tool_name}\nTool result: {payload}"
        return await self._complete(system=SUMMARY_PROMPT, user=user, json_object=False)

    async def answer_from_docs(
        self, question: str, passages: Sequence[tuple[str, str]]
    ) -> str:
        """Ask the model to answer from retrieved passages, naming the source."""
        blocks = []
        for source, text in passages:
            trimmed = " ".join(text.split())
            if len(trimmed) > 1200:
                trimmed = trimmed[:1200] + "..."
            blocks.append(f"[{source}] {trimmed}")
        user = f"Question: {question}\n\nPassages:\n" + "\n\n".join(blocks)
        return await self._complete(system=DOCS_PROMPT, user=user, json_object=False)

    async def _complete(self, *, system: str, user: str, json_object: bool) -> str:
        """One chat completion, with the provider's errors mapped to LLMError."""
        body: dict[str, Any] = {
            "model": self._model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_object:
            body["response_format"] = {"type": "json_object"}
        try:
            response = await self._http.post("/chat/completions", json=body)
        except httpx.TimeoutException as exc:
            raise LLMError("the model call timed out") from exc
        except httpx.TransportError as exc:
            raise LLMError(
                f"could not reach the model endpoint: {type(exc).__name__}"
            ) from exc
        if response.status_code >= 400:
            raise LLMError(
                f"the model endpoint returned {response.status_code}",
                status=response.status_code,
                details={"body_preview": response.text[:300]},
            )
        try:
            return response.json()["choices"][0]["message"]["content"].strip()
        except (ValueError, KeyError, IndexError, AttributeError) as exc:
            raise LLMError(
                "the model endpoint returned an unexpected body",
                details={"body_preview": response.text[:300]},
            ) from exc
