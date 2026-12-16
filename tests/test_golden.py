"""The golden dataset: every case in tests/golden/cases.json.

Each case asserts the status, the tool, the arguments and what the answer must
contain. CI runs this file as its own step, so a regression fails the build with
the case id in the failure.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from sensor_triage.agent.nodes import AgentDeps
from sensor_triage.evals.golden import GOLDEN_PATH, check_case, load_cases, run_case
from sensor_triage.evals.stub_model import KeywordRouterLLM
from sensor_triage.platform_client import RetryPolicy, SensorPlatformClient
from sensor_triage.rag.embeddings import HashingEmbedder
from sensor_triage.rag.store import RagIndex, build_from_project
from tests.conftest import BASE_URL, TEST_KEY

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CASES = load_cases(GOLDEN_PATH)

_DOCS_INDEX: RagIndex | None = None


def docs_index() -> RagIndex:
    """One in-memory index over the real docs, built once for the whole module."""
    global _DOCS_INDEX
    if _DOCS_INDEX is None:
        index = RagIndex.ephemeral(HashingEmbedder(), name="golden_docs")
        build_from_project(PROJECT_ROOT, HashingEmbedder(), index=index, max_tokens=300)
        _DOCS_INDEX = index
    return _DOCS_INDEX


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
async def test_golden_case(case, fake_app, faults) -> None:
    """Run one case against the fake platform with the stand-in model."""
    if case.platform == "unavailable":
        faults.fail_times = 99
    api_key = "wrong-key" if case.platform == "bad_key" else TEST_KEY
    client = SensorPlatformClient(
        BASE_URL,
        api_key,
        retry_policy=RetryPolicy(max_retries=0),
        transport=httpx.ASGITransport(app=fake_app),
    )

    async with client:
        state = await run_case(
            case,
            AgentDeps(llm=KeywordRouterLLM(), client=client, retriever=docs_index()),
        )

    assert check_case(case, state) == []


def test_the_dataset_has_the_size_the_spec_asked_for() -> None:
    assert 20 <= len(CASES) <= 30


def test_case_ids_are_unique() -> None:
    ids = [case.id for case in CASES]
    assert len(ids) == len(set(ids))


def test_the_edge_cases_the_spec_named_are_present() -> None:
    """Unknown device, tool failure and ambiguous question are required, not optional."""
    ids = {case.id for case in CASES}
    assert "g11-unknown-device" in ids
    assert "g13-platform-down" in ids
    assert "g14-bad-api-key" in ids
    assert "g15-ambiguous-no-device" in ids


def test_every_case_expects_something() -> None:
    """A case with no tool, no keywords and no attempt count would assert nothing."""
    for case in CASES:
        assert (
            case.expected_tool
            or case.expected_argument_keys
            or case.expected_answer_keywords
            or case.expected_attempts is not None
        ), f"{case.id} asserts nothing"
