"""Agent tests: the three nodes on their own, then whole graph runs.

Every test uses the stub model and the fake platform, so the suite needs no
API key and no network.
"""

from __future__ import annotations

import pytest

from sensor_triage.agent.graph import build_graph, run_agent
from sensor_triage.agent.nodes import (
    CLARIFY_MESSAGE,
    AgentDeps,
    call_tool,
    classify_question,
    escalation_message,
    route_after_classify,
    route_after_tool,
    tool_call_for,
    write_summary,
)
from sensor_triage.agent.state import AgentState, Classification
from tests.conftest import MakeClient
from tests.stubs import StubLLM

ANOMALY_QUESTION = "Which readings were flagged as anomalies on DEV-001?"


def anomaly_classification() -> Classification:
    return Classification(intent="anomalies", device_id="DEV-001")


# --- pure helpers -------------------------------------------------------


def test_tool_call_for_anomalies_keeps_only_given_arguments() -> None:
    name, args = tool_call_for(Classification(intent="anomalies", device_id="DEV-001"))
    assert name == "list_anomalies"
    assert args == {"device_id": "DEV-001"}


def test_tool_call_for_quality_score_without_job_id() -> None:
    name, args = tool_call_for(Classification(intent="quality_score"))
    assert name == "get_quality_score"
    assert args == {}


def test_tool_call_for_device_stats_needs_a_device() -> None:
    assert tool_call_for(Classification(intent="device_stats")) == (None, {})


def test_tool_call_for_unknown_intent() -> None:
    assert tool_call_for(Classification(intent="unknown")) == (None, {})


def test_escalation_message_names_the_cause_and_the_attempts() -> None:
    message = escalation_message({"code": "upstream_unavailable", "message": "boom"}, 2)
    assert "could not retrieve data" in message
    assert "upstream_unavailable" in message
    assert "2 attempt" in message


def test_route_after_classify_picks_the_tool_or_the_answer() -> None:
    assert route_after_classify(AgentState(question="q", tool_name="list_anomalies")) == "call_tool"
    assert route_after_classify(AgentState(question="q")) == "write_summary"


def test_route_after_tool_retries_only_transient_failures() -> None:
    transient = AgentState(
        question="q",
        status="tool_failed",
        attempts=1,
        tool_result={"ok": False, "error": {"code": "upstream_timeout", "retryable": True}},
    )
    permanent = AgentState(
        question="q",
        status="tool_failed",
        attempts=1,
        tool_result={"ok": False, "error": {"code": "not_found", "retryable": False}},
    )
    exhausted = transient.model_copy(update={"attempts": 2})

    assert route_after_tool(transient) == "call_tool"
    assert route_after_tool(permanent) == "write_summary"
    assert route_after_tool(exhausted) == "write_summary"
    assert route_after_tool(AgentState(question="q", status="tool_ok")) == "write_summary"


# --- single nodes -------------------------------------------------------


async def test_classify_question_returns_only_its_own_fields(make_client: MakeClient) -> None:
    client, _ = make_client()
    stub = StubLLM(anomaly_classification())
    state = AgentState(question=ANOMALY_QUESTION)

    async with client:
        update = await classify_question(state, AgentDeps(llm=stub, client=client))

    assert set(update) == {"status", "tool_name", "tool_args", "trace"}
    assert update["tool_name"] == "list_anomalies"
    assert state.tool_name is None, "the node must not mutate the state it was given"
    assert stub.classify_calls == [ANOMALY_QUESTION]


async def test_classify_question_asks_for_a_device_id(make_client: MakeClient) -> None:
    client, _ = make_client()
    stub = StubLLM(Classification(intent="device_stats"))

    async with client:
        update = await classify_question(
            AgentState(question="what is the average temperature?"),
            AgentDeps(llm=stub, client=client),
        )

    assert update["status"] == "unclear"
    assert update["tool_name"] is None


async def test_call_tool_counts_attempts_and_keeps_the_envelope(
    make_client: MakeClient,
) -> None:
    client, counter = make_client()
    stub = StubLLM()
    state = AgentState(
        question=ANOMALY_QUESTION,
        tool_name="list_anomalies",
        tool_args={"device_id": "DEV-001"},
    )

    async with client:
        update = await call_tool(state, AgentDeps(llm=stub, client=client))

    assert update["attempts"] == 1
    assert update["status"] == "tool_ok"
    assert update["tool_result"]["data"]["total"] == 2
    assert counter.calls == 1


async def test_write_summary_escalates_without_asking_the_model(
    make_client: MakeClient,
) -> None:
    client, _ = make_client()
    stub = StubLLM()
    state = AgentState(
        question="q",
        status="tool_failed",
        attempts=2,
        tool_result={"ok": False, "error": {"code": "upstream_unavailable", "message": "503"}},
    )

    async with client:
        update = await write_summary(state, AgentDeps(llm=stub, client=client))

    assert update["status"] == "escalated"
    assert "could not retrieve data" in update["answer"]
    assert stub.summary_calls == [], "an escalation must not spend a model call"


# --- whole graph --------------------------------------------------------


async def test_graph_answers_from_tool_data(make_client: MakeClient) -> None:
    client, _ = make_client()
    stub = StubLLM(anomaly_classification(), summary="DEV-001 has 2 flagged readings.")

    state = await run_agent(
        ANOMALY_QUESTION, deps=AgentDeps(llm=stub, client=client)
    )

    assert state.status == "answered"
    assert state.answer == "DEV-001 has 2 flagged readings."
    assert state.tool_name == "list_anomalies"
    assert len(state.trace) == 3
    question, tool_name, data = stub.summary_calls[0]
    assert question == ANOMALY_QUESTION
    assert tool_name == "list_anomalies"
    assert data["total"] == 2, "the summary is written from the real tool payload"


async def test_transient_failure_retries_once_then_escalates(
    make_client: MakeClient, faults
) -> None:
    faults.fail_times = 99
    client, counter = make_client(max_retries=0)
    stub = StubLLM(anomaly_classification())

    state = await run_agent(
        ANOMALY_QUESTION, deps=AgentDeps(llm=stub, client=client)
    )

    assert state.attempts == 2, "one call plus exactly one retry"
    assert counter.calls == 2
    assert state.status == "escalated"
    assert "could not retrieve data" in state.answer
    assert stub.summary_calls == []


async def test_permanent_failure_is_not_retried(make_client: MakeClient) -> None:
    client, counter = make_client(max_retries=0)
    stub = StubLLM(Classification(intent="device_stats", device_id="DEV-404"))

    state = await run_agent(
        "what are the stats for DEV-404?", deps=AgentDeps(llm=stub, client=client)
    )

    assert counter.calls == 1, "a 404 will not fix itself on the second try"
    assert state.status == "escalated"
    assert "not_found" in state.answer


async def test_unanswerable_question_never_calls_a_tool(make_client: MakeClient) -> None:
    client, counter = make_client()
    stub = StubLLM(Classification(intent="unknown"))

    state = await run_agent(
        "what is the weather in Kolkata?", deps=AgentDeps(llm=stub, client=client)
    )

    assert counter.calls == 0
    assert state.status == "escalated"
    assert state.answer == CLARIFY_MESSAGE


async def test_graph_has_exactly_four_nodes(make_client: MakeClient) -> None:
    """classify, call_tool, retrieve_docs, write_summary, and nothing else."""
    client, _ = make_client()
    compiled = build_graph(AgentDeps(llm=StubLLM(), client=client))
    names = set(compiled.get_graph().nodes)
    expected = {
        "classify_question",
        "call_tool",
        "retrieve_docs",
        "write_summary",
    }
    assert expected <= names
    assert names - {"__start__", "__end__"} - expected == set()


def test_route_after_classify_sends_docs_to_retrieval() -> None:
    state = AgentState(question="how does IQR work?", status="needs_docs")
    assert route_after_classify(state) == "retrieve_docs"


# --- a failing model must not become a traceback ------------------------


async def test_model_failure_at_classification_escalates_without_a_tool(
    make_client: MakeClient,
) -> None:
    from sensor_triage.errors import LLMError

    client, counter = make_client()
    stub = StubLLM(classify_error=LLMError("the model endpoint returned 429", status=429))

    state = await run_agent(ANOMALY_QUESTION, deps=AgentDeps(llm=stub, client=client))

    assert counter.calls == 0, "no tool call if the question was never understood"
    assert state.status == "escalated"
    assert "model call failed" in state.answer
    assert "llm_error" in state.answer


async def test_model_failure_at_summary_returns_the_raw_data(
    make_client: MakeClient,
) -> None:
    from sensor_triage.errors import LLMError

    client, _ = make_client()
    stub = StubLLM(anomaly_classification(), summary_error=LLMError("provider down"))

    state = await run_agent(ANOMALY_QUESTION, deps=AgentDeps(llm=stub, client=client))

    assert state.status == "escalated"
    assert "could not write a summary" in state.answer
    assert '"total": 2' in state.answer, "the real data still reaches the user"


# --- documentation questions -------------------------------------------


def docs_hit(source: str = "anomaly-methods.md") -> object:
    from sensor_triage.rag.store import Hit

    return Hit(source=source, chunk_index=0, text="The z-score flags |z| > 3.0.", score=0.8)


def test_tool_call_for_docs_returns_no_tool() -> None:
    assert tool_call_for(Classification(intent="docs")) == (None, {})


async def test_docs_question_skips_the_tool(make_client: MakeClient) -> None:
    from tests.stubs import StubRetriever

    client, counter = make_client()
    stub = StubLLM(Classification(intent="docs"))
    retriever = StubRetriever([docs_hit()])

    state = await run_agent(
        "how is the z-score threshold used?",
        deps=AgentDeps(llm=stub, client=client, retriever=retriever),
    )

    assert counter.calls == 0, "a documentation question must not call the platform"
    assert state.tool_name is None
    assert state.status == "answered"
    assert retriever.queries == [("how is the z-score threshold used?", 3)]


async def test_docs_answer_is_written_from_the_retrieved_passages(
    make_client: MakeClient,
) -> None:
    from tests.stubs import StubRetriever

    client, _ = make_client()
    stub = StubLLM(Classification(intent="docs"), docs_answer="It flags |z| > 3.0.")
    retriever = StubRetriever([docs_hit("anomaly-methods.md"), docs_hit("sensor-types.md")])

    state = await run_agent(
        "how is the z-score threshold used?",
        deps=AgentDeps(llm=stub, client=client, retriever=retriever),
    )

    assert state.answer == "It flags |z| > 3.0."
    question, passages = stub.docs_calls[0]
    assert [source for source, _text in passages] == ["anomaly-methods.md", "sensor-types.md"]


async def test_docs_question_without_an_index_escalates(make_client: MakeClient) -> None:
    from sensor_triage.agent.nodes import NO_INDEX_MESSAGE

    client, _ = make_client()
    stub = StubLLM(Classification(intent="docs"))

    state = await run_agent(
        "how is the z-score threshold used?",
        deps=AgentDeps(llm=stub, client=client, retriever=None),
    )

    assert state.status == "escalated"
    assert state.answer == NO_INDEX_MESSAGE
    assert stub.docs_calls == []


async def test_docs_question_with_no_passage_escalates(make_client: MakeClient) -> None:
    from sensor_triage.agent.nodes import NO_PASSAGE_MESSAGE
    from tests.stubs import StubRetriever

    client, _ = make_client()
    stub = StubLLM(Classification(intent="docs"))

    state = await run_agent(
        "what is the airspeed of a swallow?",
        deps=AgentDeps(llm=stub, client=client, retriever=StubRetriever([])),
    )

    assert state.status == "escalated"
    assert state.answer == NO_PASSAGE_MESSAGE
    assert stub.docs_calls == []


async def test_retrieval_failure_escalates_instead_of_crashing(
    make_client: MakeClient,
) -> None:
    from tests.stubs import StubRetriever

    client, _ = make_client()
    stub = StubLLM(Classification(intent="docs"))

    state = await run_agent(
        "how is the z-score threshold used?",
        deps=AgentDeps(
            llm=stub, client=client, retriever=StubRetriever(error=RuntimeError("index gone"))
        ),
    )

    assert state.status == "escalated"
    assert "documentation search failed" in state.answer
    assert "RuntimeError" in state.answer


async def test_docs_answer_model_failure_escalates(make_client: MakeClient) -> None:
    from sensor_triage.errors import LLMError
    from tests.stubs import StubRetriever

    client, _ = make_client()
    stub = StubLLM(Classification(intent="docs"), docs_error=LLMError("provider down"))

    state = await run_agent(
        "how is the z-score threshold used?",
        deps=AgentDeps(llm=stub, client=client, retriever=StubRetriever([docs_hit()])),
    )

    assert state.status == "escalated"
    assert "anomaly-methods.md" in state.answer
    assert "could not write an answer" in state.answer


async def test_docs_question_against_the_real_index(
    make_client: MakeClient, project_root
) -> None:
    """The wiring works with the real Chroma index and the real docs."""
    from pathlib import Path

    from sensor_triage.rag.embeddings import HashingEmbedder
    from sensor_triage.rag.store import RagIndex, build_from_project

    index = RagIndex.ephemeral(HashingEmbedder(), name="agent_docs")
    build_from_project(Path(project_root), HashingEmbedder(), index=index, max_tokens=300)
    client, counter = make_client()
    stub = StubLLM(Classification(intent="docs"), docs_answer="From anomaly-methods.md: ...")

    state = await run_agent(
        "why does the spike check use the previous window?",
        deps=AgentDeps(llm=stub, client=client, retriever=index),
    )

    assert counter.calls == 0
    assert state.status == "answered"
    _question, passages = stub.docs_calls[0]
    assert "anomaly-methods.md" in [source for source, _text in passages]


# --- the retrieve_docs node on its own ---------------------------------


async def test_retrieve_docs_returns_typed_passages(make_client: MakeClient) -> None:
    """The node's contract: a DocsQuery in, a DocsResult worth of state out."""
    from sensor_triage.agent.nodes import retrieve_docs
    from tests.stubs import StubRetriever

    client, _ = make_client()
    retriever = StubRetriever([docs_hit("anomaly-methods.md")])

    update = await retrieve_docs(
        AgentState(question="how is the z-score threshold used?", status="needs_docs"),
        AgentDeps(llm=StubLLM(), client=client, retriever=retriever, retrieval_k=2),
    )

    assert update["status"] == "docs_ok"
    assert update["doc_error"] is None
    passage = update["doc_passages"][0]
    assert passage.source == "anomaly-methods.md"
    assert passage.score == 0.8
    assert retriever.queries == [("how is the z-score threshold used?", 2)]


async def test_retrieve_docs_reports_a_typed_error_without_an_index(
    make_client: MakeClient,
) -> None:
    from sensor_triage.agent.nodes import retrieve_docs

    client, _ = make_client()

    update = await retrieve_docs(
        AgentState(question="how does IQR work?", status="needs_docs"),
        AgentDeps(llm=StubLLM(), client=client, retriever=None),
    )

    assert update["status"] == "docs_failed"
    assert update["doc_error"]["code"] == "no_index"
    assert update["doc_passages"] == []


def test_agent_imports_without_the_rag_extra() -> None:
    """The base install must work with Chroma absent: retrieval is optional."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    script = (
        "import sys; sys.modules['chromadb'] = None; "
        "import sensor_triage.agent.graph as graph; "
        "assert graph.build_default_retriever() is None"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, cwd=root
    )
    assert result.returncode == 0, result.stderr
