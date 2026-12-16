"""Build and run the graph.

    START -> classify_question -+-> call_tool -+-> write_summary -> END
                                |              |
                                |              +-> call_tool   (one retry)
                                +-> retrieve_docs -> write_summary
                                +-> write_summary  (nothing to look up)

Three conditional edges: the first routes to a tool, to retrieval, or straight
to the answer; the second decides between one retry and escalating. The graph
has four nodes. The spec capped it at three and the docs lookup lived inside
``write_summary``; the cap was lifted so retrieval has its own typed input and
output and its own place on the diagram. DECISIONS.md records why.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from sensor_triage.agent.llm import LLM, OpenAICompatibleLLM
from sensor_triage.agent.nodes import (
    AgentDeps,
    call_tool,
    classify_question,
    retrieve_docs,
    route_after_classify,
    route_after_tool,
    write_summary,
)
from sensor_triage.agent.state import AgentState
from sensor_triage.platform_client import SensorPlatformClient
from sensor_triage.rag.protocol import Retriever


def build_graph(deps: AgentDeps) -> Any:
    """Compile the graph with its dependencies bound in.

    Nodes are bound with ``functools.partial`` rather than reaching for globals,
    so two graphs with different models or clients can exist in one process, and
    a test can build a graph around a stub.
    """
    graph = StateGraph(AgentState)
    graph.add_node("classify_question", partial(classify_question, deps=deps))
    graph.add_node("call_tool", partial(call_tool, deps=deps))
    graph.add_node("retrieve_docs", partial(retrieve_docs, deps=deps))
    graph.add_node("write_summary", partial(write_summary, deps=deps))

    graph.add_edge(START, "classify_question")
    graph.add_conditional_edges(
        "classify_question",
        route_after_classify,
        {
            "call_tool": "call_tool",
            "retrieve_docs": "retrieve_docs",
            "write_summary": "write_summary",
        },
    )
    graph.add_conditional_edges(
        "call_tool",
        lambda state: route_after_tool(state, deps.max_attempts),
        {"call_tool": "call_tool", "write_summary": "write_summary"},
    )
    graph.add_edge("retrieve_docs", "write_summary")
    graph.add_edge("write_summary", END)
    return graph.compile()


async def run_agent(
    question: str,
    *,
    deps: AgentDeps | None = None,
    llm: LLM | None = None,
    client: SensorPlatformClient | None = None,
) -> AgentState:
    """Run one question through the graph and return the final state."""
    if deps is None:
        if llm is None or client is None:
            raise ValueError("pass deps, or both llm and client")
        deps = AgentDeps(llm=llm, client=client)
    compiled = build_graph(deps)
    raw: Any = await compiled.ainvoke({"question": question})
    if isinstance(raw, AgentState):
        return raw
    return AgentState.model_validate(raw)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INDEX_DIR = PROJECT_ROOT / ".chroma"


def build_default_retriever(index_dir: Path = INDEX_DIR) -> Retriever | None:
    """The on-disk documentation index, or None when it is not available.

    Two things can make it unavailable: the RAG extra is not installed (it is a
    separate requirements file), or the index has not been built yet. Both are
    normal, and a documentation question then escalates with a clear message
    instead of failing.
    """
    try:
        from sensor_triage.rag.embeddings import (
            DEFAULT_FASTEMBED_MODEL,
            FastEmbedEmbedder,
        )
        from sensor_triage.rag.store import RagIndex
    except ImportError:
        return None
    if not index_dir.exists():
        return None
    try:
        return RagIndex.persistent(index_dir, FastEmbedEmbedder(DEFAULT_FASTEMBED_MODEL))
    except Exception:  # noqa: BLE001 - a broken index must not stop the agent
        return None


async def answer_question(question: str) -> AgentState:
    """Convenience for a one-off question, using environment settings."""
    async with SensorPlatformClient.from_settings() as client, OpenAICompatibleLLM.from_settings() as llm:
        deps = AgentDeps(
            llm=llm, client=client, retriever=build_default_retriever()
        )
        return await run_agent(question, deps=deps)
