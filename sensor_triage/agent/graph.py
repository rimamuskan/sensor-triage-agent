"""Build and run the graph.

    START -> classify_question -> [tool?] -> call_tool -> [retry?] -> write_summary -> END

Both square brackets are conditional edges: the first picks a tool (or skips to
the answer when the question cannot be answered), the second decides between one
retry and escalating.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from sensor_triage.agent.llm import LLM, OpenAICompatibleLLM
from sensor_triage.agent.nodes import (
    AgentDeps,
    call_tool,
    classify_question,
    route_after_classify,
    route_after_tool,
    write_summary,
)
from sensor_triage.agent.state import AgentState
from sensor_triage.platform_client import SensorPlatformClient


def build_graph(deps: AgentDeps) -> Any:
    """Compile the graph with its dependencies bound in.

    Nodes are bound with ``functools.partial`` rather than reaching for globals,
    so two graphs with different models or clients can exist in one process, and
    a test can build a graph around a stub.
    """
    graph = StateGraph(AgentState)
    graph.add_node("classify_question", partial(classify_question, deps=deps))
    graph.add_node("call_tool", partial(call_tool, deps=deps))
    graph.add_node("write_summary", partial(write_summary, deps=deps))

    graph.add_edge(START, "classify_question")
    graph.add_conditional_edges(
        "classify_question",
        route_after_classify,
        {"call_tool": "call_tool", "write_summary": "write_summary"},
    )
    graph.add_conditional_edges(
        "call_tool",
        lambda state: route_after_tool(state, deps.max_attempts),
        {"call_tool": "call_tool", "write_summary": "write_summary"},
    )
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


async def answer_question(question: str) -> AgentState:
    """Convenience for a one-off question, using environment settings."""
    async with SensorPlatformClient.from_settings() as client, OpenAICompatibleLLM.from_settings() as llm:
        return await run_agent(question, deps=AgentDeps(llm=llm, client=client))
