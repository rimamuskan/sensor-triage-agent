"""Typed state for the agent graph.

LangGraph threads one state object through every node. A node returns only the
fields it changed and the graph merges them, so this object is the agent's
working memory for one question.

``trace`` uses a reducer (``operator.add``) because several nodes append to it
and LangGraph would otherwise overwrite it on each step.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

Intent = Literal["anomalies", "quality_score", "device_stats", "unknown"]
Status = Literal[
    "new", "unclear", "tool_ok", "tool_failed", "model_failed", "answered", "escalated"
]
Metric = Literal["temperature", "vibration", "humidity"]


class Classification(BaseModel):
    """What the model decided the question is asking for."""

    intent: Intent = "unknown"
    device_id: str | None = None
    metric: Metric | None = None
    from_ts: str | None = None
    to_ts: str | None = None
    job_id: int | None = None


class AgentState(BaseModel):
    """Everything one question carries from node to node."""

    question: str
    status: Status = "new"
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    tool_result: dict[str, Any] | None = None
    attempts: int = 0
    answer: str | None = None
    trace: Annotated[list[str], operator.add] = Field(default_factory=list)
