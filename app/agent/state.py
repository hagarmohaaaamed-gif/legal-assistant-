"""LangGraph state definition."""
from __future__ import annotations

from typing import Annotated, Any
from typing_extensions import TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    messages: Annotated[list[Any], add_messages]
    user_id: str
    thread_id: str
    role: str
    case: dict
    clarify_turns: int
    candidates: list[dict]
    selected_lawyer_id: str | None
    order: dict | None
    directive: dict
    widen_jurisdiction: bool
    widen_budget: bool
    stage: str  # intake | recommending | selecting | checkout
