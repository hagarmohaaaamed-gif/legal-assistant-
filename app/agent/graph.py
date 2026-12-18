"""Modular LangGraph definition with persistent SQLite checkpointing."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Literal
from weakref import WeakKeyDictionary

import aiosqlite
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from app.agent.nodes import intake_node, recommend_node, selection_node
from app.agent.state import AgentState
from app.config import settings

logger = logging.getLogger(__name__)


def _route_entry(state: AgentState) -> Literal["intake", "selection"]:
    stage = state.get("stage") or "intake"
    if stage == "selecting" and state.get("candidates"):
        return "selection"
    return "intake"


def _route_after_intake(state: AgentState) -> Literal["recommend", "__end__"]:
    if state.get("stage") == "recommending":
        return "recommend"
    return "__end__"


def build_graph(checkpointer=None):
    """Build and compile the modular legal assistant graph."""
    builder = StateGraph(AgentState)
    builder.add_node("intake", intake_node)
    builder.add_node("recommend", recommend_node)
    builder.add_node("selection", selection_node)

    builder.add_conditional_edges(START, _route_entry, {"intake": "intake", "selection": "selection"})
    builder.add_conditional_edges("intake", _route_after_intake, {"recommend": "recommend", "__end__": END})
    builder.add_edge("recommend", END)
    builder.add_edge("selection", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


_graphs_by_loop: WeakKeyDictionary[asyncio.AbstractEventLoop, object] = WeakKeyDictionary()


async def get_async_graph():
    """Return a compiled graph backed by persistent AsyncSqliteSaver for the current event loop."""
    loop = asyncio.get_running_loop()
    cached = _graphs_by_loop.get(loop)
    if cached is not None:
        return cached

    db_path = Path(settings.checkpoint_db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(str(db_path))
    checkpointer = AsyncSqliteSaver(conn)
    await checkpointer.setup()
    graph = build_graph(checkpointer)
    _graphs_by_loop[loop] = graph
    logger.info("LangGraph initialized with persistent SQLite checkpointer at %s", db_path)
    return graph


def get_graph():
    """Synchronous fallback getter."""
    return build_graph(MemorySaver())
