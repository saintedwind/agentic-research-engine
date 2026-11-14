"""LangGraph orchestration for the research, writing and review workflow."""
from __future__ import annotations

from typing import Any, Dict, Optional

from langgraph.graph import END, START, StateGraph

from agents.nodes import ResearchState, build_agent_nodes
from core.config import Settings, get_settings


class GraphState(ResearchState, total=False):
    """Public alias for the graph's typed state schema."""


def _after_critic(state: GraphState) -> str:
    attempts = int(state.get("revision_count", 0))
    limit = int(state.get("max_revision_loops", 0))
    revisable = state["review_status"] in {"rejected", "invalid_citations", "invalid_draft"}
    return "writer" if revisable and attempts < limit else END


def build_research_graph(
    settings: Optional[Settings] = None, *, search_tool: Any = None, llm: Any = None,
    checkpointer: Any = None,
) -> Any:
    """Build and compile the full workflow.

    Args:
        settings: Validated runtime settings; defaults to environment settings.
        search_tool: Optional Tavily-compatible search implementation (useful for tests).
        llm: Optional LangChain chat model or callable accepting a serialized prompt.
        checkpointer: Optional LangGraph checkpointer for persistence/resume.

    The state travels through ``researcher -> writer -> critic``. A rejected
    draft returns to the writer for a bounded refinement loop.
    """
    settings = settings or get_settings()
    settings.validate_limits()
    nodes = build_agent_nodes(settings, search_tool=search_tool, llm=llm)
    workflow = StateGraph(GraphState)

    def researcher(state: GraphState) -> dict:
        update = nodes["researcher"](state)
        requested = int(state.get("max_revision_loops", settings.max_revision_loops))
        return {**update, "max_revision_loops": max(0, min(requested, settings.max_revision_loops))}

    workflow.add_node("researcher", researcher)
    workflow.add_node("writer", nodes["writer"])
    workflow.add_node("critic", nodes["critic"])
    workflow.add_edge(START, "researcher")
    workflow.add_edge("researcher", "writer")
    workflow.add_edge("writer", "critic")
    workflow.add_conditional_edges("critic", _after_critic, {"writer": "writer", END: END})
    return workflow.compile(checkpointer=checkpointer)


def run_research(topic: str, **kwargs: Any) -> Dict[str, Any]:
    """Convenience helper: compile the graph and return its final state."""
    topic = (topic or "").strip()
    if not topic:
        raise ValueError("Research topic must not be blank")
    settings = kwargs.get("settings") or get_settings()
    run_config = kwargs.pop("run_config", None)
    graph = build_research_graph(**kwargs)
    return graph.invoke({
        "topic": topic, "revision_count": 0,
        "max_revision_loops": settings.max_revision_loops,
    }, config=run_config)


__all__ = ["GraphState", "ResearchState", "build_research_graph", "run_research"]
