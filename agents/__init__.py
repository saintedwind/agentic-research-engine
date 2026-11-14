"""Agents package.

Agents are the "thinking" units of the orchestration graph. Each agent is a
plain callable ``(state) -> partial_state_update`` so it can be registered
directly as a LangGraph node. Keeping them pure (no global mutable state) makes
the graph easy to unit-test with fakes/stubs.

Exports
-------
- :func:`agents.planner_node` - builds the research plan (search queries).
- :func:`agents.researcher_node` - runs web searches for each query.
- :func:`agents.writer_node` - synthesises findings into a report.
- :func:`agents.summarizer_node` - fallback rule-based summariser.
"""

from agents.nodes import (
    planner_node,
    researcher_node,
    summarizer_node,
    writer_node,
)

__all__ = [
    "planner_node",
    "researcher_node",
    "writer_node",
    "summarizer_node",
]
