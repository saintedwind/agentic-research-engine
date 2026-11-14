"""Core package: configuration and LangGraph orchestration.

Exports
-------
- :class:`core.config.Settings` - validated runtime configuration.
- :func:`core.config.get_settings` - cached settings accessor.
- :func:`core.graph.build_research_graph` - compile the research graph.
"""

from core.config import Settings, get_settings

__all__ = ["Settings", "get_settings"]
__version__ = "0.1.0"
