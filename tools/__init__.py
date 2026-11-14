"""Tools package: external capability integrations.

Currently exposes the Tavily web-search tool. The tool is wrapped in a thin,
dependency-injected class so the agentic graph can be tested without network
access by substituting a fake client.

Exports
-------
- :class:`tools.search.TavilySearchTool` - real Tavily integration.
- :class:`tools.search.SearchError` - raised on unrecoverable search failures.
"""

from tools.search import SearchError, TavilySearchTool

__all__ = ["TavilySearchTool", "SearchError"]
