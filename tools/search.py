"""
tools/search.py
===============
Real Tavily web-search integration used by the researcher agent.

Why a wrapper class?
--------------------
1. **Dependency injection** - the HTTP client is injectable, so unit tests can
   pass a fake and never hit the network.
2. **Normalisation** - Tavily's response is transformed into a small, stable
   dictionary shape that the graph state and the UI can rely on.
3. **Robustness** - transient failures are retried with exponential backoff;
   unrecoverable failures raise :class:`SearchError`.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Optional, Protocol

from requests.exceptions import ConnectionError as SearchConnectionError
from requests.exceptions import HTTPError, Timeout as SearchTimeout

from core.evidence import canonical_url

logger = logging.getLogger(__name__)

__all__ = ["TavilySearchTool", "SearchError", "SearchResult"]


class SearchError(RuntimeError):
    """Raised when a web search cannot be completed."""


class SupportsSearch(Protocol):  # pragma: no cover - structural typing only
    """Minimal protocol a Tavily-like client must satisfy."""

    def search(self, **kwargs: Any) -> Dict[str, Any]:
        ...


@dataclass(frozen=True)
class SearchResult:
    """A single normalised web result."""

    title: str
    url: str
    content: str
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialise for JSON-safe graph state / Streamlit display."""
        return asdict(self)


def _default_client(api_key: str) -> SupportsSearch:
    """Instantiate the real Tavily client lazily (import kept optional)."""
    try:
        from tavily import TavilyClient
    except ImportError as exc:  # pragma: no cover - dependency present in prod
        raise SearchError(
            "tavily-python is not installed. Run: pip install tavily-python"
        ) from exc
    return TavilyClient(api_key=api_key)


def _retryable(error: Exception) -> bool:
    if isinstance(error, (SearchConnectionError, SearchTimeout, TimeoutError)):
        return True
    if isinstance(error, HTTPError) and error.response is not None:
        return error.response.status_code in {408, 429, 500, 502, 503, 504}
    return False


class TavilySearchTool:
    """Thin, retrying facade over the Tavily search API.

    Parameters
    ----------
    api_key:
        Tavily API key. Ignored when ``client`` is provided.
    client:
        Optional pre-built client (used by tests to inject a fake).
    max_results:
        Default number of results per query.
    search_depth / topic:
        Tavily tuning options (``"basic"`` offers the best latency/cost).
    timeout:
        Per-request timeout in seconds.
    max_retries:
        Number of additional attempts on transient errors.
    backoff:
        Base delay (seconds) for exponential backoff.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        client: Optional[SupportsSearch] = None,
        max_results: int = 5,
        search_depth: str = "basic",
        topic: str = "general",
        timeout: float = 45.0,
        max_retries: int = 2,
        backoff: float = 0.75,
    ) -> None:
        if client is None and not api_key:
            raise SearchError(
                "A Tavily API key is required (or pass a client for testing)."
            )
        self._client: SupportsSearch = client or _default_client(api_key or "")
        self.max_results = max(1, int(max_results))
        self.search_depth = search_depth
        self.topic = topic
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff = max(0.0, float(backoff))

    # ------------------------------------------------------------------ API
    def search(
        self, query: str, *, max_results: Optional[int] = None
    ) -> List[SearchResult]:
        """Search the web and return normalised results.

        Parameters
        ----------
        query:
            Free-text search query.
        max_results:
            Override the instance default.

        Returns
        -------
        list[SearchResult]
            Possibly empty (never ``None``) for a valid but result-less query.

        Raises
        ------
        SearchError
            If the query is blank or every attempt fails.
        """
        query = (query or "").strip()
        if not query:
            raise SearchError("Search query must be a non-empty string.")

        limit = max(1, int(max_results or self.max_results))
        payload: Dict[str, Any] = {
            "query": query,
            "max_results": limit,
            "search_depth": self.search_depth,
            "topic": self.topic,
            "include_answer": False,
            "include_raw_content": False,
            "timeout": self.timeout,
        }

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                raw = self._client.search(**payload) or {}
                return self._normalise(raw, limit=limit)
            except Exception as exc:  # noqa: BLE001 - SDK raises varied types
                last_error = exc
                if attempt >= self.max_retries or not _retryable(exc):
                    break
                delay = self.backoff * (2 ** attempt)
                logger.warning(
                    "Tavily request failed (attempt %s/%s, %s), retrying in %.2fs",
                    attempt + 1,
                    self.max_retries + 1,
                    type(exc).__name__,
                    delay,
                )
                time.sleep(delay)

        raise SearchError(
            f"Tavily request failed ({type(last_error).__name__})."
        ) from last_error

    def search_many(self, queries: Iterable[str]) -> List[Dict[str, Any]]:
        """Run several queries, tolerating individual failures.

        Returns a flat list of ``{"query": ..., "results": [...]}`` blocks so
        the caller can see which query produced nothing.
        """
        blocks: List[Dict[str, Any]] = []
        for query in queries:
            try:
                results = self.search(query)
                blocks.append(
                    {
                        "query": query,
                        "results": [r.to_dict() for r in results],
                    }
                )
            except SearchError as exc:
                logger.warning("%s", exc)
                blocks.append(
                    {"query": query, "results": [], "error": str(exc)}
                )
        return blocks

    # -------------------------------------------------------------- internals
    @staticmethod
    def _normalise(raw: Dict[str, Any], *, limit: int) -> List[SearchResult]:
        """Convert a raw Tavily payload into ``SearchResult`` objects.

        Defensive against missing keys and odd types: the external API contract
        may change, and a single malformed item must not abort the research.
        """
        items = raw.get("results") if isinstance(raw, dict) else None
        if not isinstance(items, list):
            return []

        out: List[SearchResult] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            url = item.get("url")
            if not canonical_url(url):
                # A result without a source URL is not citable - drop it.
                continue
            try:
                score = float(item.get("score") or 0.0)
            except (TypeError, ValueError, OverflowError):
                score = 0.0
            title, content = item.get("title"), item.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            out.append(
                SearchResult(
                    title=title.strip()[:300] if isinstance(title, str) and title.strip() else url.strip(),
                    url=url.strip(),
                    content=content.strip()[:4000],
                    score=score if math.isfinite(score) else 0.0,
                )
            )
            if len(out) >= limit:
                break
        return out
