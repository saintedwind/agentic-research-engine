"""
core/config.py
==============
Centralised, validated configuration for agentic-research-engine.

Design goals
------------
* **Single source of truth** - every tunable lives on :class:`Settings`.
    * **Fail fast** - invalid configuration raises before a provider is called.
* **Testable** - ``Settings`` is a plain dataclass; build it directly in tests
  without touching the environment or the network.
* **Secret-safe** - ``repr()`` never leaks API keys.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from functools import lru_cache
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

try:  # Optional dependency: convenient for local development.
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional at runtime
    # In containers the environment is normally injected directly, so a missing
    # python-dotenv must never break the import of this module.
    pass


class ConfigError(RuntimeError):
    """Raised when the environment does not describe a valid configuration."""


#: Environment variables that must never be logged or shown in the UI.
_SECRET_FIELDS: frozenset = frozenset({"openai_api_key", "tavily_api_key"})


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read an environment variable, treating blank strings as *unset*."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    """Parse a positive integer environment variable with a clear error."""
    raw = _env(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


def _env_float(name: str, default: float, *, low: float, high: float) -> float:
    """Parse a bounded float environment variable."""
    raw = _env(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if not low <= value <= high:
        raise ConfigError(f"{name} must be within [{low}, {high}], got {value}")
    return value


@dataclass
class Settings:
    """Immutable-ish runtime settings for the research engine.

    Attributes
    ----------
    openai_api_key:
         Key used by the hosted model. Optional in local model or evidence-only mode.
    tavily_api_key:
         Key for the Tavily search API. Optional when web search is disabled.
    llm_model:
        Chat model identifier used through ``langchain-openai``.
    llm_temperature:
        Sampling temperature - kept low for factual research tasks.
    max_search_results:
        Number of web results requested per query from Tavily.
    max_research_queries:
        Upper bound on the number of queries the planner may emit.
    max_revision_loops:
        How many refinement cycles the graph may perform.
    request_timeout:
        Per-request timeout (seconds) for the LLM and search APIs.
    enable_search / enable_llm:
        Feature flags enabling graceful, dependency-free degradation.
    """

    # --- Credentials (never printed) -------------------------------------
    openai_api_key: Optional[str] = field(default=None, repr=False)
    tavily_api_key: Optional[str] = field(default=None, repr=False)

    # --- Model configuration ---------------------------------------------
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1

    # --- Research behaviour ----------------------------------------------
    max_search_results: int = 5
    max_research_queries: int = 4
    max_revision_loops: int = 1
    request_timeout: float = 45.0
    max_output_tokens: int = 600
    local_llm_url: Optional[str] = None

    # --- Feature flags ----------------------------------------------------
    enable_search: bool = True
    enable_llm: bool = True

    # ---------------------------------------------------------------- API
    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from environment variables.

        Raises
        ------
        ConfigError
            If a variable is present but malformed.
        """
        return cls(
            openai_api_key=_env("OPENAI_API_KEY"),
            tavily_api_key=_env("TAVILY_API_KEY"),
            llm_model=_env("LLM_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
            llm_temperature=_env_float(
                "LLM_TEMPERATURE", 0.1, low=0.0, high=2.0
            ),
            max_search_results=_env_int("MAX_SEARCH_RESULTS", 5, minimum=1),
            max_research_queries=_env_int(
                "MAX_RESEARCH_QUERIES", 4, minimum=1
            ),
            max_revision_loops=_env_int("MAX_REVISION_LOOPS", 1, minimum=0),
            request_timeout=_env_float("REQUEST_TIMEOUT", 45.0, low=1.0, high=120.0),
            max_output_tokens=_env_int("MAX_OUTPUT_TOKENS", 600, minimum=128),
            local_llm_url=_env("LOCAL_LLM_URL"),
            enable_search=_env("ENABLE_SEARCH", "true").lower()
            not in {"0", "false", "no"},
            enable_llm=_env("ENABLE_LLM", "true").lower()
            not in {"0", "false", "no"},
        )

    def validate(self) -> None:
        """Validate cross-field constraints.

        Raises
        ------
        ConfigError
            When a credential is required by an enabled feature but missing,
            or when a numeric bound is out of range.
        """
        missing = self.missing_credentials()
        if missing:
            raise ConfigError(f"Configure {', '.join(missing)} or disable the corresponding provider.")
        self.validate_limits()

    def validate_limits(self) -> None:
        for name, minimum, maximum in (
            ("max_search_results", 1, 10), ("max_research_queries", 1, 5),
            ("max_revision_loops", 0, 3), ("max_output_tokens", 128, 2000),
            ("request_timeout", 1, 120),
        ):
            if not minimum <= getattr(self, name) <= maximum:
                raise ConfigError(f"{name} must be within [{minimum}, {maximum}]")
        if not 0.0 <= self.llm_temperature <= 2.0:
            raise ConfigError("llm_temperature must be within [0, 2]")
        if self.local_llm_url:
            try:
                url = urlsplit(self.local_llm_url)
                valid = (
                    url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"}
                    and url.port is not None and url.username is None and url.password is None
                    and url.path.rstrip("/") == "/v1" and not url.query and not url.fragment
                )
            except ValueError:
                valid = False
            if not valid:
                raise ConfigError("LOCAL_LLM_URL must be a loopback HTTP URL ending in /v1 with an explicit port.")

    # ------------------------------------------------------------- helpers
    def redacted(self) -> Dict[str, Any]:
        """Return settings as a dict with secrets replaced by a mask."""
        out: Dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in _SECRET_FIELDS:
                out[f.name] = "***" if value else None
            else:
                out[f.name] = value
        return out

    def missing_credentials(self) -> List[str]:
        """List the human-readable names of missing, enabled credentials."""
        missing: List[str] = []
        if self.enable_llm and not (self.openai_api_key or self.local_llm_url):
            missing.append("OPENAI_API_KEY")
        if self.enable_search and not self.tavily_api_key:
            missing.append("TAVILY_API_KEY")
        return missing


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return process-wide :class:`Settings` (cached, validated).

    Reading the environment once keeps behaviour deterministic inside a
    Streamlit rerun, where the module is re-imported on every interaction.
    """
    settings = Settings.from_env()
    settings.validate()
    return settings
