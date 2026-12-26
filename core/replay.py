"""Read the bundled official excerpts and replay a reference case."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.evidence import canonical_url, check_citations, collect_evidence, render_report

SUITE_PATH = Path(__file__).resolve().parents[1] / "data/python_peps.json"
RECORDED_RUN_PATH = SUITE_PATH.parents[1] / "reports/qwen3-local-evaluation.json"


def load_suite() -> dict[str, Any]:
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    for source in suite["sources"].values():
        source["retrieved_at"] = suite["checked_date"]
    return suite


def case_results(case: dict, sources: dict) -> list[dict]:
    return [sources[key] for key in case["sources"]]


class SavedSearch:
    """Feed a fixed evidence set into the same graph used by live search."""

    def __init__(self, results: list[dict]) -> None:
        self.results = results

    def search_many(self, queries: list[str]) -> list[dict]:
        return [{"query": queries[0], "results": self.results}]


def replay_report(case: dict, sources: dict) -> dict:
    evidence = collect_evidence([{"results": case_results(case, sources)}])
    by_url = {source["url"]: source for source in evidence}
    claims = []
    for claim in case["reference_claims"]:
        source = by_url[canonical_url(sources[claim["source"]]["url"])]
        claims.append({
            "text": claim["text"],
            "citations": [{"source_id": source["id"], "quote": source["excerpt"]}],
        })
    result = {
        "topic": case["question"], "queries": [], "revision_count": 0,
        "evidence": evidence, "claims": claims, "citation_errors": check_citations(claims, evidence),
        "review_status": "reference_example" if claims else "insufficient_evidence",
        "limitations": ["This reference answer uses saved excerpts. The walkthrough makes no search or model requests."],
    }
    result["final_report"] = render_report(result)
    return result


def load_recorded_run() -> dict | None:
    if RECORDED_RUN_PATH.is_file():
        return json.loads(RECORDED_RUN_PATH.read_text(encoding="utf-8"))
    return None


def replay_model_report(case: dict, sources: dict, row: dict, model: str) -> dict:
    evidence = collect_evidence([{"results": case_results(case, sources)}])
    claims = row["final"]["claims"]
    errors = check_citations(claims, evidence) or row["final"]["citation_errors"]
    result = {
        "topic": case["question"], "queries": [], "revision_count": row["revisions"],
        "evidence": evidence, "claims": claims, "citation_errors": errors,
        "review_status": "invalid_citations" if errors else row["status"], "critique": row["review_feedback"],
        "limitations": [f"Saved run from {model} using fixed PEP excerpts. Replaying uses no provider calls."],
        "elapsed_seconds": row["seconds"], "usage": row["usage"],
    }
    result["final_report"] = render_report(result)
    return result
