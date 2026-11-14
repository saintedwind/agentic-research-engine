"""Run a local model on the fixed corpus and save both draft stages."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter

from core.config import Settings
from core.evidence import canonical_url
from core.graph import run_research
from core.replay import SavedSearch, case_results, load_suite


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--case", action="append", help="Run only the named case. Repeat to select multiple cases.")
    args = parser.parse_args()
    suite = load_suite()
    requested = set(args.case or [])
    cases = [row for row in suite["cases"] if not requested or row["id"] in requested]
    if requested - {case["id"] for case in cases}:
        parser.error("Unknown case ID.")
    settings = Settings(local_llm_url=args.local_url, llm_model=args.model, llm_temperature=0,
                        max_research_queries=1, max_output_tokens=400, request_timeout=90,
                        max_revision_loops=1)
    settings.validate_limits()
    rows = []
    for case in cases:
        sources = suite["sources"]
        start = perf_counter()
        result = run_research(case["question"], settings=settings, search_tool=SavedSearch(case_results(case, sources)))
        references = {canonical_url(sources[claim["source"]]["url"]) for claim in case["reference_claims"]}
        by_id = {source["id"]: source for source in result["evidence"]}

        def score(claims: list, errors: list, status: str) -> dict:
            cited = {by_id[c["source_id"]]["url"] for claim in claims for c in claim["citations"]
                     if c["source_id"] in by_id}
            return {
                "claims": claims, "citation_errors": errors, "status": status,
                "abstained": status == "insufficient_evidence",
                "expected_source_hit": references.issubset(cited) and not errors if references else None,
            }

        row = {
            "id": case["id"], "question": case["question"], "expected_sources": sorted(references),
            "initial": score(result["initial_claims"], result["initial_citation_errors"], result["initial_writer_status"]),
            "final": score(result["claims"], result["citation_errors"], result["review_status"]),
            "status": result["review_status"], "review_feedback": result["critique"],
            "revisions": result["revision_count"], "seconds": round(perf_counter() - start, 3),
            "usage": result["usage"],
        }
        rows.append(row)
        print(f"{row['id']}  {row['status']}  {row['seconds']:.1f}s", flush=True)
    answerable = [row for row in rows if row["expected_sources"]]
    unanswerable = [row for row in rows if not row["expected_sources"]]
    totals = {}
    for phase in ("initial", "final"):
        totals[phase] = {
            "expected_source_hits": sum(row[phase]["expected_source_hit"] for row in answerable),
            "citation_error_runs": sum(bool(row[phase]["citation_errors"]) for row in rows),
            "explicit_abstentions": sum(row[phase]["abstained"] for row in unanswerable),
            "unsupported_answers": sum(bool(row[phase]["claims"]) for row in unanswerable),
        }
    report = {
        "suite": suite["edition"], "model": args.model, "temperature": settings.llm_temperature,
        "max_output_tokens": settings.max_output_tokens, "max_revisions": settings.max_revision_loops,
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "answerable_cases": len(answerable), "insufficient_evidence_cases": len(unanswerable),
        "median_seconds": median(row["seconds"] for row in rows), "totals": totals, "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
