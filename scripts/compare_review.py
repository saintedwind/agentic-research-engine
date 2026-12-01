"""Compare saved draft stages without calling a model or changing source results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def compare(report: dict) -> dict:
    rows = report.get("cases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("cases must be a non-empty list")
    seen = set()
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("case IDs must be non-empty and unique")
        seen.add(key)
        if not isinstance(row.get("expected_sources"), list):
            raise ValueError("expected_sources must be a list")
        for phase in ("initial", "final"):
            stage = row.get(phase, {})
            if type(stage.get("abstained")) is not bool:
                raise ValueError("abstained must be boolean")
            if not isinstance(stage.get("citation_errors"), list) or not isinstance(stage.get("claims"), list):
                raise ValueError("claims and citation_errors must be lists")
            hit = stage.get("expected_source_hit")
            if (row["expected_sources"] and type(hit) is not bool) or (not row["expected_sources"] and hit is not None):
                raise ValueError("expected_source_hit must be boolean for answerable cases, null otherwise")

    def transitions(selected, predicate):
        groups = {name: [] for name in ("improved", "regressed", "both_pass", "both_fail")}
        for row in selected:
            before, after = (predicate(row[phase]) for phase in ("initial", "final"))
            name = "both_pass" if before and after else "both_fail" if not before and not after else "improved" if after else "regressed"
            groups[name].append(row["id"])
        count = len(selected)
        return {
            "cases": count,
            "initial_passes": len(groups["both_pass"]) + len(groups["regressed"]),
            "final_passes": len(groups["both_pass"]) + len(groups["improved"]),
            "pass_rate_delta": (len(groups["improved"]) - len(groups["regressed"])) / count if count else None,
            **groups,
        }

    answerable = [row for row in rows if row["expected_sources"]]
    absent = [row for row in rows if not row["expected_sources"]]
    return {
        "expected_source_coverage": transitions(answerable, lambda stage: stage["expected_source_hit"]),
        "citation_structure": transitions(rows, lambda stage: not stage["citation_errors"]),
        "explicit_abstention": transitions(absent, lambda stage: stage["abstained"]),
        "no_claims_without_evidence": transitions(absent, lambda stage: not stage["claims"]),
        "limitations": "Descriptive paired structural metrics only; not semantic accuracy, statistical significance, or a fresh model evaluation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.report.resolve() == args.output.resolve():
        parser.error("output must not overwrite the source report")
    raw = args.report.read_bytes()
    result = compare(json.loads(raw))
    result["source_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
