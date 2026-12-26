"""Exercise saved claims through the offline report renderer."""

import pytest

from core.replay import load_recorded_run, load_suite, replay_model_report


def replay(row):
    suite = load_suite()
    case = next(case for case in suite["cases"] if case["id"] == row["id"])
    return replay_model_report(case, suite["sources"], row, "recorded")


@pytest.mark.parametrize("damage", ["no citations", "empty quote", "whitespace quote", "missing quote", "null entry"])
def test_missing_evidence_cannot_be_rendered_as_a_finding(damage):
    row = next(r for r in load_recorded_run()["cases"] if r["id"] == "en-01")
    assert "## Findings" in replay(row)["final_report"]
    citations = row["final"]["claims"][0]["citations"]
    if damage == "no citations":
        citations.clear()
    elif damage == "missing quote":
        del citations[0]["quote"]
    elif damage == "null entry":
        citations[0] = None
    else:
        citations[0]["quote"] = "" if damage == "empty quote" else " \t\n "

    result = replay(row)
    assert result["citation_errors"]
    assert result["review_status"] == "invalid_citations"
    assert "## Findings" not in result["final_report"]
    assert "## Retrieved excerpts" in result["final_report"]
