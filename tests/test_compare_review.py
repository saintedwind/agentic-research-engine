import json
from copy import deepcopy
from pathlib import Path

import pytest
from scripts.compare_review import compare


def example(key, before, after):
    def stage(hit):
        return {"expected_source_hit": hit, "claims": [], "citation_errors": [], "abstained": False}
    return {"id": key, "expected_sources": ["source"], "initial": stage(before), "final": stage(after)}


def test_paired_transitions_preserve_case_identity_and_denominator():
    rows = [example("gain", False, True), example("loss", True, False),
            example("pass", True, True), example("fail", False, False)]
    original = deepcopy(rows)
    result = compare({"cases": rows})
    metric = result["expected_source_coverage"]
    assert metric["improved"] == ["gain"]
    assert metric["regressed"] == ["loss"]
    assert metric["both_pass"] == ["pass"]
    assert metric["both_fail"] == ["fail"]
    assert metric["initial_passes"] == metric["final_passes"] == 2
    assert metric["cases"] == 4 and metric["pass_rate_delta"] == 0
    assert result["explicit_abstention"]["pass_rate_delta"] is None
    assert rows == original
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("rows", [[], [example("same", True, True)] * 2])
def test_empty_or_duplicate_cases_rejected(rows):
    with pytest.raises(ValueError):
        compare({"cases": rows})


def test_truthy_non_boolean_score_rejected():
    row = example("bad", "false", True)
    with pytest.raises(ValueError, match="expected_source_hit"):
        compare({"cases": [row]})


def test_published_results_remain_seven_then_five():
    source = Path(__file__).resolve().parents[1] / "reports/qwen3-local-evaluation.json"
    result = compare(json.loads(source.read_text(encoding="utf-8")))
    metric = result["expected_source_coverage"]
    assert (metric["cases"], metric["initial_passes"], metric["final_passes"]) == (16, 7, 5)
    assert metric["pass_rate_delta"] == -0.125
    assert result["explicit_abstention"]["both_pass"]
    assert result["citation_structure"]["initial_passes"] == 18
    assert result["citation_structure"]["final_passes"] == 17
