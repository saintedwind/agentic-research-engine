"""Deterministic regressions for graph routing, evidence and provider errors."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from core.config import ConfigError, Settings
from core.evidence import collect_evidence, markdown_text
from core.graph import build_research_graph, run_research
from core.replay import SavedSearch, case_results, load_suite, replay_report
from tools.search import SearchError, TavilySearchTool


@pytest.fixture
def example():
    suite = load_suite()
    case = suite["cases"][0]
    return case, case_results(case, suite["sources"])


def settings(**overrides):
    return replace(Settings(max_research_queries=1), **overrides)


class ScriptedModel:
    def __init__(self, reviews=None, citation_error=None):
        self.reviews = iter(reviews or ['{"approved":true,"feedback":"The excerpt supports the answer."}'])
        self.citation_error = citation_error
        self.writes = 0
        self.review_calls = 0

    def invoke(self, messages):
        request = json.loads(messages[1].content)
        if "claims" in request:
            self.review_calls += 1
            review = next(self.reviews)
            if isinstance(review, Exception):
                raise review
            return review
        self.writes += 1
        source = next(row for row in request["evidence"] if "tomllib" in row["excerpt"])
        citation = {"source_id": source["source_id"], "quote": source["excerpt"]}
        if self.citation_error and self.writes == 1:
            citation.update(self.citation_error)
        return json.dumps({
            "claims": [{"text": "Python provides tomllib for reading TOML.", "citations": [citation]}],
            "limitations": [],
        })


def test_graph_emits_traceable_claim(example):
    case, sources = example
    result = run_research(case["question"], settings=settings(),
                          search_tool=SavedSearch(sources), llm=ScriptedModel())
    assert result["approved"] is True
    assert result["review_status"] == "approved"
    assert result["claims"] == result["initial_claims"]
    assert "https://peps.python.org/pep-0680/#abstract" in result["final_report"]


@pytest.mark.parametrize("response", [
    'Review unavailable', '{"approved":"false","feedback":"invalid bool"}',
    '{"feedback":"missing bool"}', TimeoutError("provider error"),
])
def test_failed_review_never_approves(example, response):
    case, sources = example
    model = ScriptedModel(reviews=[response])
    result = run_research(case["question"], settings=settings(),
                          search_tool=SavedSearch(sources), llm=model)
    assert result["review_status"] == "review_unavailable"
    assert result["approved"] is False
    assert result["revision_count"] == 0


@pytest.mark.parametrize("fault", [
    {"source_id": "S0000000000"}, {"quote": "This text is absent from the source."},
])
def test_invalid_citations_are_withheld(example, fault):
    case, sources = example
    model = ScriptedModel(citation_error=fault)
    result = run_research(case["question"], settings=settings(max_revision_loops=0),
                          search_tool=SavedSearch(sources), llm=model)
    assert result["review_status"] == "invalid_citations"
    assert "## Findings" not in result["final_report"]
    assert "## Retrieved excerpts" in result["final_report"]
    assert model.review_calls == 0


def test_writer_can_correct_invalid_citation(example):
    case, sources = example
    model = ScriptedModel(citation_error={"source_id": "S0000000000"})
    result = run_research(case["question"], settings=settings(),
                          search_tool=SavedSearch(sources), llm=model)
    assert result["approved"] is True
    assert result["revision_count"] == 1
    assert result["initial_citation_errors"]
    assert not result["citation_errors"]


def test_rejection_stops_at_revision_budget(example):
    case, sources = example
    model = ScriptedModel(reviews=['{"approved":false,"feedback":"Not enough context."}'] * 2)
    graph = build_research_graph(settings(), search_tool=SavedSearch(sources), llm=model)
    result = graph.invoke({"topic": case["question"], "max_revision_loops": 999})
    assert result["review_status"] == "rejected"
    assert result["revision_count"] == 1
    assert model.writes == model.review_calls == 2


def test_missing_evidence_never_calls_writer_or_reviewer():
    model = ScriptedModel()
    result = run_research("Research topic", settings=settings(enable_search=False), llm=model)
    assert result["review_status"] == "insufficient_evidence"
    assert result["claims"] == []
    assert result["usage"] == []
    assert model.writes == model.review_calls == 0


def test_evidence_only_displays_excerpts(example):
    case, sources = example
    result = run_research(case["question"], settings=settings(enable_llm=False),
                          search_tool=SavedSearch(sources))
    assert result["review_status"] == "evidence_only"
    assert not result["approved"]
    assert "tomllib" in result["final_report"]


def test_blank_topic_is_rejected():
    with pytest.raises(ValueError, match="blank"):
        run_research(" ", settings=settings())


def test_reused_checkpoint_starts_a_fresh_run(example):
    case, sources = example
    config = {"configurable": {"thread_id": "research-test"}}
    saver = InMemorySaver()
    run_research(case["question"], settings=settings(), search_tool=SavedSearch(sources),
                 llm=ScriptedModel(), checkpointer=saver, run_config=config)
    result = run_research("Different question", settings=settings(enable_search=False),
                          checkpointer=saver, run_config=config)
    assert result["review_status"] == "insufficient_evidence"
    assert result["initial_claims"] == []
    assert result["revision_count"] == 0


def test_replay_examples_have_traceable_claims():
    suite = load_suite()
    assert len(suite["cases"]) == 20
    for case in suite["cases"]:
        result = replay_report(case, suite["sources"])
        assert not result["citation_errors"]
        assert bool(result["claims"]) == bool(case["reference_claims"])


def test_source_ids_stable_across_duplicate_urls(example):
    _, results = example
    first = results[0]
    duplicate = {**first, "url": first["url"].split("#")[0], "score": 0.8}
    sources = collect_evidence([{"results": [first, duplicate]}])
    assert len(sources) == 1
    assert sources[0]["id"] == collect_evidence([{"results": [first]}])[0]["id"]


def test_search_applies_timeout_and_retries_transient_errors():
    class Client:
        calls = []
        def search(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                raise TimeoutError("temporary")
            return {"results": []}

    client = Client()
    assert TavilySearchTool(client=client, timeout=2, backoff=0).search("Python") == []
    assert [call["timeout"] for call in client.calls] == [2, 2]


def test_search_does_not_retry_non_transient_errors_or_expose_details():
    class Client:
        calls = 0
        def search(self, **kwargs):
            self.calls += 1
            raise ValueError("provider-only diagnostic")

    client = Client()
    with pytest.raises(SearchError, match=r"^Tavily request failed \(ValueError\)\.$"):
        TavilySearchTool(client=client, backoff=0).search("Python")
    assert client.calls == 1


def test_malformed_search_rows_are_dropped_or_normalized():
    result = TavilySearchTool._normalise({"results": [
        {"url": "javascript:alert(1)", "content": "invalid source"},
        {"url": "https://peps.python.org/pep-0680/", "content": ["bad type"]},
        {"url": "https://peps.python.org/pep-0680/", "title": {}, "content": "PEP 680", "score": "inf"},
    ]}, limit=3)
    assert len(result) == 1
    assert result[0].title == result[0].url
    assert result[0].score == 0


def test_local_provider_is_loopback_only():
    with pytest.raises(ConfigError, match="loopback"):
        settings(local_llm_url="https://example.org:8080/v1").validate_limits()


def test_external_markdown_is_rendered_as_text():
    assert markdown_text("[label](https://example.org)") == r"\[label\]\(https://example\.org\)"


def test_question_is_not_accepted_as_a_finding(example):
    case, sources = example

    class QuestionModel(ScriptedModel):
        def invoke(self, messages):
            draft = json.loads(super().invoke(messages))
            draft["claims"][0]["text"] = "نام ماژول چیست؟"
            return json.dumps(draft)

    result = run_research(case["question"], settings=settings(max_revision_loops=0),
                          search_tool=SavedSearch(sources), llm=QuestionModel())
    assert result["review_status"] == "invalid_citations"
    assert result["citation_errors"] == ["Claim 1 is phrased as a question."]
