"""Interactive entry point for saved evidence and live research."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import streamlit as st

from core.config import ConfigError, Settings
from core.evidence import markdown_text
from core.graph import run_research
from core.replay import load_recorded_run, load_suite, replay_model_report, replay_report

STATUS = {
    "approved": ("success", "The model reviewer approved this draft."),
    "rejected": ("warning", "The model reviewer rejected this draft. Check the findings before using them."),
    "review_unavailable": ("warning", "Automated review did not complete."),
    "insufficient_evidence": ("info", "The run has insufficient evidence for a sourced answer."),
    "evidence_only": ("info", "Retrieved excerpts are available for manual review."),
    "invalid_citations": ("warning", "The draft failed citation checks."),
    "invalid_draft": ("warning", "The writer response did not match the expected format."),
    "writer_unavailable": ("warning", "The writer service did not complete."),
    "reference_example": ("info", "Reference walkthrough · saved excerpts from official Python documentation."),
}

st.set_page_config(page_title="Agentic Research Engine", layout="wide")
st.title("Agentic Research Engine")
st.caption("Research reports with an excerpt and source link for each finding.")

mode = st.radio("Workspace", ["Source walkthrough", "Live research"], horizontal=True)
result = None
if mode == "Source walkthrough":
    suite = load_suite()
    recording = load_recorded_run()
    view = st.radio("Report view", ["Reference answer", "Recorded model run"], horizontal=True) if recording else "Reference answer"
    recorded_cases = {row["id"]: row for row in recording["cases"]} if recording else {}
    examples = [case for case in suite["cases"] if view == "Reference answer" or case["id"] in recorded_cases]
    example_index = st.selectbox("Research question", range(len(examples)),
                                 format_func=lambda idx: examples[idx]["question"])
    example = examples[example_index]
    if view == "Recorded model run":
        st.caption(f"Model execution recorded on {recording['run_utc'][:10]} UTC.")
        result = replay_model_report(example, suite["sources"], recorded_cases[example["id"]], recording["model"])
    else:
        result = replay_report(example, suite["sources"])
else:
    try:
        env = Settings.from_env()
        env.validate_limits()
    except ConfigError as exc:
        st.error(str(exc))
        st.stop()
    with st.sidebar:
        st.header("Live settings")
        st.caption("Leave credentials blank to use configured server credentials.")
        openai_key = st.text_input("OpenAI API key", type="password") if not env.local_llm_url else ""
        tavily_key = st.text_input("Tavily API key", type="password")
        model_label = "Configured local model" if env.local_llm_url else "Configured OpenAI model"
        use_llm = st.toggle("Synthesize and review findings", value=env.enable_llm, help=model_label)
        use_search = st.toggle("Search the web", value=env.enable_search)
        revisions = st.slider("Writer revisions", 0, 3, env.max_revision_loops)
    st.caption("Live mode sends search queries to Tavily and supplied evidence to the configured model.")
    with st.form("research"):
        topic = st.text_area("Research question", max_chars=500)
        run = st.form_submit_button("Run research", type="primary")
    if run:
        st.session_state.pop("live_result", None)
        if not topic.strip():
            st.warning("Enter a research question to continue.")
        else:
            settings = replace(
                env, openai_api_key=openai_key.strip() or env.openai_api_key,
                tavily_api_key=tavily_key.strip() or env.tavily_api_key, enable_llm=use_llm,
                enable_search=use_search, max_revision_loops=revisions,
            )
            try:
                settings.validate()
                with st.spinner("Searching, drafting, and reviewing…"):
                    start = perf_counter()
                    result = run_research(topic, settings=settings)
                    result["elapsed_seconds"] = round(perf_counter() - start, 2)
                    st.session_state["live_result"] = result
            except ConfigError as exc:
                st.error(str(exc))
            except Exception:
                st.error("Research did not complete. Check provider configuration and try again.")
    result = st.session_state.get("live_result")

if result:
    tab_report, tab_sources, tab_run = st.tabs(["Report", "Sources", "Run details"])
    evidence = {source["id"]: source for source in result["evidence"]}
    with tab_report:
        notice, description = STATUS[result["review_status"]]
        getattr(st, notice)(description)
        st.subheader(result["topic"])
        if result["review_status"] != "reference_example":
            st.caption("Check the cited excerpts and original pages before relying on these findings.")
        if not result["citation_errors"]:
            for index, claim in enumerate(result["claims"], 1):
                st.markdown(f"**{index}. {markdown_text(claim['text'])}**")
                with st.expander("Inspect supporting evidence"):
                    for citation in claim["citations"]:
                        source = evidence[citation["source_id"]]
                        st.markdown(markdown_text(citation["quote"]))
                        st.link_button(markdown_text(source["title"]), source["original_url"])
        notes = result["limitations"] + result["citation_errors"]
        if result.get("critique"):
            notes = notes + [result["critique"]]
        if notes:
            st.write("**Limitations**")
            for note in dict.fromkeys(notes):
                st.markdown(f"- {markdown_text(note)}")
        st.download_button("Download Markdown", result["final_report"], "research-report.md", "text/markdown")
    with tab_sources:
        if not evidence:
            st.info("No usable excerpts are available.")
        for source in evidence.values():
            with st.expander(f"{source['id']} · {source['title']}"):
                st.markdown(markdown_text(source["excerpt"]))
                st.caption(f"{source['origin']} · {source['retrieved_at']}")
                st.link_button("Open original source", source["original_url"])
    with tab_run:
        st.write({
            "status": result["review_status"], "writer_revisions": result["revision_count"],
            "source_count": len(evidence), "search_queries": result["queries"],
        })
        if result.get("elapsed_seconds") is not None:
            st.metric("Elapsed time", f"{result['elapsed_seconds']:.2f} s")
        if result.get("usage"):
            st.dataframe(result["usage"], hide_index=True)
        for block in result.get("research", []):
            if block.get("error"):
                st.warning("One search request failed. Evidence may be incomplete.")
                break
