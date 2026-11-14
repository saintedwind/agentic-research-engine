from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_walkthrough_runs_without_keys_and_live_form_keeps_server_keys_private(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "server-placeholder-a")
    monkeypatch.setenv("TAVILY_API_KEY", "server-placeholder-b")
    monkeypatch.delenv("LOCAL_LLM_URL", raising=False)
    monkeypatch.setenv("ENABLE_LLM", "false")
    monkeypatch.setenv("ENABLE_SEARCH", "false")
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Report", "Sources", "Run details"]
    assert app.subheader[0].value.endswith("TOML called?")
    app.selectbox[0].select(1).run()
    assert "کتابخانه" in app.subheader[0].value
    app.radio[1].set_value("Recorded model run").run()
    assert not app.exception
    assert any("Model execution recorded on" in caption.value for caption in app.caption)
    app.radio[0].set_value("Live research").run()
    assert not app.exception
    assert all(not widget.proto.default and not widget.value for widget in app.text_input)
    app.text_area[0].set_value("Check the empty evidence path.")
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["live_result"]["review_status"] == "insufficient_evidence"
    app.text_area[0].set_value("")
    app.button[0].click().run()
    assert app.warning
    assert not app.tabs
