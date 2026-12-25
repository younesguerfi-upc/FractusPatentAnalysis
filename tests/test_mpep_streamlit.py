"""Exercise the Streamlit entry point with local data and fake LLM responses."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import llm_client, patent_rag
from src.mpep_eligibility import format_example


APP = Path(__file__).resolve().parents[1] / "app.py"
SECRET = "dummy-private-value-for-test"
REJECTED = "private text from a rejected response"


@pytest.fixture
def app(monkeypatch):
    def forbid_network(*args, **kwargs):
        pytest.fail("The Streamlit tests must never make an HTTP request")

    monkeypatch.setattr(requests.sessions.Session, "request", forbid_network)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(llm_client, "load_dotenv", Mock())
    return AppTest.from_file(str(APP), default_timeout=15)


def test_missing_database_displays_setup_message(app, monkeypatch, tmp_path):
    monkeypatch.setattr(patent_rag, "PROJECT_ROOT", tmp_path)
    app.run()
    assert not app.exception
    assert any("Restore data/patents/US9692528B2.json" in item.value for item in app.error)
    assert not (tmp_path / "database" / "fractus.db").exists()


def test_local_retrieval_and_existing_tabs(app, monkeypatch):
    client = Mock(side_effect=AssertionError("LLM initialized without a click"))
    monkeypatch.setattr(llm_client, "LLMClient", client)
    app.run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Home", "Library", "Patents", "Claims", "Prior art", "Data quality",
        "Analysis", "Evidence search", "§101 Eligibility", "§102 Novelty", "§103 Obviousness",
        "Reports", "Research overview", "Export data",
    ]
    assert len(app.get("download_button")) == 2

    app.button(key="mpep_retrieval").click().run()
    assert not app.exception
    retrieval = app.session_state["mpep"]["retrieval"]
    assert retrieval["sources"][0]["source_id"] == "M1"
    assert any("[M1] MPEP §2106" in item.label for item in app.expander)

    app.button(key="btn_retrieve").click().run()
    assert not app.exception
    assert app.session_state["rag"]["retrieval"]["data"]["sources"]
    assert len(app.get("download_button")) == 3
    assert app.session_state["mpep"]["retrieval"] == retrieval
    client.assert_not_called()


def test_explicit_analysis_persists_and_exports_safely(app, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", SECRET)
    answer = format_example("M1")
    answer["claim_summary"] += f" {SECRET} sk-or-v1-fake-generated-key"
    rejected = {**answer, "steps": {**answer["steps"]}}
    rejected["steps"]["step_1"] = {
        **answer["steps"]["step_1"], "status": REJECTED,
    }
    generate = Mock(side_effect=[
        {"response": json.dumps(response), "model": "fake/model",
         "usage": {"authorization": SECRET}}
        for response in (rejected, answer)
    ])
    client = Mock(return_value=Mock(generate_response=generate))
    monkeypatch.setattr(llm_client, "LLMClient", client)
    download = Mock(wraps=st.download_button)
    monkeypatch.setattr(st, "download_button", download)

    app.run()
    client.assert_not_called()
    app.selectbox(key="mpep_claim").select(16).run()
    client.assert_not_called()
    assert any(item.label == "Dependent claim context" for item in app.expander)
    app.button(key="mpep_analysis").click().run()
    assert not app.exception
    client.assert_called_once()
    assert generate.call_count == 2
    assert "CORRECTION REQUEST" in generate.call_args.args[0]
    workflow = [item.value for item in app.markdown]
    assert any("Step 2B" in item for item in workflow)
    assert workflow.count("↓") == 3
    assert len([item for item in app.expander
                if item.label.startswith("Explanation and citations · ")]) == 4
    assert any("1 applicable · 2 not applicable · 1 insufficient information" in item.value
               for item in app.caption)
    for badge in (":blue-badge[Applicable]", ":gray-badge[Not applicable]",
                  ":orange-badge[Insufficient information]"):
        assert badge in workflow
    assert any("[M1] MPEP §2106" in item.value for item in app.text)

    app.run()
    assert not app.exception
    assert generate.call_count == 2
    result = app.session_state["mpep"]["analysis"]["result"]
    assert result["citation_validation"] == "PASSED"
    assert [call["validation"] for call in result["llm_calls"]] == ["FAILED", "PASSED"]
    payload = next(
        call.kwargs["data"] for call in reversed(download.call_args_list)
        if call.kwargs.get("key") == "mpep_export"
    )
    assert json.loads(payload) == result
    for private in (SECRET, REJECTED, "sk-or-v1-fake-generated-key", "authorization"):
        assert private not in payload
        assert private not in str(app)

    app.selectbox(key="mpep_claim").select(1).run()
    assert not any(item.label == "Download MPEP analysis JSON"
                   for item in app.get("download_button"))
    app.selectbox(key="mpep_claim").select(16).run()
    assert any(item.label == "Download MPEP analysis JSON"
               for item in app.get("download_button"))
    assert generate.call_count == 2


@pytest.mark.parametrize(("failure", "message"), [
    ("validation", "failed MPEP validation"),
    ("generation", "could not generate a usable response"),
    ("network", "Network error"),
    ("http", "HTTP 401"),
    ("missing_key", "Set OPENROUTER_API_KEY"),
])
def test_analysis_errors_are_safe(app, monkeypatch, failure, message):
    if failure != "missing_key":
        response = requests.Response()
        response.status_code = 401
        errors = {
            "generation": ValueError(REJECTED),
            "network": requests.ConnectionError(REJECTED),
            "http": requests.HTTPError(REJECTED, response=response),
        }
        generate = Mock(side_effect=errors.get(failure), return_value={
            "response": REJECTED, "model": "fake/model",
        })
        monkeypatch.setattr(llm_client, "LLMClient",
                            Mock(return_value=Mock(generate_response=generate)))
    app.run().button(key="mpep_analysis").click().run()
    assert not app.exception
    assert any(message in item.value for item in app.error)
    assert REJECTED not in str(app)
    assert not any(item.label == "Download MPEP analysis JSON"
                   for item in app.get("download_button"))
