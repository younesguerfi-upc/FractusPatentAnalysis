"""Verify dashboard chart semantics and the Streamlit entry point."""

import json
import shutil
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pytest
import requests
import streamlit as st
from streamlit.proto.WidgetStates_pb2 import WidgetStates
from streamlit.testing.v1 import AppTest

from src import llm_client, patent_rag
from src.dashboard import (
    claim_graph,
    claim_graph_data,
    claims_chart,
    count_chart,
    dataset_insights,
    dependency_counts,
    evidence_data,
    evidence_heatmap,
    quality_chart,
    quality_counts,
    ranked_parent_claims,
    relevance_chart,
    source_scores,
)
from src.patent_database import PatentDatabase
from src.patent_storage import PatentStorage

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app(monkeypatch):
    def forbid_network(*args, **kwargs):
        pytest.fail("Dashboard tests must never make an HTTP request")

    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.setattr(requests.sessions.Session, "request", forbid_network)
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)


def chart_data(chart):
    return [row for dataset in chart.proto.datasets
            for row in pa.ipc.open_stream(dataset.data.data).read_all().to_pylist()]


def test_claim_graph_uses_direct_edges_and_keeps_standalone_claims():
    claims = [
        {"claim_number": 1, "claim_type": "independent"},
        {"claim_number": 2, "claim_type": "dependent"},
        {"claim_number": 3, "claim_type": "dependent"},
        {"claim_number": 4},
    ]
    parents = {2: [1], 3: [2]}
    nodes, edges = claim_graph_data(claims, parents)
    assert [(node["Claim"], node["Type"], node["y"]) for node in nodes] == [
        (1, "Independent", 0), (2, "Dependent", 1), (3, "Dependent", 2),
        (4, "Unknown", 0),
    ]
    assert [(edge["y"], edge["y2"]) for edge in edges] == [(0, 1), (1, 2)]
    assert dependency_counts({"P": claims}, {"P": parents}) == [
        {"Direct parents": "0", "Claims": 2},
        {"Direct parents": "1", "Claims": 2},
    ]
    spec = claim_graph(claims, parents).to_dict()
    assert spec["params"][0]["select"]["fields"] == ["Claim"]
    assert spec["params"][1]["bind"] == "scales"
    focus, focus_edges = claim_graph_data(claims, parents, selected=1)
    assert [(node["Focus"], node["Direct parents"], node["Direct dependents"]) for node in focus] == [
        ("Selected", 0, 1), ("Direct neighbor", 1, 1), ("Other", 1, 0), ("Other", 0, 0),
    ]
    assert [edge["Highlighted"] for edge in focus_edges] == [True, False]
    standalone, no_edges = claim_graph_data(claims[:1], {}, selected=1)
    assert standalone[0]["Focus"] == "Selected"
    assert no_edges == []
    claim_graph(claims[:1], {}, selected=1).to_dict()
    assert claim_graph_data([], {}) == ([], [])
    assert dependency_counts({}, {}) == []
    cyclic_nodes, cyclic_edges = claim_graph_data(claims[:2], {1: [2], 2: [1]})
    assert len(cyclic_nodes) == len(cyclic_edges) == 2


def test_quality_checks_tally_false_and_missing_separately():
    rows = [{"DB matches JSON": True}, {"DB matches JSON": False}, {}]
    counts = quality_counts(rows)
    assert len(counts) == 9
    assert {row["Outcome"]: row["Patents"] for row in counts if row["Check"] == "DB matches JSON"} == {
        "Passed": 1, "Failed": 1, "Unavailable": 1,
    }
    assert {row["Outcome"]: row["Patents"] for row in counts if row["Check"] == "Sequential numbering"} == {
        "Passed": 0, "Failed": 0, "Unavailable": 3,
    }
    spec = quality_chart(counts).to_dict()
    assert spec["encoding"]["color"]["scale"]["domain"] == ["Passed", "Failed", "Unavailable"]
    assert spec["encoding"]["y"]["sort"] == [
        "DB matches JSON", "Expected count matches", "Sequential numbering",
    ]
    assert quality_counts([]) == []


def test_evidence_keeps_similarity_separate_from_judgments():
    elements = [
        {"element_id": f"E{i}", "retrieved_source_ids": ["S2"]} for i in range(4)
    ]
    sources = [
        {"source_id": "S1"},
        {"source_id": "S2", "best_score": 0.91, "patent_id": "P", "section": "claim",
         "claim_number": 4, "text": "Excerpt"},
    ]
    result = {
        "elements": elements, "sources": sources,
        "matrix": [
            {"Element": "E0", "Patent": "P", "Section": "claim", "Claim Number": 4,
             "Evidence Text": "Excerpt", "Similarity": 0.52},
            {"Element": "E1", "Patent": "P", "Section": "claim", "Claim Number": 4,
             "Evidence Text": "Different excerpt", "Similarity": 0.64},
        ],
    }
    cells, scores, distribution = evidence_data(result)
    assert all(cell["Status"] == "Not evaluated" for cell in cells)
    assert len(cells) == 8
    assert {cell["Source"] for cell in cells} == {"S1", "S2"}
    assert scores == [{"Source": "S2", "Patent": "P", "Section": "claim", "Claim": 4, "Similarity": 0.91}]
    assert next(cell for cell in cells if cell["Element"] == "E0" and cell["Source"] == "S2")[
        "Element-query similarity"
    ] == "0.5200"
    assert next(cell for cell in cells if cell["Element"] == "E1" and cell["Source"] == "S2")[
        "Element-query similarity"
    ] == "Unavailable"
    assert distribution[-1]["Elements"] == 4

    result["element_mapping"] = [
        {"element_id": "E0", "support": "explicit", "source_ids": ["S1"]},
        {"element_id": "E1", "support": "partial", "source_ids": ["S2"]},
        {"element_id": "E2", "support": "not_found"},
    ]
    cells, _, distribution = evidence_data(result)
    statuses = {(cell["Element"], cell["Source"]): cell["Status"] for cell in cells}
    assert statuses["E0", "S1"] == "Explicit support"
    assert statuses["E0", "S2"] == "Not evaluated"
    assert statuses["E1", "S2"] == "Partial support"
    assert "Not found" not in statuses.values()
    assert statuses["E2", "S2"] == "Not evaluated"
    assert [entry["Elements"] for entry in distribution] == [1, 1, 1, 1]
    assert evidence_data({})[:2] == ([], [])


def test_insights_handle_ties_empty_denominators_and_distinct_dependents():
    assert dataset_insights([], 0) == {}
    empty = dataset_insights([{"Patent": "P", "Claims": 0, "Dependent": 0}], 0)
    assert empty["average_claims"] == 0
    assert empty["average_dependencies"] is empty["dependent_share"] is None
    assert empty["most_claims"] == []
    result = dataset_insights([
        {"Patent": "B", "Claims": 4, "Dependent": 3},
        {"Patent": "A", "Claims": 4, "Dependent": 2},
    ], 6)
    assert result == {
        "average_claims": 4, "average_dependencies": 0.75, "dependent_share": 0.625,
        "most_claims": ["A", "B"], "maximum": 4,
    }
    assert ranked_parent_claims({"B": {3: [1, 1]}, "A": {2: [1], 3: [1]}}) == [
        {"Label": "A · C1", "Patent": "A", "Claim": 1, "Direct dependents": 2},
        {"Label": "B · C1", "Patent": "B", "Claim": 1, "Direct dependents": 1},
    ]


def test_source_relevance_orders_valid_scores_and_handles_missing_metadata():
    rows = source_scores([
        {"source_id": "S1", "best_score": 0.12},
        {"source_id": "S2", "best_score": 0.91, "section": "abstract"},
        {"source_id": "S3", "best_score": float("nan")},
        {"source_id": "S4"},
    ])
    assert [(row["Source"], row["Section"]) for row in rows] == [
        ("S2", "abstract"), ("S1", "Unavailable"),
    ]


def test_overview_metrics_match_sqlite_and_claim_details_change(app):
    app.run()
    assert not app.exception
    db = PatentDatabase(ROOT / "database/fractus.db")
    patents = db.get_all_patents()
    statistics = db.get_statistics()
    metrics = {metric.label: metric.value for metric in app.metric}
    assert int(metrics["Total patents"]) == statistics["patents"]
    assert int(metrics["Total claims"]) == statistics["claims"]
    assert int(metrics["Claim dependencies"]) == statistics["claim_dependencies"]
    assert int(metrics["Prior-art documents"]) == len(db.get_prior_art())
    for kind in ("Independent", "Dependent"):
        expected = sum(len(db.get_claims_by_type(p["patent_id"], kind.lower())) for p in patents)
        assert int(metrics[f"{kind} claims"]) == expected
    charts = app.get("vega_lite_chart")
    assert len(charts) == 6
    chart_patents = chart_data(charts[0])
    expected_patents = [
        {"Patent": p["patent_id"], "Claims": len(db.get_claims(p["patent_id"])),
         **{kind: len(db.get_claims_by_type(p["patent_id"], kind.lower()))
            for kind in ("Independent", "Dependent")}}
        for p in patents
    ]
    assert chart_patents == sorted(expected_patents, key=lambda row: (-row["Claims"], row["Patent"]))
    donut = [row for row in chart_data(charts[1]) if "Type" in row]
    assert sum(row["Claims"] for row in donut) == statistics["claims"]
    for row in donut:
        assert row["Share"] == row["Claims"] / statistics["claims"]
    ranking = chart_data(charts[3])
    for row in ranking:
        assert row["Direct dependents"] == len(db.get_dependent_claims(row["Patent"], row["Claim"]))
        assert row["Label"].endswith(f" · C{row['Claim']}")
    assert len({row["Label"] for row in ranking}) == len(ranking)
    assert [row["Direct dependents"] for row in ranking] == sorted(
        (row["Direct dependents"] for row in ranking), reverse=True,
    )
    claims_spec = json.loads(charts[0].proto.spec)
    assert claims_spec["transform"][0]["fold"] == ["Independent", "Dependent"]
    assert claims_spec["encoding"]["x"]["stack"] == "zero"
    assert claims_spec["encoding"]["y"]["sort"] == [row["Patent"] for row in chart_patents]
    graph = next(chart for chart in charts if "claim_node" in chart.proto.selection_mode)
    # AppTest has no chart selection API. Send the widget event a node click produces.
    state = WidgetStates()
    state.widgets.add(
        id=graph.proto.id,
        string_value=json.dumps({"selection": {"claim_node": [{"Claim": 16}]}}),
    )
    app._run(state)
    assert not app.exception
    assert app.selectbox(key="claims_number_US9692528B2").value == 16
    claim_text = db.get_claim("US9692528B2", 16)["claim_text"]
    assert any(area.value == claim_text for area in app.text_area)
    changed_graph = next(chart for chart in app.get("vega_lite_chart") if "claim_node" in chart.proto.selection_mode)
    assert [row["Claim"] for row in chart_data(changed_graph) if row.get("Focus") == "Selected"] == [16]
    app.button(key="reset_claim_graph").click().run()
    reset_graph = next(chart for chart in app.get("vega_lite_chart") if "claim_node" in chart.proto.selection_mode)
    assert reset_graph.proto.id != changed_graph.proto.id
    assert app.selectbox(key="claims_number_US9692528B2").value == 16

    other_patent = next(p for p in patents if p["patent_id"] != "US9692528B2")
    app.selectbox(key="explorer_patent").select(other_patent["patent_id"]).run()
    assert not app.exception
    assert any(item.value == other_patent["title"] for item in app.subheader)


def test_incomplete_database_is_rejected_without_overwriting(app, monkeypatch, tmp_path):
    (tmp_path / "database").mkdir()
    db = PatentDatabase(tmp_path / "database/fractus.db")
    db.create_tables()
    with db.connect() as connection:
        connection.execute("""
            INSERT INTO patents (patent_id, title, abstract, source_url, category)
            VALUES ('P1', 'A patent', '', '', 'target')
        """)
    monkeypatch.setattr(patent_rag, "PROJECT_ROOT", tmp_path)
    before = db.db_path.read_bytes()

    app.run()

    assert not app.exception
    assert any("claims expected 61, found 0" in item.value for item in app.error)
    assert not app.tabs
    assert not app.get("download_button")
    assert db.db_path.read_bytes() == before


def test_rag_charts_and_exports_with_mocked_analysis(app, monkeypatch):
    secret = "local-test-secret-value"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    generate = Mock(return_value={
        "response": json.dumps({
            "claim_summary": f"Mocked analysis {secret}",
            "element_mapping": [
                {"element_id": f"C1.E{number}", "support": "not_found",
                 "source_ids": [], "explanation": "No support found."}
                for number in range(1, 6)
            ],
            "missing_information": [],
        }),
        "model": "fake/model",
        "usage": {"authorization": secret},
    })
    client = Mock(return_value=Mock(generate_response=generate))
    monkeypatch.setattr(llm_client, "LLMClient", client)
    download = Mock(wraps=st.download_button)
    monkeypatch.setattr(st, "download_button", download)

    app.run().button(key="btn_retrieve").click().run()
    assert not app.exception
    client.assert_not_called()
    retrieval_charts = app.get("vega_lite_chart")
    assert len(retrieval_charts) == 9
    heatmap = next(chart for chart in retrieval_charts if "evidence_focus" in chart.proto.spec)
    cells = chart_data(heatmap)
    assert {cell["Status"] for cell in cells} == {"Not evaluated"}
    assert all(cell["Source"].startswith("S") for cell in cells)
    expected_elements = [f"C1.E{number}" for number in range(1, 6)]
    expected_sources = [f"S{number}" for number in range(1, 7)]
    assert len(cells) == 30
    assert {(cell["Element"], cell["Source"]) for cell in cells} == {
        (element, source) for element in expected_elements for source in expected_sources
    }
    assert {cell["Retrieved for element"] for cell in cells} == {"Yes", "No"}
    heatmap_spec = json.loads(heatmap.proto.spec)
    assert heatmap_spec["encoding"]["y"]["sort"] == expected_elements
    assert heatmap_spec["encoding"]["x"]["sort"] == expected_sources
    relevance = retrieval_charts[-1]
    scores = chart_data(relevance)
    assert [row["Similarity"] for row in scores] == sorted(
        (row["Similarity"] for row in scores), reverse=True,
    )
    relevance_spec = json.loads(relevance.proto.spec)
    assert relevance_spec["mark"]["type"] == "bar"
    assert relevance_spec["encoding"]["y"]["sort"] == [row["Source"] for row in scores]
    for chart in [*retrieval_charts[:5], heatmap, relevance]:
        assert json.loads(chart.proto.spec)["autosize"]["type"] == "fit-x"
    patents = {cell["Patent"] for cell in cells}
    assert len(patents) > 1
    patent = sorted(patents)[0]
    app.selectbox(key="rag_source_filter_retrieval_US9692528B2_1").select(patent).run()
    filtered = app.get("vega_lite_chart")
    assert {cell["Patent"] for cell in chart_data(filtered[-3])} == {patent}
    assert {row["Patent"] for row in chart_data(filtered[-1])} == {patent}
    assert json.loads(filtered[-1].proto.spec)["encoding"]["color"]["scale"] == (
        relevance_spec["encoding"]["color"]["scale"]
    )
    assert sum(row["Elements"] for row in chart_data(filtered[-2])) == 5
    client.assert_not_called()

    app.button(key="btn_analyze").click().run()
    assert not app.exception
    assert not app.error
    generate.assert_called_once()
    assert len(app.get("vega_lite_chart")) == 12
    payload = next(call.kwargs["data"] for call in download.call_args_list
                   if call.kwargs.get("key") == "export_analysis")
    assert json.loads(payload)["support_counts"]["not_found"] == 5
    assert secret not in payload
    assert secret not in str(app)
    app.run()
    generate.assert_called_once()


@pytest.mark.parametrize("chart", [
    claims_chart, quality_chart, evidence_heatmap, relevance_chart,
    lambda rows: count_chart(rows, "Status", "Elements"),
])
def test_row_charts_serialize_with_empty_data(chart):
    spec = chart([]).to_dict()
    assert spec["autosize"] == {"type": "fit-x", "contains": "padding"}
    assert spec["height"] >= 95
    assert all(not dataset for dataset in spec["datasets"].values())


@pytest.fixture
def bundled_project(monkeypatch, tmp_path):
    for folder in ("patents", "prior_art", "mpep"):
        shutil.copytree(ROOT / "data" / folder, tmp_path / "data" / folder)
    monkeypatch.setattr(patent_rag, "PROJECT_ROOT", tmp_path)
    return tmp_path


def test_first_startup_imports_exact_bundled_database(app, bundled_project):
    db_path = bundled_project / "database" / "fractus.db"
    assert not db_path.exists()

    app.run()

    assert not app.exception
    assert not app.error
    database = PatentDatabase(db_path)
    assert database.get_statistics() == {
        "patents": 4, "claims": 61, "claim_dependencies": 50,
    }
    assert {patent["patent_id"]: patent["category"] for patent in database.get_all_patents()} == {
        "US9692528B2": "target",
        "US20090232251A1": "prior_art",
        "US20100158088A1": "prior_art",
        "US20100248641A1": "prior_art",
    }
    assert len(app.tabs) == 14


@pytest.mark.parametrize("button, area, tool", [
    ("folder_open", "Library", "Patents"),
    ("account_tree", "Library", "Claims"),
    ("manage_search", "Analysis", "Evidence search"),
])
def test_home_shortcuts(app, button, area, tool):
    app.run().button(key=f"start_{button}").click().run()
    assert not app.exception
    assert app.session_state["workspace"] == area
    assert app.session_state[area.lower() + "_tool"] == tool


def test_repeated_startup_skips_the_import(app, bundled_project, monkeypatch):
    app.run()
    assert not app.exception
    assert not app.error
    db_path = bundled_project / "database" / "fractus.db"
    before = db_path.stat()
    load_patent = Mock(side_effect=AssertionError("Existing database must not be reimported"))
    monkeypatch.setattr(PatentStorage, "load_patent", load_patent)

    app.run()
    fresh_session = AppTest.from_file(str(ROOT / "app.py")).run()

    assert not app.exception and not app.error
    assert not fresh_session.exception and not fresh_session.error
    load_patent.assert_not_called()
    after = db_path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_missing_source_leaves_no_database_and_allows_retry(app, bundled_project):
    source = bundled_project / "data" / "prior_art" / "US20100248641A1.json"
    backup = source.with_suffix(".backup")
    source.rename(backup)
    db_path = bundled_project / "database" / "fractus.db"

    app.run()

    assert not app.exception
    assert any("Restore data/prior_art/US20100248641A1.json" in item.value
               for item in app.error)
    assert not db_path.exists()

    backup.rename(source)
    app.run()
    assert not app.exception
    assert not app.error
    assert PatentDatabase(db_path).get_statistics()["claim_dependencies"] == 50


def test_unverified_database_is_not_published(app, bundled_project):
    source = bundled_project / "data" / "patents" / "US9692528B2.json"
    patent = json.loads(source.read_text(encoding="utf-8"))
    next(claim for claim in patent["claims"] if claim["depends_on"])["depends_on"].pop()
    source.write_text(json.dumps(patent), encoding="utf-8")

    app.run()

    assert not app.exception
    assert any("49 claim dependencies" in item.value for item in app.error)
    assert not list((bundled_project / "database").iterdir())
