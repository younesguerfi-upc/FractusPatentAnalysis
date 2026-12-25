"""Offline acceptance checks. No external model calls."""
import json
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from src.claim_analyzer import ClaimAnalyzer
from src.expanded_dataset import build_expanded, dataset_plan
from src.mpep_retriever import MPEPRetriever
from src.patent_database import PatentDatabase
from src.patent_novelty import ROOT, PatentNoveltyAnalyzer, screen_dates
from src.patent_obviousness import PatentObviousnessAnalyzer
from src.validity_response import FACTORS, validate_response

TARGET = "US9692528B2"
A, B = "US20090232251A1", "US20100158088A1"


@pytest.fixture(scope="module")
def resources():
    return PatentDatabase(ROOT / "database/fractus.db"), MPEPRetriever(ROOT / "data/mpep")


def sample(packet):
    def cite(s):
        return {"id": s["id"], "quote": s["text"][:35]}
    sources = {s["patent_id"]: cite(s) for s in packet["sources"]}
    row = {"status": "explicit", "explanation": "Fixture", "citations": list(sources.values())}
    factors = FACTORS if packet["section"] == "2141" else ["arrangement"]
    return {"elements": {e["id"]: dict(row) for e in packet["elements"]},
            "limitations": [], "guidance": [cite(packet["guidance"][0])],
            **{k: dict(row, status="supported") for k in factors}}


@pytest.mark.parametrize("publication,expected", [
    ("2013-01-01", "Earlier publication"), ("2013-12-26", "Timing requires review"),
    ("2014-12-26", "Timing requires review"), (None, "Unknown"), ("bad", "Unknown")])
def test_screen(publication, expected):
    assert screen_dates({"priority_date": "2013-12-26"},
                        {"publication_date": publication})["timing"] == expected


def test_context_and_isolation(resources):
    analyzer = PatentNoveltyAnalyzer(*resources)
    claim = analyzer.prepare_claim(TARGET, 16)
    assert {e["id"].split(".")[0] for e in claim["elements"]} == {"C14", "C15", "C16"}
    packet = analyzer.retrieve_reference(claim, A)
    assert {s["patent_id"] for s in packet["sources"]} == {A}
    assert {s["section"] for s in packet["guidance"]} == {"2131"}
    with pytest.raises(ValueError):
        analyzer.retrieve_reference(claim, TARGET)
    with pytest.raises(ValueError):
        analyzer.analyze_reference(analyzer.prepare_claim(TARGET, 1), packet)


def test_guidance_filter(resources):
    results = resources[1].search("patent claim abstract idea", 1, sections=("2141",))
    assert results and results[0][0].section == "2141"


def test_repair_coverage_and_gaps(resources):
    client = Mock()
    analyzer = PatentNoveltyAnalyzer(*resources, client=client)
    claim = analyzer.prepare_claim(TARGET, 1)
    packet = analyzer.retrieve_reference(claim, A)
    answer = sample(packet)
    client.generate_response.side_effect = [{"response": "bad"}, {"response": json.dumps(answer)}]
    result = analyzer.analyze_reference(claim, packet)
    assert result["explicit"] == 5 and len(result["calls"]) == 2
    assert "Potential anticipation" in result["finding"]
    with pytest.raises(ValueError):
        analyzer.summarize(claim, [result, result])
    answer["arrangement"]["status"] = "uncertain"
    assert "arrangement" in analyzer._finding(answer)["finding"]
    answer["elements"]["C1.E1"]["status"] = "possible_inherent"
    assert analyzer._finding(answer)["explicit"] == 4


@pytest.mark.parametrize("bad", ["id", "quote", "element", "guidance", "reference"])
def test_invalid_citations(resources, bad):
    analyzer = PatentNoveltyAnalyzer(*resources)
    packet = analyzer.retrieve_reference(analyzer.prepare_claim(TARGET, 1), A)
    answer = sample(packet)
    if bad == "element":
        answer["elements"].pop("C1.E1")
    elif bad == "guidance":
        answer["guidance"] = []
    elif bad == "reference":
        packet["sources"][0]["patent_id"] = B
    else:
        answer["elements"]["C1.E1"]["citations"][0][bad] = "fabricated"
    with pytest.raises(ValueError):
        validate_response(json.dumps(answer), packet)


def test_no_guidance_no_call(resources):
    client, guidance = Mock(), Mock()
    guidance.search.return_value = []
    analyzer = PatentNoveltyAnalyzer(resources[0], guidance, client=client)
    claim = analyzer.prepare_claim(TARGET, 1)
    result = analyzer.analyze_reference(claim, analyzer.retrieve_reference(claim, A))
    assert "error" in result and "explicit" not in result
    client.generate_response.assert_not_called()


def test_pair(resources):
    analyzer = PatentObviousnessAnalyzer(*resources)
    claim = analyzer.prepare_claim(TARGET, 1)
    with pytest.raises(ValueError):
        analyzer.retrieve_combination(claim, A, A)
    packet = analyzer.retrieve_combination(claim, A, B)
    answer = sample(packet)
    validate_response(json.dumps(answer), packet)
    assert "hindsight" in analyzer._finding(answer)["finding"]
    answer["reason_to_combine"]["citations"] = answer["reason_to_combine"]["citations"][:1]
    with pytest.raises(ValueError):
        validate_response(json.dumps(answer), packet)


@pytest.mark.parametrize("factor", ["compatibility", "expected_success", "reason_to_combine"])
def test_combination_requires_all_three_factors(resources, factor):
    analyzer = PatentObviousnessAnalyzer(*resources)
    claim = analyzer.prepare_claim(TARGET, 1)
    packet = analyzer.retrieve_combination(claim, A, B)
    answer = sample(packet)
    for key in ("teaching_away", "hindsight"):
        answer[key]["status"] = "uncertain"
    answer[factor]["status"] = "contradicted" if factor == "compatibility" else "uncertain"
    assert "Incomplete" in analyzer._finding(validate_response(json.dumps(answer), packet))["finding"]


def test_duplicate_packet_ids(resources):
    analyzer = PatentNoveltyAnalyzer(*resources)
    packet = analyzer.retrieve_reference(analyzer.prepare_claim(TARGET, 1), A)
    answer = sample(packet)
    packet["sources"].append(packet["sources"][0])
    with pytest.raises(ValueError, match="Duplicate evidence"):
        validate_response(json.dumps(answer), packet)


def test_pair_timeout_has_no_assessment(resources):
    from src.validity_response import build_prompt
    client = Mock(attempts=[])
    client.generate_response.side_effect = [{"response": "invalid"}, TimeoutError()]
    analyzer = PatentObviousnessAnalyzer(*resources, client=client)
    claim = analyzer.prepare_claim(TARGET, 1)
    packet = analyzer.retrieve_combination(claim, A, B)
    prompt = build_prompt(packet)
    data = json.loads(prompt.split("\nDATA\n", 1)[1])
    assert data["elements"] == {e["id"]: e["text"] for e in claim["elements"]}
    assert [r["role"] for r in data["references"]] == ["primary", "secondary"]
    assert all(data["sources"][s["id"]][-1] == s["text"] for s in packet["sources"])
    assert all(data["guidance"][s["id"]] == s["text"] for s in packet["guidance"])
    assert "sha256" not in prompt
    result = analyzer.analyze_reference(claim, packet)
    assert result["timed_out"] and result["finding"] == "Not assessed"
    assert len(result["calls"]) == 2 and "answer" not in result
    assert analyzer.summarize(claim, [result])["usable"] == 0


def test_plural_claims():
    assert ClaimAnalyzer.analyze_claims([{"claim_number": 8, "claim_text":
        "8. According to any of claims 1-3, 5 or 7."}])[0]["depends_on"] == [1, 2, 3, 5, 7]


def test_link_and_duplicate_validation(resources):
    analyzer = PatentNoveltyAnalyzer(*resources, links={TARGET: [A]})
    claim = analyzer.prepare_claim(TARGET, 1)
    with pytest.raises(ValueError, match="candidate set"):
        analyzer.retrieve_reference(claim, B)
    with pytest.raises(ValueError, match="Repeated"):
        validate_response('{"elements": {}, "elements": {}}', {})


def test_truncated_attempt_is_unassessed(resources):
    client = Mock(attempts=[{"finish_reason": "length"}])
    client.generate_response.side_effect = ValueError("no response")
    analyzer = PatentNoveltyAnalyzer(*resources, client=client)
    claim = analyzer.prepare_claim(TARGET, 1)
    result = analyzer.analyze_reference(claim, analyzer.retrieve_reference(claim, A))
    assert result["finding"] == "Not assessed" and "explicit" not in result
    assert result["calls"][0]["attempts"] == client.attempts
    assert client.generate_response.call_count == 1


def test_expanded(tmp_path):
    import shutil
    shutil.copytree(ROOT / "data", tmp_path / "data")
    path = build_expanded(tmp_path)
    assert build_expanded(tmp_path) == path
    db = PatentDatabase(path)
    links, _, expected = dataset_plan(tmp_path)
    assert db.get_statistics() == expected
    assert len(links) == 4 and len(db.get_prior_art()) == 19
    with db.connect() as conn:
        assert not conn.execute("pragma foreign_key_check").fetchall()


def test_streamlit_preview(monkeypatch):
    monkeypatch.setattr("requests.sessions.Session.request", lambda *a, **k: pytest.fail("network"))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.toggle(key="expanded_rf").set_value(True).run()
    assert not app.exception and not app.error
    app.selectbox(key="review_102_target").select("US10979154B1").run()
    app.button(key="review_102_preview").click().run()
    app.button(key="review_103_preview").click().run()
    assert not app.exception and not app.error
    assert len(app.session_state["validity_history"]) == 2
