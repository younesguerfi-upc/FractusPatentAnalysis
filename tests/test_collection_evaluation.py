"""Offline evaluation invariants and failure cases."""
from copy import deepcopy
from unittest.mock import Mock

import pytest

from src.collection_evaluation import diagnostics, verify_snapshot
from src.mpep_retriever import MPEPRetriever
from src.patent_database import PatentDatabase
from src.patent_novelty import ROOT, PatentNoveltyAnalyzer, digest


@pytest.fixture(scope="module")
def analyzer():
    return PatentNoveltyAnalyzer(PatentDatabase(ROOT / "database/fractus.db"),
                                 MPEPRetriever(ROOT / "data/mpep"), client=Mock())


def test_empty_rows_and_alternatives(analyzer):
    claim = analyzer.prepare_claim("US9692528B2", 10)
    packet = analyzer.retrieve_reference(claim, "US20090232251A1", top_k=2)
    counts = diagnostics(packet)
    assert counts["empty_rows"] == 1 and counts["ambiguous"] == 1
    assert counts["passages"] > 0
    assert analyzer.analyze_reference(claim, packet)["finding"] == "Not assessed"
    analyzer.client.generate_response.assert_not_called()


def test_index_reuse_and_reference_change(analyzer):
    claim = analyzer.prepare_claim("US9692528B2", 1)
    first = analyzer.retrieve_reference(claim, "US20090232251A1")
    index = analyzer._index
    assert analyzer.retrieve_reference(claim, "US20090232251A1") == first
    assert analyzer._index is index
    second = analyzer.retrieve_reference(claim, "US20100158088A1")
    assert analyzer._index is not index
    assert {s["patent_id"] for s in second["sources"]} == {"US20100158088A1"}


def test_inconsistent_matrix(analyzer):
    claim = analyzer.prepare_claim("US9692528B2", 1)
    packet = analyzer.retrieve_reference(claim, "US20090232251A1")
    packet["missing_hits"].append(["US20090232251A1", "C1.E1"])
    with pytest.raises(ValueError, match="matrix"):
        diagnostics(packet)


@pytest.mark.parametrize("part", ["sources", "guidance", "references"])
def test_foreign_packet_rejected_before_model(analyzer, part):
    claim = analyzer.prepare_claim("US9692528B2", 1)
    packet = deepcopy(analyzer.retrieve_reference(claim, "US20090232251A1"))
    if part == "guidance":
        packet[part][0]["section"] = "2141"
    else:
        packet[part][0]["patent_id"] = "../invalid"
    del packet["packet_id"]
    packet["packet_id"] = digest(packet)
    with pytest.raises(ValueError, match="Invalid publication"):
        analyzer.analyze_reference(claim, packet)
    analyzer.client.generate_response.assert_not_called()


def test_wrong_snapshot_rejected(analyzer):
    with pytest.raises(ValueError, match="publication set"):
        verify_snapshot(ROOT, analyzer.db, {"US9692528B2": []})
