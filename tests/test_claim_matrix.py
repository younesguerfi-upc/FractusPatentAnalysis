
from types import SimpleNamespace

from src.claim_matrix import (
    CLAIM_1_ELEMENTS,
    build_claim_matrix,
)


class FakeRetriever:
    def search(self, query, top_k=3):
        passage = SimpleNamespace(
            patent_id="US20100158088A1",
            section="description",
            claim_number=None,
            page=None,
            status="auto_extracted",
            text="A radio frequency switching apparatus.",
        )
        return [(passage, 0.75)][:top_k]


def test_claim_matrix():
    matrix = build_claim_matrix(
        FakeRetriever(),
        top_k=3,
    )

    assert len(matrix) == len(CLAIM_1_ELEMENTS)

    assert matrix[0]["Element"] == "E1"
    assert matrix[0]["Patent"] == "US20100158088A1"
    assert matrix[0]["Evidence Status"] == (
        "Candidate - not reviewed"
    )
    assert matrix[0]["Similarity"] == 0.75


def test_no_evidence_is_not_a_negative_finding():
    class EmptyRetriever:
        def search(self, query, top_k=3):
            return []

    matrix = build_claim_matrix(EmptyRetriever())

    assert len(matrix) == len(CLAIM_1_ELEMENTS)
    assert all(
        row["Evidence Status"] == "No evidence retrieved"
        for row in matrix
    )
def test_multiple_evidence_results():
    class MultiRetriever:
        def search(self, query, top_k=3):
            results = [
                (
                    SimpleNamespace(
                        patent_id=f"PATENT{i}",
                        section="claims",
                        claim_number=i,
                        page=i + 1,
                        status="auto_extracted",
                        text=f"Evidence passage {i}",
                    ),
                    0.9 - i * 0.1,
                )
                for i in range(1, 4)
            ]
            return results[:top_k]

    matrix = build_claim_matrix(MultiRetriever(), top_k=3)

    assert len(matrix) == len(CLAIM_1_ELEMENTS) * 3

    first_element = [
        row for row in matrix if row["Element"] == "E1"
    ]

    assert [row["Rank"] for row in first_element] == [1, 2, 3]
    assert first_element[0]["Claim Number"] == 1
    assert first_element[0]["Page"] == 2
    assert first_element[0]["Evidence Status"] == "Candidate - not reviewed"


# ==================================================
# Task 1 (RAG) additions
# ==================================================

import json
from pathlib import Path

import pytest

from src.claim_matrix import ClaimElement, split_claim_elements


TARGET_JSON = (
    Path(__file__).resolve().parents[1]
    / "data/patents/US9692528B2.json"
)


def test_split_is_lossless_for_every_target_claim():
    claims = json.loads(TARGET_JSON.read_text(encoding="utf-8"))["claims"]

    for claim in claims:
        elements = split_claim_elements(claim["claim_text"])
        rebuilt = " ".join(element.description for element in elements)

        # No limitation removed, reordered or rewritten.
        assert rebuilt == " ".join(claim["claim_text"].split())


def test_split_real_claim_1():
    claims = json.loads(TARGET_JSON.read_text(encoding="utf-8"))["claims"]
    elements = split_claim_elements(claims[0]["claim_text"])

    assert len(elements) >= 4
    assert [e.element_id for e in elements][:2] == ["E1", "E2"]
    assert all(e.origin == "auto_split" for e in elements)
    assert all(e.query for e in elements)
    assert "ground via a resistor" in elements[-1].description


def test_split_prefix_and_dependent_claim():
    elements = split_claim_elements(
        "The device according to claim 1, wherein the switch "
        "is grounded; and the filter is tunable.",
        id_prefix="C2.E",
    )

    assert [e.element_id for e in elements] == ["C2.E1", "C2.E2", "C2.E3"]
    assert elements[0].description == "The device according to claim 1,"
    assert elements[1].description.startswith("wherein")


def test_split_rejects_empty_text():
    with pytest.raises(ValueError):
        split_claim_elements("   ")


def test_manual_elements_keep_default_origin():
    assert all(e.origin == "manual" for e in CLAIM_1_ELEMENTS)


def test_custom_elements_and_source_file_column():
    elements = [ClaimElement("X1", "custom element", "custom query")]

    matrix = build_claim_matrix(FakeRetriever(), elements=elements)

    assert len(matrix) == 1
    assert matrix[0]["Element"] == "X1"
    assert matrix[0]["Claim Limitation"] == "custom element"
    # FakeRetriever passages have no source_file attribute.
    assert matrix[0]["Source File"] is None
