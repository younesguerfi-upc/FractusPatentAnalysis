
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
