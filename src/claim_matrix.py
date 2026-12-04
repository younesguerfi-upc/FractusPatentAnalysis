
from dataclasses import dataclass

from src.prior_art_retriever import PriorArtRetriever

EVIDENCE_STATUSES = (
    "Candidate - not reviewed",
    "Relevant",
    "Uncertain",
    "Unsupported",
)
@dataclass(frozen=True)
class ClaimElement:
    element_id: str
    description: str
    query: str


# Initial manually defined elements of Claim 1.
# These are not legally verified claim constructions.
CLAIM_1_ELEMENTS = [
    ClaimElement(
        "E1",
        "RF transmitting and receiving links",
        "radio frequency transmitting receiving link",
    ),
    ClaimElement(
        "E2",
        "Test link for the RF communication system",
        "test link radio frequency transmitting receiving",
    ),
    ClaimElement(
        "E3",
        "First node between power amplifier and antenna",
        "first node power amplifier antenna contact spring switch",
    ),
    ClaimElement(
        "E4",
        "Second node between receiving filter and antenna",
        "second node receiving filter antenna contact spring",
    ),
    ClaimElement(
        "E5",
        "Second switch port connected to ground via resistor",
        "radio frequency switch port ground resistor",
    ),
]


def build_claim_matrix(
    retriever: PriorArtRetriever,
    top_k: int = 3,
) -> list[dict]:
    """Build candidate evidence matches for Claim 1."""

    rows = []

    for element in CLAIM_1_ELEMENTS:
        results = retriever.search(
            element.query,
            top_k=top_k,
        )

        for rank, (passage, score) in enumerate(results, 1):
            rows.append({
                "Element": element.element_id,
                "Claim Limitation": element.description,
                "Rank": rank,
                "Patent": passage.patent_id,
                "Section": passage.section,
                "Claim Number": passage.claim_number,
                "Page": passage.page,
                "Similarity": round(score, 4),
                "Extraction Status": passage.status,
                "Evidence Status": "Candidate - not reviewed",
                "Evidence Text": passage.text,
            })

        if not results:
            rows.append({
                "Element": element.element_id,
                "Claim Limitation": element.description,
                "Rank": None,
                "Patent": None,
                "Section": None,
                "Claim Number": None,
                "Page": None,
                "Similarity": None,
                "Extraction Status": "unknown",
                "Evidence Status": "No evidence retrieved",
                "Evidence Text": "",
            })

    return rows
