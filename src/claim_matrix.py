
import re
from dataclasses import dataclass

from src.mpep_retriever import tokenize
from src.prior_art_retriever import PriorArtRetriever

EVIDENCE_STATUSES = (
    "Candidate - not reviewed",
    "Relevant",
    "Uncertain",
    "Unsupported",
)

PROVISIONAL_ELEMENT_NOTE = (
    "Provisional: automatically split from the original claim "
    "text. Not a legally verified claim construction."
)


@dataclass(frozen=True)
class ClaimElement:
    element_id: str
    description: str
    query: str
    # "manual" = hand-written element, "auto_split" = produced by
    # split_claim_elements(). Neither is a legal claim construction.
    origin: str = "manual"


# Split points: after "comprising"/"comprising:" (first occurrence
# only), after every ";", and before every "wherein".
_COMPRISING = re.compile(r"\bcompris(?:ing|es)\b\s*:?", re.IGNORECASE)
_SEMICOLON = re.compile(r";")
_WHEREIN = re.compile(r"(?<=,)\s*(?=\bwherein\b)", re.IGNORECASE)


def split_claim_elements(
    claim_text: str,
    id_prefix: str = "E",
) -> list[ClaimElement]:
    """Split a claim into provisional elements at simple punctuation
    boundaries.

    The split is lossless: every character of the original claim text
    (except whitespace at the split points) belongs to exactly one
    element, so no limitation is removed or rewritten. Joining the
    element descriptions with single spaces gives back the
    whitespace-normalised original text.
    """

    if not isinstance(claim_text, str) or not claim_text.strip():
        raise ValueError("Claim text cannot be empty.")

    cuts = set()

    first_comprising = _COMPRISING.search(claim_text)
    if first_comprising:
        cuts.add(first_comprising.end())

    for match in _SEMICOLON.finditer(claim_text):
        cuts.add(match.end())

    for match in _WHEREIN.finditer(claim_text):
        cuts.add(match.end())

    boundaries = [0] + sorted(cuts) + [len(claim_text)]

    segments = []
    for start, end in zip(boundaries, boundaries[1:]):
        segment = " ".join(claim_text[start:end].split())
        if segment:
            segments.append(segment)

    return [
        ClaimElement(
            element_id=f"{id_prefix}{index}",
            description=segment,
            query=" ".join(tokenize(segment)),
            origin="auto_split",
        )
        for index, segment in enumerate(segments, 1)
    ]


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
    elements: list[ClaimElement] | None = None,
) -> list[dict]:
    """Build candidate evidence matches for claim elements.

    Defaults to the manually defined Claim 1 elements, so existing
    callers behave exactly as before.
    """

    if elements is None:
        elements = CLAIM_1_ELEMENTS

    rows = []

    for element in elements:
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
                # Additive provenance column (older fakes may lack it).
                "Source File": getattr(passage, "source_file", None),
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
                "Source File": None,
            })

    return rows
