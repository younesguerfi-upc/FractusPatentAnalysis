

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.mpep_retriever import tokenize


TARGET_PATENT = "US9692528"

PRIOR_ART_PATENTS = (
    "US20090232251A1",
    "US20100158088A1",
    "US20100248641A1",
)


@dataclass(frozen=True)
class PatentPassage:
    patent_id: str
    section: str
    text: str
    source_file: str
    status: str
    claim_number: int | None = None
    page: int | None = None


def chunk_text(
    text: str,
    chunk_size: int = 160,
    overlap: int = 30,
) -> list[str]:
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    words = text.split()

    if not words:
        return []

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk = words[start:start + chunk_size]

        if not chunk:
            break

        chunks.append(" ".join(chunk))

        if start + chunk_size >= len(words):
            break

    return chunks


def get_field_text(field: dict | str) -> str:
    """Read text from both patent JSON formats."""

    if isinstance(field, str):
        return field

    if not isinstance(field, dict):
        return ""

    if field.get("status") == "verified":
        verified = field.get("verified_text")

        if verified:
            return verified

    return (
        field.get("value")
        or field.get("claim_text")
        or field.get("raw_claim_text")
        or field.get("raw_text")
        or ""
    )


def get_field_status(field) -> str:
    if isinstance(field, dict):
        return field.get("status") or "unverified"

    return "unverified"


def load_prior_art(
    directory: Path,
    patent_ids: tuple[str, ...] = PRIOR_ART_PATENTS,
) -> list[PatentPassage]:
    """Load prior-art passages from JSON documents."""

    passages = []

    for patent_id in patent_ids:
        normalized_id = patent_id.upper().replace("-", "")

        if normalized_id in (TARGET_PATENT, TARGET_PATENT + "B2"):
            raise ValueError("Target patent cannot be prior art")

        path = directory / f"{patent_id}.json"

        if not path.is_file():
            raise FileNotFoundError(path)

        data = json.loads(path.read_text(encoding="utf-8"))

        actual_id = data.get(
            "patent_id",
            data.get("patent_number", data.get("doc_id"))
        )

        if isinstance(actual_id, dict):
            actual_id = actual_id.get("value")

        if actual_id:
            actual_id = str(actual_id).replace("-", "").upper()

            if actual_id != normalized_id:
                print(
                    f"Warning: {path.name} reports "
                    f"identifier {actual_id}"
                )

        # Index abstract and description.
        for section in ("abstract", "description"):
            field = data.get(section)

            if not field:
                continue

            text = get_field_text(field)

            if not isinstance(text, str) or not text.strip():
                continue

            status = get_field_status(field)

            page = None
            if isinstance(field, dict) and section == "abstract":
                page = field.get("page")

            for chunk in chunk_text(text):
                passages.append(
                    PatentPassage(
                        patent_id=patent_id,
                        section=section,
                        text=chunk,
                        source_file=str(path),
                        status=status,
                        page=page,
                    )
                )

        # Index claims.
        for claim in data.get("claims", []):
            if not isinstance(claim, dict):
                continue

            text = get_field_text(claim)

            if not isinstance(text, str) or not text.strip():
                continue

            claim_number = claim.get(
                "claim_number",
                claim.get("number"),
            )

            status = get_field_status(claim)
            page = claim.get("page")

            for chunk in chunk_text(text):
                passages.append(
                    PatentPassage(
                        patent_id=patent_id,
                        section="claim",
                        text=chunk,
                        source_file=str(path),
                        status=status,
                        claim_number=claim_number,
                        page=page,
                    )
                )

    return passages


class PriorArtRetriever:
    def __init__(
        self,
        directory: Path,
        patent_ids: tuple[str, ...] = PRIOR_ART_PATENTS,
    ):
        self.passages = load_prior_art(directory, patent_ids)

        if not self.passages:
            raise ValueError("No prior-art passages found")

        # Convert passages to term frequencies.
        self.documents = [
            Counter(tokenize(p.text))
            for p in self.passages
        ]

        frequency = Counter()

        for document in self.documents:
            frequency.update(document.keys())

        total = len(self.documents)

        # Calculate inverse document frequency.
        self.idf = {
            term: math.log((total + 1) / (count + 1)) + 1
            for term, count in frequency.items()
        }

        # Calculate document vector norms.
        self.norms = [
            math.sqrt(
                sum(
                    (count * self.idf[term]) ** 2
                    for term, count in document.items()
                )
            )
            for document in self.documents
        ]

    def search(self, query: str, top_k: int = 5):
        """Return passages ranked by TF-IDF cosine similarity."""

        if top_k <= 0:
            return []

        query_terms = Counter(tokenize(query))

        query_vector = {
            term: count * self.idf[term]
            for term, count in query_terms.items()
            if term in self.idf
        }

        query_norm = math.sqrt(
            sum(weight ** 2 for weight in query_vector.values())
        )

        if query_norm == 0:
            return []

        results = []

        for passage, document, norm in zip(
            self.passages,
            self.documents,
            self.norms,
        ):
            if norm == 0:
                continue

            dot = sum(
                query_weight
                * document.get(term, 0)
                * self.idf[term]
                for term, query_weight in query_vector.items()
            )

            score = dot / (query_norm * norm)

            if score > 0:
                results.append((passage, score))

        results.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        return results[:top_k]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    directory = root / "data/prior_art"

    retriever = PriorArtRetriever(directory)

    print(f"Indexed passages: {len(retriever.passages)}")

    queries = [
        "radio frequency transmitting and receiving link",
        "power amplifier antenna contact spring",
        "radio frequency switch connected to ground resistor",
    ]

    for query in queries:
        print(f"\nQUERY: {query}")

        for passage, score in retriever.search(query, top_k=3):
            print(f"Patent: {passage.patent_id}")
            print(f"Section: {passage.section}")
            print(f"Claim: {passage.claim_number}")
            print(f"Page: {passage.page}")
            print(f"Status: {passage.status}")
            print(f"Score: {score:.4f}")
            print(f"Text: {passage.text[:350]}\n")
