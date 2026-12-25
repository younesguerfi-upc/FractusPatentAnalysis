
import math
import re
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path


MPEP_URL = "https://www.uspto.gov/web/offices/pac/mpep/s{}.html"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by",
    "for", "from", "in", "is", "it", "of", "on",
    "or", "that", "the", "to", "under", "was",
    "what", "when", "which", "with",
}

BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4"}

# An MPEP page-title heading starts with its section number, e.g.
# "2106.04(d)  Integration of a Judicial Exception ...".
SUBSECTION_PATTERN = re.compile(
    r"^(\d{4}(?:\.\d{2})?(?:\([a-z0-9]{1,3}\))*)\s"
)
SKIP_TAGS = {"script", "style", "nav", "footer", "header"}


@dataclass(frozen=True)
class Passage:
    section: str
    text: str
    source_url: str
    # Most recent numbered <h1> heading, e.g. "2106.04(d)". None when
    # no heading identifies the subsection reliably.
    subsection: str | None = None


def parse_subsection(heading: str, section: str) -> str | None:
    """Return "2106.04(d)" from a heading of section 2106, else None."""

    match = SUBSECTION_PATTERN.match(heading)

    if match is None:
        return None

    number = match.group(1)

    if number == section or number.startswith(section + "."):
        return number

    return None


class MPEPHTMLParser(HTMLParser):
    def __init__(self, section: str = ""):
        super().__init__()
        self.section = section
        self.subsection = None
        self.blocks = []
        # Parallel to blocks: the subsection each block belongs to.
        self.block_subsections = []
        self.current = []
        self.active_tag = None
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip_depth += 1
            return

        if self.skip_depth:
            return

        if tag in BLOCK_TAGS:
            if self.active_tag is None:
                self.active_tag = tag
                self.current = []

    def handle_data(self, data):
        if not self.skip_depth and self.active_tag:
            self.current.append(data)

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
            return

        if self.skip_depth:
            return

        if tag == self.active_tag:
            text = " ".join("".join(self.current).split())

            if tag == "h1":
                # Unnumbered headings (e.g. form paragraphs) reset the
                # subsection to None instead of guessing.
                self.subsection = parse_subsection(text, self.section)

            if len(text) >= 50:
                self.blocks.append(text)
                self.block_subsections.append(self.subsection)

            self.current = []
            self.active_tag = None


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [
        word for word in words
        if word not in STOPWORDS and len(word) > 1
    ]


def load_passages(
    directory: Path,
    chunk_size: int = 900,
) -> list[Passage]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    passages = []

    for path in sorted(directory.glob("*.html")):
        section = path.stem

        parser = MPEPHTMLParser(section)
        parser.feed(path.read_text(encoding="utf-8"))

        url = MPEP_URL.format(section)

        for block, subsection in zip(
            parser.blocks, parser.block_subsections
        ):
            words = block.split()

            # Split long paragraphs into smaller passages.
            current = []
            size = 0
            if re.match(
                r"^\d{4}(?:\.\d+)?\s*[-–]\s*",
                block,
            ):
                continue

            for word in words:
                if current and size + len(word) + 1 > chunk_size:
                    passages.append(
                        Passage(
                            section, " ".join(current), url, subsection
                        )
                    )
                    current = []
                    size = 0

                current.append(word)
                size += len(word) + 1

            if current:
                passages.append(
                    Passage(section, " ".join(current), url, subsection)
                )

    return passages


class MPEPRetriever:
    def __init__(self, directory: Path):
        self.passages = load_passages(directory)

        if not self.passages:
            raise ValueError("No MPEP passages found")

        self.documents = [
            Counter(tokenize(p.text))
            for p in self.passages
        ]

        document_frequency = Counter()

        for doc in self.documents:
            document_frequency.update(doc.keys())

        total = len(self.documents)

        self.idf = {
            word: math.log(
                (total + 1) / (freq + 1)
            ) + 1
            for word, freq in document_frequency.items()
        }

        self.norms = [
            math.sqrt(sum(
                (count * self.idf[word]) ** 2
                for word, count in doc.items()
            ))
            for doc in self.documents
        ]

    def search(self, query: str, top_k: int = 5, *, sections=None):
        if top_k <= 0:
            return []

        query_terms = Counter(tokenize(query))

        query_vector = {
            word: count * self.idf[word]
            for word, count in query_terms.items()
            if word in self.idf
        }

        query_norm = math.sqrt(sum(
            value ** 2 for value in query_vector.values()
        ))

        if query_norm == 0:
            return []

        results = []

        for passage, doc, norm in zip(
            self.passages, self.documents, self.norms
        ):
            if sections is not None and passage.section not in sections:
                continue
            if norm == 0:
                continue

            dot = sum(
                weight * doc.get(word, 0) * self.idf[word]
                for word, weight in query_vector.items()
            )

            score = dot / (query_norm * norm)

            if score > 0:
                results.append((passage, score))

        results.sort(key=lambda item: item[1], reverse=True)
        return results[:top_k]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    retriever = MPEPRetriever(root / "data/mpep")

    print(f"Indexed {len(retriever.passages)} passages")

    queries = [
        "patent subject matter eligibility abstract idea",
        "anticipation every element of a claim",
        "obviousness combining prior art references",
    ]

    for query in queries:
        print(f"\nQUERY: {query}")

        for passage, score in retriever.search(query, top_k=3):
            print(f"\nSection: {passage.section}")
            print(f"Score: {score:.4f}")
            print(f"Source: {passage.source_url}")
            print(f"Text: {passage.text[:350]}...")
