"""Retrieval-Augmented Generation (RAG) over patent documents.

Pipeline (claim mode):
    SQLite claim context  ->  provisional claim elements
    ->  PriorArtRetriever (via build_claim_matrix, one query per element)
    ->  numbered, provenance-preserving sources S1..Sn
    ->  PromptBuilder.build_rag_claim_prompt  ->  LLMClient
    ->  ResponseValidator (structure + citation ids)

Pipeline (question mode):
    question  ->  PriorArtRetriever.search  ->  sources
    ->  PromptBuilder.build_rag_question_prompt  ->  LLMClient
    ->  ResponseValidator

Important distinctions kept explicit in every result:
- Claim elements are provisional, automatic splits of the original
  text, not legal claim constructions.
- Citation validation (cited ids exist in the retrieved set) is not
  groundedness (the cited passage really supports the statement).
  Groundedness is always reported as not verified.
- Absence of retrieved evidence is never a finding of novelty,
  validity or nonobviousness.
"""

import re
from pathlib import Path

from src.claim_matrix import (
    PROVISIONAL_ELEMENT_NOTE,
    build_claim_matrix,
    split_claim_elements,
)
from src.mpep_retriever import tokenize
from src.prompt_builder import PromptBuilder
from src.response_validator import ResponseValidator


PROJECT_ROOT = Path(__file__).resolve().parent.parent

GROUNDEDNESS_NOT_VERIFIED = (
    "NOT VERIFIED - citation ids were checked, but whether each "
    "cited passage supports the statement requires manual review."
)

NOT_A_FINDING = (
    "This is a limitation of the retrieved set, not a finding that "
    "the patent is novel, valid or nonobvious."
)

# Case 1: retrieval returned nothing, so the LLM was not called.
NO_PASSAGES_NOTICE = (
    "No prior-art evidence was retrieved from the local corpus. "
    + NOT_A_FINDING
)

# Backwards-compatible name for the "nothing retrieved" notice.
NO_EVIDENCE_NOTICE = NO_PASSAGES_NOTICE

LEGAL_NOTICE = (
    "Research aid only. This output does not determine novelty, "
    "validity, obviousness or patentability."
)

# Evidence status of a result. These three cases must never be merged:
# "nothing retrieved" is a retrieval fact, while "no support" and
# "support found" are unreviewed LLM judgements about retrieved text.
EVIDENCE_NO_PASSAGES = "no_passages_retrieved"
EVIDENCE_NO_SUPPORT = "retrieved_no_support"
EVIDENCE_SUPPORT_FOUND = "support_found"


def no_support_notice(source_count: int, mode: str = "claim") -> str:
    """Notice for case 2: passages were retrieved, LLM found no support."""

    if mode == "claim":
        finding = (
            "the LLM found no sufficient support for any claim element "
            "in them (all elements: not_found; unreviewed model judgement)."
        )
    else:
        finding = (
            "the LLM found no sufficient support for an answer in them "
            "(unreviewed model judgement)."
        )

    return (
        f"{source_count} prior-art passage(s) were retrieved from the "
        f"local corpus, but {finding} " + NOT_A_FINDING
    )


def count_support(element_mapping) -> dict:
    counts = {"explicit": 0, "partial": 0, "not_found": 0}
    for item in element_mapping:
        counts[item["support"]] = counts.get(item["support"], 0) + 1
    return counts


def describe_evidence_status(result) -> str:
    """One human-readable line describing the result's evidence status."""

    status = result.get("evidence_status")
    count = result.get("retrieved_source_count", len(result.get("sources", [])))
    counts = result.get("support_counts")
    detail = (
        f" ({counts['explicit']} explicit, {counts['partial']} partial, "
        f"{counts['not_found']} not_found)"
        if counts else ""
    )

    if status == EVIDENCE_NO_PASSAGES:
        return "No passages were retrieved (LLM not called)."
    if status == EVIDENCE_NO_SUPPORT:
        return (
            f"Passages retrieved ({count}), but the LLM found no "
            f"sufficient support{detail}."
        )
    if status == EVIDENCE_SUPPORT_FOUND:
        return (
            f"Passages retrieved ({count}); the LLM found partial or "
            f"explicit support{detail}. Unreviewed."
        )
    return f"Not assessed (passages retrieved: {count})."

# Words that suggest the LLM drew a legal conclusion. Matches are
# reported as warnings for human review, not treated as failures,
# because a sentence may legitimately say "this does not establish
# novelty".
LEGAL_CONCLUSION_PATTERN = re.compile(
    r"\b(novel(?:ty)?|non-?obvious(?:ness)?|obvious(?:ness)?|"
    r"anticipat\w*|patentab\w*|invalid\w*|validity)\b",
    re.IGNORECASE,
)


class RAGValidationError(ValueError):
    """The LLM answered, but its answer failed validation.

    The raw response and the retrieval result are attached so the
    failure can be reported and inspected instead of being hidden.
    """

    def __init__(self, message, raw_response=None, result=None):
        super().__init__(message)
        self.raw_response = raw_response
        self.result = result


def normalize_patent_id(patent_id) -> str:
    """US9692528B2, us-9692528 and US9692528 all become US9692528."""

    value = re.sub(r"[^A-Z0-9]", "", str(patent_id or "").upper())
    return re.sub(r"[A-Z]\d?$", "", value) if len(value) > 4 else value


def lexical_overlap(text: str, passages: list[str]) -> float | None:
    """Share of the element's terms that appear in the cited passages.

    A screening heuristic for reviewers only. High overlap does NOT
    prove support, and low overlap does not prove its absence.
    """

    terms = set(tokenize(text))

    if not terms or not passages:
        return None

    passage_terms = set()
    for passage in passages:
        passage_terms.update(tokenize(passage))

    return round(len(terms & passage_terms) / len(terms), 3)


def find_legal_conclusion_terms(texts) -> list[str]:
    found = set()
    for text in texts:
        if isinstance(text, str):
            found.update(
                match.lower()
                for match in LEGAL_CONCLUSION_PATTERN.findall(text)
            )
    return sorted(found)


class PatentRAG:

    def __init__(
        self,
        retriever=None,
        database=None,
        llm_client=None,
        top_k: int = 3,
    ):
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Defaults are created lazily so that tests can inject fakes
        # and retrieval-only use does not need an API key.
        if retriever is None:
            from src.prior_art_retriever import PriorArtRetriever
            retriever = PriorArtRetriever(PROJECT_ROOT / "data/prior_art")

        if database is None:
            from src.patent_database import PatentDatabase
            database = PatentDatabase()

        self.retriever = retriever
        self.database = database
        self._llm_client = llm_client
        self.top_k = top_k

    @property
    def llm_client(self):
        if self._llm_client is None:
            from src.llm_client import LLMClient
            self._llm_client = LLMClient()
        return self._llm_client

    # ----------------------------------------------
    # Retrieval
    # ----------------------------------------------

    def _load_claim(self, patent_id, claim_number):

        if not isinstance(patent_id, str) or not patent_id.strip():
            raise ValueError("Patent ID cannot be empty.")

        if type(claim_number) is not int or claim_number <= 0:
            raise ValueError("Invalid claim number.")

        patent_id = patent_id.strip().upper()

        patent = self.database.get_patent(patent_id)

        if patent is None:
            raise ValueError(f"Patent {patent_id} not found.")

        context = self.database.get_claim_context(patent_id, claim_number)

        if context is None:
            raise ValueError(f"Claim {claim_number} not found.")

        return patent_id, patent, context

    @staticmethod
    def _collect_sources(hits, excluded_patent_id=None):
        """Deduplicate retrieved passages into numbered sources.

        hits: iterable of (query_label, passage_dict, score).
        Passages from excluded_patent_id are dropped and counted.
        """

        excluded_key = (
            normalize_patent_id(excluded_patent_id)
            if excluded_patent_id else None
        )

        sources = []
        by_key = {}
        excluded = 0

        for label, passage, score in hits:

            if (
                excluded_key
                and normalize_patent_id(passage["patent_id"]) == excluded_key
            ):
                excluded += 1
                continue

            key = (
                passage["patent_id"],
                passage["section"],
                passage["claim_number"],
                passage["text"],
            )

            source = by_key.get(key)

            if source is None:
                source = {
                    "source_id": f"S{len(sources) + 1}",
                    "patent_id": passage["patent_id"],
                    "section": passage["section"],
                    "claim_number": passage["claim_number"],
                    "page": passage["page"],
                    "extraction_status": passage["status"],
                    "source_file": passage["source_file"],
                    "best_score": score,
                    "retrieved_for": [],
                    "text": passage["text"],
                }
                by_key[key] = source
                sources.append(source)

            source["best_score"] = max(source["best_score"], score)

            if label is not None and label not in source["retrieved_for"]:
                source["retrieved_for"].append(label)

        return sources, excluded

    def retrieve_for_claim(self, patent_id, claim_number):
        """Retrieve prior-art evidence for every element of a claim.

        Dependent claims include their inherited claim text: each claim
        in the dependency context is split, with ids like C1.E2.
        """

        patent_id, patent, context = self._load_claim(
            patent_id, claim_number
        )

        elements = []

        for claim in context["complete_context"]:
            for element in split_claim_elements(
                claim["claim_text"],
                id_prefix=f"C{claim['claim_number']}.E",
            ):
                elements.append((claim["claim_number"], element))

        matrix = build_claim_matrix(
            self.retriever,
            top_k=self.top_k,
            elements=[element for _, element in elements],
        )

        hits = [
            (
                row["Element"],
                {
                    "patent_id": row["Patent"],
                    "section": row["Section"],
                    "claim_number": row["Claim Number"],
                    "page": row["Page"],
                    "status": row["Extraction Status"],
                    "source_file": row.get("Source File"),
                    "text": row["Evidence Text"],
                },
                row["Similarity"],
            )
            for row in matrix
            if row["Patent"] is not None
        ]

        sources, excluded = self._collect_sources(hits, patent_id)

        element_dicts = [
            {
                "element_id": element.element_id,
                "claim_number": claim_no,
                "text": element.description,
                "query": element.query,
                "status": PROVISIONAL_ELEMENT_NOTE,
                "retrieved_source_ids": [
                    source["source_id"]
                    for source in sources
                    if element.element_id in source["retrieved_for"]
                ],
            }
            for claim_no, element in elements
        ]

        return {
            "patent_id": patent_id,
            "patent": patent,
            "context": context,
            "elements": element_dicts,
            "sources": sources,
            "excluded_target_passages": excluded,
            "matrix": matrix,
        }

    # ----------------------------------------------
    # Generation
    # ----------------------------------------------

    def analyze_claim(self, patent_id, claim_number):
        """Retrieve evidence for a claim and ask the LLM to map it.

        LLM/network errors are raised unchanged. Invalid LLM answers
        raise RAGValidationError with the raw response attached.
        """

        retrieval = self.retrieve_for_claim(patent_id, claim_number)

        context = retrieval["context"]
        selected = context["selected_claim"]
        elements = retrieval["elements"]
        sources = retrieval["sources"]

        result = {
            "mode": "claim",
            "patent_id": retrieval["patent_id"],
            "patent_title": retrieval["patent"]["title"],
            "claim_number": claim_number,
            "claim_type": selected["claim_type"],
            "original_claim_text": selected["claim_text"],
            "context_claims": [
                {
                    "claim_number": claim["claim_number"],
                    "claim_text": claim["claim_text"],
                }
                for claim in context["complete_context"]
            ],
            "elements": elements,
            "sources": sources,
            "excluded_target_passages":
                retrieval["excluded_target_passages"],
            "matrix": retrieval["matrix"],
            "insufficient_evidence": not sources,
            "retrieved_source_count": len(sources),
            # None = not assessed yet (set once the LLM answer validates).
            "evidence_status": None if sources else EVIDENCE_NO_PASSAGES,
            "support_counts": None,
            "analysis": None,
            "element_mapping": [],
            "citation_validation": "NOT RUN",
            "groundedness": GROUNDEDNESS_NOT_VERIFIED,
            "warnings": [],
            "notice": LEGAL_NOTICE,
            "model": None,
            "usage": None,
        }

        if not sources:
            # Nothing to ground an answer on: do not call the LLM.
            result["notice"] = NO_PASSAGES_NOTICE + " " + LEGAL_NOTICE
            return result

        prompt = PromptBuilder.build_rag_claim_prompt(
            retrieval["patent"], context, elements, sources
        )

        llm_result = self.llm_client.generate_response(prompt)

        result["model"] = llm_result["model"]
        result["usage"] = llm_result["usage"]

        raw = llm_result["response"]

        try:
            analysis = ResponseValidator.parse_json(raw)
            ResponseValidator.validate_rag_claim_response(
                analysis,
                [source["source_id"] for source in sources],
                [element["element_id"] for element in elements],
            )
        except ValueError as error:
            result["citation_validation"] = "FAILED"
            raise RAGValidationError(
                f"LLM response failed validation: {error}",
                raw_response=raw,
                result=result,
            ) from error

        result["analysis"] = analysis
        result["citation_validation"] = "PASSED"

        texts_by_id = {source["source_id"]: source["text"] for source in sources}
        mapping_by_id = {
            item["element_id"]: item
            for item in analysis["element_mapping"]
        }

        # Merge the LLM decision with the ORIGINAL element text, so the
        # LLM can never rewrite a limitation in the reported result.
        for element in elements:
            item = mapping_by_id[element["element_id"]]
            result["element_mapping"].append({
                "element_id": element["element_id"],
                "claim_number": element["claim_number"],
                "element_text": element["text"],
                "support": item["support"],
                "source_ids": item["source_ids"],
                "explanation": item["explanation"],
                "lexical_overlap": lexical_overlap(
                    element["text"],
                    [texts_by_id[sid] for sid in item["source_ids"]],
                ),
                "review_status": "unreviewed",
            })

        result["insufficient_evidence"] = all(
            item["support"] == "not_found"
            for item in result["element_mapping"]
        )

        result["support_counts"] = count_support(result["element_mapping"])

        # Sources WERE retrieved here, so never use the "nothing
        # retrieved" notice: distinguish "no support" from "support".
        if result["insufficient_evidence"]:
            result["evidence_status"] = EVIDENCE_NO_SUPPORT
            result["notice"] = (
                no_support_notice(len(sources), "claim") + " " + LEGAL_NOTICE
            )
        else:
            result["evidence_status"] = EVIDENCE_SUPPORT_FOUND

        legal_terms = find_legal_conclusion_terms(
            [analysis["claim_summary"]]
            + [item["explanation"] for item in analysis["element_mapping"]]
            + analysis["missing_information"]
        )

        if legal_terms:
            result["warnings"].append(
                "Possible legal-conclusion wording for human review: "
                + ", ".join(legal_terms)
            )

        return result

    def retrieve_for_question(self, question, exclude_patent_id=None):
        """Retrieve numbered sources for a free-form question."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        hits = [
            (
                None,
                {
                    "patent_id": passage.patent_id,
                    "section": passage.section,
                    "claim_number": passage.claim_number,
                    "page": passage.page,
                    "status": passage.status,
                    "source_file": getattr(passage, "source_file", None),
                    "text": passage.text,
                },
                round(score, 4),
            )
            for passage, score in self.retriever.search(
                question, top_k=self.top_k
            )
        ]

        return self._collect_sources(hits, exclude_patent_id)

    def ask(self, question, exclude_patent_id=None):
        """Answer a free-form question from retrieved prior-art passages."""

        sources, excluded = self.retrieve_for_question(
            question, exclude_patent_id
        )

        result = {
            "mode": "question",
            "question": question.strip(),
            "sources": sources,
            "excluded_target_passages": excluded,
            "insufficient_evidence": not sources,
            "retrieved_source_count": len(sources),
            "evidence_status": None if sources else EVIDENCE_NO_PASSAGES,
            "answer": None,
            "source_ids": [],
            "citation_validation": "NOT RUN",
            "groundedness": GROUNDEDNESS_NOT_VERIFIED,
            "warnings": [],
            "notice": LEGAL_NOTICE,
            "model": None,
            "usage": None,
        }

        if not sources:
            result["answer"] = (
                "Insufficient evidence: no passage in the local "
                "corpus matched the question."
            )
            result["notice"] = NO_PASSAGES_NOTICE + " " + LEGAL_NOTICE
            return result

        prompt = PromptBuilder.build_rag_question_prompt(question, sources)

        llm_result = self.llm_client.generate_response(prompt)

        result["model"] = llm_result["model"]
        result["usage"] = llm_result["usage"]

        raw = llm_result["response"]

        try:
            answer = ResponseValidator.parse_json(raw)
            ResponseValidator.validate_rag_question_response(
                answer, [source["source_id"] for source in sources]
            )
        except ValueError as error:
            result["citation_validation"] = "FAILED"
            raise RAGValidationError(
                f"LLM response failed validation: {error}",
                raw_response=raw,
                result=result,
            ) from error

        result["citation_validation"] = "PASSED"
        result["answer"] = answer["answer"]
        result["source_ids"] = answer["source_ids"]
        result["insufficient_evidence"] = answer["insufficient_evidence"]

        if result["insufficient_evidence"]:
            result["evidence_status"] = EVIDENCE_NO_SUPPORT
            result["notice"] = (
                no_support_notice(len(sources), "question")
                + " " + LEGAL_NOTICE
            )
        else:
            result["evidence_status"] = EVIDENCE_SUPPORT_FOUND

        legal_terms = find_legal_conclusion_terms([answer["answer"]])

        if legal_terms:
            result["warnings"].append(
                "Possible legal-conclusion wording for human review: "
                + ", ".join(legal_terms)
            )

        return result
