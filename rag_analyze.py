"""Command-line entry point for the patent RAG pipeline (Task 1).

Examples:
    python rag_analyze.py --claim 1 --retrieval-only
    python rag_analyze.py --claim 16 --save results/rag_claim16.json
    python rag_analyze.py --question "How is a loop switch used in test mode?"
"""

import argparse
import json
import sys
from pathlib import Path

import requests

from src.patent_rag import (
    PatentRAG,
    RAGValidationError,
    describe_evidence_status,
)


TARGET_PATENT_ID = "US9692528B2"


def print_sources(sources):

    print("\nRETRIEVED SOURCES (untrusted prior-art text)")
    print("-" * 60)

    if not sources:
        print("None.")

    for source in sources:
        location = source["section"]
        if source["claim_number"] is not None:
            location += f" {source['claim_number']}"

        print(
            f"[{source['source_id']}] {source['patent_id']} | {location} "
            f"| score {source['best_score']} "
            f"| extraction: {source['extraction_status']}"
        )
        if source.get("retrieved_for"):
            print(f"     retrieved for: {', '.join(source['retrieved_for'])}")
        print(f"     {source['text'][:200]}...")


def print_claim_result(result):

    print("\nORIGINAL CLAIM TEXT")
    print("-" * 60)
    print(result["original_claim_text"])

    print("\nPROVISIONAL ELEMENTS (automatic split, not legal construction)")
    print("-" * 60)
    for element in result["elements"]:
        print(f"{element['element_id']}: {element['text']}")

    print_sources(result["sources"])

    if result["excluded_target_passages"]:
        print(
            f"\nExcluded {result['excluded_target_passages']} passage(s) "
            "from the target patent itself."
        )

    if result["element_mapping"]:
        print("\nELEMENT-TO-EVIDENCE MAPPING (LLM, unreviewed)")
        print("-" * 60)
        for item in result["element_mapping"]:
            print(
                f"{item['element_id']}: {item['support'].upper()} "
                f"{item['source_ids']} "
                f"(lexical overlap: {item['lexical_overlap']})"
            )
            print(f"     {item['explanation']}")

        print("\nClaim summary:", result["analysis"]["claim_summary"])

        if result["analysis"]["missing_information"]:
            print("Missing information:")
            for item in result["analysis"]["missing_information"]:
                print(f" - {item}")


def print_footer(result):

    print("\n" + "-" * 60)
    print("Retrieved sources:", result.get(
        "retrieved_source_count", len(result["sources"])
    ))
    print("Evidence status:", describe_evidence_status(result))
    print("Insufficient evidence:", result["insufficient_evidence"])
    print("Citation id validation:", result["citation_validation"])
    print("Groundedness:", result["groundedness"])
    for warning in result["warnings"]:
        print("WARNING:", warning)
    if result["model"]:
        print("Model:", result["model"])
        print("Usage:", result["usage"])
    print("Notice:", result["notice"])


def main(argv=None):

    parser = argparse.ArgumentParser(description="FRACTUS patent RAG")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--claim", type=int, help="claim number to analyse")
    mode.add_argument("--question", help="free-form question")
    parser.add_argument("--patent", default=TARGET_PATENT_ID)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="retrieve and print sources without calling the LLM",
    )
    parser.add_argument("--save", help="write the full result as JSON")
    args = parser.parse_args(argv)

    rag = PatentRAG(top_k=args.top_k)

    print("=" * 60)
    print("FRACTUS - PATENT RAG")
    print("=" * 60)

    try:
        if args.claim is not None:
            if args.retrieval_only:
                retrieval = rag.retrieve_for_claim(args.patent, args.claim)
                result = {
                    key: retrieval[key]
                    for key in (
                        "patent_id", "elements", "sources",
                        "excluded_target_passages", "matrix",
                    )
                }
                result["original_claim_text"] = (
                    retrieval["context"]["selected_claim"]["claim_text"]
                )
                result["element_mapping"] = []
                print_claim_result(result)
            else:
                result = rag.analyze_claim(args.patent, args.claim)
                print_claim_result(result)
                print_footer(result)
        else:
            if args.retrieval_only:
                sources, _ = rag.retrieve_for_question(
                    args.question, exclude_patent_id=args.patent
                )
                result = {"question": args.question, "sources": sources}
                print_sources(sources)
            else:
                result = rag.ask(args.question, exclude_patent_id=args.patent)
                print("\nQUESTION:", result["question"])
                print_sources(result["sources"])
                print("\nANSWER:", result["answer"])
                print("Cited:", result["source_ids"])
                print_footer(result)

    except RAGValidationError as error:
        print(f"\nVALIDATION ERROR: {error}", file=sys.stderr)
        print("\nRaw LLM response:", file=sys.stderr)
        print(error.raw_response, file=sys.stderr)
        return 2

    except (requests.RequestException, ValueError) as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        return 1

    if args.save:
        path = Path(args.save)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nSaved: {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
