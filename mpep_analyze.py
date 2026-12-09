"""Command-line entry point for the preliminary MPEP §2106 analysis (Task 2).

Examples:
    python mpep_analyze.py --claim 1 --retrieval-only      (no API key)
    python mpep_analyze.py --claim 1 --save results/mpep_claim1.json

Exit codes: 0 success, 1 input/retrieval error, 2 the LLM answered but
the JSON failed validation, 3 no usable LLM output (generation failure).

Research prototype only: the output is not a legal opinion.
"""

import argparse
import json
import sys
from pathlib import Path

import requests

from src.mpep_eligibility import (
    DISCLAIMER,
    STEP_LABELS,
    STEPS,
    EligibilityGenerationError,
    EligibilityValidationError,
    MPEPEligibilityAnalyzer,
    citation_label,
)


TARGET_PATENT_ID = "US9692528B2"


def print_claim(result):

    print("\nCLAIM CONTEXT")
    print("-" * 60)
    for claim in result["context_claims"]:
        print(f"Claim {claim['claim_number']}: {claim['claim_text']}")


def print_sources(sources):

    print("\nRETRIEVED MPEP EXCERPTS (untrusted text)")
    print("-" * 60)

    if not sources:
        print("None.")

    for source in sources:
        print(
            f"[{source['source_id']}] {citation_label(source)} "
            f"| score {source['best_score']} "
            f"| retrieved for: {', '.join(source['retrieved_for'])}"
        )
        print(f"     {source['text'][:200]}...")


def print_analysis(result):

    print("\nPRELIMINARY ALICE/MAYO READING (LLM, unreviewed)")
    print("-" * 60)

    sources = {source["source_id"]: source for source in result["sources"]}

    for step in STEPS:
        item = result["steps"][step]
        indication = item["indication"] or "-"
        if step == "step_1" and item.get("category"):
            indication += f" ({item['category']})"
        cited = ", ".join(
            f"{sid} [{citation_label(sources[sid])}]"
            for sid in item["mpep_source_ids"]
        ) or "none"

        print(f"{STEP_LABELS[step]}")
        print(f"   status: {item['status']} | indication: {indication}")
        print(f"   cited: {cited}")
        print(f"   {item['explanation']}")

    analysis = result["analysis"]

    if analysis:
        print("\nClaim summary:", analysis["claim_summary"])
        print("Confidence:", analysis["confidence"])
        print("Uncertainty:", analysis["uncertainty_note"])
        if analysis["missing_information"]:
            print("Missing information:")
            for item in analysis["missing_information"]:
                print(f" - {item}")


def print_llm_calls(result, stream=sys.stdout):

    for call in result.get("llm_calls") or []:
        print(
            f"LLM call {call['call']} ({call['kind']}): "
            f"model {call['model']} | validation {call['validation']}",
            file=stream,
        )


def print_footer(result):

    print("\n" + "-" * 60)
    print("Preliminary pathway:", result["preliminary_pathway"])
    print("Retrieved MPEP excerpts:", result["retrieved_source_count"])
    print_llm_calls(result)
    print("Citation id validation:", result["citation_validation"])
    print("  ", result["citation_scope_note"])
    print("Groundedness:", result["groundedness"])
    for warning in result["warnings"]:
        print("WARNING:", warning)
    if result["model"]:
        print("Model:", result["model"])
        print("Usage:", result["usage"])
    print("Disclaimer:", result["disclaimer"])


def main(argv=None):

    parser = argparse.ArgumentParser(
        description="FRACTUS preliminary MPEP §2106 eligibility analysis"
    )
    parser.add_argument("--claim", type=int, required=True)
    parser.add_argument("--patent", default=TARGET_PATENT_ID)
    parser.add_argument(
        "--top-k", type=int, default=3,
        help="MPEP excerpts kept per query (5 queries)",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="retrieve MPEP excerpts without calling the LLM",
    )
    parser.add_argument("--save", help="write the full result as JSON")
    args = parser.parse_args(argv)

    print("=" * 60)
    print("FRACTUS - PRELIMINARY MPEP §2106 ANALYSIS")
    print("=" * 60)

    try:
        analyzer = MPEPEligibilityAnalyzer(top_k=args.top_k)

        if args.retrieval_only:
            retrieval = analyzer.retrieve(args.patent, args.claim)
            result = {
                "mode": "mpep_retrieval_only",
                "patent_id": retrieval["patent_id"],
                "claim_number": args.claim,
                "context_claims": [
                    {
                        "claim_number": claim["claim_number"],
                        "claim_text": claim["claim_text"],
                    }
                    for claim in retrieval["context"]["complete_context"]
                ],
                "queries": retrieval["queries"],
                "sources": retrieval["sources"],
                "disclaimer": DISCLAIMER,
            }
            print_claim(result)
            print_sources(result["sources"])
            print("\nRetrieval only: the LLM was not called.")
            print("Disclaimer:", DISCLAIMER)
        else:
            result = analyzer.analyze(args.patent, args.claim)
            print_claim(result)
            print_sources(result["sources"])
            print_analysis(result)
            print_footer(result)

    except EligibilityValidationError as error:
        print(
            "\nVALIDATION ERROR (the LLM answered, but its JSON was "
            f"rejected): {error}",
            file=sys.stderr,
        )
        if error.result:
            print_llm_calls(error.result, sys.stderr)
        print("\nLast raw LLM response:", file=sys.stderr)
        print(error.raw_response, file=sys.stderr)
        return 2

    except EligibilityGenerationError as error:
        print(
            "\nGENERATION ERROR (no usable LLM output; JSON validation "
            f"was not reached): {error}",
            file=sys.stderr,
        )
        if error.result:
            print_llm_calls(error.result, sys.stderr)
        return 3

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
