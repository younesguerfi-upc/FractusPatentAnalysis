"""Evaluate the patent RAG pipeline.

Retrieval evaluation (deterministic, no API key needed):
    python evaluate_rag.py

Generation evaluation (calls the OpenRouter free router):
    python evaluate_rag.py --generation --claims 1 14 16 \
        --save results/rag_eval.json

All metrics computed on labels whose review_status is not "reviewed"
are printed as PRELIMINARY.
"""

import argparse
import json
import sys
from pathlib import Path

import requests

from src.patent_rag import PatentRAG, RAGValidationError
from src.rag_evaluation import (
    evaluate_retrieval,
    load_gold,
    summarize_generation,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_GOLD = PROJECT_ROOT / "data/eval/rag_gold.json"


def print_retrieval_table(title, report):

    print(f"\n{title}")
    print(f"  Labels: {report['label_status']}")
    print(f"  Entries with relevant labels: {report['evaluated']}")

    aggregate = report["aggregate"]
    if report["evaluated"]:
        print("  " + "  ".join(
            f"{name}={value:.3f}" for name, value in aggregate.items()
        ))
        for row in report["per_entry"]:
            print(
                f"    {row['id']:7s} MRR={row['mrr']:.2f} "
                f"hit@3={row['hit@3']:.0f} recall@5={row['recall@5']:.2f}"
            )

    for row in report["no_relevant_entries"]:
        print(
            f"    {row['id']:7s} no relevant passage labelled; "
            f"retriever still returned {row['returned']} passage(s)"
        )


def run_retrieval(rag, gold, top_k):

    entries = gold["entries"]
    elements = [e for e in entries if e["type"] == "claim_element"]
    questions = [e for e in entries if e["type"] == "question"]

    def search_text(entry):
        return [p for p, _ in rag.retriever.search(entry["text"], top_k)]

    reports = {
        "claim_elements_auto_split_text": evaluate_retrieval(
            elements, search_text
        ),
        "questions": evaluate_retrieval(questions, search_text),
    }

    manual = [e for e in elements if e.get("manual_query")]
    if manual:
        reports["claim_elements_manual_query"] = evaluate_retrieval(
            manual,
            lambda e: [
                p for p, _ in rag.retriever.search(e["manual_query"], top_k)
            ],
        )

    claim_numbers = {e["claim_number"] for e in elements}
    whole_claims = {
        number: rag.database.get_claim(gold["target_patent"], number)
        for number in claim_numbers
    }
    if all(whole_claims.values()):
        reports["claim_elements_whole_claim_query"] = evaluate_retrieval(
            elements,
            lambda e: [
                p for p, _ in rag.retriever.search(
                    whole_claims[e["claim_number"]]["claim_text"], top_k
                )
            ],
        )

    print("=" * 60)
    print("RETRIEVAL EVALUATION")
    print("=" * 60)

    for name, report in reports.items():
        print_retrieval_table(name, report)

    return reports


def run_generation(rag, gold, claims):

    target = gold["target_patent"]
    runs = []
    outputs = []

    for claim_number in claims:
        print(f"\n[claim {claim_number}] running...")
        run = {"id": f"claim-{claim_number}"}
        try:
            result = rag.analyze_claim(target, claim_number)
            run.update(
                status="ok",
                support=[i["support"] for i in result["element_mapping"]],
                tokens=(result["usage"] or {}).get("total_tokens"),
                warnings=result["warnings"],
            )
            outputs.append(result)
        except RAGValidationError as error:
            run.update(status="validation_error", error=str(error),
                       raw_response=error.raw_response)
        except (requests.RequestException, ValueError) as error:
            run.update(status="llm_error", error=str(error))
        print(f"[claim {claim_number}] {run['status']} {run.get('error', '')}")
        runs.append(run)

    for entry in gold["entries"]:
        if entry["type"] != "question":
            continue
        print(f"\n[{entry['id']}] running...")
        run = {
            "id": entry["id"],
            "expect_insufficient": entry.get("expect_insufficient"),
        }
        try:
            result = rag.ask(entry["text"], exclude_patent_id=target)
            run.update(
                status="ok",
                insufficient=result["insufficient_evidence"],
                tokens=(result["usage"] or {}).get("total_tokens"),
                warnings=result["warnings"],
            )
            outputs.append(result)
        except RAGValidationError as error:
            run.update(status="validation_error", error=str(error),
                       raw_response=error.raw_response)
        except (requests.RequestException, ValueError) as error:
            run.update(status="llm_error", error=str(error))
        print(f"[{entry['id']}] {run['status']} {run.get('error', '')}")
        runs.append(run)

    summary = summarize_generation(runs)

    print("\n" + "=" * 60)
    print("GENERATION EVALUATION (automatic checks only)")
    print("=" * 60)
    for key, value in summary.items():
        print(f"  {key}: {value}")

    return {"summary": summary, "runs": runs, "outputs": outputs}


def main(argv=None):

    parser = argparse.ArgumentParser(description="Evaluate patent RAG")
    parser.add_argument("--gold", default=str(DEFAULT_GOLD))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--generation", action="store_true",
                        help="also run LLM generation checks (uses API)")
    parser.add_argument("--claims", type=int, nargs="+", default=[1, 14, 16])
    parser.add_argument("--save", help="write the full report as JSON")
    args = parser.parse_args(argv)

    gold = load_gold(args.gold)
    rag = PatentRAG(top_k=3)

    report = {"retrieval": run_retrieval(rag, gold, args.top_k)}

    if args.generation:
        report["generation"] = run_generation(rag, gold, args.claims)

    if args.save:
        path = Path(args.save)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        print(f"\nSaved: {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
