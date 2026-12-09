"""Evaluation helpers for the patent RAG pipeline.

Retrieval metrics are computed at passage-identity level:
(patent_id, section, claim_number). Several chunks of one long claim
count as one retrieved item, in rank order of first appearance.

Labels in the gold file carry a review_status. Any metric computed on
unreviewed labels is reported as PRELIMINARY, never as a verified
benchmark result.
"""

import json
from pathlib import Path


PRELIMINARY_NOTICE = (
    "PRELIMINARY - computed on unreviewed candidate labels; "
    "not a verified benchmark result."
)

VERIFIED_NOTICE = "All labels used were manually reviewed."


def passage_key(item) -> tuple:
    """Identity of a passage, from a dict or a PatentPassage-like object."""

    if isinstance(item, dict):
        return (item["patent_id"], item["section"], item["claim_number"])

    return (item.patent_id, item.section, item.claim_number)


def unique_in_order(keys) -> list:
    seen = set()
    result = []
    for key in keys:
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result


def hit_at_k(retrieved, relevant, k) -> float:
    return float(any(key in relevant for key in retrieved[:k]))


def recall_at_k(retrieved, relevant, k) -> float:
    if not relevant:
        raise ValueError("recall is undefined without relevant items")
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(retrieved, relevant) -> float:
    for rank, key in enumerate(retrieved, 1):
        if key in relevant:
            return 1.0 / rank
    return 0.0


def load_gold(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    for entry in data["entries"]:
        entry["relevant_keys"] = {
            passage_key(label) for label in entry["relevant"]
        }

    return data


def label_status(entries) -> str:
    if entries and all(
        entry.get("review_status") == "reviewed" for entry in entries
    ):
        return VERIFIED_NOTICE
    return PRELIMINARY_NOTICE


def evaluate_retrieval(entries, search, ks=(1, 3, 5)) -> dict:
    """Evaluate a search function on gold entries.

    search(entry) -> ranked list of passages (dicts or objects).
    Entries with no relevant labels are reported separately: recall is
    undefined for them, and they show how strongly the retriever
    returns passages when nothing relevant should exist.
    """

    per_entry = []
    no_relevant = []
    max_k = max(ks)

    for entry in entries:
        ranked = search(entry)
        retrieved = unique_in_order(passage_key(p) for p in ranked)

        if not entry["relevant_keys"]:
            no_relevant.append({
                "id": entry["id"],
                "returned": len(retrieved[:max_k]),
                "review_status": entry.get("review_status"),
            })
            continue

        row = {
            "id": entry["id"],
            "review_status": entry.get("review_status"),
            "mrr": reciprocal_rank(retrieved, entry["relevant_keys"]),
        }
        for k in ks:
            row[f"hit@{k}"] = hit_at_k(retrieved, entry["relevant_keys"], k)
            row[f"recall@{k}"] = recall_at_k(
                retrieved, entry["relevant_keys"], k
            )
        per_entry.append(row)

    metric_names = ["mrr"] + [
        f"{name}@{k}" for k in ks for name in ("hit", "recall")
    ]

    aggregate = {
        name: (
            round(sum(row[name] for row in per_entry) / len(per_entry), 3)
            if per_entry else None
        )
        for name in metric_names
    }

    return {
        "label_status": label_status(entries),
        "evaluated": len(per_entry),
        "aggregate": aggregate,
        "per_entry": per_entry,
        "no_relevant_entries": no_relevant,
    }


def summarize_generation(results) -> dict:
    """Aggregate automatic generation checks.

    results: list of dicts with keys
      status: "ok" | "validation_error" | "llm_error"
      expect_insufficient (optional bool), insufficient (optional bool),
      support (optional list of "explicit"/"partial"/"not_found"),
      tokens (int or None).
    Groundedness is not computed here: it needs manual review.
    """

    total = len(results)

    if not total:
        return {"runs": 0}

    ok = [r for r in results if r["status"] == "ok"]

    abstention = [r for r in ok if r.get("expect_insufficient") is not None]

    support_counts = {"explicit": 0, "partial": 0, "not_found": 0}
    for r in ok:
        for value in r.get("support") or []:
            support_counts[value] += 1

    return {
        "runs": total,
        "valid_and_cited_rate": round(len(ok) / total, 3),
        "validation_errors": sum(
            r["status"] == "validation_error" for r in results
        ),
        "llm_errors": sum(r["status"] == "llm_error" for r in results),
        "abstention_accuracy": (
            round(
                sum(
                    r["insufficient"] == r["expect_insufficient"]
                    for r in abstention
                ) / len(abstention),
                3,
            )
            if abstention else None
        ),
        "element_support_counts": support_counts,
        "total_tokens": sum(r.get("tokens") or 0 for r in results),
        "groundedness": "NOT COMPUTED - requires manual review of "
                        "saved element mappings and answers.",
    }
