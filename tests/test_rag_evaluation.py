
import json

import pytest

from src.rag_evaluation import (
    PRELIMINARY_NOTICE,
    VERIFIED_NOTICE,
    evaluate_retrieval,
    hit_at_k,
    label_status,
    load_gold,
    recall_at_k,
    reciprocal_rank,
    summarize_generation,
    unique_in_order,
)


A = ("P1", "claim", 1)
B = ("P1", "claim", 2)
C = ("P2", "abstract", None)


def test_ranking_metrics():
    retrieved = [B, A, C]
    relevant = {A, C}

    assert hit_at_k(retrieved, relevant, 1) == 0.0
    assert hit_at_k(retrieved, relevant, 2) == 1.0
    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert reciprocal_rank(retrieved, relevant) == 0.5
    assert reciprocal_rank([B], relevant) == 0.0


def test_recall_requires_relevant_items():
    with pytest.raises(ValueError):
        recall_at_k([A], set(), 1)


def test_chunks_of_one_claim_count_once():
    assert unique_in_order([A, A, B, A]) == [A, B]


def test_label_status():
    assert label_status([{"review_status": "unreviewed"}]) == (
        PRELIMINARY_NOTICE
    )
    assert label_status([
        {"review_status": "reviewed"},
        {"review_status": "unreviewed"},
    ]) == PRELIMINARY_NOTICE
    assert label_status([{"review_status": "reviewed"}]) == VERIFIED_NOTICE
    assert label_status([]) == PRELIMINARY_NOTICE


def test_evaluate_retrieval_separates_no_relevant_entries():
    entries = [
        {"id": "a", "relevant_keys": {A}, "review_status": "unreviewed"},
        {"id": "x", "relevant_keys": set(), "review_status": "unreviewed"},
    ]

    def search(entry):
        return [
            {"patent_id": "P1", "section": "claim", "claim_number": 2},
            {"patent_id": "P1", "section": "claim", "claim_number": 1},
        ]

    report = evaluate_retrieval(entries, search, ks=(1, 3))

    assert report["label_status"] == PRELIMINARY_NOTICE
    assert report["evaluated"] == 1
    assert report["aggregate"]["mrr"] == 0.5
    assert report["aggregate"]["hit@1"] == 0.0
    assert report["aggregate"]["recall@3"] == 1.0
    assert report["no_relevant_entries"] == [
        {"id": "x", "returned": 2, "review_status": "unreviewed"}
    ]


def test_summarize_generation():
    summary = summarize_generation([
        {"status": "ok", "support": ["explicit", "not_found"],
         "tokens": 10},
        {"status": "ok", "expect_insufficient": True,
         "insufficient": True, "tokens": 5},
        {"status": "validation_error"},
        {"status": "llm_error"},
    ])

    assert summary["runs"] == 4
    assert summary["valid_and_cited_rate"] == 0.5
    assert summary["validation_errors"] == 1
    assert summary["llm_errors"] == 1
    assert summary["abstention_accuracy"] == 1.0
    assert summary["element_support_counts"] == {
        "explicit": 1, "partial": 0, "not_found": 1
    }
    assert summary["total_tokens"] == 15
    assert "manual review" in summary["groundedness"]


def test_gold_file_is_well_formed_and_marked_unreviewed():
    from pathlib import Path

    from src.claim_matrix import split_claim_elements

    root = Path(__file__).resolve().parents[1]
    gold = load_gold(root / "data/eval/rag_gold.json")

    ids = [entry["id"] for entry in gold["entries"]]
    assert len(ids) == len(set(ids))

    for entry in gold["entries"]:
        assert entry["review_status"] in ("unreviewed", "reviewed")
        if entry["review_status"] == "reviewed":
            assert entry.get("reviewer")
        for label in entry["relevant"]:
            # The target patent must never be labelled as prior art.
            assert not label["patent_id"].startswith("US9692528")

    # Claim-element entries use the exact automatically split text.
    target = json.loads(
        (root / "data/patents/US9692528B2.json").read_text(encoding="utf-8")
    )
    claim_1 = target["claims"][0]["claim_text"]
    split = {
        element.element_id: element.description
        for element in split_claim_elements(claim_1, id_prefix="C1.E")
    }
    for entry in gold["entries"]:
        if entry["type"] == "claim_element":
            assert split[entry["id"]] == entry["text"]
