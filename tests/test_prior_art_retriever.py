
import json

import pytest

from src.prior_art_retriever import (
    PriorArtRetriever,
    chunk_text,
)


def make_patent(path):
    data = {
        "patent_number": "US1234567A1",
        "abstract": {
            "value": "An antenna communication system "
                     "with radio frequency switching.",
            "status": "auto_extracted",
            "page": 1,
        },
        "description": {
            "value": "A power amplifier connects to "
                     "an antenna through a switch. " * 30,
            "status": "auto_extracted",
            "page": 2,
        },
        "claims": [
            {
                "number": 1,
                "raw_text": "A radio frequency antenna "
                            "connected to a power amplifier.",
                "status": "auto_extracted",
                "verified_text": None,
                "page": 4,
            }
        ],
    }

    path.write_text(json.dumps(data), encoding="utf-8")


def test_chunking():
    text = " ".join(f"word{i}" for i in range(100))
    chunks = chunk_text(text, chunk_size=30, overlap=5)

    assert len(chunks) > 1
    assert len(chunks[0].split()) == 30
    assert chunks[0].split()[-5:] == chunks[1].split()[:5]


def test_retrieval(tmp_path):
    patent_id = "US1234567A1"
    make_patent(tmp_path / f"{patent_id}.json")

    retriever = PriorArtRetriever(
        tmp_path,
        patent_ids=(patent_id,),
    )

    results = retriever.search(
        "radio frequency antenna power amplifier",
        top_k=3,
    )

    assert results
    assert results[0][0].patent_id == patent_id
    assert results[0][1] > 0
    assert retriever.search("zzzxxyy") == []

    claim_passages = [
        p for p in retriever.passages
        if p.section == "claim"
    ]

    assert claim_passages[0].claim_number == 1
    assert claim_passages[0].page == 4

    description_passages = [
        p for p in retriever.passages
        if p.section == "description"
    ]
    assert all(p.page is None for p in description_passages)


def test_target_patent_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        PriorArtRetriever(
            tmp_path,
            patent_ids=("US9692528",),
        )
