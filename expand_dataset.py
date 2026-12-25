"""Collect four RF targets and four distinct backward citations per target."""
import json
import time
from datetime import date
from pathlib import Path

import requests

from src.claim_analyzer import ClaimAnalyzer
from src.database_bootstrap import BUNDLED_PATENTS
from src.patent_loader import PatentLoader
from src.patent_storage import PatentStorage

ROOT = Path(__file__).resolve().parent
TARGETS = ("US10979154B1", "US8995926B2", "US8774729B2", "US8665741B2")
MANIFEST = ROOT / "data/expansion.json"


def collect(pid, folder):
    storage = PatentStorage(folder, project_root=ROOT)
    if storage.patent_exists(pid):
        doc = storage.load_patent(pid)
        if "backward_us" not in doc:
            raise ValueError("Existing unrelated file")
    else:
        time.sleep(1)
        doc = PatentLoader().fetch_patent(pid, extended=True)
        doc["claims"] = ClaimAnalyzer.analyze_claims(doc["claims"])
    check = ClaimAnalyzer.validate_claims(doc["claims"])
    if (not check["total_claims"] or check["duplicate_numbers"] or check["empty_claims"]
            or check["invalid_dependencies"] or not check["sequential_numbering"]):
        raise ValueError("Claim integrity failure")
    if not date.fromisoformat(doc["priority_date"]) <= date.fromisoformat(
            doc["filing_date"]) <= date.fromisoformat(doc["publication_date"]):
        raise ValueError("Inconsistent dates")
    doc["validation"] = check
    return doc, storage


def main():
    used = {pid for _, pid, _ in BUNDLED_PATENTS} | set(TARGETS)
    links = {}
    counts = {}
    for pid in TARGETS:
        target, store = collect(pid, "patents")
        links[pid] = []
        chosen = [(target, store)]
        for ref in reversed(target["backward_us"]):
            if ref in used:
                continue
            try:
                doc, storage = collect(ref, "prior_art")
            except (ValueError, TypeError, requests.RequestException) as exc:
                print(ref, type(exc).__name__)
                continue
            if doc["publication_date"] >= target["priority_date"]:
                continue
            used.add(ref)
            links[pid].append(ref)
            chosen.append((doc, storage))
            if len(chosen) == 5:
                break
        if len(chosen) != 5:
            raise ValueError(f"Too few references for {pid}: {links}")
        for doc, storage in chosen:
            key = doc["patent_id"]
            if not storage.patent_exists(key):
                storage.save_patent(doc)
            counts[key] = [len(doc["claims"]), sum(len(c["depends_on"]) for c in doc["claims"])]
        print(pid, links[pid])
    with MANIFEST.open("x", encoding="utf-8") as file:
        json.dump({"links": links, "counts": counts}, file, indent=2)


if __name__ == "__main__":
    main()
