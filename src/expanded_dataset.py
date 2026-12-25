"""Validate and atomically publish a separate, manifest-backed research database."""
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from src.claim_analyzer import ClaimAnalyzer
from src.database_bootstrap import BUNDLED_PATENTS, EXPECTED_COUNTS, initialize_bundled_database
from src.patent_database import PatentDatabase
from src.patent_storage import PatentStorage


def dataset_plan(root):
    manifest = json.loads((Path(root) / "data/expansion.json").read_text(encoding="utf-8"))
    links, counts = manifest["links"], manifest["counts"]
    original = {key for _, key, _ in BUNDLED_PATENTS}
    ids = list(links) + [pid for refs in links.values() for pid in refs]
    if (len(links) != 4 or any(len(refs) != 4 for refs in links.values())
            or len(set(ids)) != 20 or set(ids) != set(counts) or original.intersection(ids)):
        raise ValueError("Invalid expansion manifest")
    expected = dict(EXPECTED_COUNTS)
    expected["patents"] += len(ids)
    expected["claims"] += sum(pair[0] for pair in counts.values())
    expected["claim_dependencies"] += sum(pair[1] for pair in counts.values())
    return links, counts, expected


def build_expanded(root):
    root = Path(root)
    links, counts, expected = dataset_plan(root)
    path = root / "database/fractus_expanded.db"
    if path.exists():
        if PatentDatabase(path).get_statistics() != expected:
            raise ValueError("Unexpected expanded database counts")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staging = Path(temp) / path.name
        initialize_bundled_database(staging, root)
        db = PatentDatabase(staging)
        docs = {}
        for pid, (size, edges) in counts.items():
            folder = "patents" if pid in links else "prior_art"
            doc = PatentStorage(folder, project_root=root).load_patent(pid)
            claims = doc["claims"]
            report = ClaimAnalyzer.validate_claims(claims, size)
            dates = [date.fromisoformat(doc[k]) for k in ("priority_date", "filing_date", "publication_date")]
            if (doc["patent_id"] != pid or not doc["title"] or not doc["abstract"]
                    or doc["source_url"] != f"https://patents.google.com/patent/{pid}/en"
                    or dates != sorted(dates) or not report["expected_count_matches"]
                    or not report["sequential_numbering"] or report["invalid_dependencies"]
                    or report["empty_claims"] or sum(len(c["depends_on"]) for c in claims) != edges):
                raise ValueError(f"Dataset integrity failure for {pid}")
            docs[pid] = doc
            db.insert_patent(doc, "target" if pid in links else "prior_art")
        for pid, refs in links.items():
            for ref in refs:
                if (ref not in docs[pid]["backward_us"]
                        or docs[ref]["publication_date"] >= docs[pid]["priority_date"]):
                    raise ValueError("Unsupported citation association")
        if db.get_statistics() != expected:
            raise ValueError("Expanded dataset count mismatch")
        try:
            path.hardlink_to(staging)
        except FileExistsError:
            if PatentDatabase(path).get_statistics() != expected:
                raise ValueError("Concurrent build mismatch")
    return path
