"""Offline retrieval diagnostics. Matches measure availability, not technical support."""
import json
from collections import Counter
from time import perf_counter

from src.expanded_dataset import build_expanded, dataset_plan
from src.mpep_retriever import MPEPRetriever
from src.patent_database import PatentDatabase
from src.patent_novelty import PROMPT_LIMIT, PatentNoveltyAnalyzer
from src.prior_art_retriever import PRIOR_ART_PATENTS, PriorArtRetriever
from src.rag_evaluation import evaluate_retrieval, load_gold
from src.ui_helpers import TARGET_PATENT_ID
from src.validity_response import build_prompt


def diagnostics(packet):
    """Check that the matrix accounts for each element, including empty rows."""
    ref, = packet["references"]
    pid = ref["patent_id"]
    elements = {e["id"] for e in packet["elements"]}
    matched = set()
    for source in packet["sources"]:
        if source["patent_id"] != pid:
            raise ValueError("Evidence crossed publication boundaries")
        matched.update(element for element, _, _ in source["hits"])
    missing = {element for patent, element in packet["missing_hits"] if patent == pid}
    if matched & missing or matched | missing != elements:
        raise ValueError("Incomplete or inconsistent retrieval matrix")
    return {
        "packets": 1, "element_rows": len(elements), "empty_rows": len(missing),
        "passages": len(packet["sources"]), "no_passages": int(not packet["sources"]),
        "missing_guidance": int(not packet["guidance"]),
        "over_budget": int(len(build_prompt(packet)) > PROMPT_LIMIT),
        "ambiguous": int(packet["ambiguous"]),
    }


def ranking(root, db):
    """Repeat existing label-based metrics on the original corpus only."""
    gold = load_gold(root / "data/eval/rag_gold.json")
    retriever = PriorArtRetriever(root / "data/prior_art")
    result = {}
    for kind in ("claim_element", "question"):
        entries = [e for e in gold["entries"] if e["type"] == kind]
        def search(entry):
            return [p for p, _ in retriever.search(entry["text"], top_k=5)]
        result[kind] = evaluate_retrieval(entries, search)
        if kind == "claim_element":
            paired = [e for e in entries if e.get("manual_query")]
            result["paired_auto"] = evaluate_retrieval(paired, search)
            for name, query in (
                ("paired_manual", lambda e: e["manual_query"]),
                ("paired_whole", lambda e: db.get_claim(gold["target_patent"], e["claim_number"])["claim_text"]),
            ):
                result[name] = evaluate_retrieval(
                    paired, lambda e: [p for p, _ in retriever.search(query(e), top_k=5)])
    return result


def verify_snapshot(root, db, links):
    """Compare every stored claim and edge to its frozen source before measuring."""
    ids = set(links) | {pid for refs in links.values() for pid in refs}
    if ids != {p["patent_id"] for p in db.get_all_patents()}:
        raise ValueError("Database publication set differs from manifest")
    with db.connect() as conn:
        actual = set(conn.execute("""
            SELECT child.patent_id, child.claim_number, parent.patent_id, parent.claim_number
            FROM claim_dependencies d JOIN claims child ON child.claim_id=d.claim_id
            JOIN claims parent ON parent.claim_id=d.referenced_claim_id
        """).fetchall())
    expected = set()
    for pid in sorted(ids):
        folder = "patents" if pid in links else "prior_art"
        doc = json.loads((root / "data" / folder / f"{pid}.json").read_text(encoding="utf-8"))
        row = db.get_patent(pid)
        if (row["category"] != ("target" if pid in links else "prior_art")
                or any(doc.get(field) != row[field] for field in (
                    "patent_id", "title", "abstract", "publication_date", "filing_date",
                    "priority_date", "source_url"))):
            raise ValueError(f"Metadata differs for {pid}")
        for claim, stored in zip(doc["claims"], db.get_claims(pid), strict=True):
            if any(claim[k] != stored[k] for k in ("claim_number", "claim_type", "claim_text", "raw_claim_text")):
                raise ValueError(f"Claim differs for {pid}")
            expected.update((pid, claim["claim_number"], pid, p) for p in claim["depends_on"])
        if pid in links and "backward_us" in doc and not set(links[pid]).issubset(doc["backward_us"]):
            raise ValueError(f"Unverified reference link for {pid}")
    if expected != {tuple(edge) for edge in actual}:
        raise ValueError("Claim dependency graph differs from JSON")


def evaluate_collection(root):
    start = perf_counter()
    db = PatentDatabase(build_expanded(root))
    links = {TARGET_PATENT_ID: PRIOR_ART_PATENTS, **dataset_plan(root)[0]}
    guidance = MPEPRetriever(root / "data/mpep")
    analyzer = PatentNoveltyAnalyzer(db, guidance, root / "data/prior_art", links=links)
    with db.connect() as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or conn.execute(
                "PRAGMA foreign_key_check").fetchone():
            raise ValueError("Expanded database integrity check failed")
    verify_snapshot(root, db, links)
    totals = Counter()
    targets = {}
    review = []
    for target, refs in links.items():
        claims = [analyzer.prepare_claim(target, row["claim_number"]) for row in db.get_claims(target)]
        counts = Counter(claims=len(claims), references=len(refs))
        for ref in refs:
            for claim in claims:
                packet = analyzer.retrieve_reference(claim, ref, top_k=2)
                values = diagnostics(packet)
                counts.update(values)
                if values["empty_rows"] or values["over_budget"] or values["ambiguous"]:
                    review.append({"target": target, "claim": claim["number"], "reference": ref,
                                   "missing": [e for _, e in packet["missing_hits"]],
                                   "over_budget": bool(values["over_budget"]),
                                   "ambiguous": claim["ambiguous"]})
        targets[target] = dict(counts)
        totals.update(counts)
    return {"database": db.get_statistics(), "top_k": 2, "targets": targets,
            "totals": dict(totals), "review": review, "original_labels": ranking(root, db),
            "seconds": round(perf_counter() - start, 3)}
