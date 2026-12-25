"""Offline retrieval smoke test. --live explicitly requests two public analyses."""
import argparse
import json

from src.mpep_retriever import MPEPRetriever
from src.patent_database import PatentDatabase
from src.patent_novelty import PatentNoveltyAnalyzer, ROOT
from src.patent_obviousness import PatentObviousnessAnalyzer
from src.collection_evaluation import evaluate_collection


def expanded_retrieval(save=None):
    report = evaluate_collection(ROOT)
    print(json.dumps(report["totals"], indent=2))
    for name, metrics in report["original_labels"].items():
        print(name, metrics["evaluated"], metrics["label_status"], metrics["aggregate"])
    print("Elapsed seconds", report["seconds"])
    if save:
        with open(save, "x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)


def main(live, only_103=False):
    db = PatentDatabase(ROOT / "database/fractus.db")
    guidance = MPEPRetriever(ROOT / "data/mpep")
    for cls in (PatentNoveltyAnalyzer, PatentObviousnessAnalyzer):
        if only_103 and cls is PatentNoveltyAnalyzer:
            continue
        analyzer = cls(db, guidance)
        claim = analyzer.prepare_claim("US9692528B2", 1)
        if cls is PatentNoveltyAnalyzer:
            packet = analyzer.retrieve_reference(claim, "US20090232251A1", top_k=2)
        else:
            packet = analyzer.retrieve_combination(
                claim, "US20090232251A1", "US20100158088A1", top_k=2)
        print(cls.__name__, len(claim["elements"]), "elements",
              len(packet["sources"]), "technical passages", len(packet["guidance"]), "guidance")
        if live:
            try:
                result = analyzer.analyze_reference(claim, packet)
                print(json.dumps({k: v for k, v in result.items() if k != "answer"}))
            except Exception as error:
                print(type(error).__name__, getattr(getattr(error, "response", None), "status_code", None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--save", help="New local JSON file for the expanded offline report")
    parser.add_argument("--only-103", action="store_true", help="Run the selected public pair only")
    args = parser.parse_args()
    if args.expanded and (args.live or args.only_103):
        parser.error("--expanded is a separate offline evaluation")
    if args.save and not args.expanded:
        parser.error("--save requires --expanded")
    if args.expanded:
        expanded_retrieval(args.save)
    else:
        main(args.live, args.only_103)
