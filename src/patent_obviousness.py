"""Compare a selected primary and secondary publication under §103."""
from src.patent_novelty import PatentNoveltyAnalyzer
from src.validity_worker import DeadlineClient


class PatentObviousnessAnalyzer(PatentNoveltyAnalyzer):
    section = "2141"
    query = "obviousness differences ordinary skill objective evidence Graham combination"
    reference_count = 2
    generation_seconds = 120

    def _generation_client(self):
        return DeadlineClient(self.generation_seconds)

    def retrieve_combination(self, claim, primary, secondary, *, top_k=2):
        return self._retrieve(claim, [primary, secondary], top_k)

    def _finding(self, answer):
        elements = all(r["status"] == "explicit" for r in answer["elements"].values())
        rationale = all(answer[key]["status"] == "supported" for key in
                        ("reason_to_combine", "compatibility", "expected_success"))
        concerns = any(answer[k]["status"] == "supported" for k in ("teaching_away", "hindsight"))
        if concerns:
            return {"finding": "Contrary evidence or hindsight concern requires review"}
        if elements and rationale:
            return {"finding": "Reported combination rationale requires human review"}
        return {"finding": "Incomplete evidence or combination rationale"}
