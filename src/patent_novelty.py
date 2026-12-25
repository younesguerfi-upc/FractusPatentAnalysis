"""Offline single-publication evidence packets and explicit model assessment."""
import hashlib
import json
import re
from datetime import date
from pathlib import Path
from time import perf_counter

from src.claim_matrix import ClaimElement, build_claim_matrix, split_claim_elements
from src.llm_client import LLMClient
from src.patent_rag import normalize_patent_id
from src.prior_art_retriever import PriorArtRetriever
from src.validity_response import build_prompt, validate_response
from src.validity_worker import GenerationFailure

ROOT = Path(__file__).resolve().parents[1]
PROMPT_LIMIT = 48000
REVIEW_NOTICE = "Review alternative limitations or multiple dependency paths before analysis."


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def screen_dates(target, reference):
    """Compare publication only. Leave entitlement and exceptions unresolved."""
    basis = "priority_date" if target.get("priority_date") else "filing_date"
    result = {"basis": basis, "comparison": target.get(basis),
              "publication": reference.get("publication_date"),
              "qualification": "Unverified", "timing": "Unknown"}
    try:
        for record in (target, reference):
            dates = [date.fromisoformat(record[k]) for k in
                     ("priority_date", "filing_date", "publication_date") if record.get(k)]
            if sorted(dates) != dates:
                return result
        earlier = date.fromisoformat(result["publication"]) < date.fromisoformat(result["comparison"])
    except (ValueError, TypeError):
        return result
    result["timing"] = "Earlier publication" if earlier else "Timing requires review"
    return result


class PatentNoveltyAnalyzer:
    section = "2131"
    query = "anticipation every element single reference arranged expressly inherently"
    reference_count = 1

    def __init__(self, database, guidance, directory=ROOT / "data/prior_art", client=None, links=None):
        self.db = database
        self.guidance = guidance
        self.directory = Path(directory)
        self.client = client
        self.links = links
        self._index = None
        self._index_key = None

    def prepare_claim(self, patent_id, claim_number):
        context = self.db.get_claim_context(patent_id, claim_number)
        if not context:
            raise ValueError("Unknown claim")
        elements = []
        ambiguous = False
        for claim in context["complete_context"]:
            number = claim["claim_number"]
            if (len(self.db.get_direct_dependencies(patent_id, number)) > 1
                    or re.search(r";\s*(?:and/or|or)\b", claim["claim_text"], re.I)):
                ambiguous = True
            for element in split_claim_elements(claim["claim_text"], id_prefix=f"C{number}.E"):
                elements.append({"id": element.element_id, "text": element.description,
                                 "query": element.query})
        return {"target": self.db.get_patent(patent_id), "number": claim_number,
                "elements": elements, "ambiguous": ambiguous}

    def retrieve_reference(self, claim, reference_id, *, top_k=3):
        return self._retrieve(claim, [reference_id], top_k)

    def _retrieve(self, claim, ids, top_k):
        target = claim["target"]["patent_id"]
        if self.links is not None and not set(ids).issubset(self.links.get(target, ())):
            raise ValueError("Publication outside selected target's candidate set")
        if (len(set(ids)) != self.reference_count or len(ids) != self.reference_count
                or not 1 <= top_k <= 10 or not claim["elements"]):
            raise ValueError("Invalid reference selection or retrieval limit")
        packet = {**claim, "section": self.section, "top_k": top_k,
                  "references": [], "sources": [], "guidance": [], "missing_hits": []}
        candidates = {p["patent_id"]: p for p in self.db.get_prior_art()}
        for pid in ids:
            if (pid not in candidates or not re.fullmatch(r"US\d+[A-Z]\d?", pid)
                    or normalize_patent_id(pid) == normalize_patent_id(target)):
                raise ValueError("Unknown or excluded reference")
            raw = (self.directory / f"{pid}.json").read_bytes()
            doc = json.loads(raw)
            if (doc.get("patent_id") != pid or any(
                doc.get(field) != candidates[pid].get(field)
                for field in ("publication_date", "priority_date", "filing_date", "source_url")
            )):
                raise ValueError("Source identity mismatch")
            packet["references"].append({
                "patent_id": pid, "dates": screen_dates(claim["target"], candidates[pid]),
                "description_available": bool(doc.get("description")),
                "sha256": hashlib.sha256(raw).hexdigest(),
            })
            # Reuse only the last publication while evaluating successive claims.
            index_key = (pid, packet["references"][-1]["sha256"])
            if self._index_key != index_key:
                self._index = PriorArtRetriever(self.directory, patent_ids=(pid,))
                self._index_key = index_key
            retriever = self._index
            elements = [ClaimElement(e["id"], e["text"], e["query"], "auto_split")
                        for e in claim["elements"]]
            seen = {}
            for row in build_claim_matrix(retriever, top_k=top_k, elements=elements):
                if row["Patent"] is None:
                    packet["missing_hits"].append([pid, row["Element"]])
                    continue
                if row["Patent"] != pid:
                    raise ValueError("Cross-reference evidence")
                key = (row["Section"], row["Claim Number"], row["Page"], row["Evidence Text"])
                if key not in seen:
                    source = {"id": f"S{len(packet['sources']) + 1}", "patent_id": pid,
                              "section": key[0], "claim": key[1], "page": key[2],
                              "text": key[3], "file": Path(row["Source File"] or "").name,
                              "extraction": row["Extraction Status"], "hits": []}
                    seen[key] = source
                    packet["sources"].append(source)
                seen[key]["hits"].append([row["Element"], row["Rank"], row["Similarity"]])
        for passage, score in self.guidance.search(self.query, top_k=top_k, sections=(self.section,)):
            if passage.section != self.section:
                raise ValueError("Unexpected MPEP section")
            packet["guidance"].append({"id": f"M{len(packet['guidance']) + 1}",
                "text": passage.text, "section": passage.section, "subsection": passage.subsection,
                "url": passage.source_url, "score": score, "query": self.query})
        packet["packet_id"] = digest(packet)
        return packet

    def _finding(self, answer):
        rows = answer["elements"].values()
        count = sum(r["status"] == "explicit" for r in rows)
        if count == len(rows):
            finding = ("Potential anticipation concern requiring human review"
                       if answer["arrangement"]["status"] == "supported"
                       else "Complete reported coverage, arrangement requires review")
        elif any(r["status"] in ("partial", "explicit", "possible_inherent") for r in rows):
            finding = "Incomplete explicit coverage"
        else:
            finding = "Insufficient evidence in evaluated passages"
        return {"finding": finding, "explicit": count, "total": len(rows)}

    def _generation_client(self):
        return LLMClient(max_tokens=8192, max_attempts=1)

    def analyze_reference(self, claim, evidence):
        packet = dict(evidence)
        identity = packet.pop("packet_id")
        if (digest(packet) != identity or packet["section"] != self.section
                or any(packet[k] != v for k, v in claim.items())):
            raise ValueError("Stale evidence")
        ids = [ref["patent_id"] for ref in packet["references"]]
        target = claim["target"]["patent_id"]
        if (len(ids) != self.reference_count or len(set(ids)) != len(ids)
                or any(not re.fullmatch(r"US\d+[A-Z]\d?", pid)
                       or normalize_patent_id(pid) == normalize_patent_id(target) for pid in ids)
                or (self.links is not None and not set(ids).issubset(self.links.get(target, ())))
                or any(s["patent_id"] not in ids for s in packet["sources"])
                or any(s["section"] != self.section for s in packet["guidance"])):
            raise ValueError("Invalid publication or guidance selection")
        for ref in packet["references"]:
            raw = (self.directory / (ref["patent_id"] + ".json")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
                raise ValueError("Source changed since preview")
        result = {"claim_id": digest(claim), "packet_id": identity, "calls": [],
                  "references": [r["patent_id"] for r in packet["references"]],
                  "finding": "Not assessed", "human_verified": False}
        if claim["ambiguous"]:
            return dict(result, error=REVIEW_NOTICE)
        if not packet["guidance"] or len({s["patent_id"] for s in packet["sources"]}) != self.reference_count:
            return dict(result, error="Missing technical evidence or guidance")
        prompt = build_prompt(packet)
        if len(prompt) > PROMPT_LIMIT:
            return dict(result, error="Packet too large. Reduce retrieval depth.")
        # Reasoning tokens also count toward the router's output limit.
        client = self.client or self._generation_client()
        for attempt in range(2):
            start = perf_counter()
            try:
                reply = client.generate_response(prompt)
            except (TimeoutError, GenerationFailure, ValueError) as error:
                result["calls"].append({"attempts": getattr(client, "attempts", []),
                                        "seconds": round(perf_counter() - start, 3)})
                if isinstance(error, TimeoutError):
                    return dict(result, error="Generation time limit reached. No assessment was recorded.",
                                timed_out=True)
                if isinstance(error, GenerationFailure):
                    return dict(result, error=str(error))
                return dict(result, error="No complete model response. Review the attempt metadata.")
            result["calls"].append({"model": reply.get("model"), "usage": reply.get("usage"),
                                    "attempts": getattr(client, "attempts", []),
                                    "seconds": round(perf_counter() - start, 3)})
            try:
                answer = validate_response(reply["response"], packet)
            except ValueError as exc:
                if attempt:
                    return dict(result, error="Response failed validation twice")
                prompt += f"\nRegenerate the full JSON. Previous validation error: {exc}"
                if len(prompt) > PROMPT_LIMIT:
                    return dict(result, error="Correction exceeds the prompt budget.")
                continue
            return dict(result, answer=answer, **self._finding(answer))

    def summarize(self, claim, assessments):
        seen = set()
        for item in assessments:
            key = tuple(item["references"])
            if item["claim_id"] != digest(claim) or key in seen or len(key) != self.reference_count:
                raise ValueError("Stale or duplicate assessment")
            seen.add(key)
        return {"assessments": assessments, "usable": sum("answer" in x for x in assessments),
                "warning": "Reported evidence only. Groundedness and legal qualification unverified."}
