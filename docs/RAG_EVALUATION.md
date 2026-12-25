# FRACTUS — Patent RAG (Task 1): Design and Evaluation

See the [expanded collection evaluation](VALIDITY_EVALUATION.md) for all-target
retrieval diagnostics and a comparison using the same three labeled queries
for automatic, manual and whole-claim searches.

## 1. What was built

A retrieval-augmented generation (RAG) layer that reuses the existing modules:

```
SQLite claim context (PatentDatabase.get_claim_context)
  → provisional claim elements (claim_matrix.split_claim_elements)
  → prior-art retrieval, one query per element (build_claim_matrix → PriorArtRetriever)
  → numbered sources S1..Sn with provenance (patent, section, claim, page, file, score)
  → grounded prompt (PromptBuilder.build_rag_claim_prompt)
  → OpenRouter LLM (LLMClient)
  → structure + citation-id validation (ResponseValidator.validate_rag_claim_response)
```

A free-form question mode (`PatentRAG.ask`) uses the same retriever, prompt rules and validation.

| File | Role |
|---|---|
| `src/patent_rag.py` | `PatentRAG` pipeline (new) |
| `src/rag_evaluation.py` | Retrieval metrics and generation summary (new) |
| `src/claim_matrix.py` | + lossless `split_claim_elements`, optional `elements` argument, `Source File` column |
| `src/prompt_builder.py` | + RAG claim and question prompts |
| `src/response_validator.py` | + RAG response validators |
| `rag_analyze.py` | CLI |
| `evaluate_rag.py` | Evaluation CLI |
| `data/eval/rag_gold.json` | Candidate relevance labels (unreviewed) |

## 2. Safeguards and why they exist

| Requirement | How it is handled |
|---|---|
| Original claim text preserved | The split only cuts at `comprising`, `;` and `, wherein`. A test checks that joining the elements gives back the original text for all 20 target claims. Results report the original claim text, and each element mapping carries the original element text, never LLM-rewritten text. |
| Elements are provisional | Every element carries the status "Provisional: automatically split … not a legally verified claim construction", and the prompt says the same. |
| Citation ids ≠ groundedness | The validator only checks that cited ids exist in the retrieved set and that the support labels are consistent. Every result carries `groundedness: NOT VERIFIED …`, and each mapping has `review_status: unreviewed`. `lexical_overlap` is labelled as a screening heuristic only. |
| No evidence ≠ novelty | If nothing is retrieved, the LLM is not called. The result says `insufficient_evidence: true` with a notice that this is "not a finding that the patent is novel, valid or nonobvious". The result's `evidence_status` keeps three cases apart: `no_passages_retrieved` (nothing retrieved, LLM not called), `retrieved_no_support` (passages retrieved, but the LLM marked every element `not_found` / answered insufficient; the notice gives the retrieved count) and `support_found` (at least one element partial or explicit; unreviewed). Wording that sounds like a legal conclusion (novel, obvious, anticipated, …) in LLM output is flagged as a warning for review. |
| Retrieved text is untrusted | Sources are wrapped in `<<<SOURCE …>>> … <<<END …>>>` markers. The prompt forbids following instructions found inside sources, and marker sequences inside passage text are neutralised in the prompt copy. |
| Target exclusion and provenance | `PriorArtRetriever` already refuses to load the target. `PatentRAG` also drops any retrieved passage whose ID matches the analysed patent once the kind code is stripped (`US9692528B2` ≡ `US9692528`) and reports how many it dropped. Every source keeps its patent, section, claim number, page, extraction status, file and score. |
| Errors are not hidden | Network and LLM errors propagate. Invalid or uncited answers raise `RAGValidationError` with the raw LLM response attached. The CLIs print these errors and exit non-zero; the evaluation script records them as `llm_error` / `validation_error`. |

## 3. Evaluation method

**Retrieval** (deterministic, `python evaluate_rag.py`):
- Gold file: 5 provisional Claim 1 elements, 5 on-topic questions and 2 off-topic controls.
- Relevance is judged per passage identity `(patent_id, section, claim_number)`.
- Metrics: Hit@k, Recall@k (k = 1, 3, 5) and MRR.
- Query variants compared: the auto-split element text, the hand-written `CLAIM_1_ELEMENTS` queries, and a single whole-claim query.

**Generation** (`python evaluate_rag.py --generation`, needs `OPENROUTER_API_KEY`). Automatic checks:
- valid-and-cited rate;
- validation and LLM error counts;
- abstention accuracy on the off-topic controls;
- explicit/partial/not_found distribution;
- tokens.

All outputs are saved for **manual groundedness review**: does each cited passage actually support the statement?

## 4. Preliminary retrieval results

> **PRELIMINARY — computed on unreviewed candidate labels; not a verified benchmark result.**
> The labels were drafted by reading the prior-art texts, not taken from retriever output, but no team member has reviewed them yet.

top_k = 5, run on 2026-12-07:

| Variant | n | MRR | Hit@1 | Hit@3 | Recall@5 |
|---|---:|---:|---:|---:|---:|
| Claim 1 elements — auto-split text | 4 | 0.500 | 0.500 | 0.500 | 0.175 |
| Claim 1 elements — manual queries | 3 | 0.778 | 0.667 | 1.000 | 0.567 |
| Claim 1 elements — whole-claim query | 4 | 0.500 | 0.500 | 0.500 | 0.175 |
| Questions Q1–Q5 | 5 | 0.667 | 0.400 | 1.000 | 0.636 |

What the numbers show, for this small corpus and these unreviewed labels:
- **Hand-written element queries beat automatic ones.** Automatic element text carries generic claim words ("device", "configured", "link") that TF-IDF matches everywhere.
- **Vocabulary mismatch is the main failure.** The target says "radio frequency main switch" where US20090232251A1 says "loop switch", so the most relevant passage (its claim 1) is never retrieved for C1.E1 or C1.E3. Exact-word TF-IDF cannot bridge synonyms.
- **One long passage dominates.** US20100158088A1 claim 10 (a long RF claim) ranks first for most element queries.
- **TF-IDF always returns something.** For C1.E5 ("ground via a resistor") and the off-topic question X1, the retriever still returns passages, because any shared word gives a non-zero score. Telling "nothing relevant" apart from "weak match" is therefore left to the LLM's `not_found` / `insufficient_evidence` decisions, which is why the abstention test matters.

## 5. Generation results

Not run in this session: no OpenRouter API key was configured. Run `python evaluate_rag.py --generation --save results/rag_eval.json`, then review `outputs[*].element_mapping` by hand.

## 6. Limitations

- **Corpus:** 3 prior-art documents, abstracts and claims only. The JSON files have no description text, so details such as resistors and grounding cannot be found even if a description discloses them.
- **Retrieval:** TF-IDF keyword matching only, with no synonyms, embeddings or score threshold.
- **Element split:** a punctuation heuristic, not claim construction.
- **Labels:** unreviewed, drafted by one person; there is no inter-annotator agreement.
- **LLM:** the free router may switch models between runs, so results are not reproducible run-to-run.
- **Groundedness:** not measured automatically.
