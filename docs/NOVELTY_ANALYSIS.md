# Preliminary §102 novelty analysis

Original Step 11 design · 2026-12-25

The initial implementation is now available. See the [implementation and pilot report](VALIDITY_EVALUATION.md)
for actual behavior. The design below records the original proposal. The implemented
workflow uses a fixed section-specific guidance query per packet, fingerprints
the packet, and limits each generation to one HTTP attempt. The overview keeps
separate session rows. Human verification remains external.

## Research question

For one selected claim, which individual publications merit closer review,
which passages prompted that review, and what remains unresolved?
The unit of assessment is a claim and **one publication**. A report compares
assessments side by side. It never unions their evidence to fill gaps.

The design follows [MPEP §2131](https://www.uspto.gov/web/offices/pac/mpep/s2131.html)
on disclosure and arrangement. A reference can describe a switch in one
embodiment and a resistor in another without describing the claimed connection.
Even complete component coverage requires a separate arrangement assessment.
The first version leaves interpretation of alternative embodiments, supporting
extrinsic evidence, claim construction and enablement to human review.

## Proposed interface

Add `PatentNoveltyAnalyzer` in `src/patent_novelty.py`. Inject the database,
prior-art retriever factory, guidance retriever and optional lazy LLM client.
Keep orchestration independent of Streamlit. The following signatures describe
the proposed Python API. Step 12 defines the model contract.

```python
def prepare_claim(self, patent_id: str, claim_number: int) -> dict: ...
def retrieve_reference(self, claim: dict, reference_id: str, *, top_k: int = 3) -> dict: ...
def analyze_reference(self, claim: dict, evidence: dict) -> dict: ...
def summarize(self, claim: dict, assessments: list[dict]) -> dict: ...
```

Only `analyze_reference` may contact the model. The caller explicitly selects
each reference for generation after an offline preview. No implicit batch,
automatic Streamlit rerun or transmission of private documents. Reject a
nonpositive retrieval limit, unknown selection, duplicate assessment or
assessment belonging to a different claim snapshot.

## Data flow and ownership

1. **Prepare the claim.** Load `get_patent`, `get_claim_context` and
   `get_prior_art` from SQLite. Preserve claim numbers, text and dependencies.
   Apply `split_claim_elements` to each claim in `complete_context` with
   prefixes such as `C14.E`. Always pass explicit elements to
   `build_claim_matrix` to bypass its manual Claim 1 defaults. Stop on empty
   text or elements. Flag ambiguous dependency paths for review before
   treating inherited limitations as cumulative. Fingerprint the selected
   publication, claim number, ordered claim texts and element definitions
   so stale results cannot enter the report.
2. **Screen candidates offline.** Use the date rules below. Retrieve local
   §2131 guidance once per claim using framework and claim queries. Extend
   `MPEPRetriever.search` with an optional keyword-only section filter applied
   before top-k truncation. Preserve existing behavior when omitted. Retain
   section, subsection, source URL, exact text, file version or digest, score
   and query provenance under M identifiers. Leave §101 behavior unchanged.
3. **Isolate one publication.** Resolve the selected ID against database
   candidates before accessing files. Exclude target aliases using the existing
   normalization helper as a guard. Retain full publication IDs including kind
   codes for attribution. Require agreement between metadata, filename, JSON
   ID and passage IDs. Quarantine missing or conflicting identities. The
   current loader's warning alone is insufficient for this workflow.
4. **Build the evidence packet.** Construct
   `PriorArtRetriever(directory, patent_ids=(reference_id,))` and search each
   element separately. Keep empty rows. Deduplicate identical passages within
   the publication by section, claim, page and text, retaining all locations,
   query links, ranks and scores. Assign S identifiers scoped to this packet.
   Export citations with publication ID and packet ID so two S1s cannot collide.
   Record source digest, extraction status, available sections, top-k and any
   omitted passages. Scores from separate indexes are unsuitable for ranking
   publications against one another.
5. **Assess one packet.** Bind the claim snapshot, publication, exact excerpts
   and guidance to the request. Treat all document text as untrusted. Keep
   model reasoning about disclosure separate from application-owned identity,
   dates, coverage and review status. Never silently truncate inherited claims
   or evidence. If the packet exceeds budget, return a size warning and skip
   generation. Missing guidance or zero technical passages also skips generation
   while preserving the offline preview.
6. **Validate and summarize.** Parse with `ResponseValidator.parse_json`.
   Check every required element exactly once, scope citations to supplied
   evidence, and require verbatim excerpts for reported disclosure. Reject
   foreign publications, fabricated excerpts, unknown IDs, technical claims
   supported only by M IDs and guidance claims supported only by S IDs.
   Record unresolved gaps. Recompute all counts in Python. Never convert
   generation or validation errors into negative evidence.

## Preliminary chronological screen

Use the target's recorded priority date as a provisional comparison date.
If absent, show its filing date as a labeled fallback and keep qualification
uncertain. Validate calendar dates and flag inconsistent metadata. Preserve
raw dates, comparison basis and reason in every assessment.

| Candidate publication date | Preview decision |
|---|---|
| Strictly earlier than the provisional date | Earlier publication candidate |
| Same day or later | Timing requires review |
| Missing, malformed or no reliable comparison date | Timing unknown |

Keep all candidates visible. An earlier publication gets no automatic legal
qualification. A later publication may have an earlier effective filing date.
Under [35 USC §102](https://www.law.cornell.edu/uscode/text/35/102), different
prior-art routes and exceptions can matter. Leave the governing statutory
regime, priority entitlement for the claimed subject matter, public availability,
inventorship, ownership and exceptions unresolved pending review. Timing
uncertainty stays visible even when technical coverage is complete.

## Decision rules

Track retrieved passages, passages actually supplied, model-reported evaluation,
reported support and independent reviewer decisions separately. A prompt log
proves only what was supplied. Human verification starts unset and cannot be
written by the model. A matching quotation verifies text provenance only.

For each reference, count distinct elements with validated reports of explicit
disclosure over **all** provisional elements, including inherited and empty rows.
Display possible inherency separately. Require a technical explanation of why
the feature would necessarily follow and send it for human review, consistent
with [MPEP §2112](https://www.uspto.gov/web/offices/pac/mpep/s2112.html).
That section is a design reference and is absent from the bundled guidance.

| Condition, evaluated in order | Report |
|---|---|
| Skipped, failed or invalid assessment | Not assessed, with reason and no coverage fraction |
| No reported support | Insufficient evidence in evaluated passages |
| Any unresolved element, including possible inherency | Incomplete explicit coverage, list gaps and review items |
| All explicit, arrangement unresolved or conflicting | Complete reported element coverage, arrangement requires review |
| All explicit and claimed arrangement supported by cited passages from the same disclosure | Potential anticipation concern requiring human review |

Always show timing, source completeness and groundedness separately. Treat
incompatible embodiments as an arrangement conflict. No report determines
validity or novelty. If every reference failed, show no usable assessment.

Example with four limitations and two publications

| Publication | E1 | E2 | E3 | E4 | Explicit coverage |
|---|---|---|---|---|---|
| A | Reported | Reported | Gap | Gap | 2/4 |
| B | Gap | Gap | Reported | Reported | 2/4 |

Neither row qualifies for the review flag. Adding another publication cannot
change either row's coverage.

## Failure handling and evaluation

Allow one initial client call and at most one correction for invalid structured
output using the same evidence. The existing client can make three HTTP attempts
per call, giving a ceiling of six attempts per selected publication. Stop on
transport failure after client handling. Isolate failed references. Preserve
the returned model, usage, latency, correction count, warnings and reported
cost when available. Mark unavailable telemetry unknown. Never infer zero cost
or an underlying model from the router name. Keep keys out of logs.

### Acceptance cases for future tests

- Claim 16 includes 14, 15 and 16. A missing inherited limitation blocks full coverage.
- A §2131 hit below the global cutoff survives section filtering. Unfiltered searches remain unchanged.
- Earlier, equal, later, missing and invalid dates preserve the distinctions above.
- Target aliases, identity mismatch, stale packets and cross-reference citations fail closed.
- Complementary references remain separate. Multiple passages of one reference may support one limitation.
- A verified quotation from an incompatible embodiment cannot resolve the arrangement conflict.
- Possible inherency alone, fabricated quotes, duplicate elements and prompt injection cannot produce automatic full coverage.
- Missing guidance, empty retrieval and oversized inputs make zero LLM calls.
- A failed correction leaves coverage unavailable. Other valid references remain reportable.
- Use offline fixtures and fake clients first. Evaluate retrieval recall, citation validity,
  unsupported assertions and human agreement separately on reviewed examples.

## Development checkpoint

Step 10.5 verified 246 passing tests at commit `524b51e`. Step 11 records
the proposed architecture only. Step 12 will specify prompts and response
schemas. Steps 13–20 cover filtering, date screening, evidence grouping,
analysis, validation, tests and evaluation. Plan tests in
`tests/test_patent_novelty.py` and `tests/test_mpep_retriever.py`.
No schema migration, additional dependency, UI change or §103 implementation
is required at this stage.
