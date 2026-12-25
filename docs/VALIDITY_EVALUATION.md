# RF dataset and preliminary evidence evaluation

## Reproduce the local checks

Run from the repository root in the project virtual environment. Start the dashboard
once to bootstrap the original database on a fresh checkout.

```powershell
python -m streamlit run app.py
python -m pytest tests/ -q
python evaluate_validity.py
python evaluate_validity.py --expanded
```

The last command checks all claims of each target against its linked references.
Add `--save my_review.json` to write a new report. Existing files are protected
against replacement. See the [final results](collection_review.json) and
[first run before detecting alternatives](expanded_retrieval.json).

## Step 43 — Retrieval across the expanded collection

The offline evaluation checked SQLite integrity and foreign keys, compared
publication roles and key metadata, and matched the original and cleaned texts,
types and dependency graph of 462 claims against local JSON. There were 390
links. Only 84 claims belong to the five targets. Each was evaluated against
every candidate linked to its own target, with up to two matches per element.

| Target | Claims | References | Comparisons | Element searches | Empty |
|---|---:|---:|---:|---:|---:|
| US9692528B2 | 20 | 3 | 60 | 504 | 7 |
| US10979154B1 | 20 | 4 | 80 | 672 | 0 |
| US8995926B2 | 15 | 4 | 60 | 520 | 0 |
| US8774729B2 | 9 | 4 | 36 | 392 | 0 |
| US8665741B2 | 20 | 4 | 80 | 700 | 16 |
| Total | 84 | 19 | 316 | 2,788 | 23 |

The retriever returned at least one match for 2,765 element searches (99.18%).
The 2,899 passage records were deduplicated within each comparison only.
Every comparison had guidance and technical passages. All §102 prompts fit the
48,000-character preview budget. Matching one common term can produce a result.
Neither availability nor prompt length establishes relevance or successful generation.
Inherited limitations can occur repeatedly across the comparisons.

Review US9692528B2 claims 10, 13 and 20 and US8665741B2 claims 6 and 18.
In particular, splitting semicolon-separated alternatives can create fragments
such as “in hand” and can imply that alternatives are cumulative. The analyzer
now flags semicolons followed by “or” or “and/or” in the full context. Eleven
comparisons remain available for preview but require manual interpretation.
This heuristic does not catch all alternative constructions. Other empty rows
remain visible even when the rest of the comparison can be assessed.

### Ranking on the original labels

Using [the original labels](../data/eval/rag_gold.json), only three element
queries have both manual and automatic forms and positive relevance labels.
The comparison below uses the same three for every method, with the original
three-reference index. MRR is limited to the first five retrieved results.

| Query | MRR | Hit@3 | Recall@5 |
|---|---:|---:|---:|
| Automatic element text | 0.667 | 0.667 | 0.233 |
| Whole claim | 0.667 | 0.667 | 0.233 |
| Manual technical terms | 0.778 | 1.000 | 0.567 |

For all four positively labeled elements, automatic Recall@5 was 0.175.
The five positively labeled questions yielded 0.636. Cases without positive
labels are reported separately. These small, unreviewed examples suggest
testing better query wording. No expanded-corpus relevance rate is available.

## Steps 45–48 — Engineering checks and handoff

The final offline suite passed 286 tests in 71.70 seconds. An earlier run
stopped progressing during dashboard tests and was interrupted. The complete
diagnostic rerun passed without changing the assertions. The cause of the
first stall was not isolated.

The analyzer reuses only the most recent single-publication index, keyed by
publication and source digest. The final local run took 4.158 seconds including
snapshot verification and label evaluation. This is a single-machine measurement.
The preview and generation paths check publication identity, current target
associations when supplied, source digests and guidance section. Duplicate
source IDs are rejected. The original database hash was unchanged. Git ignored
the environment file, virtual environment, local tooling and both SQLite files.

Streamlit's local agent API returned HTTP 200 on Home, all three shortcuts,
and both preview actions. The preview responses contained download controls.
The final check exercised the application without sending public data to an LLM.
No browser screenshot or independent user accessibility study was completed.

Suggested demonstration: enable the expanded collection, inspect claim 16 of
US9692528B2 and its inherited context, preview Claim 1 under both analysis
sections, then compare the warning on Claim 10. Download the evidence JSON
and inspect the exact source identifiers in that file. Preview data carries no
human verification. For independent review, record target, claim, reference,
element, excerpt, expert judgment, rationale, reviewer and disagreement resolution.

Proposed commit order after approval: dataset and import checks, analysis and
worker modules, Streamlit controls and styling, evaluation CLI and reports.
Include the matching tests in each commit and separate shared-file edits by
hunk. No staging, commits or pushes were performed.

Use `python evaluate_validity.py --live` only to deliberately send the public
example excerpts to OpenRouter. Never supply private data. The free router can
select a different underlying model per attempt. Usage is provider-reported.

## Mixed dataset

Use **Expanded RF dataset** in the sidebar. On first use the app imports
the four bundled documents and twenty new JSON files into a separate
`database/fractus_expanded.db`. The original `database/fractus.db` remains
the four-document baseline. The expanded database has 5 targets, 19 candidate
publications, 462 claims and 390 dependency links. No in-place migration is needed.
The app checks counts on reopen. Rebuild a fresh expanded snapshot if source
data changes, keeping the previous database as a backup.

The selected RF testing and communications targets were engineering choices,
without Fractus review. Each new target has four distinct cited publications.
The links in [the manifest](../data/expansion.json) represent candidate selection,
not verified relevance. Per-document source URLs, dates, claims and descriptions
are stored in JSON. The original three references still lack descriptions.
The expansion collector traverses US backward citations in reverse page order,
skipping duplicates, invalid records and publications on or after the target's
recorded priority date. This is a convenience sample with selection bias.
The manifest is the frozen input for offline imports. Run `python expand_dataset.py`
only in a clean collection workspace without an expansion manifest to rediscover
candidates online. Google Patents can change over time.

Claim references are detected textually. Lists and numeric ranges are recognized.
Multiple parent paths block automated analysis until reviewed. Implicit dependencies,
cancelled claims, alternate claim numbering and unusual markup require manual QA.
Changing roles dynamically across targets would require extending the current
category model. Candidate associations currently live in the manifest.

## Model contract and failure handling

The prompt in `src/validity_response.py` constructs a JSON example from the
actual element IDs. Each assessment has a status, explanation and exact
source quotes. Technical citations use S identifiers, guidance uses M identifiers.
Unknown keys, duplicate fields, missing elements, fabricated excerpts and
unsupported substantive statuses fail validation. A single regeneration is
allowed for schema validation errors. The model may still misinterpret evidence.

§102 evaluates one publication. Python counts reported explicit elements across
the full dependency context. Possible inherency stays outside that count.
Arrangement requires an independent cited assessment. Timing remains unverified.

§103 uses one reviewer-selected primary and one secondary reference from the
target's candidate list. This prevents a combinatorial search. It asks about
differences, ordinary skill, reason to combine, compatibility, expected success,
teaching away, objective indicia and hindsight. Supported motivation, compatibility
and expected success each require excerpts from both references. Review the
whole answer even when a rationale is reported. The design draws on
[USPTO MPEP §2141](https://www.uspto.gov/web/offices/pac/mpep/s2141.html)
and [§2143](https://www.uspto.gov/web/offices/pac/mpep/s2143.html).
The local retrieval corpus supplies §2141 for the combination workflow.
Guidance snapshots have not been independently checked for completeness.

## Live pilot on US9692528B2, Claim 1

Depth two per element. Five provisional elements. §102 used US20090232251A1
with four unique technical passages. §103 added US20100158088A1 for eight
unique technical passages. Both used two guidance passages.

| Run | Actual model | Total tokens | Outcome |
|---|---|---:|---|
| §102 initial 1 | nvidia/nemotron-3.5-lightning:free | 6896 | Truncated |
| §102 initial 2 | nvidia/nemotron-3.5-super-vl:free | 6896 | Truncated |
| §102 initial 3 | nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free | 6896 | Truncated |
| §103 initial 1–3 | nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free | 8179 each | All truncated |
| §102 follow-up | nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free | 6027 | Passed validation in 53.656 s, insufficient evidence in evaluated passages |
| §103 follow-up | Unknown | Unknown | Stopped locally after over five minutes without a response. No assessment or cost metadata available. |

All initial requests reached the 4096 completion-token limit. The two new
workflows now request up to 8192 tokens with concise explanations and one
transport attempt per generation. Existing RAG and eligibility defaults remain
unchanged. The §102 follow-up needed no correction. Initial per-attempt latency
was not recorded. All initial requests and the §102 follow-up reported zero cost.
The follow-up changed both prompt and budget, so this pilot cannot isolate the
effect of either change.

### Step 44 follow-up — bounded §103 generation

The HTTP read timeout alone allowed the initial experiment to wait for over
five minutes. The default §103 client now runs each generation in a separate
Python process. The initial request and optional JSON correction share 120
seconds measured by a monotonic clock. The parent terminates a stalled local
worker and returns an unassessed result. Cleanup may add a small delay.
The deadline covers model calls after retrieval. It cannot guarantee that
the provider stopped inference or that an interrupted request incurred no cost.
No automatic retry follows a timeout. Injected test clients bypass the worker.

The compact §103 prompt defines one response row once, labels the primary and
secondary references and preserves every provisional element and retrieved
excerpt. Retrieval scores, file names and digests stay in the local packet.
This keeps the same validation rules without adding a separate generation
for each factor. Splitting the work across calls remains an untested alternative.

Run `python evaluate_validity.py --only-103` for local retrieval or explicitly
add `--live` to submit the public example to OpenRouter. A successful response
only establishes that the structural and quotation checks passed.

The bounded rerun used the same Claim 1 pair, five elements, eight technical
passages and two guidance excerpts. OpenRouter returned
`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`. The first response
passed validation in 107.519 seconds including worker overhead. The model
reported **Incomplete evidence or combination rationale**. No correction was
needed. Usage was 2,072 input and 6,174 completion tokens (3,929 reasoning),
8,246 total, reported cost zero. Input fell from 4,083 tokens in the initial
pilot to 2,072. One successful trial cannot establish a reliability rate or
attribute the improvement to prompt compression alone. The summary CLI did
not retain the full response for independent review.

The regression suite passed 275 tests in 82.24 seconds including simulated
stalls, deadline sharing, Unicode transport and evidence preservation.

No independent expert relevance labels or claim charts were obtained.
Retrieval accuracy, unsupported assertion rates, false negatives, semantic
grounding and legal accuracy remain unmeasured. Software tests check behavior
and provenance only. No commit or publication is part of these experiments.
