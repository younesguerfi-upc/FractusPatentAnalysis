# FRACTUS — AI-Assisted Patent Analysis System

## Preliminary evidence review

Run `python -m streamlit run app.py` from the project root to load the dashboard theme.
Start on **Home** for shortcuts and collection statistics. Open **Library** for patents,
claims, prior art and data quality. Under **Analysis**, choose **Evidence search**,
**§101 Eligibility**, **§102 Novelty** or **§103 Obviousness**.
Preview local passages first. The separate analysis button sends selected public
excerpts through OpenRouter. Under **Reports**, **Research overview** compares session findings
and provides a JSON export. Explicit coverage measures reported evidence only.

Enable **Expanded RF dataset** in the sidebar for 24 documents, 462 claims and
390 dependency links. The original four-document database remains available.
See [evaluation and reproduction instructions](docs/VALIDITY_EVALUATION.md)
and [novelty architecture](docs/NOVELTY_ANALYSIS.md).

Run `python evaluate_validity.py --expanded` for the offline collection check.
It compares SQLite with the local source documents and evaluates every target
claim against its linked references. The [saved report](docs/collection_review.json)
lists empty element searches and comparisons that require manual review.

## 1. Project Overview

This project is developed in the context of the FRACTUS Challenge, as part of the Master's degree in Artificial Intelligence for the Connected Industry (AI4CI) at Universitat Politècnica de Catalunya (UPC).

The main objective is to develop an AI-assisted system capable of retrieving, organizing and analyzing patent information to support future patent validity assessment.

The initial development tasks were:

- Automatic patent collection and claim extraction.
- Structured database development.
- Large Language Model integration for technical claim analysis.

## 2. Project Status

| Task | Description | Status |
|---|---|---|
| Task 1 | Patent collection and preprocessing | Completed |
| Task 2 | SQLite database and information retrieval | Completed |
| Task 3 | LLM integration and structured analysis | Implemented and tested |
| RAG Task 1 | Patent RAG: claim-to-prior-art retrieval with cited LLM answers | Implemented; evaluation preliminary (see docs/RAG_EVALUATION.md) |
| MPEP Task 2 | Preliminary MPEP §2106 (Alice/Mayo) eligibility reading with cited excerpts | Research prototype; mocked tests only so far |
| §102 | Single-publication evidence and arrangement review | Research prototype |
| §103 | Selected reference pair and combination reasoning | Research prototype |
| RF expansion | Four additional targets and sixteen citations | Optional local dataset |

## 3. Main Features

- Automatic patent retrieval from Google Patents.
- Patent metadata and abstract extraction.
- Automatic claim extraction and preprocessing.
- Preliminary independent and dependent claim classification.
- Direct and indirect claim dependency identification.
- Structured JSON data storage.
- SQLite relational database.
- Keyword-based patent claim retrieval.
- Recursive claim dependency retrieval.
- OpenRouter free LLM integration.
- Evidence-based prompt construction.
- Textual and structured JSON claim analysis.
- Automatic retries for empty or incomplete LLM responses.
- Deterministic JSON response validation.
- Automated software testing using pytest.

## 4. Dataset

The initial dataset consists of one target patent and three prior-art documents.

| Patent ID | Category | Claims |
|---|---|---:|
| US9692528B2 | Target patent | 20 |
| US20090232251A1 | Prior art | 16 |
| US20100158088A1 | Prior art | 16 |
| US20100248641A1 | Prior art | 9 |
| Total | 4 documents | 61 |

### Dataset Statistics

- Total patent documents: 4
- Target patents: 1
- Prior-art documents: 3
- Total claims: 61
- Independent claim candidates: 11
- Claims containing references: 50
- Stored claim dependency relationships: 50

Claim classification is based on explicit textual references and should be considered preliminary rather than a definitive legal classification.

## 5. System Architecture

The implemented system follows a modular architecture.

Google Patents → Patent Loader → Claim Analyzer → JSON Storage → SQLite Database → Patent AI Analyzer → Prompt Builder → OpenRouter LLM → Response Validator → Structured Analysis.

Each component has a specific responsibility, allowing the system to be maintained, tested and extended independently.

## 6. Database Design

The SQLite database contains three main tables.

| Table | Description |
|---|---|
| patents | Patent metadata and abstracts |
| claims | Patent claim texts and preliminary classifications |
| claim_dependencies | Relationships between referencing and referenced claims |

The database supports patent retrieval, claim retrieval, keyword search, direct dependencies, recursive dependencies and complete claim context generation.

## 7. LLM Integration

The system uses OpenRouter through its free model router.

The LLM receives the selected patent claim together with its complete dependency context and structured analysis instructions.

### Current Configuration

| Parameter | Value |
|---|---|
| Provider | OpenRouter |
| Router | openrouter/free |
| Temperature | 0.1 |
| Maximum completion tokens | 4096 |
| Request timeout | 120 seconds |
| Maximum attempts | 3 |
| Retry delay | 3 seconds |

The actual LLM model may vary depending on availability.

### Structured Analysis

The generated analysis contains five main fields:

- technical_summary
- technical_features
- introduced_features
- inherited_features
- missing_information

The response validator checks JSON structure, required fields, data types and basic claim dependency consistency.

## 8. Technologies

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| Requests | HTTP communication |
| BeautifulSoup | Patent information extraction |
| SQLite | Relational database |
| JSON | Structured data storage |
| Python-dotenv | Environment configuration |
| OpenRouter | LLM integration |
| Pytest | Automated testing |
| Git and GitHub | Version control |
| PyCharm | Development environment |

## 9. Installation

Clone the repository:

`git clone https://github.com/younesguerfi-upc/FractusPatentAnalysis.git`

`cd FractusPatentAnalysis`

Create a Python virtual environment:

`python -m venv .venv`

Activate the environment on Windows:

`.\.venv\Scripts\Activate.ps1`

Install dependencies:

`python -m pip install -r requirements.txt`

## 10. API Configuration

Create a local `.env` file containing the following environment variables:

`OPENROUTER_API_KEY=your_api_key_here`

`OPENROUTER_MODEL=openrouter/free`

A valid OpenRouter API key is required for live LLM analysis.

The `.env` file must never be committed to GitHub.

## 11. Running the Application

### Collect a Target Patent

`python main.py`

### Collect Prior-Art Documents

`python collect_prior_art.py`

### Prepare the Database

Start Streamlit to bootstrap a missing database from the bundled JSON files. The manual CLI commands `python init_database.py` and `python import_database.py` are available for standalone use.

### Test Database Queries

`python query_database.py`

### Test Claim Dependencies

`python query_dependencies.py`

### Test the LLM Connection

`python test_llm_connection.py`

### Test Database and LLM Integration

`python test_llm_database.py`

### Perform Textual Patent Analysis

`python analyze_patent.py`

### Perform Structured Patent Analysis

`python test_structured_analysis.py`

Example input:

- Patent ID: US9692528B2
- Claim number: 16

### Patent RAG (claim-to-prior-art evidence with citations)

`python rag_analyze.py --claim 1 --retrieval-only` (no API key needed)

`python rag_analyze.py --claim 16 --save results/rag_claim16.json`

`python rag_analyze.py --question "How is a loop switch used in test mode?"`

### Preliminary MPEP §2106 Eligibility Analysis (Alice/Mayo)

`python mpep_analyze.py --claim 1 --retrieval-only` (no API key needed; the LLM is not called)

`python mpep_analyze.py --claim 1 --save results/mpep_claim1.json` (uses the OpenRouter API)

`python mpep_analyze.py --patent US9692528B2 --claim 16 --top-k 2`

How it works (`src/mpep_eligibility.py`):

1. The selected claim and the claims it depends on are read from SQLite (`PatentDatabase.get_claim_context`).
2. `MPEPRetriever` runs one fixed query per step (Step 1, Step 2A Prong One, Step 2A Prong Two, Step 2B) plus one query with the claim text. Only MPEP §2106 passages are kept. They are numbered `M1..Mn`, and each keeps its subsection (for example `2106.04(d)`) when a numbered heading identifies it reliably. Otherwise the subsection is `null`.
3. The LLM gets the claim text and the numbered excerpts. Both are marked as untrusted data, and the excerpts are the only legal guidance it may use. It must return JSON with a status for each step: `applicable`, `not_applicable` or `insufficient_information`. An applicable step also needs a preliminary indication and at least one `M` citation.
4. The answer is validated. Exact fields are required, enum values and citation ids are checked, duplicate ids are rejected, and the step order is enforced (Prong One is reached only if Step 1 finds a statutory category, Prong Two only if a judicial exception is recited, Step 2B only if it is not integrated). Every `[Mx]` written in an explanation must also appear in that step's `mpep_source_ids`. Citations are never added automatically.
5. If validation fails, the model gets one correction request (`MAX_REPAIR_ATTEMPTS = 1`). The request contains its previous answer and the exact validation error, and it tells the model to either list the excerpt it relies on or switch the step to `insufficient_information` rather than add a citation. The schema is not relaxed. The result's `llm_calls` lists each call, and a warning notes when an answer passed only after a correction. At most 2 `LLMClient` calls are made per analysis (each can retry empty or truncated output internally).
6. The code, not the LLM, writes a one-line "preliminary pathway" summary (for example, "Ended at Step 2A Prong One: no judicial exception recited"). Wording such as "eligible" or "patentable" in the LLM text is flagged as a warning for human review.

If no §2106 excerpt is retrieved, the LLM is not called and every step is reported as `insufficient_information`.

Failure types and CLI exit codes:

| Exit code | Meaning |
|---|---|
| 0 | Success |
| 1 | Input or retrieval error (for example, unknown patent or claim, or missing API key) |
| 2 | Validation failure: the LLM answered, but its JSON was rejected, including after the correction request. The last raw answer is printed. |
| 3 | Generation failure: no usable LLM output (HTTP or network error, empty or truncated output such as `finish_reason: length` from a reasoning model, or filtered content). JSON validation was not reached, and no correction request is sent. |

Assumptions and limitations:

- Research prototype only. Its output is not a legal opinion and not an eligibility determination.
- Guidance is limited to the locally stored MPEP §2106 page (`data/mpep/2106.html`, revision as downloaded). Case law, USPTO examples and later guidance updates are not included.
- Retrieval is lexical (TF-IDF) with fixed queries, so relevant passages can be missed.
- The streamlined analysis (MPEP 2106.06) is not modelled.
- Passing citation validation only means the cited ids exist in the retrieved set. It does not show that an excerpt supports the statement (groundedness is not verified) or that the analysis is legally correct.
- Only the claim text is analysed. The specification, prosecution history and claim construction are not available.
- Free OpenRouter models vary in quality. Small reasoning models can use all 4096 completion tokens on reasoning (generation failure), and the long prompt makes this more likely. The automated tests use mocked LLM responses only, and no real LLM evaluation has been performed yet.

### Evaluate Patent RAG

`python evaluate_rag.py` (retrieval metrics; labels are unreviewed, so results are preliminary)

`python evaluate_rag.py --generation --save results/rag_eval.json` (uses the API)

Design, safeguards and preliminary results: `docs/RAG_EVALUATION.md`.

### FRACTUS Patent Intelligence Dashboard (Streamlit)

From the repository root, install the dependencies and launch the app.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. The dashboard follows Streamlit's light or dark theme.

If `database/fractus.db` is missing, Streamlit builds it from the four bundled JSON files in `data/patents` and `data/prior_art`. It verifies 4 patents, 61 claims, and 50 claim dependencies before publishing the database. Existing databases are checked against the same table and row counts. If validation fails, restore a complete copy or move the database aside before restarting Streamlit. If a bundled JSON file is missing, restore the file named in the startup message and rerun the app.

- **Home** shows four collection totals and charts comparing detected claim types across publications. Open **More statistics and data quality** for the two claim-type totals, dependency distribution, most referenced claims and quality checks.
- **Patent Dataset Insights** reports claims divided by patents, stored dependency records divided by claims (including claims with zero parents), dependent claims divided by all claims, and the patent IDs tied for the most claims. Claim-based averages and percentages are omitted when there are no claims. Data-quality bars count one passed, failed, or unavailable outcome per patent per check, using SQLite and source JSON validation records.
- **Claims** keeps the layered dependency graph and the claim details panel. Click a node or use the selector to inspect claim text, direct parents, and the full dependency chain. Hover for the claim type and direct parent and dependent counts. A gold outline marks the selected claim and gold lines mark its direct relationships. Scroll to zoom, drag to pan, and use **Reset graph view** to restore the viewport while keeping the selected claim.
- **Patent RAG** shows a source-only evidence heatmap. Hover for passage details, citation or retrieval context, and element-query TF-IDF similarity when recorded. Click a status in the legend to emphasize it. Where multiple source patents are available, **Filter sources by patent** narrows the heatmap and the ranked relevance chart together. Relevance uses the best TF-IDF similarity for each passage across the retrieval queries. The coverage table counts distinct retrieved source IDs per element.
- **Evidence status by element** shows counts for explicit support, partial support, not found, and not evaluated across the full RAG result. Only cited source cells inherit explicit or partial judgments from validated model output. Uncited pairs and retrieval-only results remain unevaluated. “Not found” is an element-level judgment limited to the retrieved set. Similarity scores measure text relevance and do not establish legal support or confidence.
- **MPEP §101 Analysis** shows the four Alice/Mayo stages in order, with a summary of the model-reported stage statuses. Expand each stage for its explanation and citation references, and open the retrieved excerpts by source ID. The workflow retains the uncertainty information and legal disclaimer.

In **Analysis → §101 Eligibility**, the two actions are:

- **Retrieve MPEP Guidance** searches the local MPEP §2106 corpus. You can inspect numbered excerpts, section and subsection numbers where available, relevance scores, and source links. This action needs no API key.
- **Analyze with LLM** performs its own retrieval and sends the claim context and excerpts to OpenRouter. It requires `OPENROUTER_API_KEY` in `.env` and runs only when clicked. Review the preliminary Alice/Mayo steps, citations, uncertainty, and any correction history. **Download MPEP analysis JSON** exports the returned result with credential redaction after the action completes successfully.

The tab keeps the latest result of each action during the Streamlit session and shows it when its patent and claim are selected. Reruns and selection changes do not repeat LLM calls. Restart the app after changing `.env`.

The MPEP tab is a research aid and provides no legal opinion or eligibility determination. It uses a local copy of §2106 and lexical retrieval, which may miss relevant guidance. The model sees claims and their dependencies without the specification or prosecution history. Citation validation checks excerpt IDs and leaves substantive groundedness for human review.

The existing Overview, Patent Explorer, Claims, Data Quality, Prior Art, Patent RAG, and Export tabs remain available. Dashboard helpers and UI flows are tested in `tests/test_dashboard.py`. Streamlit tests use local data and fake LLM responses.

## 12. Automated Testing

The table below is the Task 3 snapshot (105 tests). The full suite also covers RAG, UI helpers, MPEP retrieval and eligibility validation, and the MPEP Streamlit tab.

| Component | Tests | Passed |
|---|---:|---:|
| Patent Loader | 3 | 3 |
| Claim Analyzer | 7 | 7 |
| Patent Storage | 4 | 4 |
| Dataset Validation | 4 | 4 |
| Patent Database | 18 | 18 |
| Real Database | 9 | 9 |
| Response Validator | 15 | 15 |
| Prompt Builder | 13 | 13 |
| LLM Client | 14 | 14 |
| Patent AI Analyzer | 18 | 18 |
| Total | 105 | 105 |

Before running the complete test suite on a fresh installation, initialize and import the database.

`python import_database.py`

Run all automated tests:

`python -m pytest tests/ -v`

With `uv`, without creating a project environment:

`uv run --no-project --python 3.12 --with-requirements requirements.txt python -m pytest tests/ -v`

The original 105-test snapshot is historical. The latest full regression run passed 286 tests.

Mocked LLM responses are used for automated testing without consuming external API quota.

## 13. Experimental Evaluation

Two structured analysis experiments were performed using patent US9692528B2.

| Metric | Claim 14 | Claim 16 |
|---|---:|---:|
| Claim type | Independent | Dependent |
| Context claims | 1 | 3 |
| API attempts | 2 | 2 |
| Introduced features listed | 9 | 5 |
| Inherited features listed | 0 | 9 |
| Total tokens across attempts | 8,214 | 9,657 |
| Reported API cost | $0 | $0 |
| JSON validation | Passed | Passed |

Both experiments successfully generated structured responses after an automatic retry.

The total reported token consumption was 17,871 tokens, with zero reported API cost.

Additional evaluation details are available in `docs/EVALUATION.md`.

## 14. Current Limitations

- The initial dataset contains only four patent documents.
- Claim classification relies on textual references.
- Patent extraction depends on the Google Patents HTML structure.
- Free LLM availability and response quality may vary.
- Some reasoning models may exhaust their completion token budget.
- HTTP errors and network timeouts are not automatically retried.
- Response validation does not guarantee factual or legal correctness.
- Token usage returned by the application covers the successful attempt rather than all attempts.
- The §101, §102 and §103 modules provide preliminary research findings requiring human review.

## 15. Future Development

Further research priorities include:

- Verification and versioning of local MPEP guidance.
- Semantic search and document embeddings.
- Expert review of RAG evidence, claim mappings and preliminary §101, §102 and §103 assessments.
- Extended experimental evaluation.
- Interactive review of ambiguous dependency paths.

## 16. References

- Google Patents: https://patents.google.com/
- OpenRouter: https://openrouter.ai/
- OpenRouter Free Router: https://openrouter.ai/openrouter/free
- USPTO MPEP: https://www.uspto.gov/web/offices/pac/mpep/
- SQLite: https://www.sqlite.org/
- Pytest: https://docs.pytest.org/

## 17. Academic Context

FRACTUS Challenge

Master's degree in Artificial Intelligence for the Connected Industry (AI4CI)

Universitat Politècnica de Catalunya (UPC)

Academic Year 2026–2027

This project is an academic research prototype. Its generated analyses are intended to support technical patent investigation and do not constitute professional legal opinions.
