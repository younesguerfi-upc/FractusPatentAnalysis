# FRACTUS — AI-Assisted Patent Analysis System

## 1. Project Overview

This project is developed in the context of the FRACTUS Challenge, as part of the Master's degree in Artificial Intelligence for the Connected Industry (AI4CI) at Universitat Politècnica de Catalunya (UPC).

The main objective is to develop an AI-assisted system capable of retrieving, organizing and analyzing patent information to support future patent validity assessment.

The current implementation focuses on three initial development tasks:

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
| Future phase | Legal knowledge integration (MPEP §101) | Planned |
| Future phase | Patent validity assessment | Planned |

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

### Initialize the Database

`python init_database.py`

### Import the Patent Dataset

`python import_database.py`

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

### Evaluate Patent RAG

`python evaluate_rag.py` (retrieval metrics; labels are unreviewed, so results are preliminary)

`python evaluate_rag.py --generation --save results/rag_eval.json` (uses the API)

Design, safeguards and preliminary results: `docs/RAG_EVALUATION.md`.

### Streamlit Interface

Initialize and import the database first (`python init_database.py`, `python import_database.py`), then run from the repository root:

`python -m streamlit run app.py`

The app opens at http://localhost:8501 with tabs for Overview, Patent Explorer, Claims, Data Quality, Prior Art, Patent RAG and Export. Retrieval runs locally. The LLM is called only when you click "Analyze with LLM" or "Ask", and needs `OPENROUTER_API_KEY` in `.env`. Results stay in the browser session, so ordinary page reruns do not repeat LLM calls. Exports never include credentials. After changing `.env`, restart the app.

UI helper logic (no Streamlit needed) is tested in `tests/test_ui_helpers.py`.

## 12. Automated Testing

The system currently contains 105 automated test cases.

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

All 105 tests passed during local development.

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
- The system does not currently perform automated legal patent validity assessment.

## 15. Future Development

The next development phase will investigate:

- Integration of the Manual of Patent Examining Procedure (MPEP).
- Semantic search and document embeddings.
- Retrieval-Augmented Generation (RAG).
- Automated prior-art comparison.
- Claim-to-evidence mapping.
- Evidence-based legal reasoning.
- Patent eligibility analysis under 35 U.S.C. §101.
- Novelty analysis under 35 U.S.C. §102.
- Nonobviousness analysis under 35 U.S.C. §103.
- Extended experimental evaluation.
- Interactive user interface.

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