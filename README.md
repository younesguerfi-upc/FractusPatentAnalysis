
# FRACTUS Challenge – AI-Assisted Patent Analysis

## 1. Project Overview

This project is developed as part of the FRACTUS Challenge within the Master's program in Artificial Intelligence for the Connected Industry (AI4CI) at Universitat Politècnica de Catalunya (UPC).

The main objective is to develop an AI-assisted system capable of collecting, processing, storing and analyzing US patent documents.

The long-term goal is to support patent validity analysis based on three legal criteria:

- 35 U.S.C. §101 – Patent eligibility
- 35 U.S.C. §102 – Novelty
- 35 U.S.C. §103 – Non-obviousness

The system aims to combine structured patent data, information retrieval and Large Language Models (LLMs) to provide evidence-based patent analysis.

## 2. Project Status

The project is currently under development.

| Task | Description | Status |
|---|---|---|
| Task 1 | Patent collection and processing | Completed |
| Task 2 | Database development and retrieval | Completed |
| Task 3 | Large Language Model integration | Upcoming |
| Future work | Legal knowledge integration and RAG | Planned |
| Future work | Patent validity analysis | Planned |
| Future work | User interface and evaluation | Planned |

## 3. Implemented Features

### Task 1 – Patent Collection and Processing

- Automatic patent retrieval from Google Patents.
- Extraction of patent metadata and abstracts.
- Automatic extraction of patent claims.
- Preliminary classification of independent and dependent claims.
- Identification of claim references.
- Validation of extracted patent data.
- Structured JSON storage.
- Collection of prior-art documents.

### Task 2 – Database Development

- SQLite relational database.
- Automatic database initialization.
- Import of patent documents from JSON files.
- Storage of patent metadata and claims.
- Management of claim dependency relationships.
- Patent and claim retrieval.
- Keyword-based claim search.
- Prior-art retrieval.
- Recursive claim dependency retrieval.
- Complete claim context reconstruction.
- Database integrity validation.
- Duplicate prevention during repeated imports.

### Task 3 – LLM Integration (Upcoming)

- Integration with the OpenRouter API.
- Selection and testing of free LLMs.
- Connection between the LLM and the patent database.
- Prompt engineering for patent analysis.
- Structured AI-generated responses.
- Evaluation of response accuracy and reliability.

## 4. Dataset

The initial dataset contains one target patent and three prior-art documents.

| Patent ID | Category | Claims |
|---|---|---:|
| US9692528B2 | Target patent | 20 |
| US20090232251A1 | Prior art | 16 |
| US20100158088A1 | Prior art | 16 |
| US20100248641A1 | Prior art | 9 |
| Total | 4 documents | 61 |

### Dataset Statistics

| Metric | Value |
|---|---:|
| Total patent documents | 4 |
| Target patents | 1 |
| Prior-art documents | 3 |
| Extracted claims | 61 |
| Preliminary independent claims | 11 |
| Claims containing references | 50 |
| Stored claim relationships | 50 |

### Target Patent

- Patent ID: US9692528B2
- Title: Device, terminal, method and storage medium for improving radio frequency link receiving and transmitting performance
- Assignee: ZTE Corporation
- Priority date: December 26, 2013
- Publication date: June 27, 2017
- Number of claims: 20

Source: https://patents.google.com/patent/US9692528B2/en

## 5. System Architecture

The current implementation follows a modular architecture.

```mermaid
flowchart TD
    A[Google Patents] --> B[Patent Loader]
    B --> C[Claim Analyzer]
    C --> D[JSON Storage]
    D --> E[SQLite Database]
    E --> F[Patent and Claim Retrieval]
    F --> G[Claim Context Reconstruction]
    G -. Planned .-> H[LLM Integration]
    H -. Planned .-> I[AI-Assisted Patent Analysis]
```

The first two tasks establish the data collection and retrieval foundation required for future AI integration.

## 6. Database Architecture

The SQLite database contains three main tables:

- patents: stores patent metadata and abstracts.
- claims: stores patent claims and preliminary claim classifications.
- claim_dependencies: stores relationships between claims.

```mermaid
erDiagram
    PATENTS ||--o{ CLAIMS : contains
    CLAIMS ||--o{ CLAIM_DEPENDENCIES : references
    CLAIMS ||--o{ CLAIM_DEPENDENCIES : referenced_by

    PATENTS {
        TEXT patent_id PK
        TEXT title
        TEXT abstract
        TEXT assignee
        TEXT inventors
        TEXT priority_date
        TEXT filing_date
        TEXT publication_date
        TEXT source_url
        TEXT category
    }

    CLAIMS {
        INTEGER claim_id PK
        TEXT patent_id FK
        INTEGER claim_number
        TEXT raw_claim_text
        TEXT claim_text
        TEXT claim_type
    }

    CLAIM_DEPENDENCIES {
        INTEGER claim_id PK, FK
        INTEGER referenced_claim_id PK, FK
    }
```

### Claim Dependency Example

For patent US9692528B2:

```mermaid
flowchart LR
    A[Claim 16] --> B[Claim 15]
    B --> C[Claim 14]
```

When Claim 16 is selected, the system retrieves Claims 14 and 15 together with Claim 16.

This provides additional technical context for future LLM-based analysis.

## 7. Project Structure

```text
FractusPatentAnalysis/
│
├── data/
│   ├── patents/
│   │   └── US9692528B2.json
│   └── prior_art/
│       ├── US20090232251A1.json
│       ├── US20100158088A1.json
│       └── US20100248641A1.json
│
├── database/
│   └── fractus.db
│
├── src/
│   ├── __init__.py
│   ├── patent_loader.py
│   ├── claim_analyzer.py
│   ├── patent_storage.py
│   └── patent_database.py
│
├── tests/
│   ├── test_patent_loader.py
│   ├── test_claim_analyzer.py
│   ├── test_patent_storage.py
│   ├── test_dataset.py
│   ├── test_patent_database.py
│   └── test_real_database.py
│
├── main.py
├── collect_prior_art.py
├── init_database.py
├── import_database.py
├── query_database.py
├── query_dependencies.py
├── requirements.txt
├── .gitignore
└── README.md
```

The SQLite database is generated locally and is not included in the GitHub repository.

## 8. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| Requests | HTTP requests and patent retrieval |
| BeautifulSoup | HTML parsing and data extraction |
| JSON | Structured patent data storage |
| SQLite | Relational database |
| Pytest | Automated testing |
| PyCharm | Development environment |
| Git and GitHub | Version control |
| OpenRouter | Planned LLM integration |

## 9. Installation

### Prerequisites

- Python 3.12
- Git
- Access to the GitHub repository

### Clone the repository

```bash
git clone https://github.com/younesguerfi-upc/FractusPatentAnalysis.git
cd FractusPatentAnalysis
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## 10. Running the Project

### Retrieve a patent

```bash
python main.py
```

Enter a US patent identifier when requested.

Example:

```text
US9692528B2
```

### Collect prior-art documents

```bash
python collect_prior_art.py
```

### Initialize the database

```bash
python init_database.py
```

### Import patent data

```bash
python import_database.py
```

Expected database statistics:

```text
Patents: 4
Claims: 61
Claim dependencies: 50
```

### Test database queries

```bash
python query_database.py
```

### Test claim dependency retrieval

```bash
python query_dependencies.py
```

## 11. Testing and Validation

The project includes automated tests covering patent processing, data storage, database operations and data integrity.

Before running the complete test suite, initialize and populate the database:

```bash
python import_database.py
```

Run all tests:

```bash
python -m pytest tests/ -v
```

### Latest Test Results

| Test Module | Passed Tests |
|---|---:|
| Patent loader | 3 |
| Claim analyzer | 7 |
| Patent storage | 4 |
| Dataset validation | 4 |
| Patent database | 18 |
| Real database validation | 9 |
| Total | 45 |

Latest recorded result:

```text
45 passed in 2.23s
```

All 45 tests passed during the latest validation.

The tests cover:

- Patent metadata extraction.
- Claim extraction and classification.
- JSON storage and retrieval.
- Database creation and initialization.
- Duplicate prevention.
- Keyword-based search.
- Direct and recursive claim dependencies.
- Database integrity.
- Consistency between JSON files and database records.
- Invalid data and error handling.

## 12. Future Development

The next development phase will focus on LLM integration.

- [x] Project initialization
- [x] Patent retrieval
- [x] Claim extraction
- [x] Claim reference identification
- [x] JSON storage
- [x] Prior-art collection
- [x] SQLite database implementation
- [x] Patent and claim retrieval
- [x] Recursive dependency retrieval
- [x] Automated testing
- [x] Initial GitHub commit
- [ ] OpenRouter API integration
- [ ] Free LLM evaluation
- [ ] Prompt engineering
- [ ] AI-assisted claim analysis
- [ ] Structured LLM responses
- [ ] MPEP legal knowledge integration
- [ ] Semantic information retrieval
- [ ] Retrieval-Augmented Generation (RAG)
- [ ] Patent eligibility analysis (§101)
- [ ] Novelty analysis (§102)
- [ ] Non-obviousness analysis (§103)
- [ ] System evaluation
- [ ] User interface

## 13. Current Limitations

- The dataset is currently limited to four patent documents.
- Claim classification is based on textual claim references and is preliminary.
- Extracted claim text has not yet been independently verified against official patent documents.
- Information retrieval currently relies on SQL queries and keyword matching.
- LLM integration has not yet been implemented.
- Legal reasoning and patent validity assessment are planned for future development.
- Passing automated tests does not establish legal accuracy or complete code coverage.

## 14. References

- Google Patents: https://patents.google.com/
- United States Patent and Trademark Office: https://www.uspto.gov/
- Manual of Patent Examining Procedure: https://www.uspto.gov/web/offices/pac/mpep/
- SQLite Documentation: https://www.sqlite.org/docs.html
- Python Documentation: https://docs.python.org/3/
- Pytest Documentation: https://docs.pytest.org/
- OpenRouter: https://openrouter.ai/
- OpenRouter Free Models: https://openrouter.ai/openrouter/free

## 15. Academic Context

- Project: FRACTUS Challenge
- University: Universitat Politècnica de Catalunya (UPC)
- Master's program: Artificial Intelligence for the Connected Industry (AI4CI)
- Development status: Work in progress

This project is an academic research prototype intended to support patent analysis. It is not a substitute for professional legal assessment.
