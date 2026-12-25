# FRACTUS Patent Analysis System — Initial Evaluation

This historical evaluation predates the [expanded dataset and validity pilot](VALIDITY_EVALUATION.md).

## 1. Evaluation Objective

The objective of this evaluation is to assess the initial implementation of the patent collection, database management and LLM-assisted patent analysis pipeline.

## 2. Dataset

The current dataset contains four patent documents, including one target patent and three prior-art documents.

| Metric | Result |
|---|---:|
| Patent documents | 4 |
| Extracted claims | 61 |
| Independent claim candidates | 11 |
| Claims containing references | 50 |
| Stored dependency relationships | 50 |

The patent documents and their claim relationships are stored in a structured SQLite database.

## 3. Automated Software Testing

A total of 105 automated test cases were implemented using pytest.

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

All automated tests passed during local development.

Mocked API responses were used to test the LLM integration without consuming API quota.

## 4. LLM Experimental Results

Two structured analysis experiments were performed using patent US9692528B2.

Claim 14 was selected as an independent claim, while Claim 16 was selected as a dependent claim.

| Metric | Claim 14 | Claim 16 |
|---|---:|---:|
| Context claims | 1 | 3 |
| API attempts | 2 | 2 |
| Introduced features listed | 9 | 5 |
| Inherited features listed | 0 | 9 |
| Total tokens across attempts | 8,214 | 9,657 |
| Reported API cost | $0 | $0 |
| JSON validation | Passed | Passed |

Both experiments successfully generated structured JSON responses after an automatic retry.

The total token consumption was 17,871 tokens, with a reported API cost of zero.

## 5. Observed Challenges and Solutions

| Challenge | Implemented solution |
|---|---|
| Unstructured patent information | JSON and SQLite storage |
| Indirect claim dependencies | Recursive SQL queries |
| Unsupported inherited limitations | Strict dependency instructions |
| Empty LLM responses | Automatic retry mechanism |
| Token budget exhaustion | Increased token budget |
| Invalid JSON responses | Deterministic response validation |
| Software regressions | Automated testing |

## 6. Current Limitations

- The evaluation dataset contains only four patent documents.
- Only two structured LLM experiments were evaluated.
- Claim classification is based on explicit textual references.
- Automated tests verify software functionality rather than general LLM accuracy.
- Response validation does not guarantee complete factual or legal correctness.
- Token usage returned by the application covers only the successful API attempt.
- Legal knowledge integration, semantic retrieval and automated prior-art comparison remain future objectives.

## 7. Conclusion

The initial implementation demonstrates the feasibility of combining automated patent retrieval, relational database management and LLM-assisted technical claim analysis.

The three initial development tasks have been implemented and tested.

The system provides a functional foundation for the next development phase, which will focus on MPEP integration, Retrieval-Augmented Generation, prior-art comparison and AI-assisted patent validity assessment.
