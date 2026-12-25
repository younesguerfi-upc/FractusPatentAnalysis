"""Small, Streamlit-free helpers used by app.py.

Kept separate from the UI so they can be unit-tested without starting
Streamlit. Nothing here calls the LLM or changes the RAG logic.
"""

import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import requests

from src.database_bootstrap import EXPECTED_COUNTS
from src.mpep_eligibility import EligibilityGenerationError, EligibilityValidationError
from src.patent_rag import RAGValidationError


TARGET_PATENT_ID = "US9692528B2"

# Environment variable names that may hold credentials.
SECRET_NAME_PATTERN = re.compile(
    r"(api[_-]?key|token|secret|password|authorization|credential)",
    re.IGNORECASE,
)

# Token-looking strings (e.g. OpenRouter "sk-or-v1-..." or "Bearer ...").
SECRET_VALUE_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9_\-\.]{8,})"
)

REDACTED = "[REDACTED]"

EXTRACTION_FIELDS = ("status", "page", "verified_text", "confidence")


# ----------------------------------------------
# Secrets
# ----------------------------------------------

def secret_values(environ=None) -> list[str]:
    """Values of environment variables whose name looks like a secret."""

    environ = os.environ if environ is None else environ
    return [
        value
        for name, value in environ.items()
        if SECRET_NAME_PATTERN.search(name) and value and len(value) >= 8
    ]


def redact(text, environ=None) -> str:
    """Remove secret values and token-looking strings from text."""

    text = str(text)
    for value in secret_values(environ):
        text = text.replace(value, REDACTED)
    return SECRET_VALUE_PATTERN.sub(REDACTED, text)


def sanitize_for_export(value, environ=None):
    """Deep copy that drops secret-named keys and redacts strings."""

    if isinstance(value, dict):
        return {
            str(key): sanitize_for_export(item, environ)
            for key, item in value.items()
            if not SECRET_NAME_PATTERN.search(str(key))
        }
    if isinstance(value, (list, tuple, set)):
        return [sanitize_for_export(item, environ) for item in value]
    if isinstance(value, str):
        return redact(value, environ)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return redact(str(value), environ)


def to_export_json(value, environ=None) -> str:
    return json.dumps(
        sanitize_for_export(value, environ), indent=2, ensure_ascii=False
    )


def safe_mpep_result(result):
    """Keep validation outcomes without diagnostics derived from rejected text."""

    safe = sanitize_for_export(result)
    for call in safe["llm_calls"]:
        if (call["validation"] or "").startswith("FAILED:"):
            call["validation"] = "FAILED"
    safe["warnings"] = [
        warning.split(" First error:", 1)[0] for warning in safe["warnings"]
    ]
    return safe


# ----------------------------------------------
# Errors
# ----------------------------------------------

def friendly_error(error, environ=None) -> str:
    """A short, secret-free description of an exception for the UI."""

    if isinstance(error, RAGValidationError):
        return (
            "The LLM answered, but its output failed validation and was "
            f"not accepted. {redact(error, environ)}"
        )
    if isinstance(error, requests.Timeout):
        return "The LLM request timed out. Please try again later."
    if isinstance(error, requests.ConnectionError):
        return (
            "Network error: the LLM service could not be reached. "
            "Check your internet connection."
        )
    if isinstance(error, requests.HTTPError):
        status = getattr(error.response, "status_code", None)
        hint = (
            " Check that the API key in .env is valid."
            if status in (401, 403) else ""
        )
        return f"The LLM service returned HTTP {status}.{hint}"
    if isinstance(error, requests.RequestException):
        return "The LLM request failed (network/HTTP error)."
    if isinstance(error, ModuleNotFoundError):
        return (
            f"Missing Python dependency: {error.name}. Run "
            "`python -m pip install -r requirements.txt`."
        )
    if isinstance(error, FileNotFoundError):
        name = Path(str(error.filename or error)).name
        return f"Required data file not found: {redact(name, environ)}"
    if isinstance(error, sqlite3.Error):
        return f"Database error: {redact(error, environ)}"
    if isinstance(error, ValueError):
        return redact(error, environ)
    return f"Unexpected error ({type(error).__name__}): {redact(error, environ)}"


def mpep_error(error) -> str:
    """Describe MPEP failures without exposing provider or validator details."""

    if isinstance(error, EligibilityValidationError):
        return "The model response failed MPEP validation after the allowed correction."
    if isinstance(error, EligibilityGenerationError):
        cause = error.__cause__
        if isinstance(cause, ValueError) and str(cause) == "OpenRouter API key is missing.":
            return "Set OPENROUTER_API_KEY in .env to run LLM analysis."
        if isinstance(cause, requests.RequestException) and not isinstance(
            cause, requests.exceptions.InvalidJSONError
        ):
            return friendly_error(cause)
        return "The LLM could not generate a usable response. Please try again."
    if isinstance(error, sqlite3.Error):
        return "The patent database could not be read."
    if isinstance(error, requests.RequestException):
        return friendly_error(error)
    if isinstance(error, ValueError):
        return "Check that the selected patent, claim text, and local MPEP guidance are available."
    return "MPEP processing failed. The data or model response may be incomplete."


# ----------------------------------------------
# Database
# ----------------------------------------------

def database_problem(db_path, expected_counts=EXPECTED_COUNTS) -> str | None:
    """Check that the existing SQLite file contains the complete FRACTUS dataset."""
    path = Path(db_path)
    if not path.is_file():
        return (
            f"Database not found at {redact(path.name)}. "
            "Streamlit bootstraps a missing database from the bundled JSON files."
        )

    recovery = (
        "Restore a complete copy, or move the existing database aside and restart "
        "Streamlit to rebuild it from the bundled JSON files."
    )
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            tables = {
                row[0] for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            missing = [table for table in EXPECTED_COUNTS if table not in tables]
            if missing:
                return f"Missing required database tables: {', '.join(missing)}. {recovery}"

            counts_query = ", ".join(
                f'(SELECT COUNT(*) FROM "{table}")' for table in EXPECTED_COUNTS
            )
            actual = dict(zip(EXPECTED_COUNTS, conn.execute(f"SELECT {counts_query}").fetchone()))
    except (OSError, sqlite3.Error):
        return f"The FRACTUS database could not be read. {recovery}"

    if actual != expected_counts:
        details = ". ".join(
            f"{table} expected {expected}, found {actual[table]}"
            for table, expected in expected_counts.items()
        )
        return f"FRACTUS database counts do not match. {details}. {recovery}"

    return None


def default_index(options, preferred=TARGET_PATENT_ID) -> int:
    return options.index(preferred) if preferred in options else 0


def overview_rows(patents, claims_by_patent) -> list[dict]:
    rows = []
    for patent in patents:
        claims = claims_by_patent.get(patent["patent_id"], [])
        rows.append({
            "Patent": patent["patent_id"],
            "Category": patent.get("category"),
            "Title": patent.get("title"),
            "Assignee": patent.get("assignee"),
            "Priority date": patent.get("priority_date"),
            "Filing date": patent.get("filing_date"),
            "Publication date": patent.get("publication_date"),
            "Claims": len(claims),
            "Independent": sum(
                c.get("claim_type") == "independent" for c in claims
            ),
            "Dependent": sum(
                c.get("claim_type") == "dependent" for c in claims
            ),
        })
    return rows


def claim_label(claim) -> str:
    return f"Claim {claim['claim_number']} ({claim.get('claim_type', '?')})"


# ----------------------------------------------
# Data quality
# ----------------------------------------------

def load_source_json(data_dirs) -> dict:
    """patent_id -> parsed JSON for every patent JSON in data_dirs."""

    documents = {}
    for directory in data_dirs:
        for path in sorted(Path(directory).glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict) and data.get("patent_id"):
                data["_file"] = str(Path(directory).name + "/" + path.name)
                documents[data["patent_id"]] = data
    return documents


def quality_rows(patents, claims_by_patent, source_json) -> list[dict]:
    """Quality facts actually available: JSON validation + DB counts.

    Fields that the dataset does not record are reported as
    "not available" instead of being guessed.
    """

    rows = []
    for patent in patents:
        patent_id = patent["patent_id"]
        db_claims = claims_by_patent.get(patent_id, [])
        document = source_json.get(patent_id)
        validation = (document or {}).get("validation") or {}

        expected = validation.get("total_claims")
        missing_metadata = [
            field for field in (
                "title", "abstract", "assignee", "priority_date",
                "filing_date", "publication_date", "source_url",
            )
            if not patent.get(field)
        ]

        rows.append({
            "Patent": patent_id,
            "Source JSON": (document or {}).get("_file", "not available"),
            "Claims in DB": len(db_claims),
            "Claims in JSON validation": (
                expected if expected is not None else "not available"
            ),
            "DB matches JSON": (
                len(db_claims) == expected if expected is not None
                else "not available"
            ),
            "Expected count matches": _available(
                validation, "expected_count_matches"
            ),
            "Sequential numbering": _available(
                validation, "sequential_numbering"
            ),
            "Duplicate numbers": _available(validation, "duplicate_numbers"),
            "Empty claims": _count_available(validation, "empty_claims"),
            "Invalid dependencies": _count_available(
                validation, "invalid_dependencies"
            ),
            "Missing metadata": ", ".join(missing_metadata) or "none",
        })
    return rows


def _available(mapping, key):
    value = mapping.get(key)
    return "not available" if value is None else value


def _count_available(mapping, key):
    value = mapping.get(key)
    return len(value) if isinstance(value, list) else "not available"


def extraction_metadata_fields(source_json) -> list[str]:
    """Which per-claim extraction fields (page, OCR status, ...) exist."""

    present = set()
    for document in source_json.values():
        for claim in document.get("claims") or []:
            if isinstance(claim, dict):
                present.update(k for k in EXTRACTION_FIELDS if k in claim)
    return sorted(present)


# ----------------------------------------------
# Prior art / RAG display
# ----------------------------------------------

def passage_counts(passages) -> list[dict]:
    """Indexed passage counts per prior-art patent and section."""

    counts = {}
    for passage in passages:
        key = (passage.patent_id, passage.section)
        counts[key] = counts.get(key, 0) + 1
    return [
        {"Patent": patent, "Section": section, "Passages": count}
        for (patent, section), count in sorted(counts.items())
    ]


def source_rows(sources) -> list[dict]:
    rows = []
    for source in sources:
        rows.append({
            "Source": source["source_id"],
            "Patent": source["patent_id"],
            "Section": source["section"],
            "Claim": source.get("claim_number"),
            "Score": source.get("best_score"),
            "Extraction": source.get("extraction_status"),
            "Retrieved for": ", ".join(source.get("retrieved_for") or []),
        })
    return rows


def mapping_rows(element_mapping) -> list[dict]:
    return [
        {
            "Element": item["element_id"],
            "Support (LLM, unreviewed)": item["support"],
            "Sources": ", ".join(item["source_ids"]) or "-",
            "Lexical overlap": item.get("lexical_overlap"),
            "Explanation": item["explanation"],
        }
        for item in element_mapping
    ]


def is_stale(stored, patent_id, claim_number) -> bool:
    """True if a stored result belongs to a different selection."""

    return bool(stored) and (
        stored.get("patent_id"), stored.get("claim_number")
    ) != (patent_id, claim_number)
