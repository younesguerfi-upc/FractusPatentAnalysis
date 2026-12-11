
import json
import sqlite3
from types import SimpleNamespace

import pytest
import requests

from src.patent_rag import RAGValidationError
from src.ui_helpers import (
    REDACTED,
    database_problem,
    default_index,
    extraction_metadata_fields,
    friendly_error,
    is_stale,
    load_source_json,
    mapping_rows,
    overview_rows,
    passage_counts,
    quality_rows,
    redact,
    sanitize_for_export,
    source_rows,
    to_export_json,
)


ENV = {"OPENROUTER_API_KEY": "sk-or-v1-supersecretvalue", "HOME": "/home/x"}


# ==================================================
# Secrets
# ==================================================

def test_redact_removes_env_secret_and_token_patterns():
    text = "key=sk-or-v1-supersecretvalue header=Bearer abcdefghijkl"

    cleaned = redact(text, ENV)

    assert "supersecret" not in cleaned
    assert "abcdefghijkl" not in cleaned
    assert cleaned.count(REDACTED) == 2


def test_redact_keeps_non_secret_env_values():
    assert redact("path /home/x", ENV) == "path /home/x"


def test_export_drops_secret_keys_and_redacts_values():
    payload = {
        "api_key": "anything",
        "Authorization": "Bearer abcdefghijkl",
        "nested": [{"text": "uses sk-or-v1-supersecretvalue", "n": 3}],
        "model": "openrouter/free",
    }

    exported = to_export_json(payload, ENV)
    data = json.loads(exported)

    assert "api_key" not in data and "Authorization" not in data
    assert "supersecret" not in exported
    assert data["nested"][0]["n"] == 3
    assert data["model"] == "openrouter/free"


def test_export_handles_non_json_values():
    assert sanitize_for_export({"t": (1, 2), "o": object}, ENV)["t"] == [1, 2]


# ==================================================
# Errors
# ==================================================

def test_friendly_error_messages_do_not_leak_secrets():
    error = ValueError("bad key sk-or-v1-supersecretvalue")
    assert "supersecret" not in friendly_error(error, ENV)

    http = requests.HTTPError(response=SimpleNamespace(status_code=401))
    message = friendly_error(http, ENV)
    assert "HTTP 401" in message and "API key" in message

    assert "timed out" in friendly_error(requests.Timeout(), ENV)
    assert "Network error" in friendly_error(requests.ConnectionError(), ENV)


def test_friendly_error_for_validation_missing_module_and_file():
    validation = RAGValidationError("LLM response failed validation: x")
    assert "failed validation" in friendly_error(validation, ENV)

    missing = ModuleNotFoundError("No module", name="dotenv")
    assert "dotenv" in friendly_error(missing, ENV)
    assert "requirements.txt" in friendly_error(missing, ENV)

    not_found = FileNotFoundError("/very/private/path/US1.json")
    message = friendly_error(not_found, ENV)
    assert "US1.json" in message and "/very/private" not in message


# ==================================================
# Database checks
# ==================================================

@pytest.fixture
def database_path(tmp_path):
    path = tmp_path / "fractus #1.db"
    with sqlite3.connect(path) as conn:
        for table, count in (("patents", 4), ("claims", 61), ("claim_dependencies", 50)):
            conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY)")
            conn.executemany(f"INSERT INTO {table} (id) VALUES (?)",
                             ((number,) for number in range(1, count + 1)))
    return path


def test_database_problem_missing_file_is_not_created(tmp_path):
    path = tmp_path / "missing.db"

    message = database_problem(path)

    assert "not found" in message
    assert "bootstraps a missing database" in message
    assert not path.exists()


def test_database_problem_missing_claim_dependencies(database_path):
    with sqlite3.connect(database_path) as conn:
        conn.execute("DROP TABLE claim_dependencies")
        conn.execute("CREATE VIEW claim_dependencies AS SELECT id FROM claims")

    message = database_problem(database_path)
    assert "Missing required database tables: claim_dependencies." in message
    assert "restart Streamlit" in message


def test_database_problem_without_tables(tmp_path):
    path = tmp_path / "f.db"
    sqlite3.connect(path).close()
    assert "Missing required database tables: patents, claims, claim_dependencies." in database_problem(path)


@pytest.mark.parametrize(("table", "expected"), [
    ("patents", 4), ("claims", 61), ("claim_dependencies", 50),
])
def test_database_problem_rejects_incorrect_counts(database_path, table, expected):
    with sqlite3.connect(database_path) as conn:
        conn.execute(f"DELETE FROM {table} WHERE id = 1")
    before = database_path.read_bytes()

    message = database_problem(database_path)

    for name, count in (("patents", 4), ("claims", 61), ("claim_dependencies", 50)):
        actual = expected - 1 if name == table else count
        assert f"{name} expected {count}, found {actual}" in message
    assert database_path.read_bytes() == before


def test_database_problem_accepts_valid_database_read_only(database_path, monkeypatch):
    connect = sqlite3.connect

    def read_only_connection(database, *, uri):
        assert database.endswith("?mode=ro")
        assert uri is True
        return connect(database, uri=uri)

    monkeypatch.setattr(sqlite3, "connect", read_only_connection)
    assert database_problem(database_path) is None


def test_database_problem_unreadable_error_is_safe(tmp_path):
    path = tmp_path / "fractus.db"
    path.write_text("invalid SQLite file")
    message = database_problem(path)
    assert "could not be read" in message
    assert str(path) not in message


def test_default_index():
    assert default_index(["A", "US9692528B2"]) == 1
    assert default_index(["A", "B"]) == 0


# ==================================================
# Tables
# ==================================================

PATENTS = [
    {"patent_id": "US1", "category": "target", "title": "T",
     "abstract": "A", "assignee": None, "priority_date": "2020",
     "filing_date": "2020", "publication_date": "2021",
     "source_url": "u"},
    {"patent_id": "US2", "category": "prior_art", "title": "P",
     "abstract": "A", "assignee": "X", "priority_date": "2019",
     "filing_date": "2019", "publication_date": "2020",
     "source_url": "u"},
]

CLAIMS = {
    "US1": [{"claim_number": 1, "claim_type": "independent"},
            {"claim_number": 2, "claim_type": "dependent"}],
    "US2": [],
}


def test_overview_rows_count_claim_types():
    rows = overview_rows(PATENTS, CLAIMS)

    assert rows[0]["Claims"] == 2
    assert rows[0]["Independent"] == 1 and rows[0]["Dependent"] == 1
    assert rows[1]["Claims"] == 0


def test_quality_rows_report_unavailable_instead_of_guessing():
    source_json = {
        "US1": {"_file": "patents/US1.json", "validation": {
            "total_claims": 2, "expected_count_matches": True,
            "sequential_numbering": True, "duplicate_numbers": False,
            "empty_claims": [], "invalid_dependencies": [3],
        }},
    }

    rows = {r["Patent"]: r for r in quality_rows(PATENTS, CLAIMS, source_json)}

    assert rows["US1"]["DB matches JSON"] is True
    assert rows["US1"]["Invalid dependencies"] == 1
    assert rows["US1"]["Missing metadata"] == "assignee"
    assert rows["US2"]["Source JSON"] == "not available"
    assert rows["US2"]["DB matches JSON"] == "not available"
    assert rows["US2"]["Sequential numbering"] == "not available"


def test_load_source_json_and_extraction_fields(tmp_path):
    (tmp_path / "US1.json").write_text(json.dumps({
        "patent_id": "US1",
        "claims": [{"claim_number": 1, "claim_text": "x"}],
    }))
    (tmp_path / "broken.json").write_text("{not json")

    documents = load_source_json([tmp_path])

    assert list(documents) == ["US1"]
    assert extraction_metadata_fields(documents) == []

    documents["US1"]["claims"][0]["page"] = 3
    assert extraction_metadata_fields(documents) == ["page"]


def test_passage_counts():
    passages = [
        SimpleNamespace(patent_id="US2", section="claim"),
        SimpleNamespace(patent_id="US2", section="claim"),
        SimpleNamespace(patent_id="US2", section="abstract"),
    ]

    assert passage_counts(passages) == [
        {"Patent": "US2", "Section": "abstract", "Passages": 1},
        {"Patent": "US2", "Section": "claim", "Passages": 2},
    ]


def test_source_and_mapping_rows_use_returned_fields():
    sources = [{
        "source_id": "S1", "patent_id": "US2", "section": "claim",
        "claim_number": 4, "best_score": 0.5,
        "extraction_status": "unverified",
        "retrieved_for": ["C1.E1", "C1.E2"], "text": "t",
    }]
    mapping = [{
        "element_id": "C1.E1", "support": "not_found", "source_ids": [],
        "lexical_overlap": None, "explanation": "none",
    }]

    assert source_rows(sources)[0]["Retrieved for"] == "C1.E1, C1.E2"
    row = mapping_rows(mapping)[0]
    assert row["Support (LLM, unreviewed)"] == "not_found"
    assert row["Sources"] == "-"


def test_is_stale():
    stored = {"patent_id": "US1", "claim_number": 1}

    assert not is_stale(stored, "US1", 1)
    assert is_stale(stored, "US1", 2)
    assert not is_stale(None, "US1", 1)
