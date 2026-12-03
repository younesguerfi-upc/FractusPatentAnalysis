
import pytest
import sqlite3

from src.patent_database import PatentDatabase


# ==================================================
# TEST FIXTURES
# ==================================================

@pytest.fixture
def database(tmp_path):

    db_path = tmp_path / "test_fractus.db"

    db = PatentDatabase(db_path)

    db.create_tables()

    return db


@pytest.fixture
def sample_patent():

    return {
        "patent_id": "US1234567B2",
        "title": "Test RF Patent",
        "abstract": "A radio frequency testing device.",
        "assignee": "Test Company",
        "inventors": ["Test Inventor"],
        "priority_date": "2020-01-01",
        "filing_date": "2020-06-01",
        "publication_date": "2022-01-01",
        "source_url": "https://example.com/patent",

        "claims": [

            {
                "claim_number": 1,
                "raw_claim_text":
                    "1. A device comprising an antenna.",
                "claim_text":
                    "A device comprising an antenna.",
                "claim_type": "independent",
                "depends_on": []
            },

            {
                "claim_number": 2,
                "raw_claim_text":
                    "2. The device according to claim 1 "
                    "comprising a filter.",
                "claim_text":
                    "The device according to claim 1 "
                    "comprising a filter.",
                "claim_type": "dependent",
                "depends_on": [1]
            },

            {
                "claim_number": 3,
                "raw_claim_text":
                    "3. The device according to claim 2 "
                    "comprising an amplifier.",
                "claim_text":
                    "The device according to claim 2 "
                    "comprising an amplifier.",
                "claim_type": "dependent",
                "depends_on": [2]
            }

        ]
    }


# ==================================================
# TEST 1 - DATABASE CREATION
# ==================================================

def test_database_creation(database):

    assert database.db_path.exists()

    assert set(database.get_tables()) == {
        "patents",
        "claims",
        "claim_dependencies"
    }


# ==================================================
# TEST 2 - EMPTY DATABASE
# ==================================================

def test_empty_database(database):

    statistics = database.get_statistics()

    assert statistics["patents"] == 0
    assert statistics["claims"] == 0
    assert statistics["claim_dependencies"] == 0


# ==================================================
# TEST 3 - PATENT INSERTION
# ==================================================

def test_insert_patent(database, sample_patent):

    result = database.insert_patent(
        sample_patent,
        "target"
    )

    assert result["claims"] == 3
    assert result["dependencies"] == 2

    statistics = database.get_statistics()

    assert statistics["patents"] == 1
    assert statistics["claims"] == 3
    assert statistics["claim_dependencies"] == 2


# ==================================================
# TEST 4 - DUPLICATE PREVENTION
# ==================================================

def test_duplicate_prevention(database, sample_patent):

    database.insert_patent(sample_patent, "target")

    database.insert_patent(sample_patent, "target")

    statistics = database.get_statistics()

    assert statistics["patents"] == 1
    assert statistics["claims"] == 3
    assert statistics["claim_dependencies"] == 2


# ==================================================
# TEST 5 - PATENT RETRIEVAL
# ==================================================

def test_get_patent(database, sample_patent):

    database.insert_patent(sample_patent, "target")

    patent = database.get_patent("US1234567B2")

    assert patent is not None

    assert patent["title"] == "Test RF Patent"

    assert patent["inventors"] == ["Test Inventor"]

    assert patent["category"] == "target"


# ==================================================
# TEST 6 - CLAIM RETRIEVAL
# ==================================================

def test_get_claims(database, sample_patent):

    database.insert_patent(sample_patent, "target")

    claims = database.get_claims("US1234567B2")

    assert len(claims) == 3

    assert [
        claim["claim_number"]
        for claim in claims
    ] == [1, 2, 3]


# ==================================================
# TEST 7 - SPECIFIC CLAIM
# ==================================================

def test_get_specific_claim(database, sample_patent):

    database.insert_patent(sample_patent, "target")

    claim = database.get_claim("US1234567B2", 2)

    assert claim is not None

    assert claim["claim_number"] == 2

    assert claim["claim_type"] == "dependent"


# ==================================================
# TEST 8 - CLAIM CLASSIFICATION
# ==================================================

def test_claim_classification(database, sample_patent):

    database.insert_patent(sample_patent, "target")

    independent = database.get_claims_by_type(
        "US1234567B2",
        "independent"
    )

    dependent = database.get_claims_by_type(
        "US1234567B2",
        "dependent"
    )

    assert len(independent) == 1

    assert len(dependent) == 2


# ==================================================
# TEST 9 - KEYWORD SEARCH
# ==================================================

def test_keyword_search(database, sample_patent):

    database.insert_patent(sample_patent, "target")

    results = database.search_claims("antenna")

    assert len(results) == 1

    assert results[0]["claim_number"] == 1

    assert database.search_claims("ANTENNA") == results

    assert database.search_claims("nonexistent") == []


# ==================================================
# TEST 10 - DIRECT DEPENDENCIES
# ==================================================

def test_direct_dependencies(database, sample_patent):

    database.insert_patent(sample_patent, "target")

    dependencies = database.get_direct_dependencies(
        "US1234567B2", 3
    )

    assert [
        claim["claim_number"]
        for claim in dependencies
    ] == [2]


# ==================================================
# TEST 11 - RECURSIVE DEPENDENCIES
# ==================================================

def test_recursive_dependencies(database, sample_patent):

    database.insert_patent(sample_patent, "target")

    dependencies = database.get_all_dependencies(
        "US1234567B2", 3
    )

    assert [
        claim["claim_number"]
        for claim in dependencies
    ] == [1, 2]


# ==================================================
# TEST 12 - COMPLETE CLAIM CONTEXT
# ==================================================

def test_claim_context(database, sample_patent):

    database.insert_patent(sample_patent, "target")

    context = database.get_claim_context(
        "US1234567B2", 3
    )

    assert context["total_context_claims"] == 3

    assert [
        claim["claim_number"]
        for claim in context["complete_context"]
    ] == [1, 2, 3]


# ==================================================
# TEST 13 - REVERSE DEPENDENCIES
# ==================================================

def test_reverse_dependencies(database, sample_patent):

    database.insert_patent(sample_patent, "target")

    claims = database.get_dependent_claims(
        "US1234567B2", 2
    )

    assert [
        claim["claim_number"]
        for claim in claims
    ] == [3]


# ==================================================
# TEST 14 - MISSING INFORMATION
# ==================================================

def test_missing_information(database):

    assert database.get_patent("US9999999B2") is None

    assert database.get_claim("US9999999B2", 1) is None

    assert database.get_claims("US9999999B2") == []

    assert database.get_claim_context(
        "US9999999B2", 1
    ) is None


# ==================================================
# TEST 15 - INVALID DEPENDENCY AND ROLLBACK
# ==================================================

def test_invalid_dependency(database, sample_patent):

    sample_patent["claims"][2]["depends_on"] = [99]

    with pytest.raises(ValueError):

        database.insert_patent(sample_patent, "target")

    statistics = database.get_statistics()

    assert statistics["patents"] == 0
    assert statistics["claims"] == 0
    assert statistics["claim_dependencies"] == 0


# ==================================================
# TEST 16 - FOREIGN KEY PROTECTION
# ==================================================

def test_foreign_key_protection(database):

    with pytest.raises(sqlite3.IntegrityError):

        with database.connect() as connection:

            connection.execute("""

                INSERT INTO claims (
                    patent_id,
                    claim_number,
                    raw_claim_text,
                    claim_text,
                    claim_type
                )

                VALUES (?, ?, ?, ?, ?)

            """, (
                "US9999999B2",
                1,
                "Test claim",
                "Test claim",
                "independent"
            ))


# ==================================================
# TEST 17 - PRIOR ART RETRIEVAL
# ==================================================

def test_prior_art_retrieval(database, sample_patent):

    database.insert_patent(sample_patent, "prior_art")

    prior_art = database.get_prior_art()

    assert len(prior_art) == 1

    assert prior_art[0]["category"] == "prior_art"


# ==================================================
# TEST 18 - INVALID CATEGORY
# ==================================================

def test_invalid_category(database, sample_patent):

    with pytest.raises(ValueError):

        database.insert_patent(
            sample_patent,
            "invalid_category"
        )

    assert database.get_statistics()["patents"] == 0
