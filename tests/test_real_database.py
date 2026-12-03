
import pytest

from src.patent_database import PatentDatabase
from src.patent_storage import PatentStorage


@pytest.fixture
def database():

    db = PatentDatabase()

    assert db.db_path.exists()

    return db


# TEST 1 - Verify real database statistics

def test_real_database_statistics(database):

    statistics = database.get_statistics()

    assert statistics["patents"] == 4

    assert statistics["claims"] == 61

    assert statistics["claim_dependencies"] == 50


# TEST 2 - Verify claims against original JSON files

@pytest.mark.parametrize(
    "folder, patent_id, expected_count",
    [
        ("patents", "US9692528B2", 20),
        ("prior_art", "US20090232251A1", 16),
        ("prior_art", "US20100158088A1", 16),
        ("prior_art", "US20100248641A1", 9)
    ]
)
def test_real_patent_claims(
    database, folder, patent_id, expected_count
):

    storage = PatentStorage(folder)

    original_patent = storage.load_patent(patent_id)

    database_claims = database.get_claims(patent_id)

    original_claims = original_patent["claims"]

    assert len(database_claims) == expected_count

    assert len(database_claims) == len(original_claims)

    for db_claim, original_claim in zip(
        database_claims,
        original_claims
    ):

        assert (
            db_claim["claim_number"]
            == original_claim["claim_number"]
        )

        assert (
            db_claim["claim_text"]
            == original_claim["claim_text"]
        )

        assert (
            db_claim["raw_claim_text"]
            == original_claim["raw_claim_text"]
        )

        assert (
            db_claim["claim_type"]
            == original_claim["claim_type"]
        )

        dependencies = database.get_direct_dependencies(
            patent_id,
            db_claim["claim_number"]
        )

        assert [
            claim["claim_number"]
            for claim in dependencies
        ] == original_claim["depends_on"]


# TEST 3 - Verify real recursive dependencies

def test_real_claim_context(database):

    context = database.get_claim_context(
        "US9692528B2", 16
    )

    assert context["total_context_claims"] == 3

    assert [
        claim["claim_number"]
        for claim in context["complete_context"]
    ] == [14, 15, 16]


# TEST 4 - Verify real keyword search

def test_real_keyword_search(database):

    results = database.search_claims("antenna")

    assert len(results) == 17

    prior_art_results = [
        result
        for result in results
        if result["category"] == "prior_art"
    ]

    assert len(prior_art_results) == 13

    assert all(
        "antenna" in result["claim_text"].lower()
        for result in results
    )


# TEST 5 - Verify SQLite integrity

def test_database_integrity(database):

    with database.connect() as connection:

        result = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        assert [row[0] for row in result] == ["ok"]

        violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        assert violations == []


# TEST 6 - Verify claim relationship integrity

def test_relationship_integrity(database):

    with database.connect() as connection:

        invalid_relationships = connection.execute("""

            SELECT d.claim_id

            FROM claim_dependencies AS d

            JOIN claims AS child
                ON d.claim_id = child.claim_id

            JOIN claims AS parent
                ON d.referenced_claim_id = parent.claim_id

            WHERE child.patent_id != parent.patent_id

            OR parent.claim_number >= child.claim_number

        """).fetchall()

        assert invalid_relationships == []
