
import pytest

from src.patent_storage import PatentStorage
from src.claim_analyzer import ClaimAnalyzer


@pytest.mark.parametrize(
    "category, patent_id, expected_count",
    [
        ("patents", "US9692528B2", 20),
        ("prior_art", "US20090232251A1", 16),
        ("prior_art", "US20100158088A1", 16),
        ("prior_art", "US20100248641A1", 9),
    ]
)
def test_real_patent_dataset(
    category, patent_id, expected_count
):

    storage = PatentStorage(category)

    assert storage.patent_exists(patent_id)

    patent = storage.load_patent(patent_id)

    # Verify patent metadata
    assert patent["patent_id"] == patent_id
    assert patent["title"]
    assert patent["abstract"]
    assert patent["source_url"]

    # Verify claims
    claims = patent["claims"]

    assert len(claims) == expected_count

    # Validate claim structure
    report = ClaimAnalyzer.validate_claims(
        claims,
        expected_count
    )

    assert report["expected_count_matches"] is True
    assert report["duplicate_numbers"] is False
    assert report["sequential_numbering"] is True
    assert report["empty_claims"] == []
    assert report["invalid_dependencies"] == []

    # Verify that original claim text is preserved
    for claim in claims:
        assert claim["raw_claim_text"].strip()

    # Verify saved validation information
    assert patent["validation"]["total_claims"] == expected_count
