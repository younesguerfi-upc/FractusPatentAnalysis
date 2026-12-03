
from src.claim_analyzer import ClaimAnalyzer


def test_independent_claim():

    claims = [
        {
            "claim_number": 1,
            "claim_text": "1. A device comprising an antenna."
        }
    ]

    result = ClaimAnalyzer.analyze_claims(claims)

    assert result[0]["claim_type"] == "independent"

    assert result[0]["depends_on"] == []


def test_dependent_claim():

    claims = [
        {
            "claim_number": 2,
            "claim_text": "2. The device according to claim 1."
        }
    ]

    result = ClaimAnalyzer.analyze_claims(claims)

    assert result[0]["claim_type"] == "dependent"

    assert result[0]["depends_on"] == [1]


def test_claim_text_cleaning():

    claims = [
        {
            "claim_number": 1,
            "claim_text": "1. A radio frequency device."
        }
    ]

    result = ClaimAnalyzer.analyze_claims(claims)

    assert result[0]["claim_text"] == (
        "A radio frequency device."
    )

    assert result[0]["raw_claim_text"] == (
        "1. A radio frequency device."
    )


def test_valid_claims():

    claims = [
        {
            "claim_number": 1,
            "claim_text": "1. A device."
        },
        {
            "claim_number": 2,
            "claim_text": "2. A device according to claim 1."
        }
    ]

    analyzed = ClaimAnalyzer.analyze_claims(claims)

    report = ClaimAnalyzer.validate_claims(
        analyzed, expected_count=2
    )

    assert report["total_claims"] == 2

    assert report["expected_count_matches"] is True

    assert report["duplicate_numbers"] is False

    assert report["sequential_numbering"] is True

    assert report["invalid_dependencies"] == []


def test_duplicate_claims():

    claims = [
        {
            "claim_number": 1,
            "claim_text": "1. A device."
        },
        {
            "claim_number": 1,
            "claim_text": "1. Another device."
        }
    ]

    analyzed = ClaimAnalyzer.analyze_claims(claims)

    report = ClaimAnalyzer.validate_claims(analyzed)

    assert report["duplicate_numbers"] is True


def test_invalid_dependency():

    claims = [
        {
            "claim_number": 1,
            "claim_text": "1. A device according to claim 99."
        }
    ]

    analyzed = ClaimAnalyzer.analyze_claims(claims)

    report = ClaimAnalyzer.validate_claims(analyzed)

    assert len(report["invalid_dependencies"]) == 1


def test_empty_claim():

    claims = [
        {
            "claim_number": 1,
            "claim_text": "1. "
        }
    ]

    analyzed = ClaimAnalyzer.analyze_claims(claims)

    report = ClaimAnalyzer.validate_claims(analyzed)

    assert report["empty_claims"] == [1]
