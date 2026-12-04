
import json
import pytest

from src.response_validator import ResponseValidator


@pytest.fixture
def valid_response():

    return {
        "technical_summary": "RF calibration test method.",
        "technical_features": [
            "RF main switch",
            "Power amplifier"
        ],
        "introduced_features": [
            "RF switch configuration"
        ],
        "inherited_features": [],
        "missing_information": [
            "Operating frequency"
        ]
    }


@pytest.fixture
def independent_context():

    return {
        "all_dependencies": []
    }


@pytest.fixture
def dependent_context():

    return {
        "all_dependencies": [
            {"claim_number": 14},
            {"claim_number": 15}
        ]
    }


# TEST 1: Valid JSON parsing

def test_parse_valid_json(valid_response):

    raw_response = json.dumps(valid_response)

    result = ResponseValidator.parse_json(raw_response)

    assert result == valid_response


# TEST 2: JSON inside Markdown fences

def test_parse_markdown_json(valid_response):

    raw_response = (
        "```json\n"
        + json.dumps(valid_response)
        + "\n```"
    )

    result = ResponseValidator.parse_json(raw_response)

    assert result == valid_response


# TEST 3: Invalid JSON

def test_parse_invalid_json():

    with pytest.raises(ValueError):

        ResponseValidator.parse_json(
            "This is not valid JSON."
        )


# TEST 4: Empty response

def test_parse_empty_response():

    with pytest.raises(ValueError):

        ResponseValidator.parse_json("")


# TEST 5: JSON array instead of object

def test_parse_json_array():

    with pytest.raises(ValueError):

        ResponseValidator.parse_json(
            '["feature1", "feature2"]'
        )


# TEST 6: Non-string response

def test_parse_non_string_response():

    with pytest.raises(ValueError):

        ResponseValidator.parse_json(None)


# TEST 7: Valid independent claim response

def test_valid_independent_response(
    valid_response,
    independent_context
):

    result = ResponseValidator.validate_response(
        valid_response,
        independent_context
    )

    assert result is True


# TEST 8: Missing required field

def test_missing_required_field(
    valid_response,
    independent_context
):

    del valid_response["technical_summary"]

    with pytest.raises(ValueError):

        ResponseValidator.validate_response(
            valid_response,
            independent_context
        )


# TEST 9: Unexpected field

def test_unexpected_field(
    valid_response,
    independent_context
):

    valid_response["legal_validity"] = "Valid"

    with pytest.raises(ValueError):

        ResponseValidator.validate_response(
            valid_response,
            independent_context
        )


# TEST 10: Empty technical summary

def test_empty_summary(
    valid_response,
    independent_context
):

    valid_response["technical_summary"] = ""

    with pytest.raises(ValueError):

        ResponseValidator.validate_response(
            valid_response,
            independent_context
        )


# TEST 11: Incorrect field type

def test_invalid_list_type(
    valid_response,
    independent_context
):

    valid_response["technical_features"] = "RF switch"

    with pytest.raises(ValueError):

        ResponseValidator.validate_response(
            valid_response,
            independent_context
        )


# TEST 12: Invalid list element

def test_invalid_list_element(
    valid_response,
    independent_context
):

    valid_response["technical_features"] = [123]

    with pytest.raises(ValueError):

        ResponseValidator.validate_response(
            valid_response,
            independent_context
        )


# TEST 13: Empty feature

def test_empty_feature(
    valid_response,
    independent_context
):

    valid_response["technical_features"] = [""]

    with pytest.raises(ValueError):

        ResponseValidator.validate_response(
            valid_response,
            independent_context
        )


# TEST 14: Invented inherited limitations

def test_invalid_inherited_features(
    valid_response,
    independent_context
):

    valid_response["inherited_features"] = [
        "Feature inherited from Claim 1"
    ]

    with pytest.raises(
        ValueError,
        match="inherited claim limitations"
    ):

        ResponseValidator.validate_response(
            valid_response,
            independent_context
        )


# TEST 15: Valid dependent claim response

def test_valid_dependent_response(
    valid_response,
    dependent_context
):

    valid_response["inherited_features"] = [
        "RF switch configuration from Claim 14",
        "Calibration-state detection from Claim 15"
    ]

    result = ResponseValidator.validate_response(
        valid_response,
        dependent_context
    )

    assert result is True
