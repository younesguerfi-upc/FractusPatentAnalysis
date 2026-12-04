
import json
import pytest
import requests

from unittest.mock import Mock, patch

from src.patent_ai_analyzer import PatentAIAnalyzer


@pytest.fixture
def sample_patent():

    return {
        "patent_id": "US9692528B2",
        "title": "Radio frequency link calibration",
        "assignee": "ZTE Corp",
        "abstract": "A method for improving RF link performance."
    }


@pytest.fixture
def independent_context():

    claim = {
        "claim_number": 14,
        "claim_type": "independent",
        "claim_text": (
            "A test method using a radio frequency main switch."
        )
    }

    return {
        "selected_claim": claim,
        "direct_dependencies": [],
        "all_dependencies": [],
        "complete_context": [claim],
        "total_context_claims": 1
    }


@pytest.fixture
def dependent_context():

    claim_14 = {
        "claim_number": 14,
        "claim_type": "independent",
        "claim_text": "A test method using an RF main switch."
    }

    claim_15 = {
        "claim_number": 15,
        "claim_type": "dependent",
        "claim_text": (
            "The method according to claim 14, "
            "including calibration-state detection."
        )
    }

    claim_16 = {
        "claim_number": 16,
        "claim_type": "dependent",
        "claim_text": (
            "The method according to claim 15, "
            "including signal modulation and amplification."
        )
    }

    return {
        "selected_claim": claim_16,
        "direct_dependencies": [claim_15],
        "all_dependencies": [claim_14, claim_15],
        "complete_context": [
            claim_14,
            claim_15,
            claim_16
        ],
        "total_context_claims": 3
    }


@pytest.fixture
def valid_analysis():

    return {
        "technical_summary": "RF calibration test method.",
        "technical_features": [
            "RF main switch"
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
def analyzer(sample_patent, independent_context):

    with patch(
        "src.patent_ai_analyzer.PatentDatabase"
    ) as mock_database:

        with patch(
            "src.patent_ai_analyzer.LLMClient"
        ) as mock_llm:

            instance = PatentAIAnalyzer()

            instance.database.get_patent.return_value = (
                sample_patent
            )

            instance.database.get_claim_context.return_value = (
                independent_context
            )

            return instance


def create_llm_result(response):

    return {
        "model": "test-model:free",
        "response": response,
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "cost": 0
        }
    }


# TEST 1: Successful textual analysis

def test_textual_analysis(analyzer):

    analyzer.llm_client.generate_response.return_value = (
        create_llm_result("RF calibration analysis.")
    )

    result = analyzer.analyze_claim(
        "US9692528B2",
        14
    )

    assert result["patent_id"] == "US9692528B2"
    assert result["claim_number"] == 14
    assert result["claim_type"] == "independent"
    assert result["analysis"] == "RF calibration analysis."
    assert result["model"] == "test-model:free"
    assert result["usage"]["total_tokens"] == 150


# TEST 2: Structured independent claim

def test_structured_independent_claim(
    analyzer,
    valid_analysis
):

    analyzer.llm_client.generate_response.return_value = (
        create_llm_result(json.dumps(valid_analysis))
    )

    result = analyzer.analyze_claim_structured(
        "US9692528B2",
        14
    )

    assert result["claim_type"] == "independent"
    assert result["direct_dependencies"] == []
    assert result["all_dependencies"] == []
    assert result["context_claims"] == 1
    assert result["analysis"]["inherited_features"] == []
    assert result["validation_status"] == "PASSED"


# TEST 3: Structured dependent claim

def test_structured_dependent_claim(
    analyzer,
    dependent_context,
    valid_analysis
):

    analyzer.database.get_claim_context.return_value = (
        dependent_context
    )

    valid_analysis["technical_summary"] = (
        "Signal modulation and amplification."
    )

    valid_analysis["technical_features"] = [
        "Signal modulation",
        "Signal amplification"
    ]

    valid_analysis["introduced_features"] = [
        "Signal modulation",
        "Signal amplification"
    ]

    valid_analysis["inherited_features"] = [
        "RF switch configuration from Claim 14",
        "Calibration-state detection from Claim 15"
    ]

    analyzer.llm_client.generate_response.return_value = (
        create_llm_result(json.dumps(valid_analysis))
    )

    result = analyzer.analyze_claim_structured(
        "US9692528B2",
        16
    )

    assert result["claim_number"] == 16
    assert result["claim_type"] == "dependent"
    assert result["direct_dependencies"] == [15]
    assert result["all_dependencies"] == [14, 15]
    assert result["context_claims"] == 3
    assert len(result["analysis"]["inherited_features"]) == 2
    assert result["validation_status"] == "PASSED"


# TEST 4: Patent ID normalization

def test_patent_id_normalization(
    analyzer,
    valid_analysis
):

    analyzer.llm_client.generate_response.return_value = (
        create_llm_result(json.dumps(valid_analysis))
    )

    result = analyzer.analyze_claim_structured(
        "  us9692528b2  ",
        14
    )

    assert result["patent_id"] == "US9692528B2"

    analyzer.database.get_patent.assert_called_once_with(
        "US9692528B2"
    )


# TEST 5: Empty patent ID

def test_empty_patent_id(analyzer):

    with pytest.raises(
        ValueError,
        match="Patent ID cannot be empty"
    ):

        analyzer.analyze_claim_structured("", 14)

    analyzer.llm_client.generate_response.assert_not_called()


# TEST 6: Invalid claim numbers

@pytest.mark.parametrize(
    "claim_number",
    [0, -1, "14", None, True]
)
def test_invalid_claim_number(
    analyzer,
    claim_number
):

    with pytest.raises(
        ValueError,
        match="Invalid claim number"
    ):

        analyzer.analyze_claim_structured(
            "US9692528B2",
            claim_number
        )

    analyzer.llm_client.generate_response.assert_not_called()


# TEST 7: Missing patent

def test_missing_patent(analyzer):

    analyzer.database.get_patent.return_value = None

    with pytest.raises(
        ValueError,
        match="not found"
    ):

        analyzer.analyze_claim_structured(
            "US9999999B2",
            14
        )

    analyzer.llm_client.generate_response.assert_not_called()


# TEST 8: Missing claim

def test_missing_claim(analyzer):

    analyzer.database.get_claim_context.return_value = None

    with pytest.raises(
        ValueError,
        match="Claim 99 not found"
    ):

        analyzer.analyze_claim_structured(
            "US9692528B2",
            99
        )

    analyzer.llm_client.generate_response.assert_not_called()


# TEST 9: Invalid JSON response

def test_invalid_json_response(analyzer):

    analyzer.llm_client.generate_response.return_value = (
        create_llm_result("Invalid JSON response.")
    )

    with pytest.raises(
        ValueError,
        match="invalid JSON"
    ):

        analyzer.analyze_claim_structured(
            "US9692528B2",
            14
        )


# TEST 10: Missing required JSON field

def test_missing_json_field(
    analyzer,
    valid_analysis
):

    del valid_analysis["technical_summary"]

    analyzer.llm_client.generate_response.return_value = (
        create_llm_result(json.dumps(valid_analysis))
    )

    with pytest.raises(
        ValueError,
        match="Missing fields"
    ):

        analyzer.analyze_claim_structured(
            "US9692528B2",
            14
        )


# TEST 11: Invalid inherited features

def test_invalid_inherited_features(
    analyzer,
    valid_analysis
):

    valid_analysis["inherited_features"] = [
        "Unsupported feature inherited from Claim 1"
    ]

    analyzer.llm_client.generate_response.return_value = (
        create_llm_result(json.dumps(valid_analysis))
    )

    with pytest.raises(
        ValueError,
        match="inherited claim limitations"
    ):

        analyzer.analyze_claim_structured(
            "US9692528B2",
            14
        )


# TEST 12: LLM connection failure

def test_llm_connection_failure(analyzer):

    analyzer.llm_client.generate_response.side_effect = (
        requests.exceptions.ConnectionError(
            "Connection failed."
        )
    )

    with pytest.raises(
        requests.exceptions.ConnectionError
    ):

        analyzer.analyze_claim_structured(
            "US9692528B2",
            14
        )


# TEST 13: Correct prompt sent to LLM

def test_prompt_sent_to_llm(
    analyzer,
    valid_analysis
):

    analyzer.llm_client.generate_response.return_value = (
        create_llm_result(json.dumps(valid_analysis))
    )

    analyzer.analyze_claim_structured(
        "US9692528B2",
        14
    )

    analyzer.llm_client.generate_response.assert_called_once()

    prompt = (
        analyzer.llm_client.generate_response.call_args.args[0]
    )

    assert "US9692528B2" in prompt
    assert "Claim number: 14" in prompt
    assert "Referenced claims: []" in prompt
    assert "Return only a valid JSON object" in prompt


# TEST 14: Model and usage preservation

def test_model_and_usage_preservation(
    analyzer,
    valid_analysis
):

    llm_result = create_llm_result(
        json.dumps(valid_analysis)
    )

    analyzer.llm_client.generate_response.return_value = (
        llm_result
    )

    result = analyzer.analyze_claim_structured(
        "US9692528B2",
        14
    )

    assert result["model"] == llm_result["model"]
    assert result["usage"] == llm_result["usage"]
