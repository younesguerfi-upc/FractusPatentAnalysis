
import pytest
import requests

from unittest.mock import Mock, patch

from src.llm_client import LLMClient


@pytest.fixture
def client(monkeypatch):

    monkeypatch.setenv(
        "OPENROUTER_API_KEY",
        "fake-test-api-key"
    )

    monkeypatch.setenv(
        "OPENROUTER_MODEL",
        "openrouter/free"
    )

    return LLMClient()


def create_mock_response(
    content="Test patent analysis.",
    finish_reason="stop",
    model="test-model:free"
):

    response = Mock()

    response.status_code = 200

    response.json.return_value = {
        "model": model,
        "choices": [
            {
                "message": {
                    "content": content
                },
                "finish_reason": finish_reason
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "cost": 0
        }
    }

    return response


# TEST 1: Valid configuration

def test_valid_configuration(client):

    assert client.api_key == "fake-test-api-key"
    assert client.model == "openrouter/free"


# TEST 2: Missing API key

def test_missing_api_key(monkeypatch):

    monkeypatch.delenv(
        "OPENROUTER_API_KEY",
        raising=False
    )

    with patch("src.llm_client.load_dotenv"):

        with pytest.raises(
            ValueError,
            match="OpenRouter API key is missing"
        ):

            LLMClient()


# TEST 3: Reject non-free router configuration

def test_invalid_model(monkeypatch):

    monkeypatch.setenv(
        "OPENROUTER_API_KEY",
        "fake-test-api-key"
    )

    monkeypatch.setenv(
        "OPENROUTER_MODEL",
        "non-free-model"
    )

    with pytest.raises(
        ValueError,
        match="Only the free router is enabled"
    ):

        LLMClient()


# TEST 4: Empty prompt

def test_empty_prompt(client):

    with patch("src.llm_client.requests.post") as mock_post:

        with pytest.raises(
            ValueError,
            match="Prompt cannot be empty"
        ):

            client.generate_response("")

        mock_post.assert_not_called()


# TEST 5: Successful LLM response

def test_successful_response(client):

    mock_response = create_mock_response()

    with patch(
        "src.llm_client.requests.post",
        return_value=mock_response
    ) as mock_post:

        result = client.generate_response(
            "Analyze patent claim 14."
        )

    assert result["model"] == "test-model:free"

    assert result["response"] == "Test patent analysis."

    assert result["usage"]["total_tokens"] == 150

    assert result["usage"]["cost"] == 0

    mock_post.assert_called_once()


# TEST 6: Correct API request

def test_request_payload(client):

    with patch(
        "src.llm_client.requests.post",
        return_value=create_mock_response()
    ) as mock_post:

        client.generate_response(
            "Analyze patent claim 16."
        )

    args, kwargs = mock_post.call_args

    assert args[0] == LLMClient.BASE_URL

    assert kwargs["headers"]["Authorization"] == (
        "Bearer fake-test-api-key"
    )

    assert kwargs["headers"]["Content-Type"] == (
        "application/json"
    )

    payload = kwargs["json"]

    assert payload["model"] == "openrouter/free"

    assert payload["temperature"] == 0.1

    assert payload["max_tokens"] == 4096

    assert payload["messages"][0]["role"] == "system"

    assert payload["messages"][1]["role"] == "user"

    assert payload["messages"][1]["content"] == (
        "Analyze patent claim 16."
    )

    assert kwargs["timeout"] == 120


# TEST 7: Empty response followed by success

def test_retry_after_empty_response(client):

    empty_response = create_mock_response(
        content=""
    )

    valid_response = create_mock_response(
        content="Successful analysis after retry."
    )

    with patch(
        "src.llm_client.requests.post",
        side_effect=[
            empty_response,
            valid_response
        ]
    ) as mock_post:

        with patch(
            "src.llm_client.time.sleep"
        ) as mock_sleep:

            result = client.generate_response(
                "Analyze patent claim 14."
            )

    assert result["response"] == (
        "Successful analysis after retry."
    )

    assert mock_post.call_count == 2

    mock_sleep.assert_called_once_with(3)


# TEST 8: Token limit reached followed by success

def test_retry_after_token_limit(client):

    incomplete_response = create_mock_response(
        content="",
        finish_reason="length"
    )

    valid_response = create_mock_response(
        content="Complete structured analysis."
    )

    with patch(
        "src.llm_client.requests.post",
        side_effect=[
            incomplete_response,
            valid_response
        ]
    ) as mock_post:

        with patch("src.llm_client.time.sleep"):

            result = client.generate_response(
                "Generate structured JSON."
            )

    assert result["response"] == (
        "Complete structured analysis."
    )

    assert mock_post.call_count == 2


# TEST 9: Maximum retry attempts reached

def test_maximum_retries(client):

    empty_response = create_mock_response(
        content=""
    )

    with patch(
        "src.llm_client.requests.post",
        return_value=empty_response
    ) as mock_post:

        with patch(
            "src.llm_client.time.sleep"
        ) as mock_sleep:

            with pytest.raises(
                ValueError,
                match="after 3 attempts"
            ):

                client.generate_response(
                    "Analyze patent claim."
                )

    assert mock_post.call_count == 3

    assert mock_sleep.call_count == 2


# TEST 10: Content filtering

def test_content_filter(client):

    filtered_response = create_mock_response(
        content="",
        finish_reason="content_filter"
    )

    with patch(
        "src.llm_client.requests.post",
        return_value=filtered_response
    ) as mock_post:

        with pytest.raises(
            ValueError,
            match="response was filtered"
        ):

            client.generate_response(
                "Analyze patent claim."
            )

    mock_post.assert_called_once()


# TEST 11: HTTP error

def test_http_error(client):

    mock_response = Mock()

    mock_response.status_code = 429

    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError(
            "Too many requests",
            response=mock_response
        )
    )

    with patch(
        "src.llm_client.requests.post",
        return_value=mock_response
    ) as mock_post:

        with pytest.raises(
            requests.exceptions.HTTPError
        ):

            client.generate_response(
                "Analyze patent claim."
            )

    mock_post.assert_called_once()


# TEST 12: Network timeout

def test_network_timeout(client):

    with patch(
        "src.llm_client.requests.post",
        side_effect=requests.exceptions.Timeout(
            "Request timed out."
        )
    ) as mock_post:

        with pytest.raises(
            requests.exceptions.Timeout
        ):

            client.generate_response(
                "Analyze patent claim."
            )

    mock_post.assert_called_once()


# TEST 13: Response without choices

def test_missing_choices(client):

    mock_response = Mock()

    mock_response.json.return_value = {
        "model": "test-model:free",
        "choices": [],
        "usage": {}
    }

    with patch(
        "src.llm_client.requests.post",
        return_value=mock_response
    ) as mock_post:

        with patch("src.llm_client.time.sleep"):

            with pytest.raises(
                ValueError,
                match="after 3 attempts"
            ):

                client.generate_response(
                    "Analyze patent claim."
                )

    assert mock_post.call_count == 3


# TEST 14: Incomplete non-empty response

def test_incomplete_non_empty_response(client):

    incomplete_response = create_mock_response(
        content='{"technical_summary":',
        finish_reason="length"
    )

    valid_response = create_mock_response(
        content='{"technical_summary": "RF calibration"}'
    )

    with patch(
        "src.llm_client.requests.post",
        side_effect=[
            incomplete_response,
            valid_response
        ]
    ) as mock_post:

        with patch("src.llm_client.time.sleep"):

            result = client.generate_response(
                "Generate JSON analysis."
            )

    assert result["response"] == (
        '{"technical_summary": "RF calibration"}'
    )

    assert mock_post.call_count == 2
