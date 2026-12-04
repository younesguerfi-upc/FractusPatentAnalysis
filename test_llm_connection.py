
import requests

from src.llm_client import LLMClient


def main():

    print("=" * 60)
    print("FRACTUS - LLM CONNECTION TEST")
    print("=" * 60)

    try:

        client = LLMClient()

        print("\nAPI key: Configured")
        print(f"Requested model: {client.model}")

        prompt = (
            "Explain the difference between an independent "
            "patent claim and a dependent patent claim "
            "in three simple sentences."
        )

        print("\nPrompt:")
        print(prompt)

        print("\nSending request to OpenRouter...")

        result = client.generate_response(prompt)

        print("\n" + "=" * 60)
        print("LLM RESPONSE")
        print("=" * 60)

        print(f"\nActual model: {result['model']}")

        print("\nResponse:")
        print(result["response"])

        print("\nToken usage:")
        print(result["usage"])

        print("\nConnection test: PASSED")

    except requests.exceptions.HTTPError as error:

        print("\nHTTP error:", error.response.status_code)

        print("Connection test: FAILED")

    except requests.exceptions.RequestException as error:

        print("\nConnection error:", type(error).__name__)

        print("Connection test: FAILED")

    except ValueError as error:

        print("\nConfiguration or response error:", error)

        print("Connection test: FAILED")


if __name__ == "__main__":
    main()
