
import requests
import sqlite3

from src.patent_database import PatentDatabase
from src.llm_client import LLMClient
from src.prompt_builder import PromptBuilder


def main():

    print("=" * 60)
    print("FRACTUS - DATABASE AND LLM INTEGRATION")
    print("=" * 60)

    try:

        database = PatentDatabase()

        patent_id = "US9692528B2"
        claim_number = 16

        print(f"\nPatent ID: {patent_id}")
        print(f"Selected claim: {claim_number}")

        # Step 1: Retrieve patent information

        patent = database.get_patent(patent_id)

        if patent is None:
            raise ValueError("Patent not found.")

        print("\nPatent retrieved successfully.")

        # Step 2: Retrieve complete claim context

        context = database.get_claim_context(
            patent_id,
            claim_number
        )

        if context is None:
            raise ValueError("Claim not found.")

        dependency_numbers = [
            claim["claim_number"]
            for claim in context["all_dependencies"]
        ]

        print("Referenced claims:", dependency_numbers)

        print(
            "Total context claims:",
            context["total_context_claims"]
        )

        # Step 3: Build the LLM prompt

        prompt = PromptBuilder.build_claim_prompt(
            patent,
            context
        )

        print("\n" + "=" * 60)
        print("GENERATED PROMPT")
        print("=" * 60)

        print(prompt)

        # Step 4: Connect to the LLM

        client = LLMClient()

        print("\nSending patent information to OpenRouter...")

        result = client.generate_response(prompt)

        # Step 5: Display the AI analysis

        print("\n" + "=" * 60)
        print("AI-GENERATED PATENT ANALYSIS")
        print("=" * 60)

        print(f"\nActual model: {result['model']}")

        print("\nAnalysis:")
        print(result["response"])

        print("\nToken usage:")
        print(result["usage"])

        print("\nIntegration test: PASSED")

    except requests.exceptions.HTTPError as error:

        print("\nHTTP error:", error.response.status_code)
        print("Integration test: FAILED")

    except requests.exceptions.RequestException as error:

        print("\nConnection error:", type(error).__name__)
        print("Integration test: FAILED")

    except (ValueError, sqlite3.Error) as error:

        print("\nError:", error)
        print("Integration test: FAILED")


if __name__ == "__main__":
    main()
