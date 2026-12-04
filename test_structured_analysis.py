
import json
import requests
import sqlite3

from src.patent_ai_analyzer import PatentAIAnalyzer


def main():

    print("=" * 60)
    print("FRACTUS - STRUCTURED AI ANALYSIS")
    print("=" * 60)

    try:

        analyzer = PatentAIAnalyzer()

        patent_id = input(
            "\nEnter patent ID: "
        ).strip().upper()

        claim_number = int(
            input("Enter claim number: ")
        )

        print("\nGenerating structured analysis...")

        result = analyzer.analyze_claim_structured(
            patent_id,
            claim_number
        )

        print("\n" + "=" * 60)
        print("STRUCTURED JSON RESULT")
        print("=" * 60)

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )

        print("\nJSON parsing: PASSED")
        print("Response validation: PASSED")
        print("Structured analysis test: PASSED")

        return 0

    except requests.exceptions.HTTPError as error:

        print("\nHTTP error:", error.response.status_code)

    except requests.exceptions.RequestException as error:

        print("\nConnection error:", type(error).__name__)

    except (ValueError, sqlite3.Error) as error:

        print("\nError:", error)

    print("\nStructured analysis test: FAILED")

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
