
import requests
import sqlite3

from src.patent_ai_analyzer import PatentAIAnalyzer


def main():

    print("=" * 60)
    print("FRACTUS - AI PATENT ANALYSIS SYSTEM")
    print("=" * 60)

    try:

        analyzer = PatentAIAnalyzer()

        patents = analyzer.database.get_all_patents()

        print("\nAvailable patents:\n")

        for index, patent in enumerate(patents, start=1):

            print(
                f"{index}. {patent['patent_id']} "
                f"({patent['category']})"
            )

        patent_id = input(
            "\nEnter patent ID: "
        ).strip().upper()

        patent = analyzer.database.get_patent(patent_id)

        if patent is None:
            raise ValueError("Patent not found.")

        claims = analyzer.database.get_claims(patent_id)

        print(f"\nPatent title: {patent['title']}")
        print(f"Available claims: {len(claims)}")

        claim_number = int(
            input("\nEnter claim number: ")
        )

        print("\nAnalyzing patent claim...")

        result = analyzer.analyze_claim(
            patent_id,
            claim_number
        )

        print("\n" + "=" * 60)
        print("AI PATENT ANALYSIS RESULT")
        print("=" * 60)

        print("\nPatent ID:", result["patent_id"])
        print("Claim number:", result["claim_number"])
        print("Claim type:", result["claim_type"])

        print(
            "Direct dependencies:",
            result["direct_dependencies"]
        )

        print(
            "All dependencies:",
            result["all_dependencies"]
        )

        print(
            "Total context claims:",
            result["context_claims"]
        )

        print("LLM model:", result["model"])

        print("\nAI ANALYSIS:\n")
        print(result["analysis"])

        print("\nTOKEN USAGE")

        usage = result["usage"]

        print("Input tokens:", usage.get("prompt_tokens"))
        print("Output tokens:", usage.get("completion_tokens"))
        print("Total tokens:", usage.get("total_tokens"))
        print("Reported cost:", usage.get("cost"))

        print("\nAnalysis completed successfully.")

    except requests.exceptions.HTTPError as error:

        print("\nHTTP error:", error.response.status_code)

    except requests.exceptions.RequestException as error:

        print("\nConnection error:", type(error).__name__)

    except (ValueError, sqlite3.Error) as error:

        print("\nError:", error)


if __name__ == "__main__":
    main()
