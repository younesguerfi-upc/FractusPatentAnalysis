
import requests

from src.patent_loader import PatentLoader
from src.claim_analyzer import ClaimAnalyzer
from src.patent_storage import PatentStorage


def main():

    print("=" * 60)
    print("FRACTUS - AI-Assisted Patent Analysis")
    print("Task 1 - Patent Retrieval and Claim Analysis")
    print("=" * 60)

    patent_id = input("\nEnter a US patent number: ")


    loader = PatentLoader()
    analyzer = ClaimAnalyzer()
    storage = PatentStorage()

    try:

        # Retrieve patent
        patent = loader.fetch_patent(patent_id)

        print("\n" + "=" * 60)
        print("PATENT INFORMATION")
        print("=" * 60)

        print(f"Patent ID: {patent['patent_id']}")
        print(f"Title: {patent['title']}")
        print(f"Assignee: {patent['assignee']}")
        print(f"Priority date: {patent['priority_date']}")
        print(f"Filing date: {patent['filing_date']}")
        print(f"Publication date: {patent['publication_date']}")

        print("\nInventors:")

        for inventor in patent["inventors"]:
            print(f" - {inventor}")

        print(f"\nAbstract:\n{patent['abstract']}")
        print(f"\nSource: {patent['source_url']}")

        # Analyze claims
        analyzed_claims = analyzer.analyze_claims(
            patent["claims"]
        )

        patent["claims"] = analyzed_claims

        # Expected number for our target patent
        expected_count = (
            20 if patent["patent_id"] == "US9692528B2"
            else None
        )

        # Validate claims
        validation = analyzer.validate_claims(
            analyzed_claims,
            expected_count
        )
        patent["validation"] = validation

        print("\n" + "=" * 60)
        print("CLAIM CLASSIFICATION")
        print("=" * 60)

        for claim in analyzed_claims:

            dependencies = claim["depends_on"]

            dependency_text = (
                ", ".join(map(str, dependencies))
                if dependencies
                else "None"
            )

            print(
                f"Claim {claim['claim_number']:02d} | "
                f"{claim['claim_type'].upper():11s} | "
                f"Depends on: {dependency_text}"
            )

        print("\n" + "=" * 60)
        print("VALIDATION REPORT")
        print("=" * 60)

        print(
            f"Total claims: "
            f"{validation['total_claims']}"
        )

        print(
            f"Independent claims: "
            f"{validation['independent_claims']}"
        )

        print(
            f"Dependent claims: "
            f"{validation['dependent_claims']}"
        )

        print(
            f"Expected count matches: "
            f"{validation['expected_count_matches']}"
        )

        print(
            f"Duplicate claim numbers: "
            f"{validation['duplicate_numbers']}"
        )

        print(
            f"Sequential numbering: "
            f"{validation['sequential_numbering']}"
        )

        print(
            f"Empty claims: "
            f"{validation['empty_claims']}"
        )

        print(
            f"Invalid dependencies: "
            f"{validation['invalid_dependencies']}"
        )

        # Final validation
        is_valid = (
            validation["total_claims"] > 0
            and validation["expected_count_matches"] is not False
            and not validation["duplicate_numbers"]
            and validation["sequential_numbering"]
            and not validation["empty_claims"]
            and not validation["invalid_dependencies"]
        )

        print("\nPatent retrieval: SUCCESS")


        if is_valid:

            print("Claim validation: PASSED")

            print("\n" + "=" * 60)
            print("PATENT STORAGE")
            print("=" * 60)

            # Save patent locally
            file_path = storage.save_patent(patent)

            print("\nPatent saved successfully.")
            print(f"File location: {file_path}")

            # Load the saved patent
            loaded_patent = storage.load_patent(
                patent["patent_id"]
            )

            print("\nTesting saved patent...")

            print(
                f"Patent ID: "
                f"{loaded_patent['patent_id']}"
            )

            print(
                f"Total saved claims: "
                f"{len(loaded_patent['claims'])}"
            )

            # Verify that no data was lost
            if loaded_patent == patent:
                print("Data integrity: PASSED")
            else:
                print("Data integrity: FAILED")

        else:

            print("Claim validation: FAILED")
            print("Patent was not saved.")



    except requests.RequestException as error:
        print(f"\nConnection error: {error}")

    except ValueError as error:
        print(f"\nExtraction error: {error}")

    except OSError as error:
        print(f"\nStorage error: {error}")


if __name__ == "__main__":
    main()
