
import time
import requests

from src.patent_loader import PatentLoader
from src.claim_analyzer import ClaimAnalyzer
from src.patent_storage import PatentStorage


def main():

    print("=" * 60)
    print("FRACTUS - Prior Art Collection")
    print("=" * 60)

    prior_art_ids = [
        "US20090232251A1",
        "US20100158088A1",
        "US20100248641A1"
    ]

    loader = PatentLoader()
    analyzer = ClaimAnalyzer()
    storage = PatentStorage("prior_art")

    successful = 0
    failed = 0
    total_claims = 0

    for patent_id in prior_art_ids:

        print("\n" + "=" * 60)
        print(f"Processing: {patent_id}")
        print("=" * 60)

        try:

            # Retrieve patent information
            patent = loader.fetch_patent(patent_id)

            # Analyze claims
            patent["claims"] = analyzer.analyze_claims(
                patent["claims"]
            )

            # Validate claims
            validation = analyzer.validate_claims(
                patent["claims"]
            )

            patent["validation"] = validation

            # Check structural validity
            is_valid = (
                validation["total_claims"] > 0
                and not validation["duplicate_numbers"]
                and validation["sequential_numbering"]
                and not validation["empty_claims"]
                and not validation["invalid_dependencies"]
            )

            if not is_valid:
                raise ValueError("Claim validation failed.")

            # Save patent
            file_path = storage.save_patent(patent)

            # Verify saved data
            if storage.load_patent(patent_id) != patent:
                raise ValueError("Data integrity check failed.")

            successful += 1
            total_claims += len(patent["claims"])

            print(f"\nTitle: {patent['title']}")
            print(f"Assignee: {patent['assignee']}")
            print(f"Priority date: {patent['priority_date']}")
            print(f"Publication date: {patent['publication_date']}")
            print(f"Total claims: {len(patent['claims'])}")

            print(
                f"Independent claims: "
                f"{validation['independent_claims']}"
            )

            print(
                f"Dependent claims: "
                f"{validation['dependent_claims']}"
            )

            print(f"Saved to: {file_path}")
            print("Status: SUCCESS")

        except (requests.RequestException, ValueError, OSError) as error:

            failed += 1
            print(f"Status: FAILED - {error}")

        # Delay between requests
        time.sleep(2)

    print("\n" + "=" * 60)
    print("COLLECTION SUMMARY")
    print("=" * 60)

    print(f"Requested patents: {len(prior_art_ids)}")
    print(f"Successfully collected: {successful}")
    print(f"Failed: {failed}")
    print(f"Total prior-art claims: {total_claims}")


if __name__ == "__main__":
    main()
