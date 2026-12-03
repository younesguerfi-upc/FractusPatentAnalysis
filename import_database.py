
import sqlite3

from src.patent_storage import PatentStorage
from src.claim_analyzer import ClaimAnalyzer
from src.patent_database import PatentDatabase


def main():

    print("=" * 60)
    print("FRACTUS - Database Import")
    print("=" * 60)

    database = PatentDatabase()
    database.create_tables()

    dataset = [
        ("patents", "US9692528B2", "target", 20),
        ("prior_art", "US20090232251A1", "prior_art", 16),
        ("prior_art", "US20100158088A1", "prior_art", 16),
        ("prior_art", "US20100248641A1", "prior_art", 9)
    ]

    successful = 0
    failed = 0
    total_claims = 0
    total_dependencies = 0

    for folder, patent_id, category, expected_count in dataset:

        print("\n" + "=" * 60)
        print(f"Importing: {patent_id}")
        print("=" * 60)

        try:

            storage = PatentStorage(folder)
            patent = storage.load_patent(patent_id)

            if patent["patent_id"] != patent_id:
                raise ValueError("Patent ID mismatch.")

            for field in ("title", "abstract", "source_url"):
                if not patent.get(field):
                    raise ValueError(
                        f"Missing required field: {field}"
                    )

            validation = ClaimAnalyzer.validate_claims(
                patent["claims"],
                expected_count
            )

            is_valid = (
                validation["expected_count_matches"]
                and not validation["duplicate_numbers"]
                and validation["sequential_numbering"]
                and not validation["empty_claims"]
                and not validation["invalid_dependencies"]
            )

            if not is_valid:
                raise ValueError("Claim validation failed.")

            result = database.insert_patent(
                patent,
                category
            )

            successful += 1
            total_claims += result["claims"]
            total_dependencies += result["dependencies"]

            print(f"Title: {patent['title']}")
            print(f"Category: {category}")
            print(f"Claims imported: {result['claims']}")
            print(
                f"Dependencies imported: "
                f"{result['dependencies']}"
            )
            print("Status: SUCCESS")

        except (
            sqlite3.Error,
            OSError,
            ValueError,
            KeyError,
            TypeError
        ) as error:

            failed += 1
            print(f"Status: FAILED - {error}")

    print("\n" + "=" * 60)
    print("IMPORT SUMMARY")
    print("=" * 60)

    print(f"Requested patents: {len(dataset)}")
    print(f"Successfully imported: {successful}")
    print(f"Failed imports: {failed}")
    print(f"Total imported claims: {total_claims}")
    print(f"Total imported dependencies: {total_dependencies}")

    print("\n" + "=" * 60)
    print("DATABASE STATISTICS")
    print("=" * 60)

    statistics = database.get_statistics()

    print(f"Total patents: {statistics['patents']}")
    print(f"Total claims: {statistics['claims']}")
    print(
        f"Total claim dependencies: "
        f"{statistics['claim_dependencies']}"
    )

    if (
        failed == 0
        and successful == len(dataset)
        and statistics["patents"] == 4
        and statistics["claims"] == 61
        and statistics["claim_dependencies"]
        == total_dependencies
    ):

        print("\nDatabase import validation: PASSED")

    else:

        print("\nDatabase import validation: FAILED")


if __name__ == "__main__":
    main()
