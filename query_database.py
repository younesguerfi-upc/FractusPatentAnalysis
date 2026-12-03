
from src.patent_database import PatentDatabase


def print_section(title):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main():

    print_section("FRACTUS - Database Query System")

    database = PatentDatabase()

    target_id = "US9692528B2"

    # TEST 1 - Retrieve all patents

    print_section("TEST 1 - ALL PATENTS")

    patents = database.get_all_patents()

    for patent in patents:

        print(
            f"{patent['patent_id']} | "
            f"{patent['category']}"
        )

    print(f"\nTotal patents: {len(patents)}")

    # TEST 2 - Retrieve a specific patent

    print_section("TEST 2 - TARGET PATENT")

    patent = database.get_patent(target_id)

    if patent:

        print(f"Patent ID: {patent['patent_id']}")
        print(f"Title: {patent['title']}")
        print(f"Assignee: {patent['assignee']}")
        print(f"Priority date: {patent['priority_date']}")

    else:

        print("Patent not found.")

    # TEST 3 - Retrieve all target claims

    print_section("TEST 3 - ALL TARGET CLAIMS")

    claims = database.get_claims(target_id)

    for claim in claims:

        print(
            f"Claim {claim['claim_number']:02d} | "
            f"{claim['claim_type'].upper()}"
        )

    print(f"\nTotal claims: {len(claims)}")

    # TEST 4 - Retrieve Claim 16

    print_section("TEST 4 - SPECIFIC CLAIM")

    claim = database.get_claim(target_id, 16)

    if claim:

        print(f"Patent ID: {claim['patent_id']}")
        print(f"Claim number: {claim['claim_number']}")
        print(f"Claim type: {claim['claim_type']}")
        print(f"\nClaim text:\n{claim['claim_text']}")

    else:

        print("Claim not found.")

    # TEST 5 - Filter claims by type

    print_section("TEST 5 - CLAIM CLASSIFICATION")

    independent = database.get_claims_by_type(
        target_id,
        "independent"
    )

    dependent = database.get_claims_by_type(
        target_id,
        "dependent"
    )

    print(f"Independent claims: {len(independent)}")
    print(f"Dependent claims: {len(dependent)}")

    print("\nIndependent claim numbers:")

    for claim in independent:

        print(f" - Claim {claim['claim_number']}")

    # TEST 6 - Keyword search

    print_section("TEST 6 - KEYWORD SEARCH")

    keyword = "antenna"

    results = database.search_claims(keyword)

    print(f"Keyword: {keyword}")
    print(f"Matching claims: {len(results)}")

    for result in results:

        print(
            f" - {result['patent_id']} | "
            f"Claim {result['claim_number']} | "
            f"{result['category']}"
        )

    # TEST 7 - Retrieve prior art

    print_section("TEST 7 - PRIOR ART DOCUMENTS")

    prior_art = database.get_prior_art()

    for patent in prior_art:

        print(f"\nPatent ID: {patent['patent_id']}")
        print(f"Title: {patent['title']}")
        print(f"Publication: {patent['publication_date']}")

    print(f"\nTotal prior-art documents: {len(prior_art)}")

    # TEST 8 - Missing information

    print_section("TEST 8 - MISSING INFORMATION")

    missing_patent = database.get_patent(
        "US999999999B2"
    )

    missing_claim = database.get_claim(
        target_id,
        999
    )

    print(f"Missing patent: {missing_patent}")
    print(f"Missing claim: {missing_claim}")

    # FINAL VALIDATION

    print_section("QUERY VALIDATION")

    specific_claim = database.get_claim(target_id, 16)

    if (
        len(patents) == 4
        and database.get_patent(target_id) is not None
        and len(claims) == 20
        and specific_claim is not None
        and specific_claim["claim_number"] == 16
        and len(independent) == 4
        and len(dependent) == 16
        and len(results) > 0
        and all(
            keyword.lower() in r["claim_text"].lower()
            for r in results
        )
        and len(prior_art) == 3
        and missing_patent is None
        and missing_claim is None
    ):

        print("Database query validation: PASSED")

    else:

        print("Database query validation: FAILED")


if __name__ == "__main__":
    main()
