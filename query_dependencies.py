
from src.patent_database import PatentDatabase


def print_section(title):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def claim_numbers(claims):

    return [
        claim["claim_number"]
        for claim in claims
    ]


def main():

    print_section("FRACTUS - Claim Dependency Analysis")

    database = PatentDatabase()

    patent_id = "US9692528B2"

    # TEST 1 - Direct dependencies

    print_section("TEST 1 - DIRECT DEPENDENCIES")

    direct = database.get_direct_dependencies(
        patent_id, 16
    )

    print("Selected claim: 16")
    print(f"Direct dependencies: {claim_numbers(direct)}")

    # TEST 2 - Recursive dependencies

    print_section("TEST 2 - RECURSIVE DEPENDENCIES")

    recursive = database.get_all_dependencies(
        patent_id, 16
    )

    print("Selected claim: 16")
    print(f"All dependencies: {claim_numbers(recursive)}")

    # TEST 3 - Complete claim context

    print_section("TEST 3 - COMPLETE CLAIM CONTEXT")

    context = database.get_claim_context(
        patent_id, 16
    )

    print(f"Patent ID: {context['patent_id']}")
    print(
        f"Selected claim: "
        f"{context['selected_claim']['claim_number']}"
    )

    print(
        f"Direct dependencies: "
        f"{claim_numbers(context['direct_dependencies'])}"
    )

    print(
        f"All dependencies: "
        f"{claim_numbers(context['all_dependencies'])}"
    )

    print(
        f"Complete context: "
        f"{claim_numbers(context['complete_context'])}"
    )

    print(
        f"Total context claims: "
        f"{context['total_context_claims']}"
    )

    # TEST 4 - Display complete claim texts

    print_section("TEST 4 - COMPLETE CLAIM TEXTS")

    for claim in context["complete_context"]:

        print(f"\nClaim {claim['claim_number']}")
        print(f"Type: {claim['claim_type']}")
        print(f"Text: {claim['claim_text']}")

    # TEST 5 - Reverse dependencies

    print_section("TEST 5 - REVERSE DEPENDENCIES")

    dependent = database.get_dependent_claims(
        patent_id, 15
    )

    print("Selected claim: 15")
    print(
        f"Referencing claims: "
        f"{claim_numbers(dependent)}"
    )

    # TEST 6 - Independent claim

    print_section("TEST 6 - INDEPENDENT CLAIM")

    independent_context = database.get_claim_context(
        patent_id, 14
    )

    print("Selected claim: 14")

    print(
        f"All dependencies: "
        f"{claim_numbers(independent_context['all_dependencies'])}"
    )

    print(
        f"Total context claims: "
        f"{independent_context['total_context_claims']}"
    )

    # TEST 7 - Missing claim

    print_section("TEST 7 - MISSING CLAIM")

    missing = database.get_claim_context(
        patent_id, 999
    )

    print(f"Missing claim context: {missing}")

    # FINAL VALIDATION

    print_section("DEPENDENCY VALIDATION")

    if (
        claim_numbers(direct) == [15]
        and claim_numbers(recursive) == [14, 15]
        and claim_numbers(
            context["complete_context"]
        ) == [14, 15, 16]
        and context["total_context_claims"] == 3
        and claim_numbers(dependent) == [16, 17]
        and independent_context["all_dependencies"] == []
        and independent_context["total_context_claims"] == 1
        and missing is None
    ):

        print("Claim dependency validation: PASSED")

    else:

        print("Claim dependency validation: FAILED")


if __name__ == "__main__":
    main()
