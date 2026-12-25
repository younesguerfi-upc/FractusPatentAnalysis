
import re


class ClaimAnalyzer:

    @staticmethod
    def analyze_claims(claims):

        analyzed_claims = []

        for claim in claims:

            claim_number = claim["claim_number"]
            raw_text = claim["claim_text"]

            # Remove the leading claim number
            clean_text = re.sub(
                r"^\s*\d+\.\s*",
                "",
                raw_text
            )

            # Find references to other claims
            references = set()
            for group in re.findall(
                r"\bclaims?\s+(\d+(?:\s*(?:[-–—,]|\bto\b|\bthrough\b|\band\b|\bor\b)\s*(?:(?:and|or)\s+)?\d+)*)",
                clean_text, re.I,
            ):
                for first, last in re.findall(
                    r"(\d+)(?:\s*(?:[-–—]|to|through)\s*(\d+))?", group, re.I
                ):
                    start, end = int(first), int(last or first)
                    if end < start or end - start > 1000:
                        raise ValueError("Invalid claim range")
                    references.update(range(start, end + 1))
            dependencies = sorted(references)

            # Preliminary classification
            if dependencies:
                claim_type = "dependent"
            else:
                claim_type = "independent"

            analyzed_claims.append({
                "claim_number": claim_number,
                "raw_claim_text": raw_text,
                "claim_text": clean_text,
                "claim_type": claim_type,
                "depends_on": dependencies
            })

        return analyzed_claims

    @staticmethod
    def validate_claims(claims, expected_count=None):

        numbers = [
            claim["claim_number"]
            for claim in claims
        ]

        empty_claims = [
            claim["claim_number"]
            for claim in claims
            if not claim["claim_text"].strip()
        ]

        invalid_dependencies = []

        for claim in claims:

            for dependency in claim["depends_on"]:

                if (
                    dependency not in numbers
                    or dependency >= claim["claim_number"]
                ):
                    invalid_dependencies.append({
                        "claim": claim["claim_number"],
                        "reference": dependency
                    })

        return {
            "total_claims": len(claims),

            "expected_count_matches": (
                len(claims) == expected_count
                if expected_count is not None
                else None
            ),

            "independent_claims": sum(
                c["claim_type"] == "independent"
                for c in claims
            ),

            "dependent_claims": sum(
                c["claim_type"] == "dependent"
                for c in claims
            ),

            "duplicate_numbers": (
                len(numbers) != len(set(numbers))
            ),

            "sequential_numbering": (
                numbers == list(
                    range(1, len(claims) + 1)
                )
            ),

            "empty_claims": empty_claims,

            "invalid_dependencies": invalid_dependencies
        }
