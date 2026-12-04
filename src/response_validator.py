
import json
import re


class ResponseValidator:

    REQUIRED_FIELDS = {
        "technical_summary",
        "technical_features",
        "introduced_features",
        "inherited_features",
        "missing_information"
    }

    LIST_FIELDS = [
        "technical_features",
        "introduced_features",
        "inherited_features",
        "missing_information"
    ]

    @staticmethod
    def parse_json(response):

        if not isinstance(response, str):
            raise ValueError("LLM response must be a string.")

        cleaned_response = response.strip()

        # Remove Markdown JSON fences if present

        cleaned_response = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned_response,
            flags=re.IGNORECASE
        )

        cleaned_response = re.sub(
            r"\s*```$",
            "",
            cleaned_response
        )

        try:

            result = json.loads(cleaned_response)

        except json.JSONDecodeError as error:

            raise ValueError(
                "The LLM returned invalid JSON."
            ) from error

        if not isinstance(result, dict):

            raise ValueError(
                "The response must be a JSON object."
            )

        return result

    @classmethod
    def validate_response(cls, response, context):

        if not isinstance(response, dict):

            raise ValueError("Invalid response object.")

        missing_fields = (
            cls.REQUIRED_FIELDS - set(response.keys())
        )

        if missing_fields:

            raise ValueError(
                f"Missing fields: {sorted(missing_fields)}"
            )

        unexpected_fields = (
            set(response.keys()) - cls.REQUIRED_FIELDS
        )

        if unexpected_fields:

            raise ValueError(
                f"Unexpected fields: {sorted(unexpected_fields)}"
            )

        summary = response["technical_summary"]

        if not isinstance(summary, str) or not summary.strip():

            raise ValueError("Invalid technical summary.")

        for field in cls.LIST_FIELDS:

            values = response[field]

            if not isinstance(values, list):

                raise ValueError(
                    f"{field} must be a list."
                )

            for value in values:

                if not isinstance(value, str) or not value.strip():

                    raise ValueError(
                        f"{field} contains an invalid value."
                    )

        # Verify claim dependency consistency

        dependencies = context["all_dependencies"]

        if not dependencies and response["inherited_features"]:

            raise ValueError(
                "A claim without dependencies cannot "
                "contain inherited claim limitations."
            )

        return True
