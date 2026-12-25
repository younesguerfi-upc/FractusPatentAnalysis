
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
    def parse_json(response, *, reject_duplicates=False):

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

            def unique_object(pairs):
                obj = dict(pairs)
                if len(obj) != len(pairs):
                    raise ValueError("Repeated JSON field")
                return obj

            result = json.loads(cleaned_response, object_pairs_hook=(
                unique_object if reject_duplicates else None
            ))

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

    # ==================================================
    # RAG RESPONSE VALIDATION
    #
    # These checks verify STRUCTURE and CITATION IDS only.
    # A valid source id does NOT prove that the cited passage
    # supports the statement (groundedness). Groundedness must be
    # reviewed separately.
    # ==================================================

    RAG_CLAIM_FIELDS = {
        "claim_summary",
        "element_mapping",
        "missing_information"
    }

    RAG_MAPPING_FIELDS = {
        "element_id",
        "support",
        "source_ids",
        "explanation"
    }

    RAG_SUPPORT_VALUES = ("explicit", "partial", "not_found")

    RAG_QUESTION_FIELDS = {
        "answer",
        "source_ids",
        "insufficient_evidence"
    }

    @staticmethod
    def _check_fields(obj, required, name):

        if not isinstance(obj, dict):
            raise ValueError(f"{name} must be a JSON object.")

        missing = required - set(obj.keys())

        if missing:
            raise ValueError(
                f"{name}: missing fields: {sorted(missing)}"
            )

        unexpected = set(obj.keys()) - required

        if unexpected:
            raise ValueError(
                f"{name}: unexpected fields: {sorted(unexpected)}"
            )

    @staticmethod
    def _check_source_ids(values, allowed_ids, name):

        if not isinstance(values, list):
            raise ValueError(f"{name}: source_ids must be a list.")

        for value in values:

            if not isinstance(value, str):
                raise ValueError(
                    f"{name}: source ids must be strings."
                )

            if value not in allowed_ids:
                raise ValueError(
                    f"{name}: cites unknown source id {value!r}; "
                    f"retrieved ids are {sorted(allowed_ids)}."
                )

        if len(set(values)) != len(values):
            raise ValueError(f"{name}: duplicate source ids.")

    @classmethod
    def validate_rag_claim_response(
        cls, response, source_ids, element_ids
    ):

        allowed_ids = set(source_ids)

        cls._check_fields(
            response, cls.RAG_CLAIM_FIELDS, "RAG response"
        )

        summary = response["claim_summary"]

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Invalid claim summary.")

        missing_information = response["missing_information"]

        if not isinstance(missing_information, list) or not all(
            isinstance(item, str) and item.strip()
            for item in missing_information
        ):
            raise ValueError(
                "missing_information must be a list of strings."
            )

        mapping = response["element_mapping"]

        if not isinstance(mapping, list):
            raise ValueError("element_mapping must be a list.")

        returned_ids = []

        for item in mapping:

            cls._check_fields(
                item, cls.RAG_MAPPING_FIELDS, "element_mapping item"
            )

            element_id = item["element_id"]
            name = f"Element {element_id}"

            returned_ids.append(element_id)

            if item["support"] not in cls.RAG_SUPPORT_VALUES:
                raise ValueError(
                    f"{name}: invalid support value "
                    f"{item['support']!r}."
                )

            cls._check_source_ids(item["source_ids"], allowed_ids, name)

            if item["support"] == "not_found" and item["source_ids"]:
                raise ValueError(
                    f"{name}: 'not_found' must not cite sources."
                )

            if item["support"] != "not_found" and not item["source_ids"]:
                raise ValueError(
                    f"{name}: '{item['support']}' requires "
                    "at least one source id."
                )

            explanation = item["explanation"]

            if not isinstance(explanation, str) or not explanation.strip():
                raise ValueError(f"{name}: invalid explanation.")

        if sorted(returned_ids) != sorted(element_ids):
            raise ValueError(
                "element_mapping must contain each element exactly "
                f"once. Expected {list(element_ids)}, "
                f"got {returned_ids}."
            )

        return True

    @classmethod
    def validate_rag_question_response(cls, response, source_ids):

        cls._check_fields(
            response, cls.RAG_QUESTION_FIELDS, "RAG response"
        )

        answer = response["answer"]

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Invalid answer.")

        insufficient = response["insufficient_evidence"]

        if not isinstance(insufficient, bool):
            raise ValueError(
                "insufficient_evidence must be true or false."
            )

        cls._check_source_ids(
            response["source_ids"], set(source_ids), "Answer"
        )

        if insufficient and response["source_ids"]:
            raise ValueError(
                "An insufficient-evidence answer must not cite sources."
            )

        if not insufficient and not response["source_ids"]:
            raise ValueError(
                "An answer must cite at least one source id."
            )

        return True
