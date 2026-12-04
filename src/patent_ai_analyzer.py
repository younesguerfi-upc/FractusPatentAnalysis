
from src.patent_database import PatentDatabase
from src.llm_client import LLMClient
from src.prompt_builder import PromptBuilder
from src.response_validator import ResponseValidator


class PatentAIAnalyzer:

    def __init__(self):

        self.database = PatentDatabase()
        self.llm_client = LLMClient()
        self.prompt_builder = PromptBuilder()

    def analyze_claim(self, patent_id, claim_number):

        patent_id = patent_id.strip().upper()

        if not patent_id:
            raise ValueError("Patent ID cannot be empty.")

        if not isinstance(claim_number, int) or claim_number <= 0:
            raise ValueError("Invalid claim number.")

        # Retrieve patent information

        patent = self.database.get_patent(patent_id)

        if patent is None:
            raise ValueError(
                f"Patent {patent_id} not found."
            )

        # Retrieve complete claim context

        context = self.database.get_claim_context(
            patent_id,
            claim_number
        )

        if context is None:
            raise ValueError(
                f"Claim {claim_number} not found."
            )

        # Build the prompt

        prompt = self.prompt_builder.build_claim_prompt(
            patent,
            context
        )

        # Generate AI analysis

        result = self.llm_client.generate_response(prompt)

        # Prepare the analysis result

        return {
            "patent_id": patent_id,
            "patent_title": patent["title"],
            "claim_number": claim_number,
            "claim_type": context["selected_claim"]["claim_type"],
            "direct_dependencies": [
                claim["claim_number"]
                for claim in context["direct_dependencies"]
            ],
            "all_dependencies": [
                claim["claim_number"]
                for claim in context["all_dependencies"]
            ],
            "context_claims": context["total_context_claims"],
            "model": result["model"],
            "analysis": result["response"],
            "usage": result["usage"]
        }

    def analyze_claim_structured(self, patent_id, claim_number):

        patent_id = patent_id.strip().upper()

        if not patent_id:

            raise ValueError("Patent ID cannot be empty.")

        if type(claim_number) is not int or claim_number <= 0:

            raise ValueError("Invalid claim number.")

        # Retrieve patent information

        patent = self.database.get_patent(patent_id)

        if patent is None:

            raise ValueError(
                f"Patent {patent_id} not found."
            )

        # Retrieve claim context

        context = self.database.get_claim_context(
            patent_id,
            claim_number
        )

        if context is None:

            raise ValueError(
                f"Claim {claim_number} not found."
            )

        # Generate structured prompt

        prompt = (
            self.prompt_builder.build_structured_claim_prompt(
                patent,
                context
            )
        )

        # Send prompt to the LLM

        result = self.llm_client.generate_response(prompt)

        # Convert the response to JSON

        structured_analysis = ResponseValidator.parse_json(
            result["response"]
        )

        # Validate the response

        ResponseValidator.validate_response(
            structured_analysis,
            context
        )

        # Combine database information and AI analysis

        return {
            "patent_id": patent_id,
            "patent_title": patent["title"],
            "claim_number": claim_number,
            "claim_type": context["selected_claim"]["claim_type"],

            "direct_dependencies": [
                claim["claim_number"]
                for claim in context["direct_dependencies"]
            ],

            "all_dependencies": [
                claim["claim_number"]
                for claim in context["all_dependencies"]
            ],

            "context_claims": context["total_context_claims"],

            "analysis": structured_analysis,

            "model": result["model"],
            "usage": result["usage"],
            "validation_status": "PASSED"
        }

