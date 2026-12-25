
import os
import time
import requests

from pathlib import Path
from dotenv import load_dotenv


class LLMClient:

    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, *, max_tokens=4096, max_attempts=3):

        self.max_tokens = max_tokens
        self.max_attempts = max_attempts
        self.attempts = []

        project_root = Path(__file__).resolve().parent.parent

        load_dotenv(project_root / ".env")

        self.api_key = os.getenv("OPENROUTER_API_KEY")

        self.model = os.getenv(
            "OPENROUTER_MODEL",
            "openrouter/free"
        )

        if not self.api_key:
            raise ValueError("OpenRouter API key is missing.")

        if self.model != "openrouter/free":
            raise ValueError("Only the free router is enabled.")

    def generate_response(self, prompt):

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an AI assistant specializing "
                        "in patent technology. Follow the "
                        "requested output format precisely."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.1,
            "max_tokens": self.max_tokens
        }

        max_attempts = self.max_attempts
        self.attempts = []

        for attempt in range(1, max_attempts + 1):

            print(f"\nLLM request attempt: {attempt}/{max_attempts}")

            started = time.perf_counter()
            response = requests.post(
                self.BASE_URL,
                headers=headers,
                json=payload,
                timeout=120
            )

            response.raise_for_status()

            result = response.json()

            choices = result.get("choices") or []

            choice = choices[0] if choices else {}

            message = choice.get("message") or {}

            content = message.get("content")

            actual_model = result.get("model", self.model)

            finish_reason = choice.get("finish_reason")

            usage = result.get("usage") or {}
            self.attempts.append({
                "model": result.get("model"), "usage": usage,
                "finish_reason": finish_reason,
                "seconds": round(time.perf_counter() - started, 3),
            })

            print("Actual model:", actual_model)
            print("Finish reason:", finish_reason)
            print("Token usage:", usage)

            if (
                isinstance(content, str)
                and content.strip()
                and finish_reason not in ("length", "error", "content_filter")
            ):

                return {
                    "model": actual_model,
                    "response": content.strip(),
                    "usage": usage
                }

            print("Empty or incomplete LLM response.")

            if finish_reason == "content_filter":
                raise ValueError("The LLM response was filtered.")

            if attempt < max_attempts:

                print("Retrying in 3 seconds...")

                time.sleep(3)

        raise ValueError(
            "The LLM failed to return a complete response "
            f"after {max_attempts} attempts."
        )
