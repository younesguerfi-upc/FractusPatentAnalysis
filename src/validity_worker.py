"""Run one OpenRouter request in a disposable process for a hard local deadline."""
import contextlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import requests

from src.llm_client import LLMClient


def run_worker(command, prompt, deadline):
    """Use pipes so patent text never appears in process arguments or files."""
    if perf_counter() >= deadline:
        raise TimeoutError
    with subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as process:
        try:
            output, _ = process.communicate(prompt.encode("utf-8"),
                                            timeout=max(0, deadline - perf_counter()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise TimeoutError from None
        if perf_counter() >= deadline:
            raise TimeoutError
        if process.returncode:
            raise ValueError("Generation worker failed")
    return json.loads(output)


class DeadlineClient:
    """Share one monotonic deadline across the initial and correction calls."""

    def __init__(self, seconds):
        self.deadline = perf_counter() + seconds
        self.attempts = []

    def generate_response(self, prompt):
        self.attempts = []
        data = run_worker([sys.executable, "-B", "-m", "src.validity_worker"],
                          prompt, self.deadline)
        self.attempts = data["attempts"]
        if "error" in data:
            raise GenerationFailure(data["error"])
        return data["reply"]


class GenerationFailure(Exception):
    """Safe, fixed diagnostic from the worker."""


def generate(prompt):
    try:
        client = LLMClient(max_tokens=8192, max_attempts=1)
    except ValueError:
        return {"error": "Check the OpenRouter API key and free router configuration.", "attempts": []}
    try:
        return {"reply": client.generate_response(prompt), "attempts": client.attempts}
    except requests.HTTPError as error:
        status = error.response.status_code if error.response is not None else "unknown"
        message = f"OpenRouter returned HTTP {status}."
    except requests.RequestException:
        message = "Network error during generation."
    except (ValueError, KeyError, TypeError, AttributeError):
        message = "No complete model response. Review the attempt metadata."
    return {"error": message, "attempts": client.attempts}


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        result = generate(sys.stdin.buffer.read().decode("utf-8"))
    print(json.dumps(result))
