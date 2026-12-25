"""Offline checks for process cancellation and shared generation budget."""
import sys
from time import perf_counter
from unittest.mock import Mock

import pytest

from src import validity_worker as worker


def test_stalled_subprocess_is_stopped():
    start = perf_counter()
    with pytest.raises(TimeoutError):
        worker.run_worker([sys.executable, "-c", "import time; time.sleep(20)"],
                          "public fixture", start + 0.4)
    assert perf_counter() - start < 5


def test_expired_budget_never_starts_another_process(monkeypatch):
    process = Mock()
    monkeypatch.setattr(worker.subprocess, "Popen", process)
    with pytest.raises(TimeoutError):
        worker.DeadlineClient(0).generate_response("test")
    process.assert_not_called()


def test_regeneration_keeps_same_deadline(monkeypatch):
    run = Mock(side_effect=[{"attempts": [{"model": "fixture"}], "reply": {"response": "bad"}},
                            TimeoutError()])
    monkeypatch.setattr(worker, "run_worker", run)
    client = worker.DeadlineClient(120)
    assert client.generate_response("first")["response"] == "bad"
    with pytest.raises(TimeoutError):
        client.generate_response("repair")
    assert run.call_args_list[0].args[2] == run.call_args_list[1].args[2]
    assert client.attempts == []


def test_worker_redacts_request_errors(monkeypatch):
    client = Mock(attempts=[])
    client.generate_response.side_effect = worker.requests.ConnectionError("sensitive content")
    monkeypatch.setattr(worker, "LLMClient", Mock(return_value=client))
    assert worker.generate("fixture") == {"error": "Network error during generation.", "attempts": []}


def test_unicode_transport():
    reply = worker.run_worker(
        [sys.executable, "-c", "import sys,json; print(json.dumps(sys.stdin.buffer.read().decode()))"],
        "§103 – antenna", perf_counter() + 10)
    assert reply == "§103 – antenna"
