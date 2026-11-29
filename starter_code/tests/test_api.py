"""
Tests for the FastAPI layer in main.py.

The real assistant needs Langfuse, Redis, Qdrant and the LLM proxy, so these
tests swap in a fake assistant and only check the HTTP behavior: request
validation, the response shape and how errors map to status codes.
"""
import httpx
import openai
import pytest
from fastapi.testclient import TestClient

import main
from assistant import TurnResult


class FakeAssistant:
    """Stand-in for SmartphoneAssistant that returns a canned result or raises."""

    def __init__(self, result: TurnResult | None = None, error: Exception | None = None):
        """
        :param
            result (TurnResult | None): Value `answer` returns.
            error (Exception | None): Exception `answer` raises instead, if set.
        """
        self.result = result or TurnResult(response="canned answer")
        self.error = error
        self.calls = []

    async def answer(self, user_input: str, user_id: str, session_id: str) -> TurnResult:
        """Record the call, then raise `error` or return `result`."""
        self.calls.append((user_input, user_id, session_id))
        if self.error:
            raise self.error
        return self.result


class FakeLangfuse:
    """Stand-in for the Langfuse client so shutdown does not need a server."""

    def flush(self) -> None:
        """Do nothing."""


def make_client(monkeypatch, fake: FakeAssistant) -> TestClient:
    """
    Build a TestClient whose app uses `fake` instead of the real assistant.

    :param
        monkeypatch: pytest fixture used to replace module attributes.
        fake (FakeAssistant): Assistant the app should use.

    :returns
        TestClient: Client for the app (enter it with `with` to run startup).
    """
    monkeypatch.setattr(main, "SmartphoneAssistant", lambda: fake)
    monkeypatch.setattr(main, "get_client", lambda: FakeLangfuse())
    return TestClient(main.app)


VALID_BODY = {"user_input": "Tell me about the Pixel 7", "user_id": "James", "session_id": "s1"}


def make_openai_error(error_class, status_code: int):
    """
    Build an openai APIStatusError subclass instance with a fake HTTP response.

    :param
        error_class: openai exception class to instantiate.
        status_code (int): HTTP status of the fake response.
    """
    response = httpx.Response(status_code, request=httpx.Request("POST", "http://proxy/chat"))
    return error_class("proxy error", response=response, body=None)


def test_health(monkeypatch):
    """GET /health reports the service is up."""
    with make_client(monkeypatch, FakeAssistant()) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_and_passes_ids(monkeypatch):
    """POST /ask forwards the request fields and returns the answer with the IDs."""
    fake = FakeAssistant()
    with make_client(monkeypatch, fake) as client:
        response = client.post("/ask", json=VALID_BODY)

    assert response.status_code == 200
    assert response.json() == {
        "response": "canned answer", "blocked": False, "user_id": "James", "session_id": "s1",
    }
    assert fake.calls == [("Tell me about the Pixel 7", "James", "s1")]


def test_ask_reports_blocked_input(monkeypatch):
    """A guardrail refusal comes back with blocked set to true."""
    fake = FakeAssistant(result=TurnResult(response="I can't respond to that.", blocked=True))
    with make_client(monkeypatch, fake) as client:
        body = client.post("/ask", json=VALID_BODY).json()

    assert body["blocked"] is True
    assert body["response"] == "I can't respond to that."


@pytest.mark.parametrize("missing", ["user_input", "user_id", "session_id"])
def test_ask_rejects_missing_fields(monkeypatch, missing):
    """Each QueryRequest field is required; leaving one out gives 422."""
    body = {k: v for k, v in VALID_BODY.items() if k != missing}
    with make_client(monkeypatch, FakeAssistant()) as client:
        assert client.post("/ask", json=body).status_code == 422


@pytest.mark.parametrize(
    "error, expected_status",
    [
        (make_openai_error(openai.RateLimitError, 429), 429),
        (make_openai_error(openai.BadRequestError, 400), 502),
        (RuntimeError("boom"), 500),
    ],
)
def test_ask_maps_errors_to_status_codes(monkeypatch, error, expected_status):
    """Rate limits give 429, other LLM proxy errors 502, anything else 500."""
    with make_client(monkeypatch, FakeAssistant(error=error)) as client:
        response = client.post("/ask", json=VALID_BODY)

    assert response.status_code == expected_status
    # Internal error details must not leak to the caller
    assert "boom" not in response.text
