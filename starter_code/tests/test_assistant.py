"""Tests for the assistant helpers that do not need any external service."""
import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage

import assistant
from assistant import SmartphoneAssistant, generate_context


def test_generate_context_without_tool_calls():
    """With no tool calls, a note is appended after the AI message."""
    conversation = []
    message = AIMessage(content="hello")

    asyncio.run(generate_context(message, conversation))

    assert conversation[0] is message
    assert "No tool calls found" in conversation[1].content
    assert len(conversation) == 2


def test_generate_context_runs_smartphone_tool(monkeypatch):
    """A SmartphoneInfo call is answered with a ToolMessage linked to the call ID."""
    fake_store = SimpleNamespace(
        similarity_search=lambda query, k: [SimpleNamespace(page_content=f"Model: {query}")]
    )
    monkeypatch.setattr(assistant, "get_product_store", lambda path, model: fake_store)
    monkeypatch.setattr(assistant, "get_embeddings_model", lambda: None)
    message = AIMessage(
        content="",
        tool_calls=[{"name": "SmartphoneInfo", "args": {"model": "Pixel 7"}, "id": "call-1"}],
    )
    conversation = []

    asyncio.run(generate_context(message, conversation))

    assert isinstance(conversation[1], ToolMessage)
    assert conversation[1].tool_call_id == "call-1"
    assert conversation[1].content == "Model: Pixel 7"


def make_rails_result(output_data: dict, content: str = "refused"):
    """Build an object shaped like a NeMo Guardrails GenerationResponse."""
    return SimpleNamespace(output_data=output_data, response=[{"role": "assistant", "content": content}])


def run_check(output_data: dict):
    """
    Run SmartphoneAssistant.check_input with fake rails returning `output_data`.

    The constructor is skipped (it would call Langfuse); only `rails` is set.
    """
    async def fake_generate_async(**kwargs):
        return make_rails_result(output_data)

    instance = SmartphoneAssistant.__new__(SmartphoneAssistant)
    instance.rails = SimpleNamespace(generate_async=fake_generate_async)
    return asyncio.run(instance.check_input("question"))


def test_check_input_allows():
    """An allowed input is not blocked and has no message."""
    check = run_check({"allowed": True, "triggered_input_rail": None})
    assert check.blocked is False
    assert check.message == ""


def test_check_input_blocks_on_triggered_rail():
    """A triggered rail blocks the input and returns the refusal and rail name."""
    check = run_check({"allowed": False, "triggered_input_rail": "self check input"})
    assert check.blocked is True
    assert check.message == "refused"
    assert check.triggered_rail == "self check input"
