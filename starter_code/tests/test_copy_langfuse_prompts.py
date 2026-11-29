"""Tests for copying prompts between Langfuse projects (no Langfuse needed)."""
from types import SimpleNamespace

from scripts.copy_langfuse_prompts import PRODUCTION_LABEL, copy_prompt, to_create_messages


class FakeSource:
    """Stands in for the source Langfuse client and returns one stored prompt."""

    def __init__(self):
        self.get_calls = []

    def get_prompt(self, name, **kwargs):
        self.get_calls.append((name, kwargs))
        return SimpleNamespace(
            # Fetched messages carry a "type" field, as real Langfuse prompts do
            prompt=[{"type": "message", "role": "system", "content": "Question: {{user_input}}"}],
            config={"temperature": 0},
            version=3,
        )


class FakeDestination:
    """Stands in for the destination Langfuse client and records what is created."""

    def __init__(self):
        self.created = []

    def create_prompt(self, **kwargs):
        self.created.append(kwargs)
        return SimpleNamespace(version=1)


def test_copy_prompt_copies_messages_config_and_label():
    """The production prompt is copied unchanged and labeled production."""
    source, destination = FakeSource(), FakeDestination()

    version = copy_prompt(source, destination, "context_system_prompt")

    assert version == 1
    # The latest version is fetched, not a cached copy
    assert source.get_calls == [("context_system_prompt", {"type": "chat", "cache_ttl_seconds": 0})]
    created = destination.created[0]
    assert created["name"] == "context_system_prompt"
    assert created["type"] == "chat"
    assert created["prompt"] == [{"role": "system", "content": "Question: {{user_input}}"}]
    assert created["config"] == {"temperature": 0}
    assert created["labels"] == [PRODUCTION_LABEL]
    assert "version 3" in created["commit_message"]


def test_to_create_messages_drops_type_and_keeps_placeholders():
    """Ordinary messages lose their "type" field; placeholders keep type and name."""
    fetched = [
        {"type": "message", "role": "system", "content": "Hi {{user_id}}"},
        {"type": "placeholder", "name": "conversation"},
    ]

    assert to_create_messages(fetched) == [
        {"role": "system", "content": "Hi {{user_id}}"},
        {"type": "placeholder", "name": "conversation"},
    ]
