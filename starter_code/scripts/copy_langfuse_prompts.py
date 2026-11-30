"""
Copy the assistant's prompts from one Langfuse project to another.

Use this when moving from self-hosted Langfuse to Langfuse Cloud: the app
loads its prompts from Langfuse at startup, so the new project needs them
before the app can run.

The source project is read from the SOURCE_LANGFUSE_* variables and the
destination from the usual LANGFUSE_* variables the app uses:

    SOURCE_LANGFUSE_PUBLIC_KEY, SOURCE_LANGFUSE_SECRET_KEY, SOURCE_LANGFUSE_BASE_URL
    LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL

Run from starter_code/:

    uv run python scripts/copy_langfuse_prompts.py

Each run creates a new version of every prompt in the destination and gives
it the "production" label (the version the app fetches by default).
"""
import os
import sys
from pathlib import Path

import dotenv
from langfuse import Langfuse

# Make starter_code/ importable so the prompt names are defined in one place
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from assistant import PROMPT_NAMES  # noqa: E402

# Label the app fetches when no version or label is given
PRODUCTION_LABEL = "production"


def langfuse_client_from_env(prefix: str) -> Langfuse:
    """
    Create a Langfuse client from <prefix>LANGFUSE_* environment variables.

    :param
        prefix (str): "" for the app's own project, "SOURCE_" for the project
            the prompts are copied from.

    :returns
        Langfuse: Client for that project. Tracing is disabled because the
            script only reads and writes prompts.

    :raises
        KeyError: If one of the three variables is not set.
    """
    return Langfuse(
        public_key=os.environ[f"{prefix}LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ[f"{prefix}LANGFUSE_SECRET_KEY"],
        base_url=os.environ[f"{prefix}LANGFUSE_BASE_URL"],
        tracing_enabled=False,
    )


def to_create_messages(messages: list[dict]) -> list[dict]:
    """
    Convert chat messages read from Langfuse into the form create_prompt takes.

    Fetched messages carry a "type" field ("message" or "placeholder") that
    create_prompt rejects for ordinary messages, so those are reduced to
    role and content. Placeholders keep their type and name.

    :param
        messages (list[dict]): Messages from a fetched chat prompt's `.prompt`.

    :returns
        list[dict]: Messages ready to pass to create_prompt.
    """
    converted = []
    for message in messages:
        if message.get("type") == "placeholder":
            converted.append({"type": "placeholder", "name": message["name"]})
        else:
            converted.append({"role": message["role"], "content": message["content"]})
    return converted


def copy_prompt(source: Langfuse, destination: Langfuse, name: str) -> int:
    """
    Copy the production version of one chat prompt to another project.

    The prompt messages and config are copied as they are, so any edits made
    in the source project's UI carry over.

    :param
        source (Langfuse): Client for the project to copy from.
        destination (Langfuse): Client for the project to copy to.
        name (str): Prompt name, the same in both projects.

    :returns
        int: Version number of the new prompt in the destination project.
    """
    # Bypass the SDK's prompt cache so the latest production version is read
    source_prompt = source.get_prompt(name, type="chat", cache_ttl_seconds=0)
    new_prompt = destination.create_prompt(
        name=name,
        type="chat",
        prompt=to_create_messages(source_prompt.prompt),
        config=source_prompt.config,
        labels=[PRODUCTION_LABEL],
        commit_message=f"Copied from version {source_prompt.version} of the source project",
    )
    return new_prompt.version


def main() -> None:
    """Copy every prompt the assistant uses and report the new versions."""
    dotenv.load_dotenv()
    source = langfuse_client_from_env("SOURCE_")
    destination = langfuse_client_from_env("")

    for name in PROMPT_NAMES:
        version = copy_prompt(source, destination, name)
        print(f"Copied {name} -> version {version} ({PRODUCTION_LABEL})")


if __name__ == "__main__":
    main()
