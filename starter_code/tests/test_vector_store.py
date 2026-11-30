"""Tests for turning the smartphone catalog into documents (no Qdrant needed)."""
import json

import pytest

import vector_store
from assistant import DATASET_PATH
from vector_store import DEFAULT_QDRANT_URL, create_qdrant_client, load_smartphone_documents


def test_one_document_per_catalog_entry():
    """The bundled catalog yields one document per entry, each naming its model."""
    with open(DATASET_PATH) as f:
        entries = json.load(f)

    documents = load_smartphone_documents(str(DATASET_PATH))

    assert len(documents) == len(entries)
    assert documents[0].page_content.startswith(f"Model: {entries[0]['model']}\n")


def test_missing_fields_become_empty(tmp_path):
    """Fields absent from an entry are written as empty values, keeping the layout."""
    path = tmp_path / "phones.json"
    path.write_text(json.dumps([{"model": "Test Phone", "price": "100"}]))

    content = load_smartphone_documents(str(path))[0].page_content

    assert "Model: Test Phone\nPrice: 100\nRating: \n" in content
    assert content.endswith("In Stock: ")
    assert len(content.splitlines()) == 12


@pytest.fixture
def captured_client_args(monkeypatch):
    """Replace QdrantClient with a stub that records its keyword arguments."""
    captured = {}
    monkeypatch.setattr(vector_store, "QdrantClient", lambda **kwargs: captured.update(kwargs))
    return captured


def test_qdrant_client_uses_cloud_url_and_key(monkeypatch, captured_client_args):
    """QDRANT_URL and QDRANT_API_KEY are passed to the client (Qdrant Cloud)."""
    monkeypatch.setenv("QDRANT_URL", "https://example.cloud.qdrant.io:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")

    create_qdrant_client()

    assert captured_client_args == {"url": "https://example.cloud.qdrant.io:6333", "api_key": "test-key"}


@pytest.mark.parametrize("api_key", [None, ""])
def test_qdrant_client_defaults_to_local_without_key(monkeypatch, captured_client_args, api_key):
    """Without the variables, the client targets local Qdrant and sends no key."""
    monkeypatch.delenv("QDRANT_URL", raising=False)
    if api_key is None:
        monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    else:
        monkeypatch.setenv("QDRANT_API_KEY", api_key)

    create_qdrant_client()

    assert captured_client_args == {"url": DEFAULT_QDRANT_URL, "api_key": None}
