"""Tests for turning the smartphone catalog into documents (no Qdrant needed)."""
import json

from assistant import DATASET_PATH
from vector_store import load_smartphone_documents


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
