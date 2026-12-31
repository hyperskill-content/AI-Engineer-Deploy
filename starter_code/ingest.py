"""
One-off job: load datasets/smartphones.json, embed every phone and store the vectors in Qdrant.

Run it once per Qdrant instance (local or Qdrant Cloud) before starting the service:

    uv run python ingest.py             # does nothing if the collection already exists
    uv run python ingest.py --recreate  # drops the collection and builds it again

It uses the same settings as the service (QDRANT_URL, QDRANT_API_KEY and the embeddings model),
so the stored vectors always match the model that embeds the questions.
"""
import argparse
import json
import sys

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from main import COLLECTION_NAME, DATASET_PATH, QDRANT_API_KEY, QDRANT_URL, embeddings_model, langfuse


def load_documents(json_path) -> list[Document]:
    """
    Load the smartphones JSON file and convert each entry to a Document.

    :param
        json_path: Path to the JSON file containing smartphone data.

    :returns
        list[Document]: One document per smartphone.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    documents = []
    for entry in data:
        # Build a readable content string from the JSON entry
        content = (
            f"Model: {entry.get('model', '')}\n"
            f"Price: {entry.get('price', '')}\n"
            f"Rating: {entry.get('rating', '')}\n"
            f"SIM: {entry.get('sim', '')}\n"
            f"Processor: {entry.get('processor', '')}\n"
            f"RAM: {entry.get('ram', '')}\n"
            f"Battery: {entry.get('battery', '')}\n"
            f"Display: {entry.get('display', '')}\n"
            f"Camera: {entry.get('camera', '')}\n"
            f"Card: {entry.get('card', '')}\n"
            f"OS: {entry.get('os', '')}\n"
            f"In Stock: {entry.get('in_stock', '')}"
        )
        documents.append(Document(page_content=content))

    return documents


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed the smartphone catalog into Qdrant.")
    parser.add_argument("--recreate", action="store_true", help="drop the collection first if it exists")
    args = parser.parse_args()

    qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    if qdrant_client.collection_exists(collection_name=COLLECTION_NAME):
        if not args.recreate:
            count = qdrant_client.count(collection_name=COLLECTION_NAME).count
            print(f"Collection '{COLLECTION_NAME}' already exists at {QDRANT_URL} with {count} points. Nothing to do.")
            return 0
        qdrant_client.delete_collection(collection_name=COLLECTION_NAME)
        print(f"Dropped collection '{COLLECTION_NAME}'.")

    documents = load_documents(DATASET_PATH)
    print(f"Loaded {len(documents)} documents from {DATASET_PATH.name}.")

    # Ask the embeddings model for its vector size instead of hard-coding it
    vector_size = len(embeddings_model.embed_query("vector size probe"))

    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )

    qdrant_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings_model,
    )
    qdrant_store.add_documents(documents=documents)

    count = qdrant_client.count(collection_name=COLLECTION_NAME).count
    print(f"Stored {count} points ({vector_size} dimensions, cosine) in '{COLLECTION_NAME}' at {QDRANT_URL}.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        # main.py creates the Langfuse client on import; send what it buffered before exiting
        langfuse.flush()
