"""
Smartphone product database backed by a Qdrant vector store.

The vector store is built lazily: nothing is loaded or embedded when the API
starts. The first time the SmartphoneInfo tool needs the database,
`get_product_store` builds it (or connects to the existing collection) and
caches it for every later call.
"""
import json
import os
import threading

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langfuse import observe

# Name of the Qdrant collection that holds the smartphone documents
COLLECTION_NAME = "smartphones"

# Length of each embedding vector (dimensions). 1536 matches
# text-embedding-ada-002; change it if you switch embeddings models.
EMBEDDING_SIZE = 1536

# Qdrant server used when the QDRANT_URL environment variable is not set
# (the local Docker container). In production QDRANT_URL points at the
# Qdrant Cloud cluster and QDRANT_API_KEY holds its API key.
DEFAULT_QDRANT_URL = "http://localhost:6333"

# Cached vector store and the lock that stops two concurrent requests from
# building it at the same time
_product_store: QdrantVectorStore | None = None
_product_store_lock = threading.Lock()


def load_smartphone_documents(json_path: str) -> list[Document]:
    """
    Read the smartphone catalog and turn each entry into a LangChain Document.

    :param
        json_path (str): Path to the JSON file containing a list of smartphone
            entries (dicts with keys such as model, price, rating, ram).

    :returns
        list[Document]: One Document per smartphone. Its page_content is a
            readable, line-per-field description of the phone.

    :raises
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    documents = []
    for entry in data:
        # Build a readable content string from the JSON entry. Missing fields
        # become empty strings so every document has the same layout.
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


def create_qdrant_client() -> QdrantClient:
    """
    Create a Qdrant client from the QDRANT_URL and QDRANT_API_KEY environment
    variables.

    The variables are read at call time so values loaded from .env are picked
    up. QDRANT_API_KEY is optional: a local Qdrant container needs no key,
    while a Qdrant Cloud cluster rejects requests without one.

    :returns
        QdrantClient: Client for the configured Qdrant server.
    """
    return QdrantClient(
        url=os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL),
        # An empty value (e.g. "QDRANT_API_KEY=" in .env) means no key
        api_key=os.getenv("QDRANT_API_KEY") or None,
    )


@observe(name="embed_documents")
def build_product_store(json_path: str, embeddings_model: Embeddings) -> QdrantVectorStore:
    """
    Connect to the smartphone collection in Qdrant, creating and filling it
    first if it does not exist yet.

    Embedding the catalog costs LLM credits, so the documents are only
    embedded when the collection is missing. Otherwise the existing
    collection is reused as is.

    :param
        json_path (str): Path to the smartphone catalog JSON file.
        embeddings_model (Embeddings): Model used to embed documents and queries.

    :returns
        QdrantVectorStore: Vector store ready for similarity search.
    """
    qdrant_client = create_qdrant_client()

    if not qdrant_client.collection_exists(collection_name=COLLECTION_NAME):
        # First run: create the collection with cosine distance, then embed
        # and upload every smartphone document
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_SIZE, distance=Distance.COSINE),
        )
        qdrant_store = QdrantVectorStore(
            client=qdrant_client,
            collection_name=COLLECTION_NAME,
            embedding=embeddings_model,
        )
        qdrant_store.add_documents(documents=load_smartphone_documents(json_path))
        return qdrant_store

    # Later runs: the collection is already filled, so just connect to it
    return QdrantVectorStore(
        client=qdrant_client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings_model,
    )


def get_product_store(json_path: str, embeddings_model: Embeddings) -> QdrantVectorStore:
    """
    Return the cached product vector store, building it on the first call.

    A failed build is not cached, so the next tool call tries again (for
    example after Qdrant comes back up).

    :param
        json_path (str): Path to the smartphone catalog JSON file.
        embeddings_model (Embeddings): Model used to embed documents and queries.

    :returns
        QdrantVectorStore: The shared vector store.
    """
    global _product_store

    # Double-checked locking: skip the lock once the store exists, and check
    # again inside the lock in case another thread built it while we waited
    if _product_store is None:
        with _product_store_lock:
            if _product_store is None:
                _product_store = build_product_store(json_path, embeddings_model)
    return _product_store
