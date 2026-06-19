"""
Builds and persists a ChromaDB collection from data/processed/chunks.jsonl.

WHY CHROMADB:
- Local, file-persisted, zero infra to stand up - good for a portfolio
  project that needs to be cloneable and runnable without a hosted vector
  DB subscription.
- Has a built-in embedding function interface so we can plug in OpenAI
  embeddings directly without hand-rolling batching logic.

EMBEDDING MODEL CHOICE:
We use OpenAI's text-embedding-3-small - cheap, fast, good enough quality
for this corpus size (low thousands of chunks). text-embedding-3-large
would improve retrieval quality marginally at higher cost; small is the
right tradeoff for a project this size and is easy to swap later.
"""

import json
import logging
import os
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

logger = logging.getLogger(__name__)

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
DB_PATH = "data/processed/chroma_db"
COLLECTION_NAME = "cp_hints"
EMBEDDING_MODEL = "text-embedding-3-small"

# Chroma has a per-call doc limit; batch to stay safely under it.
BATCH_SIZE = 100


def load_chunks() -> list[dict]:
    chunks = []
    with open(CHUNKS_PATH) as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def build_vector_store(reset: bool = False) -> chromadb.Collection:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in environment")

    embedding_fn = OpenAIEmbeddingFunction(api_key=api_key, model_name=EMBEDDING_MODEL)

    client = chromadb.PersistentClient(path=DB_PATH)

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            logger.info(f"Deleted existing collection '{COLLECTION_NAME}'")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    chunks = load_chunks()
    logger.info(f"Loaded {len(chunks)} chunks to embed")

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        ids = [c["chunk_id"] for c in batch]
        documents = [c["text"] for c in batch]
        metadatas = [
            {
                "slug": c["slug"],
                "chunk_type": c["chunk_type"],
                "tags": ",".join(c.get("tags", [])),  # chroma metadata must be flat scalars
                "rating": c.get("rating") or 0,
                "source": c.get("source", "codeforces"),
                "problem_url": c.get("problem_url", ""),
            }
            for c in batch
        ]

        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.info(f"Upserted batch {i // BATCH_SIZE + 1} ({len(batch)} chunks)")

    logger.info(f"Vector store built. Total chunks in collection: {collection.count()}")
    return collection


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_vector_store(reset=True)
