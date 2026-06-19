"""
Retrieval layer over the ChromaDB collection.

Two-stage retrieval:
  1. Vector similarity search restricted to PROBLEM_STATEMENT chunks only.
     We deliberately do NOT search over approach/editorial text directly -
     a user's input is a problem statement, so the best embedding-space
     match is against other problem statements, not against editorial
     prose (which uses very different vocabulary - "we can show that..."
     vs. "given an array of n integers...").
  2. Once we know which problems (slugs) are most similar, we pull their
     APPROACH and FULL_EDITORIAL chunks directly by slug (exact metadata
     lookup, not similarity search) - this is the actual content fed to
     the hint generator.

This two-stage design is the most defensible part of the RAG architecture
and worth explaining clearly in an interview: naive RAG would just embed
everything and search over the whole mixed bag, which in practice retrieves
noisy or mismatched chunk types.
"""

import logging
import os
from dataclasses import dataclass

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

logger = logging.getLogger(__name__)

DB_PATH = "data/processed/chroma_db"
COLLECTION_NAME = "cp_hints"
EMBEDDING_MODEL = "text-embedding-3-small"


@dataclass
class RetrievedProblem:
    slug: str
    similarity_score: float  # 1 - cosine_distance, higher = more similar
    tags: list[str]
    rating: int
    problem_url: str
    approach_text: str | None
    full_editorial_text: str | None


class Retriever:
    def __init__(self):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set in environment")

        embedding_fn = OpenAIEmbeddingFunction(api_key=api_key, model_name=EMBEDDING_MODEL)
        client = chromadb.PersistentClient(path=DB_PATH)
        self.collection = client.get_collection(COLLECTION_NAME, embedding_function=embedding_fn)

    def find_similar_problems(
        self,
        query_statement: str,
        top_k: int = 5,
        tag_boost: list[str] | None = None,
    ) -> list[RetrievedProblem]:
        """
        Stage 1: vector search over problem statements only.
        tag_boost: if the user/UI suggests likely tags (e.g. from a
        dropdown), we slightly rerank results that share those tags higher.
        This is optional - works fine with tag_boost=None too.
        """
        results = self.collection.query(
            query_texts=[query_statement],
            n_results=top_k * 3,  # overfetch, then filter to statement-type + rerank
            where={"chunk_type": "problem_statement"},
        )

        candidates = []
        ids = results["ids"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        for chunk_id, distance, meta in zip(ids, distances, metadatas):
            similarity = 1 - distance
            tags = meta["tags"].split(",") if meta["tags"] else []

            score = similarity
            if tag_boost:
                overlap = len(set(tags) & set(tag_boost))
                score += 0.05 * overlap  # small, deliberate nudge - not a dominant factor

            candidates.append((score, similarity, meta, tags))

        candidates.sort(key=lambda c: c[0], reverse=True)
        top_candidates = candidates[:top_k]

        results_out = []
        for score, similarity, meta, tags in top_candidates:
            slug = meta["slug"]
            approach_text = self._get_chunk_text(slug, "approach")
            full_editorial_text = self._get_chunk_text(slug, "full_editorial")

            results_out.append(RetrievedProblem(
                slug=slug,
                similarity_score=round(similarity, 4),
                tags=tags,
                rating=meta["rating"],
                problem_url=meta["problem_url"],
                approach_text=approach_text,
                full_editorial_text=full_editorial_text,
            ))

        return results_out

    def _get_chunk_text(self, slug: str, chunk_type: str) -> str | None:
        """Exact metadata lookup, not similarity search - stage 2 of retrieval."""
        result = self.collection.get(
            where={"$and": [{"slug": slug}, {"chunk_type": chunk_type}]},
            limit=1,
        )
        if result["documents"]:
            return result["documents"][0]
        return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    retriever = Retriever()

    test_query = (
        "Given an array of n integers, find the maximum sum of a "
        "contiguous subarray. n can be up to 200000."
    )
    matches = retriever.find_similar_problems(test_query, top_k=3)
    for m in matches:
        print(f"{m.slug} (sim={m.similarity_score}, tags={m.tags})")
        print(f"  Has approach: {bool(m.approach_text)}, Has editorial: {bool(m.full_editorial_text)}")
