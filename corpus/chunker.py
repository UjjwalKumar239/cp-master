"""
Chunking strategy for the RAG corpus.

WHY NOT NAIVE FIXED-SIZE CHUNKING:
Most RAG tutorials chunk text into fixed token windows (e.g. 512 tokens
with overlap). That works for generic document QA but is a poor fit here
because what we actually want to retrieve is "approach descriptions" -
the part of an editorial that says *why* a technique applies - not
arbitrary 512-token slices that might cut a problem statement in half or
merge two unrelated sections together.

Instead we chunk by semantic role:
  - PROBLEM_STATEMENT chunk: the problem text itself (used to find
    "problems similar to this one" via embedding similarity)
  - APPROACH chunk: the first 1-3 paragraphs of an editorial, which is
    almost always where the core idea/insight is stated, before the
    editorial dives into implementation detail or full proofs
  - FULL_EDITORIAL chunk: the complete editorial text, used only as a
    fallback / for Level 3 (most specific) hints, never for retrieval
    matching itself (too noisy - implementation details drown out the
    core idea in embedding space)

Each chunk carries metadata (tags, rating, slug, chunk_type) so the
retriever can filter/boost results by, e.g., the kind of chunk it is.
"""

import re
import logging
from dataclasses import dataclass, field, asdict
from enum import Enum

logger = logging.getLogger(__name__)


class ChunkType(str, Enum):
    PROBLEM_STATEMENT = "problem_statement"
    APPROACH = "approach"
    FULL_EDITORIAL = "full_editorial"


@dataclass
class Chunk:
    chunk_id: str
    slug: str
    chunk_type: ChunkType
    text: str
    tags: list[str] = field(default_factory=list)
    rating: int | None = None
    source: str = "codeforces"  # or "cses"
    problem_url: str = ""


def _split_into_paragraphs(text: str) -> list[str]:
    # Editorials use blank lines or sentence-ending breaks; normalize both.
    paras = re.split(r"\n\s*\n|\n(?=[A-Z])", text)
    return [p.strip() for p in paras if p.strip()]


def extract_approach_chunk(editorial_text: str, max_paragraphs: int = 3) -> str:
    """
    Heuristic: the core idea is almost always stated in the first few
    paragraphs, before code blocks or detailed complexity analysis appear.
    We cut off early if we hit something that looks like a code block or
    a "Time complexity:" marker, since that signals we've moved past the
    conceptual explanation into implementation detail.
    """
    paragraphs = _split_into_paragraphs(editorial_text)
    approach_paragraphs = []

    stop_markers = ("time complexity", "code:", "implementation:", "```")

    for para in paragraphs[:max_paragraphs + 2]:  # look a bit beyond max in case of short paras
        lowered = para.lower()
        if any(marker in lowered for marker in stop_markers):
            break
        approach_paragraphs.append(para)
        if len(approach_paragraphs) >= max_paragraphs:
            break

    return "\n\n".join(approach_paragraphs)


def chunk_problem(
    slug: str,
    statement: str,
    editorial_text: str | None,
    tags: list[str],
    rating: int | None,
    problem_url: str,
    source: str = "codeforces",
) -> list[Chunk]:
    """
    Produces up to 3 chunks per problem: statement, approach, full editorial.
    Editorial-derived chunks are skipped if no editorial was found/scraped
    (common for newer or less popular problems).
    """
    chunks = []

    if statement.strip():
        chunks.append(Chunk(
            chunk_id=f"{slug}_statement",
            slug=slug,
            chunk_type=ChunkType.PROBLEM_STATEMENT,
            text=statement.strip(),
            tags=tags,
            rating=rating,
            source=source,
            problem_url=problem_url,
        ))

    if editorial_text and editorial_text.strip():
        approach_text = extract_approach_chunk(editorial_text)
        if approach_text:
            chunks.append(Chunk(
                chunk_id=f"{slug}_approach",
                slug=slug,
                chunk_type=ChunkType.APPROACH,
                text=approach_text,
                tags=tags,
                rating=rating,
                source=source,
                problem_url=problem_url,
            ))

        chunks.append(Chunk(
            chunk_id=f"{slug}_full_editorial",
            slug=slug,
            chunk_type=ChunkType.FULL_EDITORIAL,
            text=editorial_text.strip(),
            tags=tags,
            rating=rating,
            source=source,
            problem_url=problem_url,
        ))

    return chunks


def chunks_to_jsonl(chunks: list[Chunk], path: str) -> None:
    import json
    with open(path, "w") as f:
        for chunk in chunks:
            d = asdict(chunk)
            d["chunk_type"] = chunk.chunk_type.value
            f.write(json.dumps(d) + "\n")
    logger.info(f"Wrote {len(chunks)} chunks to {path}")
