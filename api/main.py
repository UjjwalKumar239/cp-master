"""
FastAPI app exposing the CP hint generator as a REST API.

Endpoints:
  POST /hint           -> generate a hint at a given level for a problem
  GET  /health         -> basic liveness check
  GET  /similar        -> debug endpoint, returns raw retrieval results
                          without calling the LLM (useful for eval/debugging
                          retrieval quality independent of generation quality)
"""

import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "rag"))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from hint_generator import HintGenerator, HintLevel
from retriever import Retriever

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="CP Hint Generator API",
    description="RAG-powered hint generation for competitive programming problems",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this in a real deployment
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy singletons - avoid reconnecting to Chroma / re-creating OpenAI client per request
_generator: HintGenerator | None = None
_retriever: Retriever | None = None


def get_generator() -> HintGenerator:
    global _generator
    if _generator is None:
        _generator = HintGenerator()
    return _generator


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


class HintRequest(BaseModel):
    problem_statement: str = Field(..., min_length=20, description="The CP problem statement text")
    level: int = Field(1, ge=1, le=3, description="Hint level: 1=nudge, 2=technique, 3=detailed")
    top_k: int = Field(3, ge=1, le=10, description="Number of similar problems to retrieve")
    tag_boost: list[str] | None = Field(None, description="Optional tags to rerank retrieval toward")


class HintResponse(BaseModel):
    hint_text: str
    level: int
    grounded_in: list[str]
    retrieval_confidence: float


class SimilarRequest(BaseModel):
    problem_statement: str = Field(..., min_length=20)
    top_k: int = Field(5, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/hint", response_model=HintResponse)
def get_hint(req: HintRequest):
    try:
        generator = get_generator()
        result = generator.generate_hint(
            problem_statement=req.problem_statement,
            level=HintLevel(req.level),
            top_k=req.top_k,
            tag_boost=req.tag_boost,
        )
        return HintResponse(
            hint_text=result.hint_text,
            level=result.level.value,
            grounded_in=result.grounded_in,
            retrieval_confidence=result.retrieval_confidence,
        )
    except Exception as e:
        logger.exception("Hint generation failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/similar")
def get_similar(req: SimilarRequest):
    """Debug/eval endpoint: raw retrieval results, no LLM call."""
    try:
        retriever = get_retriever()
        results = retriever.find_similar_problems(req.problem_statement, top_k=req.top_k)
        return {
            "results": [
                {
                    "slug": r.slug,
                    "similarity_score": r.similarity_score,
                    "tags": r.tags,
                    "rating": r.rating,
                    "problem_url": r.problem_url,
                    "has_approach_text": bool(r.approach_text),
                }
                for r in results
            ]
        }
    except Exception as e:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
