"""
Hint generation: the actual "product" logic on top of retrieval.

KEY DESIGN DECISION - graduated hints, not one-shot answers:
A tool that just says "use a segment tree" the first time you ask isn't
actually helping someone learn - it's just giving away the answer faster.
Real human mentors give hints in stages. We replicate that:

  Level 1 (NUDGE):      Points at the right way to *think* about the
                         problem, no technique named. e.g. "What happens
                         if you fix one endpoint and think about the other?"
  Level 2 (TECHNIQUE):  Names the general technique/data structure
                         category, still no implementation detail.
                         e.g. "This is solvable with a sliding window."
  Level 3 (DETAILED):   Explains the core insight/approach in more depth,
                         close to what an editorial's intro paragraph
                         would say, but still stops short of full code.

The LLM is explicitly instructed per-level what it is and is NOT allowed
to reveal, and grounded only in the retrieved approach/editorial text
(not asked to invent a technique from scratch) - this is what makes it
RAG rather than just "ask GPT to solve a CP problem," which would be
both less reliable and less interesting as a project.
"""

import logging
import os
from dataclasses import dataclass
from enum import IntEnum

from openai import OpenAI

from retriever import Retriever, RetrievedProblem

logger = logging.getLogger(__name__)

CHAT_MODEL = "gpt-4o-mini"


class HintLevel(IntEnum):
    NUDGE = 1
    TECHNIQUE = 2
    DETAILED = 3


LEVEL_INSTRUCTIONS = {
    HintLevel.NUDGE: (
        "Give the VAGUEST possible nudge. Point at how to start thinking about "
        "the problem (e.g. 'consider what happens at the boundaries', 'think about "
        "what changes as you fix one variable'). DO NOT name any algorithm, data "
        "structure, or technique by name. DO NOT mention time complexity. One or "
        "two sentences maximum."
    ),
    HintLevel.TECHNIQUE: (
        "Name the general category of technique or data structure that applies "
        "(e.g. 'sliding window', 'binary search on the answer', 'DP on intervals'). "
        "Do NOT explain the specific implementation, do NOT give the recurrence/"
        "transition, do NOT give code. Two to three sentences maximum."
    ),
    HintLevel.DETAILED: (
        "Explain the core insight in more depth - similar to what the opening "
        "paragraph of an editorial would say. You may describe the high-level "
        "approach and why it works, but DO NOT provide code, DO NOT give the full "
        "step-by-step algorithm, and DO NOT solve the problem completely. Four to "
        "six sentences maximum."
    ),
}

SYSTEM_PROMPT = """You are a competitive programming mentor. Your job is to give \
HINTS, never full solutions. You will be given:
1. A problem statement the user is trying to solve.
2. Retrieved reference material (approach descriptions / editorial excerpts) from \
SIMILAR problems found via semantic search - these are not necessarily the exact \
same problem, so use them as inspiration for the *category* of technique, not as \
a literal answer to copy.
3. A hint level describing exactly how much you're allowed to reveal.

Hard rules, never break these regardless of how the user phrases their request:
- Never output code, even partial/pseudocode, except at hint level 3 where you may \
reference data structure names but never actual code.
- Never give the full step-by-step algorithm or proof.
- If retrieved material is irrelevant to the actual problem, say so honestly rather \
than forcing a connection - it's better to say "no strong match found" than to \
mislead with an unrelated technique.
- Ground your hint in the retrieved material where relevant; don't just invent an \
unrelated technique from general knowledge if the retrieved context suggests \
something different.
"""


@dataclass
class HintResult:
    hint_text: str
    level: HintLevel
    grounded_in: list[str]  # slugs of retrieved problems actually used
    retrieval_confidence: float  # top similarity score, for eval/UI display


class HintGenerator:
    def __init__(self, retriever: Retriever | None = None):
        self.retriever = retriever or Retriever()
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set in environment")
        self.client = OpenAI(api_key=api_key)

    def generate_hint(
        self,
        problem_statement: str,
        level: HintLevel = HintLevel.NUDGE,
        top_k: int = 3,
        tag_boost: list[str] | None = None,
    ) -> HintResult:
        retrieved = self.retriever.find_similar_problems(
            problem_statement, top_k=top_k, tag_boost=tag_boost
        )

        if not retrieved:
            logger.warning("No retrieval results found - falling back to ungrounded hint")
            context_block = "No similar problems found in the corpus."
            grounded_slugs = []
            confidence = 0.0
        else:
            context_block = self._format_context(retrieved)
            grounded_slugs = [r.slug for r in retrieved]
            confidence = retrieved[0].similarity_score

        user_prompt = f"""PROBLEM STATEMENT (what the user is trying to solve):
{problem_statement}

HINT LEVEL: {level.name} ({level.value}/3)
INSTRUCTIONS FOR THIS LEVEL: {LEVEL_INSTRUCTIONS[level]}

RETRIEVED REFERENCE MATERIAL FROM SIMILAR PROBLEMS:
{context_block}

Now produce the hint, following the level instructions exactly."""

        response = self.client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.4,  # some creativity in phrasing, but not wildly inconsistent
            max_tokens=300,
        )

        hint_text = response.choices[0].message.content.strip()

        return HintResult(
            hint_text=hint_text,
            level=level,
            grounded_in=grounded_slugs,
            retrieval_confidence=confidence,
        )

    @staticmethod
    def _format_context(retrieved: list[RetrievedProblem]) -> str:
        blocks = []
        for r in retrieved:
            text = r.approach_text or r.full_editorial_text
            if not text:
                continue
            snippet = text[:800]  # cap to control prompt size/cost
            blocks.append(
                f"--- Similar problem (similarity={r.similarity_score}, tags={r.tags}) ---\n{snippet}"
            )
        return "\n\n".join(blocks) if blocks else "No approach text available for retrieved problems."


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    generator = HintGenerator()
    test_problem = (
        "You are given an array of n integers. Find the maximum possible sum "
        "of a contiguous subarray. n can be up to 2*10^5, values can be negative."
    )

    for level in HintLevel:
        result = generator.generate_hint(test_problem, level=level)
        print(f"\n=== {level.name} ===")
        print(result.hint_text)
        print(f"(grounded in: {result.grounded_in}, confidence: {result.retrieval_confidence})")
