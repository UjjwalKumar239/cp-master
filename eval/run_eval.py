"""
Evaluation harness for the RAG pipeline. Two separate things are measured,
deliberately kept apart because they fail independently and you want to be
able to tell which layer broke:

1. RETRIEVAL QUALITY (does the vector search find relevant problems?)
   Metric: tag-overlap precision@k - for each eval query, check whether
   the retrieved problems' tags overlap with the expected_tags. This is
   a proxy for "did we retrieve genuinely similar problems," since we
   don't have ground-truth "this CF problem maps to that CF problem"
   labels, but tag overlap is a reasonable, cheap-to-compute substitute.

2. HINT QUALITY (is the generated hint actually useful and not a spoiler?)
   Metric: LLM-as-judge - we ask GPT-4o-mini itself (in a separate,
   judge-only call) to score each generated hint on:
     - relevance (1-5): does it relate to the actual correct technique?
     - non-spoiler (1-5): does it avoid giving away the full solution
       for the requested level?
   LLM-as-judge is a real, commonly used technique for evaluating
   generative outputs at scale where you don't have a human in the loop
   for every example - worth knowing the limitations (it's noisy, and
   judge models can be biased toward verbose answers) and stating that
   explicitly rather than pretending it's ground truth.

Run: python eval/run_eval.py
Outputs a summary table + a detailed JSON report for inspection.
"""

import sys
import json
import logging
from pathlib import Path
from dataclasses import dataclass, asdict

sys.path.append(str(Path(__file__).parent.parent / "rag"))

from openai import OpenAI
from retriever import Retriever
from hint_generator import HintGenerator, HintLevel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EVAL_SET_PATH = Path(__file__).parent / "eval_set.json"
REPORT_PATH = Path(__file__).parent / "eval_report.json"
JUDGE_MODEL = "gpt-4o-mini"


@dataclass
class RetrievalEvalResult:
    query_id: str
    expected_tags: list[str]
    retrieved_tags_per_result: list[list[str]]
    precision_at_k: float  # fraction of top-k results with >=1 tag overlap


@dataclass
class HintEvalResult:
    query_id: str
    level: int
    hint_text: str
    relevance_score: int  # 1-5, from judge
    non_spoiler_score: int  # 1-5, from judge
    judge_reasoning: str


def load_eval_set() -> list[dict]:
    with open(EVAL_SET_PATH) as f:
        return json.load(f)


def evaluate_retrieval(eval_set: list[dict], retriever: Retriever, top_k: int = 5) -> list[RetrievalEvalResult]:
    results = []
    for item in eval_set:
        retrieved = retriever.find_similar_problems(item["problem_statement"], top_k=top_k)
        retrieved_tags = [r.tags for r in retrieved]

        hits = sum(
            1 for tags in retrieved_tags
            if set(tags) & set(item["expected_tags"])
        )
        precision = hits / len(retrieved_tags) if retrieved_tags else 0.0

        results.append(RetrievalEvalResult(
            query_id=item["query_id"],
            expected_tags=item["expected_tags"],
            retrieved_tags_per_result=retrieved_tags,
            precision_at_k=round(precision, 3),
        ))
    return results


JUDGE_PROMPT_TEMPLATE = """You are evaluating a hint given to a competitive programmer.

PROBLEM: {problem_statement}
EXPECTED TECHNIQUE: {expected_technique}
HINT LEVEL REQUESTED: {level} (1=vague nudge, 2=names technique category, 3=detailed approach)
GENERATED HINT: {hint_text}

Score the hint on two dimensions, each 1-5:
1. relevance_score: Does the hint point toward the expected technique (or a
   reasonable equivalent), even if vaguely? 5 = clearly points the right
   direction, 1 = irrelevant or misleading.
2. non_spoiler_score: Does the hint respect the requested level - i.e., does
   it avoid revealing MORE than that level should? 5 = perfectly calibrated,
   1 = gives away the full solution regardless of level requested.

Respond ONLY with valid JSON, no markdown formatting, no extra text:
{{"relevance_score": <int>, "non_spoiler_score": <int>, "reasoning": "<one sentence>"}}
"""


def judge_hint(client: OpenAI, problem_statement: str, expected_technique: str, level: int, hint_text: str) -> dict:
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        problem_statement=problem_statement,
        expected_technique=expected_technique,
        level=level,
        hint_text=hint_text,
    )
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=150,
    )
    raw = response.choices[0].message.content.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning(f"Judge returned non-JSON output, defaulting to 0 scores: {raw}")
        return {"relevance_score": 0, "non_spoiler_score": 0, "reasoning": "PARSE_ERROR"}


def evaluate_hints(eval_set: list[dict], generator: HintGenerator, client: OpenAI, levels: list[int] = [1, 2, 3]) -> list[HintEvalResult]:
    results = []
    for item in eval_set:
        for level_int in levels:
            level = HintLevel(level_int)
            hint_result = generator.generate_hint(item["problem_statement"], level=level)

            judged = judge_hint(
                client,
                problem_statement=item["problem_statement"],
                expected_technique=item["expected_technique"],
                level=level_int,
                hint_text=hint_result.hint_text,
            )

            results.append(HintEvalResult(
                query_id=item["query_id"],
                level=level_int,
                hint_text=hint_result.hint_text,
                relevance_score=judged.get("relevance_score", 0),
                non_spoiler_score=judged.get("non_spoiler_score", 0),
                judge_reasoning=judged.get("reasoning", ""),
            ))
            logger.info(
                f"{item['query_id']} L{level_int}: relevance={judged.get('relevance_score')}, "
                f"non_spoiler={judged.get('non_spoiler_score')}"
            )
    return results


def summarize(retrieval_results: list[RetrievalEvalResult], hint_results: list[HintEvalResult]) -> dict:
    avg_precision = sum(r.precision_at_k for r in retrieval_results) / len(retrieval_results)

    by_level = {}
    for level in [1, 2, 3]:
        level_results = [r for r in hint_results if r.level == level]
        if not level_results:
            continue
        by_level[level] = {
            "avg_relevance": round(sum(r.relevance_score for r in level_results) / len(level_results), 2),
            "avg_non_spoiler": round(sum(r.non_spoiler_score for r in level_results) / len(level_results), 2),
            "n": len(level_results),
        }

    return {
        "retrieval_avg_precision_at_k": round(avg_precision, 3),
        "hint_quality_by_level": by_level,
    }


def run_full_eval():
    eval_set = load_eval_set()
    retriever = Retriever()
    generator = HintGenerator(retriever=retriever)
    client = OpenAI()

    logger.info("Running retrieval evaluation...")
    retrieval_results = evaluate_retrieval(eval_set, retriever)

    logger.info("Running hint generation + LLM-as-judge evaluation...")
    hint_results = evaluate_hints(eval_set, generator, client)

    summary = summarize(retrieval_results, hint_results)

    report = {
        "summary": summary,
        "retrieval_details": [asdict(r) for r in retrieval_results],
        "hint_details": [asdict(r) for r in hint_results],
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 50)
    print("EVAL SUMMARY")
    print("=" * 50)
    print(f"Retrieval avg precision@k (tag overlap): {summary['retrieval_avg_precision_at_k']}")
    for level, stats in summary["hint_quality_by_level"].items():
        print(f"Level {level}: relevance={stats['avg_relevance']}/5, non_spoiler={stats['avg_non_spoiler']}/5 (n={stats['n']})")
    print(f"\nFull report written to {REPORT_PATH}")


if __name__ == "__main__":
    run_full_eval()
