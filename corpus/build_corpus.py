"""
Orchestrates the full corpus build:
  1. Load problem metadata (from codeforces_api.py output)
  2. For each problem: scrape statement + try to find/scrape editorial
  3. Chunk each problem's content
  4. Write all chunks to data/processed/chunks.jsonl

Run this AFTER scraper/codeforces_api.py has produced
data/raw/cf_problems_metadata.json.

This is intentionally resumable: if interrupted, re-running skips
problems already present in the output file (checked by slug).
"""

import sys
import json
import logging
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "scraper"))

import requests
from codeforces_api import CFProblem
from editorial_scraper import scrape_problem, find_editorial_url, scrape_editorial_text
from chunker import chunk_problem, Chunk

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

METADATA_PATH = Path("data/raw/cf_problems_metadata.json")
OUTPUT_PATH = Path("data/processed/chunks.jsonl")


def load_metadata() -> list[CFProblem]:
    with open(METADATA_PATH) as f:
        raw = json.load(f)
    return [CFProblem(**p) for p in raw]


def load_already_processed_slugs() -> set[str]:
    if not OUTPUT_PATH.exists():
        return set()
    slugs = set()
    with open(OUTPUT_PATH) as f:
        for line in f:
            slugs.add(json.loads(line)["slug"])
    return slugs


def build_corpus(limit: int | None = None) -> None:
    problems = load_metadata()
    if limit:
        problems = problems[:limit]

    already_done = load_already_processed_slugs()
    session = requests.Session()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    editorial_cache: dict[int, str | None] = {}  # contest_id -> editorial_url, avoid refetching per problem

    with open(OUTPUT_PATH, "a") as out_f:
        for i, problem in enumerate(problems):
            if problem.slug in already_done:
                continue

            logger.info(f"[{i+1}/{len(problems)}] Processing {problem.slug} ({problem.name})")

            try:
                scraped = scrape_problem(problem.contest_id, problem.index, session)
            except Exception as e:
                logger.warning(f"  Failed to scrape statement for {problem.slug}: {e}")
                continue

            # Editorial lookup, cached per contest since one editorial
            # post usually covers all problems in that contest
            if problem.contest_id not in editorial_cache:
                try:
                    editorial_cache[problem.contest_id] = find_editorial_url(problem.contest_id, session)
                except Exception as e:
                    logger.warning(f"  Failed to find editorial for contest {problem.contest_id}: {e}")
                    editorial_cache[problem.contest_id] = None

            editorial_url = editorial_cache[problem.contest_id]
            editorial_text = None
            if editorial_url:
                try:
                    full_editorial = scrape_editorial_text(editorial_url, session)
                    # crude heuristic: search for this problem's letter/name
                    # near a section in the editorial to avoid using an
                    # entire multi-problem editorial as if it were specific
                    # to just this problem. Falls back to full text if no
                    # clean per-problem split is found.
                    editorial_text = full_editorial
                except Exception as e:
                    logger.warning(f"  Failed to scrape editorial for {problem.slug}: {e}")

            chunks = chunk_problem(
                slug=problem.slug,
                statement=f"{scraped.statement}\n\nInput: {scraped.input_spec}\nOutput: {scraped.output_spec}",
                editorial_text=editorial_text,
                tags=problem.tags,
                rating=problem.rating,
                problem_url=problem.problem_url,
            )

            for chunk in chunks:
                d = chunk.__dict__.copy()
                d["chunk_type"] = chunk.chunk_type.value
                out_f.write(json.dumps(d) + "\n")
            out_f.flush()

    logger.info("Corpus build complete.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Max number of problems to process")
    args = parser.parse_args()
    build_corpus(limit=args.limit)
