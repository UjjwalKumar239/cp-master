"""
Codeforces API client for fetching problem metadata.

Codeforces exposes a public, unauthenticated API at codeforces.com/api/.
We use it to pull problem lists with tags, ratings, and contest info.
NOTE: The API does NOT provide editorial text or problem statement bodies -
just metadata (name, tags, rating, contestId/index). Statement bodies and
editorials are scraped separately via editorial_scraper.py because they
only exist as rendered HTML on contest/blog pages.

Rate limiting: Codeforces asks for <= 1 request per 2 seconds for API use
in their unofficial guidance. We enforce that here with a simple sleep.
"""

import time
import logging
from dataclasses import dataclass, asdict
from typing import Optional
import requests

logger = logging.getLogger(__name__)

CF_API_BASE = "https://codeforces.com/api"
REQUEST_DELAY_SECONDS = 2.0  # be polite, avoid getting rate-limited/banned


@dataclass
class CFProblem:
    contest_id: int
    index: str  # e.g. "A", "B1"
    name: str
    rating: Optional[int]
    tags: list[str]

    @property
    def problem_url(self) -> str:
        return f"https://codeforces.com/problemset/problem/{self.contest_id}/{self.index}"

    @property
    def slug(self) -> str:
        return f"{self.contest_id}{self.index}"


class CodeforcesAPIError(Exception):
    pass


class CodeforcesClient:
    def __init__(self, request_delay: float = REQUEST_DELAY_SECONDS):
        self.request_delay = request_delay
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "cp-hint-generator/1.0 (educational portfolio project)"
        })

    def _get(self, endpoint: str, params: dict | None = None) -> dict:
        url = f"{CF_API_BASE}/{endpoint}"
        resp = self.session.get(url, params=params, timeout=15)
        time.sleep(self.request_delay)

        if resp.status_code != 200:
            raise CodeforcesAPIError(f"HTTP {resp.status_code} for {url}")

        data = resp.json()
        if data.get("status") != "OK":
            raise CodeforcesAPIError(f"API error: {data.get('comment', 'unknown')}")

        return data["result"]

    def fetch_all_problems(self) -> list[CFProblem]:
        """
        Fetches the full Codeforces problemset (metadata only).
        Endpoint: problemset.problems
        """
        result = self._get("problemset.problems")
        raw_problems = result["problems"]

        problems = []
        for p in raw_problems:
            problems.append(CFProblem(
                contest_id=p.get("contestId"),
                index=p.get("index"),
                name=p.get("name"),
                rating=p.get("rating"),
                tags=p.get("tags", []),
            ))
        logger.info(f"Fetched {len(problems)} problems from Codeforces API")
        return problems

    def filter_problems(
        self,
        problems: list[CFProblem],
        min_rating: int = 800,
        max_rating: int = 2200,
        required_tags: Optional[list[str]] = None,
        limit: Optional[int] = None,
    ) -> list[CFProblem]:
        """
        Filters down the full problem list to a manageable, useful subset.
        Default range (800-2200) covers beginner-to-upper-intermediate CP,
        which is where hint-based learning is most valuable (very easy
        problems don't need hints, very hard ones need full editorials).
        """
        filtered = [
            p for p in problems
            if p.rating is not None and min_rating <= p.rating <= max_rating
        ]

        if required_tags:
            filtered = [
                p for p in filtered
                if any(tag in p.tags for tag in required_tags)
            ]

        # Dedup by slug just in case, keep deterministic order
        seen = set()
        deduped = []
        for p in filtered:
            if p.slug not in seen:
                seen.add(p.slug)
                deduped.append(p)

        if limit:
            deduped = deduped[:limit]

        return deduped


def save_problems_json(problems: list[CFProblem], path: str) -> None:
    import json
    with open(path, "w") as f:
        json.dump([asdict(p) for p in problems], f, indent=2)
    logger.info(f"Saved {len(problems)} problems to {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    client = CodeforcesClient()
    all_problems = client.fetch_all_problems()
    subset = client.filter_problems(all_problems, min_rating=800, max_rating=2000, limit=300)
    save_problems_json(subset, "data/raw/cf_problems_metadata.json")
