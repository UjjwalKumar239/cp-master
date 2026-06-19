"""
Scrapes problem statements from CSES (cses.fi/problemset).

CSES is a good secondary source because:
- Problems are organized by topic/category (already tagged for us -
  no need to infer tags like we sometimes do for Codeforces).
- Pages are simple, consistent HTML - low scraping maintenance cost.
- No official editorials, but the category itself ("Sorting and Searching",
  "Dynamic Programming I/II", "Graph Algorithms") is a strong hint signal
  on its own, which we use directly as a retrieval tag.

CSES does not have a public API, so everything here is HTML scraping.
"""

import time
import logging
from pathlib import Path
from dataclasses import dataclass
import requests
from bs4 import BeautifulSoup

from editorial_scraper import fetch_html  # reuse caching logic

logger = logging.getLogger(__name__)

CSES_BASE = "https://cses.fi"
REQUEST_DELAY_SECONDS = 2.0


@dataclass
class CSESProblem:
    problem_id: str
    name: str
    category: str
    statement: str
    url: str


def fetch_category_listing(session: requests.Session) -> dict[str, list[tuple[str, str]]]:
    """
    Returns {category_name: [(problem_id, problem_name), ...]}
    by parsing the main problemset listing page.
    """
    html = fetch_html(f"{CSES_BASE}/problemset/list/", session)
    soup = BeautifulSoup(html, "html.parser")

    categories: dict[str, list[tuple[str, str]]] = {}
    current_category = "Uncategorized"

    for el in soup.select("h2, a.task"):
        if el.name == "h2":
            current_category = el.get_text(strip=True)
            categories.setdefault(current_category, [])
        elif el.name == "a" and "task" in el.get("class", []):
            href = el.get("href", "")
            problem_id = href.strip("/").split("/")[-1]
            name = el.get_text(strip=True)
            categories.setdefault(current_category, []).append((problem_id, name))

    return categories


def scrape_cses_problem(problem_id: str, name: str, category: str, session: requests.Session) -> CSESProblem:
    url = f"{CSES_BASE}/problemset/task/{problem_id}"
    html = fetch_html(url, session)
    soup = BeautifulSoup(html, "html.parser")

    content = soup.find("div", class_="content")
    statement = content.get_text(separator="\n", strip=True) if content else ""

    return CSESProblem(
        problem_id=problem_id,
        name=name,
        category=category,
        statement=statement,
        url=url,
    )


def scrape_all(limit_per_category: int = 5) -> list[CSESProblem]:
    """
    Scrapes a bounded sample across categories rather than the whole
    site, to keep corpus size and scrape time reasonable for a portfolio
    project. Increase limit_per_category for a fuller corpus.
    """
    session = requests.Session()
    categories = fetch_category_listing(session)
    logger.info(f"Found {len(categories)} categories")

    results = []
    for category, problems in categories.items():
        for problem_id, name in problems[:limit_per_category]:
            try:
                scraped = scrape_cses_problem(problem_id, name, category, session)
                results.append(scraped)
                logger.info(f"Scraped CSES {problem_id}: {name}")
            except Exception as e:
                logger.warning(f"Failed to scrape {problem_id} ({name}): {e}")
    return results


if __name__ == "__main__":
    import json
    from dataclasses import asdict

    logging.basicConfig(level=logging.INFO)
    problems = scrape_all(limit_per_category=5)

    out_path = Path("data/raw/cses_problems.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump([asdict(p) for p in problems], f, indent=2)

    logger.info(f"Saved {len(problems)} CSES problems to {out_path}")
