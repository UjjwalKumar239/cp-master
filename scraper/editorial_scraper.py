"""
Scrapes problem statement bodies and editorial text from Codeforces pages.

The official API only gives metadata (tags, rating, name) - it does NOT
return the problem statement or editorial content. Those only exist as
rendered HTML, so we fetch and parse pages directly with BeautifulSoup.

IMPORTANT - scraping etiquette:
- We throttle requests (REQUEST_DELAY_SECONDS) to avoid hammering CF servers.
- We cache every page we fetch to data/raw/html_cache/ so re-runs don't
  re-hit the network for pages we already have.
- We scrape only what's needed for this educational/portfolio project and
  respect that Codeforces problem statements are usually fine to use for
  non-commercial study tools; editorials are linked from blog entries and
  are scraped the same way.
"""

import os
import time
import logging
import hashlib
from pathlib import Path
from dataclasses import dataclass
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

REQUEST_DELAY_SECONDS = 2.0
CACHE_DIR = Path("data/raw/html_cache")
HEADERS = {"User-Agent": "cp-hint-generator/1.0 (educational portfolio project)"}


@dataclass
class ScrapedProblem:
    slug: str
    contest_id: int
    index: str
    statement: str
    input_spec: str
    output_spec: str
    examples: list[dict]  # [{"input": "...", "output": "..."}]


def _cache_path(url: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()[:24]
    return CACHE_DIR / f"{key}.html"


def fetch_html(url: str, session: requests.Session) -> str:
    """Fetch a page with on-disk caching and polite rate limiting."""
    cache_file = _cache_path(url)
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")

    resp = session.get(url, headers=HEADERS, timeout=15)
    time.sleep(REQUEST_DELAY_SECONDS)

    if resp.status_code != 200:
        raise RuntimeError(f"Failed to fetch {url}: HTTP {resp.status_code}")

    cache_file.write_text(resp.text, encoding="utf-8")
    return resp.text


def parse_problem_statement(html: str, slug: str, contest_id: int, index: str) -> ScrapedProblem:
    """
    Parses a Codeforces problem page. CF problem statements live inside
    a div with class 'problem-statement'. Structure (typical):
      .header -> title
      first plain <div> after header -> main statement
      .input-specification, .output-specification
      .sample-tests -> .input/.output pre blocks
    """
    soup = BeautifulSoup(html, "html.parser")
    container = soup.find("div", class_="problem-statement")

    if container is None:
        raise ValueError(f"Could not find problem-statement container for {slug}")

    # Main statement: everything between header and input-specification
    statement_parts = []
    for div in container.find_all("div", recursive=False):
        classes = div.get("class", [])
        if "header" in classes:
            continue
        if "input-specification" in classes or "output-specification" in classes:
            break
        statement_parts.append(div.get_text(separator=" ", strip=True))
    statement = "\n".join(statement_parts).strip()

    input_spec_div = container.find("div", class_="input-specification")
    output_spec_div = container.find("div", class_="output-specification")
    input_spec = input_spec_div.get_text(separator=" ", strip=True) if input_spec_div else ""
    output_spec = output_spec_div.get_text(separator=" ", strip=True) if output_spec_div else ""

    examples = []
    sample_div = container.find("div", class_="sample-tests")
    if sample_div:
        inputs = sample_div.find_all("div", class_="input")
        outputs = sample_div.find_all("div", class_="output")
        for inp, out in zip(inputs, outputs):
            inp_pre = inp.find("pre")
            out_pre = out.find("pre")
            examples.append({
                "input": inp_pre.get_text("\n", strip=True) if inp_pre else "",
                "output": out_pre.get_text("\n", strip=True) if out_pre else "",
            })

    return ScrapedProblem(
        slug=slug,
        contest_id=contest_id,
        index=index,
        statement=statement,
        input_spec=input_spec,
        output_spec=output_spec,
        examples=examples,
    )


def scrape_problem(contest_id: int, index: str, session: requests.Session) -> ScrapedProblem:
    url = f"https://codeforces.com/problemset/problem/{contest_id}/{index}"
    html = fetch_html(url, session)
    slug = f"{contest_id}{index}"
    return parse_problem_statement(html, slug, contest_id, index)


def find_editorial_url(contest_id: int, session: requests.Session) -> str | None:
    """
    Editorials are linked from the contest page, usually as a 'Tutorial' or
    'Editorial' link near the top. We look for an <a> tag whose text
    contains 'Tutorial' or 'Editorial' on the contest's main page.
    """
    url = f"https://codeforces.com/contest/{contest_id}"
    try:
        html = fetch_html(url, session)
    except RuntimeError as e:
        logger.warning(f"Could not fetch contest page for {contest_id}: {e}")
        return None

    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a"):
        text = a.get_text(strip=True).lower()
        if "tutorial" in text or "editorial" in text:
            href = a.get("href", "")
            if href.startswith("/"):
                return f"https://codeforces.com{href}"
            return href
    return None


def scrape_editorial_text(editorial_url: str, session: requests.Session) -> str:
    """
    Editorial blog posts live in a div with class 'ttypography' inside
    the blog entry. We extract all paragraph/text content from there.
    """
    html = fetch_html(editorial_url, session)
    soup = BeautifulSoup(html, "html.parser")
    content = soup.find("div", class_="ttypography")
    if content is None:
        return ""
    return content.get_text(separator="\n", strip=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    session = requests.Session()

    # Smoke test on a single well-known problem
    problem = scrape_problem(4, "A", session)
    print(f"Scraped: {problem.slug}")
    print(problem.statement[:300])
    print(f"Examples found: {len(problem.examples)}")

    editorial_url = find_editorial_url(4, session)
    print(f"Editorial URL: {editorial_url}")
