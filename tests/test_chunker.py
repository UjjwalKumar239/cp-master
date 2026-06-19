"""
Unit tests for corpus/chunker.py. These are the easiest tests to run in
any environment since they require no API keys and no network access -
good for a CI pipeline (GitHub Actions) badge in the README.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "corpus"))

import pytest
from chunker import extract_approach_chunk, chunk_problem, ChunkType


class TestExtractApproachChunk:
    def test_stops_before_time_complexity_marker(self):
        editorial = (
            "The key insight is that we can use a greedy approach.\n\n"
            "We sort the events by end time and pick greedily.\n\n"
            "Time complexity: O(n log n) due to sorting.\n\n"
            "Code:\n```\nfor event in events: ...\n```"
        )
        result = extract_approach_chunk(editorial)
        assert "greedy approach" in result
        assert "sort the events" in result
        assert "Time complexity" not in result
        assert "```" not in result

    def test_caps_at_max_paragraphs(self):
        editorial = "\n\n".join([f"Paragraph {i} about the approach." for i in range(10)])
        result = extract_approach_chunk(editorial, max_paragraphs=3)
        assert result.count("Paragraph") == 3

    def test_empty_editorial_returns_empty(self):
        result = extract_approach_chunk("")
        assert result == ""

    def test_short_editorial_without_stop_markers(self):
        editorial = "Use binary search on the answer. Check feasibility for each midpoint."
        result = extract_approach_chunk(editorial, max_paragraphs=3)
        assert "binary search" in result


class TestChunkProblem:
    def test_produces_statement_chunk_when_no_editorial(self):
        chunks = chunk_problem(
            slug="1A",
            statement="Find the maximum subarray sum.",
            editorial_text=None,
            tags=["dp"],
            rating=1200,
            problem_url="https://codeforces.com/problemset/problem/1/A",
        )
        assert len(chunks) == 1
        assert chunks[0].chunk_type == ChunkType.PROBLEM_STATEMENT

    def test_produces_three_chunks_when_editorial_present(self):
        chunks = chunk_problem(
            slug="1A",
            statement="Find the maximum subarray sum.",
            editorial_text="The key idea is to track running sum.\n\nTime complexity: O(n).",
            tags=["dp"],
            rating=1200,
            problem_url="https://codeforces.com/problemset/problem/1/A",
        )
        types = {c.chunk_type for c in chunks}
        assert ChunkType.PROBLEM_STATEMENT in types
        assert ChunkType.APPROACH in types
        assert ChunkType.FULL_EDITORIAL in types

    def test_skips_empty_statement(self):
        chunks = chunk_problem(
            slug="1A",
            statement="   ",
            editorial_text=None,
            tags=[],
            rating=None,
            problem_url="",
        )
        assert len(chunks) == 0

    def test_chunk_ids_are_unique_and_predictable(self):
        chunks = chunk_problem(
            slug="4A",
            statement="Statement text.",
            editorial_text="Approach text here for the editorial.",
            tags=["greedy"],
            rating=1000,
            problem_url="https://codeforces.com/problemset/problem/4/A",
        )
        ids = [c.chunk_id for c in chunks]
        assert "4A_statement" in ids
        assert len(ids) == len(set(ids))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
