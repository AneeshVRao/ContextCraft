"""Benchmark metrics: small pure functions, each with its formula and a worked example.

Every score is per question, in 0..1 and higher is better. ``bootstrap_ci`` and
``paired_bootstrap`` turn the per-question scores into a mean with a 95% interval.
"""

from __future__ import annotations

import random
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator


class Location(BaseModel):
    """Where an answer is in the corpus: a file, or a symbol in it with a line range.

    ``symbol`` is a top-level function, a class, ``Class.method`` or a module-level name.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    file: str
    symbol: str | None = None
    lines: tuple[int, int] | None = None

    @model_validator(mode="after")
    def check(self) -> Self:
        if (self.symbol is None) != (self.lines is None):
            raise ValueError("give both symbol and lines, or neither")
        if self.lines and not 1 <= self.lines[0] <= self.lines[1]:
            raise ValueError(f"bad line range {self.lines}")
        return self


@dataclass(frozen=True)
class Retrieved:
    """The parts of a retrieved chunk that scoring needs."""

    id: str
    file: str
    type: str  # function | class | module | partial
    name: str
    parent: str | None  # the class of a method or of a field group
    start: int
    end: int
    score: float


def matches(chunk: Retrieved, loc: Location) -> bool:
    """Whether *chunk* is the expected symbol, not merely code near it.

    Same file, and:

    - function or class: same qualified name and overlapping lines (overlap alone would
      let a whole-class chunk "hit" every question about one of its methods; the name
      alone would accept an ``@overload`` stub);
    - a method whose chunk has no parent, because the parser lost its class: same method
      name and overlapping lines;
    - ``partial`` (a piece of a split function): same qualified name;
    - a field group of a class: the class is expected and the lines overlap;
    - module-level code, which has no name of its own: overlapping lines.

    Example: ``Reader.load`` at lines 12-14 matches the chunk ``load`` (parent ``Reader``,
    lines 10-20) but not the chunk ``Reader`` (lines 1-90).
    """
    if chunk.file != loc.file:
        return False
    if loc.symbol is None or loc.lines is None:
        return True  # file-only ground truth
    overlap = chunk.start <= loc.lines[1] and loc.lines[0] <= chunk.end
    if chunk.type == "module":
        return overlap
    if loc.symbol == (f"{chunk.parent}.{chunk.name}" if chunk.parent else chunk.name):
        return overlap or chunk.type == "partial"
    if chunk.parent is None and loc.symbol.endswith(f".{chunk.name}"):
        return overlap
    return chunk.type == "class" and chunk.parent == loc.symbol and overlap


def hit_at_k(
    chunks: Sequence[Retrieved], expected: Sequence[Location], k: int, all_required: bool = False
) -> float:
    """1 if the top *k* chunks contain an expected location, else 0.

    With *all_required* (multi-hop questions) every expected location must be there.

    Example: the only match is at rank 7, so hit@5 = 0 and hit@10 = 1. Averaged over
    questions, hit@5 = 0.8 means 8 of 10 questions had the answer in the first 5 chunks.
    """
    found = [any(matches(c, loc) for c in chunks[:k]) for loc in expected]
    return float(all(found) if all_required else any(found))


def reciprocal_rank(
    chunks: Sequence[Retrieved], expected: Sequence[Location], k: int = 10
) -> float:
    """1 / rank of the first matching chunk, 0 if none is in the top *k*.

    The mean over questions is MRR@k. Example: first matches at ranks 1, 4 and nowhere
    give (1 + 1/4 + 0) / 3 = 0.417.
    """
    for rank, chunk in enumerate(chunks[:k], start=1):
        if any(matches(chunk, loc) for loc in expected):
            return 1 / rank
    return 0.0


def correctness(facts: Sequence[bool], contradicts: bool) -> float:
    """Key facts the answer states correctly / all key facts; 0 if it contradicts one.

    Example: 2 of 3 facts stated gives 0.667; the same answer with a false claim about
    the third gives 0.
    """
    return 0.0 if contradicts else sum(facts) / len(facts)


def is_grounded(answer: str, context: Sequence[Retrieved]) -> bool:
    """Whether the answer cites its context correctly (no LLM involved).

    It must name the path of at least one file in the context, and every line range
    written right after such a path (``a.py:12-14``, ``a.py (lines 12-14)``) must lie
    inside one retrieved chunk of that file.

    Example, with ``a.py`` lines 10-20 in the context: "see a.py:12" is grounded,
    "see a.py:99" and "see b.py:12" are not.
    """
    # A colon counts only right before the number, and nothing may cross a line break:
    # "a.py:" and then a numbered list and "a.py: 3 functions" cite no lines.
    # ponytail: reads one range per path mention; "a.py:1-5, 9-12" checks only 1-5.
    number = r"L?(\d+)(?: *[-\u2013] *L?(\d+))?"
    spans = rf"(?![\w/])(?:[`*\])]*(?::|[ ,:(]*\blines? *){number})?"
    cited = False
    for file in {c.file for c in context}:
        for m in re.finditer(r"(?<![\w/.-])" + re.escape(file) + spans, answer):
            cited = True
            if m[1] is None:
                continue
            start, end = int(m[1]), int(m[2] or m[1])
            if not any(c.file == file and c.start <= start <= end <= c.end for c in context):
                return False
    return cited


def bootstrap_ci(
    values: Sequence[float], resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """(mean, low, high): the mean with its 95% percentile bootstrap interval.

    Draw len(values) questions with replacement, take their mean, repeat *resamples*
    times; the interval is the middle 95% of those means. It answers "how much could
    this score move had we happened to pick other questions of the same kind?"

    Example: 5 hits and 5 misses give a mean of 0.5 and an interval of about 0.2 to 0.8.
    """
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(resamples))
    cuts = statistics.quantiles(means, n=40, method="inclusive")  # 2.5%, 5%, ..., 97.5%
    return statistics.fmean(values), cuts[0], cuts[-1]


def paired_bootstrap(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """(mean of a - b, low, high) over the same questions: is config A better than B?

    Subtract per question first, then bootstrap the differences. Hard questions are hard
    for both configs, and the subtraction removes that shared noise. An interval that
    excludes 0 means the difference is unlikely to be luck of the question draw.

    Example: a = [1, 1, 0, 1], b = [1, 0, 0, 1] gives differences [0, 1, 0, 0], mean 0.25.
    """
    return bootstrap_ci([x - y for x, y in zip(a, b, strict=True)])


def percentile(values: Sequence[float], p: int) -> float:
    """The *p*-th percentile (1-99), interpolated. Example: p50 of [1, 2, 10] is 2."""
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[p - 1]
