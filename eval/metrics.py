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
    shown: tuple[int, int]  # the lines in the prompt, which adds a few around the chunk


def matches(chunk: Retrieved, loc: Location) -> bool:
    """Whether *chunk* is the expected symbol, not merely code near it.

    Same file, and:

    - function or class: same qualified name and overlapping lines (overlap alone would
      let a whole-class chunk "hit" every question about one of its methods; the name
      alone would accept an ``@overload`` stub);
    - a method whose chunk has no parent, because the parser lost its class: same method
      name and overlapping lines;
    - ``partial`` (a piece of a split function): the same, so only the piece that holds
      the expected lines counts;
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
        return overlap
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


# Line numbers as models write them: "12", "12-14", "L12-L14", "12 to 14".
_LINE = r"(?>L?\d+)"
_RANGE = rf"{_LINE} *(?:[-\u2013\u2014]|to|through) *{_LINE}"
_ONE = rf"(?:{_RANGE}|{_LINE})"
_AND = r"(?:, *(?:and )?| and )"
# "lines 12, 40-44 and 50", "line 12", "L12-L14". A last number followed by a word is not a line.
_LINES = re.compile(
    rf"\b[Ll]ines(?: numbers)?[ :*_`]*({_ONE}(?:{_AND}(?:{_RANGE}|{_LINE}(?! *\w)))*)"
    rf"|\b[Ll]ine(?: number)?[ :*_`]*({_ONE})"
    r"|\b(L\d+ *[-\u2013\u2014] *L?\d+)"
)
# Right after a file name: ":12-14, 40-44", "#L12", "(12-14)", "| 12-14 |", but not ":12, 3 calls".
_AFTER_FILE = re.compile(
    rf"[`*\])]*[:#]({_ONE}(?:{_AND}(?:{_RANGE}(?! *(?!and\b|or\b)[a-z])|{_LINE}(?! *[-\u2013\u2014\w)])))*)"
    rf"|[`* ]*[|(\[][ `*]*({_RANGE})(?=[ `*]*[|)\],;])"
)
_OF = r"[ `*),]*(?:of|in|from)\b"
# Names that are read as files even if they are not in the context. ".js" needs a folder
# (Node.js is not a file); .json, .yaml and .html are left out, as they are often URL paths.
_FILE = r"[\w./-]*\w\.(?:pyi?|jsx|tsx?|go|md|rst|toml|cfg|ini)|[\w.-]*/[\w./-]*\w\.js"


def _citations(answer: str, path: str) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """(file names, [(lines, the files they can belong to)]) that *answer* cites.

    Lines belong to the nearest file name before them. "Lines 1-5 of a.py" belong to the
    one after them. Where the text leaves it open, both are returned.
    """
    names: list[str] = []
    lines: list[tuple[str, list[str]]] = []
    for text in re.sub(r"\b\w+://\S+", "", answer).splitlines():
        files = list(re.finditer(path, text))
        # The last file named above this line of text. After a bare name, which is often only an
        # example, it can also be the last one with a folder.
        earlier = names[-1:] + [name for name in names if "/" in name.removeprefix("./")][-1:]
        names += [f[0] for f in files]
        for f in files:
            if m := _AFTER_FILE.match(text, f.end()):
                lines.append((m[1] or m[2], [f[0]]))
        for m in _LINES.finditer(text):
            before = [f[0] for f in files if f.end() <= m.start()][-1:]
            after = next((f for f in files if f.start() >= m.end()), None)
            link = text[m.end() : after.start()] if after else ""
            if after and re.fullmatch(rf"{_OF} (?:the )?(?:file )?[`*\[(]*", link):
                before = []
            elif before and not re.match(_OF, link):
                after = None
            else:
                before = before or earlier
            lines.append((m[1] or m[2] or m[3], before + ([after[0]] if after else [])))
    return names, lines


def is_grounded(answer: str, context: Sequence[Retrieved]) -> bool:
    """Whether the answer cites its context, and nothing else (no LLM involved).

    - It cites the full path of at least one file in the context.
    - Every file it cites is in the context. ``io.py:12`` may stand for ``toylib/io.py:12``.
    - Every line it cites was shown to the model, from the file it is cited from.

    A name without a folder or a line number is not a citation: ``main.py`` is often only an
    example.

    Example, with lines 10-20 of ``lib/a.py`` in the prompt: "see lib/a.py:12, not main.py"
    is grounded; "see lib/a.py:99", "see lib/a.py and lib/b.py" and "see a.py" are not.
    """
    shown: dict[str, set[int]] = {}
    for c in context:
        shown.setdefault(c.file, set()).update(range(c.shown[0], c.shown[1] + 1))
    known = [re.escape(file) for file in sorted(shown, key=len, reverse=True)]
    names, cited = _citations(answer, rf"(?<![\w/.-])(?:{'|'.join([*known, _FILE])})(?![\w/])")

    def files(name: str) -> list[str]:
        name = name.removeprefix("./")
        return [file for file in shown if file == name or file.endswith(f"/{name}")]

    def was_shown(lines: str, owners: list[str]) -> bool:
        numbers = [int(n) for n in re.findall(r"\d+", lines)]
        wanted = range(numbers[0], numbers[-1] + 1)
        return len(wanted) > 0 and any(
            shown[file].issuperset(wanted) for name in owners for file in files(name)
        )

    paths = [name for name in names if "/" in name.removeprefix("./")]
    with_lines = [name for _, owners in cited for name in owners]
    return (
        any(name.removeprefix("./") in shown for name in [*paths, *with_lines])
        and all(files(name) for name in paths)
        and all(
            was_shown(m, owners) for text, owners in cited if owners for m in re.findall(_ONE, text)
        )
    )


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
