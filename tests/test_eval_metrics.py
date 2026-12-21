"""eval/metrics.py: hit matching, hit@k, MRR, answer scores and the paired bootstrap."""

from __future__ import annotations

import random

import pytest
from metrics import (
    Location,
    Retrieved,
    bootstrap_ci,
    correctness,
    hit_at_k,
    is_grounded,
    matches,
    paired_bootstrap,
    percentile,
    reciprocal_rank,
)


def _chunk(
    name: str = "load",
    *,
    type: str = "function",
    parent: str | None = None,
    span: tuple[int, int] = (10, 20),
    file: str = "toylib/io.py",
) -> Retrieved:
    return Retrieved("id", file, type, name, parent, span[0], span[1], 0.5)


def _loc(symbol: str = "load", lines: tuple[int, int] = (12, 14)) -> Location:
    return Location(file="toylib/io.py", symbol=symbol, lines=lines)


MISS = _chunk("other")
HIT = _chunk()


def test_function_matches_by_name_in_the_same_file() -> None:
    assert matches(HIT, _loc())
    assert not matches(MISS, _loc())  # overlapping lines are not enough
    assert not matches(_chunk(file="toylib/other.py"), _loc())


def test_whole_class_chunk_does_not_match_a_method_question() -> None:
    method = _loc("Reader.load")
    assert matches(_chunk("load", parent="Reader"), method)
    assert not matches(_chunk("Reader", type="class", span=(1, 90)), method)
    assert not matches(_chunk("load", parent="Writer"), method)


def test_method_chunk_that_lost_its_class_still_matches() -> None:
    """tree-sitter can't parse some files fully; their methods are stored without a parent."""
    method = _loc("Reader.load")
    assert matches(_chunk("load"), method)
    assert not matches(_chunk("load", span=(40, 45)), method)  # another function called load
    assert not matches(_chunk("load", type="partial", span=(40, 45)), method)
    assert not matches(_chunk("save"), method)


def test_overload_stub_of_the_same_name_does_not_match() -> None:
    assert not matches(_chunk(span=(5, 6)), _loc())


def test_partial_chunk_matches_its_symbol_wherever_it_starts() -> None:
    assert matches(_chunk(type="partial", span=(40, 60)), _loc())
    assert not matches(_chunk("other", type="partial"), _loc())


def test_field_group_of_a_class_matches_the_class_on_overlap() -> None:
    loc = _loc("Settings", (12, 14))
    assert matches(_chunk("retries", type="class", parent="Settings"), loc)
    assert not matches(_chunk("retries", type="class", parent="Settings", span=(30, 40)), loc)


def test_module_level_code_matches_by_line_overlap() -> None:
    loc = _loc("DEFAULTS", (12, 14))
    assert matches(_chunk("io", type="module"), loc)
    assert not matches(_chunk("io", type="module", span=(15, 20)), loc)


def test_location_without_symbol_matches_any_chunk_of_the_file() -> None:
    assert matches(MISS, Location(file="toylib/io.py"))


@pytest.mark.parametrize(
    "bad",
    [
        {"symbol": "load"},
        {"lines": (1, 2)},
        {"symbol": "load", "lines": (5, 4)},
        {"symbol": "load", "lines": (0, 4)},
        {"symbol": "load", "lines": (1, 4), "line": 3},
    ],
)
def test_location_rejects(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Location(file="toylib/io.py", **bad)  # type: ignore[arg-type]


def test_hit_at_k_counts_only_the_top_k() -> None:
    chunks = [MISS, MISS, HIT]
    assert hit_at_k(chunks, [_loc()], k=3) == 1.0
    assert hit_at_k(chunks, [_loc()], k=2) == 0.0


def test_hit_at_k_any_location_unless_all_are_required() -> None:
    both = [_loc(), _loc("save", (30, 31))]
    save = _chunk("save", span=(30, 35))
    assert hit_at_k([HIT], both, k=5) == 1.0
    assert hit_at_k([HIT], both, k=5, all_required=True) == 0.0
    assert hit_at_k([HIT, save], both, k=5, all_required=True) == 1.0


def test_reciprocal_rank_uses_the_first_match() -> None:
    assert reciprocal_rank([MISS, MISS, HIT, HIT], [_loc()]) == pytest.approx(1 / 3)
    assert reciprocal_rank([MISS] * 10 + [HIT], [_loc()]) == 0.0


def test_correctness_is_the_share_of_facts_and_zero_on_contradiction() -> None:
    assert correctness([True, True, False], contradicts=False) == pytest.approx(2 / 3)
    assert correctness([True, True, True], contradicts=True) == 0.0


@pytest.mark.parametrize(
    ("answer", "grounded"),
    [
        ("It is in `toylib/io.py`.", True),
        ("See toylib/io.py:12-14.", True),
        ("See `toylib/io.py:10`.", True),
        ("See `toylib/io.py` (lines 12-14).", True),
        ("See toylib/io.py, line 12.", True),
        ("See toylib/io.py:L12-L14.", True),
        ("See toylib/io.py:12-99.", False),
        ("See `toylib/io.py` (lines 40-44).", False),
        ("See toylib/io.py:12 and toylib/io.py:99.", False),
        ("toylib/io.py has 99 callers.", True),
        ("See toylib/missing.py:12.", False),
        ("See docs/toylib/io.py:12.", False),
        ("See toylib/io.pyi:12.", False),
        ("It just works.", False),
    ],
)
def test_grounded(answer: str, grounded: bool) -> None:
    assert is_grounded(answer, [HIT]) is grounded


@pytest.mark.parametrize(
    "answer",
    [
        "The flow in `toylib/io.py`:\n1. `load` opens the file\n2. it parses it",
        "The flow in toylib/io.py:\n\n99. a list item",
        "toylib/io.py: 3 functions matter here",
        "toylib/io.py, 99 of them",
    ],
)
def test_numbers_that_are_not_line_citations_are_ignored(answer: str) -> None:
    assert is_grounded(answer, [HIT])


def test_grounded_accepts_lines_from_any_chunk_of_the_file() -> None:
    assert is_grounded("toylib/io.py:41", [HIT, _chunk("save", span=(40, 45))])


def test_bootstrap_ci() -> None:
    assert bootstrap_ci([0.5] * 8) == (0.5, 0.5, 0.5)
    values = [1.0] * 5 + [0.0] * 5
    mean, low, high = bootstrap_ci(values)
    assert mean == 0.5
    assert low == pytest.approx(0.2, abs=0.11)  # binomial(10, 0.5): 95% of means in 0.2-0.8
    assert high == pytest.approx(0.8, abs=0.11)
    assert bootstrap_ci(values) == (mean, low, high)  # fixed seed


def test_paired_bootstrap_sees_a_small_steady_gain_through_question_noise() -> None:
    noise = random.Random(1)
    base = [noise.random() for _ in range(30)]
    better = [b + 0.1 for b in base]
    assert paired_bootstrap(better, base) == pytest.approx((0.1, 0.1, 0.1))
    assert bootstrap_ci(better)[1] < bootstrap_ci(base)[2]  # unpaired intervals overlap


def test_paired_bootstrap_needs_the_same_questions() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 0.0], [1.0])


def test_percentile() -> None:
    values = [float(v) for v in range(1, 102)]
    assert percentile(values, 50) == 51.0
    assert percentile(values, 95) == 96.0
    assert percentile([3.0], 95) == 3.0
