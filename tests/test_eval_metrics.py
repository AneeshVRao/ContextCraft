"""eval/metrics.py: hit matching, hit@k, MRR, answer scores and the paired bootstrap."""

from __future__ import annotations

import random
import time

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
    shown: tuple[int, int] | None = None,
) -> Retrieved:
    return Retrieved("id", file, type, name, parent, span[0], span[1], 0.5, shown or span)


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


def test_piece_of_a_split_function_matches_only_with_the_expected_lines() -> None:
    assert matches(_chunk(type="partial", span=(14, 60)), _loc())
    assert not matches(_chunk(type="partial", span=(400, 500)), _loc())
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
        ("", False),
        # other ways to write the lines
        ("See `toylib/io.py` at line 12.", True),
        ("See `toylib/io.py` at line 99.", False),
        ("See `toylib/io.py`, starting at line 99.", False),
        ("See toylib/io.py#L12-L14.", True),
        ("See toylib/io.py#L99.", False),
        ("Lines 12-14 of `toylib/io.py` do it.", True),
        ("It is in lines 40-44 of `toylib/io.py`.", False),
        ("It is on line 99 in the file toylib/io.py.", False),
        ("See toylib/io.py lines 12 to 14.", True),
        ("See toylib/io.py lines 12 to 99.", False),
        ("See toylib/io.py:14-12.", False),
        # several ranges after one path
        ("See toylib/io.py:10-12, 14-20.", True),
        ("See toylib/io.py:10-12, 40-44.", False),
        ("See `toylib/io.py` (lines 12 and 99).", False),
        ("toylib/io.py:12, 3 functions call it.", True),
        ("1) See toylib/io.py:12, 2) it returns.", True),
        ("It fails at toylib/io.py, line 12, 422.", True),
        ("See toylib/io.py:12-14, 3-4 times.", True),
        # the lines further from the file name
        ("In `toylib/io.py`, `load` (lines 12-14).", True),
        ("In `toylib/io.py`, `load` (lines 40-44).", False),
        ("`toylib/io.py` (function `load`, lines 40-44)", False),
        ("`toylib/io.py` - lines 40-44", False),
        ("`toylib/io.py` **(lines 40-44)**", False),
        ("`toylib/io.py` [lines 40-44]", False),
        ("`toylib/io.py` (40-44)", False),
        ("`toylib/io.py` (12-14)", True),
        ("`toylib/io.py` (L40-L44)", False),
        ("| `toylib/io.py` | 40-44 | opens it |", False),
        ("| `toylib/io.py` | 12-14 | opens it |", True),
        ("`toylib/io.py` (3-5 functions)", True),
        ("toylib/io.py (line 12 and line 99)", False),
        ("toylib/io.py, lines 12-14 and lines 40-44", False),
        ("Lines 40-44 of the `load` function in `toylib/io.py`", False),
        ("Lines 12-14 of the `load` function in `toylib/io.py`", True),
        ("**File:** `toylib/io.py`\n**Lines:** 40-44", False),
        ("**File:** `toylib/io.py`\n**Lines:** 12-14", True),
        ("In `toylib/io.py`:\n- `load` (line 12)\n- `save` (line 99)", False),
        ("`toylib/io.py` does it. See line 99.", False),
        ("On line 99, `toylib/io.py` does it.", False),
        ("`toylib/io.py` has 99 lines, 3 of them matter.", True),
        # files outside the context
        ("See toylib/io.py:12 and other/missing.py:5.", False),
        ("See toylib/io.py:12 and `other/missing.py`.", False),
        ("See toylib/io.py:12, unlike web/app.tsx.", False),
        ("See toylib/io.py:12; a Node.js client can call it too.", True),
        ("See ./toylib/io.py:12.", True),
        # a bare name without a line number is no citation: often an example, like main.py
        ("See toylib/io.py:12 and missing.py.", True),
        ("See toylib/io.py:12 and ./missing.py.", True),
        ("See toylib/io.py:12 and README.md.", True),
        ("Save your app as `main.py` and run it. See `toylib/io.py` (line 12).", True),
        ("`toylib/io.py` has it. Call it in `main.py`.\n- `load` (lines 12-14)", True),
        ("`toylib/io.py` has it. Call it in `main.py`.\n- `load` (lines 40-44)", False),
        ("Call it in `main.py`.\n- `load` (lines 12-14) is in `toylib/io.py`", True),
        ("See `io.py`.", False),
        ("See toylib/io.py:12 and missing.py:12.", False),
        ("See toylib/io.py:12 and line 12 of `missing.py`.", False),
        ("See toylib/io.py:12. In `missing.py`, `load` is on line 12.", False),
        ("See toylib/io.py:12 and docs/README.md.", False),
        # the short name of a file in the context
        ("See toylib/io.py:12; io.py:14 closes it.", True),
        ("See toylib/io.py:12; io.py:99 closes it.", False),
        ("See io.py:12.", False),  # at least one full path is needed
        # not files of the repository
        ("toylib/io.py serves /api/openapi.json, see https://x.org/a/b.py#L5.", True),
        ("toylib/io.py calls json.loads and Reader.read, e.g. twice.", True),
    ],
)
def test_grounded(answer: str, grounded: bool) -> None:
    assert is_grounded(answer, [HIT]) is grounded


def test_grounded_accepts_every_line_the_model_was_shown() -> None:
    """The prompt has a few lines around each chunk, and neighbouring chunks form one text."""
    first, second = _chunk(shown=(5, 25)), _chunk("save", span=(31, 40), shown=(26, 45))
    assert is_grounded("toylib/io.py:5-9", [first])
    assert not is_grounded("toylib/io.py:4-9", [first])
    assert is_grounded("toylib/io.py:8-42", [first, second])
    assert not is_grounded("toylib/io.py:8-42", [first])


def test_a_file_outside_any_folder_needs_a_line_number_too() -> None:
    setup = _chunk(file="setup.py")
    assert not is_grounded("See setup.py.", [setup])
    assert is_grounded("See setup.py:12.", [setup])
    assert is_grounded("See toylib/io.py and setup.py.", [HIT, setup])


def test_lines_must_be_in_the_file_they_are_cited_from() -> None:
    other = _chunk("save", span=(40, 45), file="toylib/util.py")
    assert is_grounded("Line 12 of toylib/io.py calls line 41 of toylib/util.py", [HIT, other])
    assert not is_grounded("Line 41 of toylib/io.py calls toylib/util.py", [HIT, other])
    assert not is_grounded("toylib/io.py calls it from line 12 of toylib/util.py", [HIT, other])


def test_each_line_belongs_to_the_nearest_file() -> None:
    other = _chunk("save", span=(40, 45), file="toylib/util.py")
    both = [HIT, other]
    assert is_grounded("`toylib/io.py`: `load` (line 12). `toylib/util.py`: `save` (line 41)", both)
    assert not is_grounded(
        "`toylib/io.py`: `load` (line 41). `toylib/util.py`: `save` (line 12)", both
    )
    assert is_grounded("First `toylib/io.py`.\nThen `save` at line 41 (`toylib/util.py`).", both)
    assert is_grounded("`toylib/io.py` calls it.\n**File:** `util.py`\n**Lines:** 40-44", both)


@pytest.mark.parametrize("text", ["a", "_", "a/", "a.", "line 1 ", "12-14, ", "a.py ", "`*"])
def test_a_long_answer_is_checked_quickly(text: str) -> None:
    start = time.perf_counter()
    is_grounded("toylib/io.py:12 " + text * 50_000, [HIT])
    assert time.perf_counter() - start < 5


def test_grounded_reads_paths_with_unusual_characters() -> None:
    page = _chunk(file="web/app/[id]/page.tsx")
    assert is_grounded("See `web/app/[id]/page.tsx:12`.", [page])
    assert not is_grounded("See `web/app/[id]/page.tsx:99`.", [page])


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
