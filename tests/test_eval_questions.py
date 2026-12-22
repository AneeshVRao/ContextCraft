"""eval/questions.py: the question schema and the ground-truth check against the corpus."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from metrics import Location
from questions import QuestionSet, check_corpus, checklist_line, load_questions

FIXTURE = Path(__file__).parent / "fixtures" / "eval_questions.json"
ROOT = Path(__file__).parents[1]
RAW: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_the_fixture_loads() -> None:
    qs = load_questions(FIXTURE)
    assert [q.id for q in qs.questions] == ["fake-001", "fake-002", "fake-003", "fake-004"]
    assert qs.corpus.library_prefix == "toylib/"
    assert qs.questions[2].all_required
    assert not qs.questions[0].all_required
    assert qs.questions[0].expected[0].lines == (10, 14)


def test_the_checklist_line_shows_everything_that_is_scored() -> None:
    code = "https://github.com/fastapi/fastapi/blob/aaaa"
    question = load_questions(FIXTURE).questions[2]
    question.notes = "Both are needed."
    assert checklist_line(question, "aaaa") == (
        "**fake-003** (own) How does a banana get from the docs example into Reader? **Open:** "
        f"[`docs/example.py:1-4`]({code}/docs/example.py#L1-L4) `main` and "
        f"[`toylib/io.py:31-33`]({code}/toylib/io.py#L31-L33) `Reader.read` "
        "**Facts:** (1) main() builds a Reader. (2) Reader.read() peels it. "
        "**Note:** Both are needed."
    )
    question = load_questions(FIXTURE).questions[1]
    question.expected = [Location(file="toylib/io.py")]
    line = checklist_line(question, "aaaa")
    assert "([thread](https://github.com/example/toylib/issues/1))" in line
    assert f"[`toylib/io.py`]({code}/toylib/io.py) **Facts:**" in line


def _set(key: str, value: object) -> Callable[[dict[str, Any]], None]:
    return lambda q: q.__setitem__(key, value)


@pytest.mark.parametrize(
    "change",
    [
        _set("id", "fake-002"),
        _set("question", "Why does my banana go brown when I read it twice?"),
        _set("question", "x" * 501),  # the product cuts questions at 500 characters
        _set("answer", ["only one fact"]),
        _set("answer", ["1", "2", "3", "4", "5"]),
        _set("answer", ["fine", " "]),
        _set("type", "trivia"),
        _set("phrasing", "casual"),
        _set("split", "train"),
        _set("source", "https://stackoverflow.com/q/1"),
        _set("expected", []),
        _set("expected", [{"file": "toylib\\io.py"}]),
        _set("anwser", ["typo"]),
    ],
)
def test_bad_questions_are_rejected(change: Callable[[dict[str, Any]], None]) -> None:
    raw = copy.deepcopy(RAW)
    change(raw["questions"][0])
    with pytest.raises(ValueError):
        QuestionSet.model_validate(raw)


SOURCE = """\
from typing import overload

LIMIT = 3
A, B = 1, 2


@overload
def load(x: int) -> int: ...
@overload
def load(x: str) -> str: ...
def load(x):
    return x


class Reader:
    size = 1

    @property
    def data(self):
        def helper():
            return 1

        return helper()


if LIMIT:

    def late():
        return 2
"""


def _problems(tmp_path: Path, symbol: str, lines: tuple[int, int]) -> list[str]:
    (tmp_path / "m.py").write_text(SOURCE, encoding="utf-8", newline="\n")
    raw = copy.deepcopy(RAW)
    raw["questions"] = raw["questions"][:1]
    raw["questions"][0]["expected"] = [{"file": "m.py", "symbol": symbol, "lines": lines}]
    return check_corpus(QuestionSet.model_validate(raw), tmp_path)


@pytest.mark.parametrize(
    ("symbol", "lines"),
    [
        ("load", (11, 12)),
        ("LIMIT", (3, 3)),
        ("B", (4, 4)),
        ("Reader", (15, 16)),
        ("Reader.data", (20, 21)),  # code in a nested function: its method, exact lines
        ("late", (28, 29)),
    ],
)
def test_ground_truth_that_matches_the_corpus(
    tmp_path: Path, symbol: str, lines: tuple[int, int]
) -> None:
    assert _problems(tmp_path, symbol, lines) == []


@pytest.mark.parametrize(
    ("symbol", "lines", "message"),
    [
        ("nope", (1, 1), "no symbol nope"),
        ("helper", (20, 21), "no symbol helper"),
        ("data", (19, 23), "no symbol data"),
        ("load", (12, 14), "lines 12-14 are outside load"),
    ],
)
def test_wrong_ground_truth_is_reported(
    tmp_path: Path, symbol: str, lines: tuple[int, int], message: str
) -> None:
    (problem,) = _problems(tmp_path, symbol, lines)
    assert problem.startswith("fake-001: m.py")
    assert message in problem


def test_missing_files_are_reported(tmp_path: Path) -> None:
    problems = check_corpus(load_questions(FIXTURE), tmp_path)
    assert "fake-001: toylib/io.py does not exist" in problems


def test_the_own_repo_set_is_valid() -> None:
    qs = load_questions(ROOT / "eval" / "own_repo" / "questions.json")
    assert len(qs.questions) == 10
    assert check_corpus(qs, ROOT) == []
