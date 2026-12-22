"""The FastAPI question set: the promised mix, and a checklist that matches it."""

from __future__ import annotations

from pathlib import Path

from questions import checklist_line, load_questions

FOLDER = Path(__file__).parents[1] / "eval" / "fastapi"
QS = load_questions(FOLDER / "questions.json")


def test_the_promised_mix() -> None:
    questions = QS.questions
    assert len(questions) == 60
    assert sum(q.source != "own" for q in questions) >= 40
    assert sum(q.phrasing == "everyday" for q in questions) >= 0.3 * 60
    assert len({q.type for q in questions}) == 5
    assert QS.corpus.commit == "db70c3c1a3369c2a0ae26ceb92239abaf305e17b"


def test_only_library_code_is_expected() -> None:
    """The protocol's rule: doc examples and tests that answer a question are misses."""
    prefix = QS.corpus.library_prefix
    assert prefix == "fastapi/"
    places = [loc for q in QS.questions for loc in q.expected]
    assert all(loc.file.startswith(prefix) and loc.lines for loc in places)


def test_the_checklist_shows_every_question_as_it_is() -> None:
    """An edited question must show up in the checklist, or its tick says nothing."""
    text = (FOLDER / "VERIFY.md").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.startswith("- [")]
    assert [line[len("- [ ] ") :] for line in lines] == [
        checklist_line(q, QS.corpus.commit) for q in QS.questions
    ]
    assert {line[: len("- [ ] ")] for line in lines} <= {"- [ ] ", "- [x] ", "- [X] "}
