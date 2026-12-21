"""The FastAPI question set: the promised mix, and a checklist that matches it."""

from __future__ import annotations

from pathlib import Path

from questions import Question, load_questions

FOLDER = Path(__file__).parents[1] / "eval" / "fastapi"
QS = load_questions(FOLDER / "questions.json")
CODE = f"https://github.com/fastapi/fastapi/blob/{QS.corpus.commit}"


def checklist_line(q: Question) -> str:
    """The line of VERIFY.md after its checkbox."""
    places = []
    for loc in q.expected:
        assert loc.lines is not None
        first, last = loc.lines
        places.append(
            f"[`{loc.file}:{first}-{last}`]({CODE}/{loc.file}#L{first}-L{last}) `{loc.symbol}`"
        )
    facts = " ".join(f"({i}) {fact}." for i, fact in enumerate(q.answer, start=1))
    source = "own" if q.source == "own" else f"[thread]({q.source})"
    note = f" **Note:** {q.notes}" if q.notes else ""
    return (
        f"**{q.id}** ({source}) {q.question} **Open:** "
        f"{(' and ' if q.all_required else ' or ').join(places)} **Facts:** {facts}{note}"
    )


def test_the_promised_mix() -> None:
    questions = QS.questions
    assert len(questions) == 60
    assert sum(q.source != "own" for q in questions) >= 40
    assert sum(q.phrasing == "everyday" for q in questions) >= 0.3 * 60
    assert len({q.type for q in questions}) == 5
    assert QS.corpus.commit == "db70c3c1a3369c2a0ae26ceb92239abaf305e17b"


def test_the_checklist_shows_every_question_as_it_is() -> None:
    """An edited question must show up in the checklist, or its tick says nothing."""
    text = (FOLDER / "VERIFY.md").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.startswith("- [")]
    assert [line[len("- [ ] ") :] for line in lines] == [checklist_line(q) for q in QS.questions]
    assert {line[: len("- [ ] ")] for line in lines} <= {"- [ ] ", "- [x] ", "- [X] "}
