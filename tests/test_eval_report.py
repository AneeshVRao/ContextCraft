"""eval/report.py on small hand-computed results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from questions import load_questions
from report import report

QS = load_questions(Path(__file__).parent / "fixtures" / "eval_questions.json")
# Test-split questions: fake-001 (load, 10-14), fake-002 (Reader.read, 31-33),
# fake-003 (needs docs/example.py main AND Reader.read). fake-004 is dev.

LOAD = ("toylib/io.py", "load", None, 10, 14)
READ = ("toylib/io.py", "read", "Reader", 30, 35)
MAIN = ("docs/example.py", "main", None, 1, 4)
NOISE = ("toylib/z.py", "z", None, 1, 2)


def _chunks(*specs: tuple[Any, ...]) -> list[dict[str, Any]]:
    keys = ("file", "name", "parent", "start", "end")
    return [
        {"id": "x", "type": "function", "score": 0.1, "shown": [s[3], s[4]]} | dict(zip(keys, s))
        for s in specs
    ]


def _retrieval(
    question: str,
    config: str,
    chunks: list[dict[str, Any]],
    deps: list[dict[str, Any]] | None = None,
    slice: str = "full",
    latency: float = 0.1,
) -> dict[str, Any]:
    deps = deps or []
    return {
        "slice": slice,
        "config": config,
        "question": question,
        "retrieved": chunks,
        "deps": deps,
        "in_context": len(chunks) + len(deps),
        "latency_s": latency,
        "embed_s": 3.5,
    }


# rrf: hits at rank 1, at rank 6, and one of two required locations at rank 2.
RRF = [
    _retrieval("fake-001", "rrf", _chunks(LOAD), latency=0.1),
    _retrieval("fake-002", "rrf", _chunks(*[NOISE] * 5, READ), latency=0.2),
    _retrieval("fake-003", "rrf", _chunks(NOISE, READ), latency=0.3),
    _retrieval("fake-004", "rrf", _chunks(NOISE), latency=9.0),
]
# rerank_deps: always rank 1, and the missing location arrives as a dependency.
DEPS = [
    _retrieval("fake-001", "rerank_deps", _chunks(LOAD)),
    _retrieval("fake-002", "rerank_deps", _chunks(READ)),
    _retrieval("fake-003", "rerank_deps", _chunks(READ), _chunks(MAIN)),
    _retrieval("fake-004", "rerank_deps", _chunks(NOISE)),
]


def _answers(config: str, scores: dict[str, list[tuple[float, bool | None]]]) -> list[Any]:
    """Stored answers that should score (correctness in quarters, grounded)."""
    return [
        {
            "question": q,
            "config": config,
            "run": i,
            "answer": "See toylib/io.py." if grounded else "No idea.",
            "facts": [n < correct * 4 for n in range(4)],
            "contradicts": False,
        }
        for q, runs in scores.items()
        for i, (correct, grounded) in enumerate(runs, start=1)
    ]


def _cells(text: str, section: str, label: str) -> list[str]:
    """The cells after *label* in the first table row starting with it under *section*."""
    body = text.split(f"## {section}\n", 1)[1].split("\n## ", 1)[0]
    row = next(line for line in body.splitlines() if line.startswith(f"| {label} |"))
    return [c.strip() for c in row.strip("|").split("|")][1:]


def _mean(cell: str) -> str:
    return cell.split(" ")[0]


def test_retrieval_scores_use_only_test_questions() -> None:
    text = report(QS, RRF + DEPS, [])
    rrf = _cells(text, "Retrieval, full corpus", "rrf")
    # hit@5: 1, 0, 0. hit@10: 1, 1, 0. MRR: 1, 1/6, 1/2. In context: 1, 1, 0.
    assert [_mean(c) for c in rrf[:4]] == ["0.33", "0.67", "0.56", "0.67"]
    assert rrf[4:] == ["200 ms", "290 ms"]  # p50 and p95 of 0.1, 0.2, 0.3 s
    deps = _cells(text, "Retrieval, full corpus", "rerank_deps")
    # fake-003 has only one of two locations in the top 10; the dependency adds the other.
    assert [_mean(c) for c in deps[:4]] == ["0.67", "0.67", "1.00", "1.00"]
    assert "3 test questions" in text


def test_paired_differences_against_rrf() -> None:
    text = report(QS, RRF + DEPS, [])
    diff = _cells(text, "Retrieval, full corpus: difference from rrf", "rerank_deps")
    # Per question: hit@5 0, 1, 0; hit@10 0, 0, 0; MRR 0, 5/6, 1/2; context 0, 0, 1.
    assert [_mean(c) for c in diff] == ["+0.33", "+0.00", "+0.44", "+0.33"]
    assert diff[1] == "+0.00 [+0.00, +0.00]"


def test_library_slice_and_groups() -> None:
    library = [r | {"slice": "library"} for r in RRF if r["question"] != "fake-003"]
    text = report(QS, RRF + library, [])
    row = _cells(text, "Retrieval, library only", "rrf")
    assert [_mean(c) for c in row] == ["0.50", "1.00", "0.58", "1.00"]
    assert _cells(text, "By group (hit@10, full corpus)", "everyday") == ["1", "1.00"]
    assert _cells(text, "By group (hit@10, full corpus)", "code-terms") == ["2", "0.50"]
    assert _cells(text, "By group (hit@10, full corpus)", "multi-hop") == ["1", "0.00"]


def test_answers_average_the_runs_per_question() -> None:
    answers = _answers(
        "rrf",
        {
            "fake-001": [(1.0, True), (0.5, False)],
            "fake-002": [(0.5, True), (0.5, True)],
            "fake-003": [(0.0, False), (0.0, False)],
            "fake-004": [(1.0, True), (1.0, True)],
        },
    ) + _answers("closed_book", {q.id: [(0.25, None)] * 2 for q in QS.questions})
    text = report(QS, RRF, answers)
    rrf = _cells(text, "Answers (2 runs)", "rrf")
    # Correctness 0.75, 0.5, 0; grounded 0.5, 1, 0; both 0.5, 0.5, 0.
    assert [_mean(c) for c in rrf] == ["0.42", "0.50", "0.33"]
    closed = _cells(text, "Answers (2 runs)", "closed_book")
    assert _mean(closed[0]) == "0.25"
    assert closed[1:] == ["—", "—"]
    diff = _cells(text, "Answers (2 runs): difference from rrf", "closed_book")
    assert _mean(diff[0]) == "-0.17"
    assert diff[1:] == ["—", "—"]


def test_a_contradiction_scores_zero() -> None:
    answers = _answers("rrf", {q.id: [(1.0, True)] for q in QS.questions})
    answers[0]["contradicts"] = True
    text = report(QS, RRF, answers)
    assert _mean(_cells(text, "Answers (1 runs)", "rrf")[0]) == "0.67"


def test_exact_search_is_its_own_section() -> None:
    text = report(QS, RRF + [r | {"slice": "exact"} for r in RRF], [])
    row = _cells(text, "Retrieval, full corpus, exact search", "rrf")
    assert [_mean(c) for c in row] == ["0.33", "0.67", "0.56", "0.67"]


def test_library_is_compared_with_exact_on_the_library_questions() -> None:
    """The two slices differ only in the distractors; fake-003 is not a library question."""
    exact = [r | {"slice": "exact"} for r in RRF]
    library = [
        _retrieval("fake-001", "rrf", _chunks(LOAD), slice="library"),
        _retrieval("fake-002", "rrf", _chunks(READ), slice="library"),
        _retrieval("fake-004", "rrf", _chunks(NOISE), slice="library"),
    ]
    text = report(QS, RRF + exact + library, [])
    row = _cells(text, "Library only: difference from exact search", "rrf")
    # fake-001 is the same; fake-002 goes from rank 6 to rank 1.
    assert [_mean(c) for c in row] == ["+0.50", "+0.00", "+0.42", "+0.00"]
    assert row[1] == "+0.00 [+0.00, +0.00]"
    same = _cells(text, "Exact search: difference from the approximate index", "rrf")
    assert same == ["+0.00 [+0.00, +0.00]"] * 4
    assert "difference from exact" not in report(QS, RRF + library, [])


def test_empty_answers_score_zero_and_are_counted() -> None:
    answers = _answers("rrf", {q.id: [(1.0, True)] * 2 for q in QS.questions})
    for row in answers:
        if row["question"] in ("fake-001", "fake-004") and row["run"] == 1:  # fake-004 is dev
            row.update(answer="", facts=[False] * 4)
    text = report(QS, RRF, answers)
    assert [_mean(c) for c in _cells(text, "Answers (2 runs)", "rrf")] == ["0.83"] * 3
    assert "Empty answers, scored 0: rrf 1 of 6." in text
    assert "Empty answers" not in report(
        QS, RRF, _answers("rrf", {q.id: [(1.0, True)] for q in QS.questions})
    )


def _unjudged(rows: list[Any], *runs: tuple[str, int]) -> list[Any]:
    missing = {"facts": None, "contradicts": None}
    return [r | missing if (r["question"], r["run"]) in runs else r for r in rows]


def test_a_run_without_a_verdict_is_left_out_of_the_average() -> None:
    answers = _unjudged(
        _answers(
            "rrf",
            {
                "fake-001": [(1.0, True), (0.5, False), (0.25, True)],
                "fake-002": [(1.0, True)] * 3,
                "fake-003": [(0.0, True)] * 3,
                "fake-004": [(1.0, True)] * 3,
            },
        ),
        ("fake-001", 1),
        ("fake-004", 1),  # dev
    )
    text = report(QS, RRF, answers)
    # Correct 0.375, 1, 0. Grounded doesn't need the judge: 2/3, 1, 1. Both 0.125, 1, 0.
    assert [_mean(c) for c in _cells(text, "Answers (3 runs)", "rrf")] == ["0.46", "0.89", "0.38"]
    assert "Answers without a usable verdict: rrf 1 of 9." in text
    assert "left out" not in text


def test_a_question_without_any_verdict_is_left_out_for_every_config() -> None:
    """The configs are compared question by question, so all need the same questions."""
    scores = {
        "fake-001": [(1.0, True)] * 2,
        "fake-002": [(0.5, True)] * 2,
        "fake-003": [(0.0, False)] * 2,
        "fake-004": [(1.0, True)] * 2,
    }
    deps = _unjudged(_answers("rerank_deps", scores), ("fake-003", 1), ("fake-003", 2))
    text = report(QS, RRF + DEPS, _answers("rrf", scores) + deps)
    for config in ("rrf", "rerank_deps"):
        row = _cells(text, "Answers (2 runs)", config)
        assert [_mean(c) for c in row] == ["0.75", "0.67", "0.75"]
    diff = _cells(text, "Answers (2 runs): difference from rrf", "rerank_deps")
    assert diff == ["+0.00 [+0.00, +0.00]"] * 3
    assert "Answers without a usable verdict: rerank_deps 2 of 6." in text
    assert (
        "Left out of Correct and Both for every configuration, because one of them has no "
        "verdict at all: 1 of 3 questions (fake-003)."
    ) in text


def test_a_report_without_any_verdict_still_runs() -> None:
    scores = {q.id: [(1.0, True)] for q in QS.questions}
    answers = _answers("rrf", scores) + _answers("rerank_deps", scores)
    text = report(QS, RRF + DEPS, _unjudged(answers, *((q.id, 1) for q in QS.questions)))
    assert _cells(text, "Answers (1 runs)", "rrf") == ["—", "1.00 [1.00, 1.00]", "—"]
    assert "3 of 3 questions" in text


def test_questions_without_any_result_are_counted() -> None:
    fts = [
        _retrieval(q.id, "fts", _chunks(LOAD) if q.id == "fake-001" else []) for q in QS.questions
    ]
    text = report(QS, RRF + fts, [])
    assert "Questions with no result at all: fts 2 of 3." in text
    assert "no result at all" not in report(QS, RRF, [])


def test_report_refuses_incomplete_results() -> None:
    with pytest.raises(SystemExit, match=r"rerank_deps.*fake-002"):
        report(QS, RRF + [r for r in DEPS if r["question"] != "fake-002"], [])
    uneven = _answers("rrf", {"fake-001": [(1.0, True)] * 2, "fake-002": [(1.0, True)]})
    with pytest.raises(SystemExit, match=r"rrf.*fake-002, fake-003"):
        report(QS, RRF, uneven)


def test_report_needs_rrf_to_compare_with() -> None:
    with pytest.raises(SystemExit, match="rrf"):
        report(QS, DEPS, [])
