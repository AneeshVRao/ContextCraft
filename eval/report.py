"""Turn the stored benchmark rows into the Markdown tables of BENCHMARK.md."""

from __future__ import annotations

import sys
from collections import defaultdict
from collections.abc import Iterable
from statistics import fmean
from typing import Any

from metrics import (
    Retrieved,
    bootstrap_ci,
    correctness,
    hit_at_k,
    is_grounded,
    paired_bootstrap,
    percentile,
    reciprocal_rank,
)
from questions import Question, QuestionSet

BASELINE = "rrf"  # the product's search without a Cohere key; the others are compared with it

Row = dict[str, Any]
Scores = dict[str, list[float]]  # metric -> one score per question, in question order
METRICS = ("hit@5", "hit@10", "MRR@10", "Context hit")
ANSWER_METRICS = ("Correct", "Grounded", "Both")


def _by_config(rows: Iterable[Row], questions: list[Question]) -> dict[str, list[list[Row]]]:
    """config -> rows of each question. Exits if a config is missing questions or runs:
    an average over whatever happened to finish would not be comparable."""
    found: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    wanted = [q.id for q in questions]
    for row in rows:
        if row["question"] in wanted:
            found[row["config"]][row["question"]].append(row)
    if found and BASELINE not in found:
        sys.exit(f"No {BASELINE} results to compare with")
    runs = max((len(r) for by_q in found.values() for r in by_q.values()), default=0)
    for config, by_q in found.items():
        if missing := [q for q in wanted if len(by_q[q]) != runs]:
            sys.exit(f"{config} is incomplete, finish the run first: {', '.join(missing)}")
    return {config: [by_q[q] for q in wanted] for config, by_q in found.items()}


def _context(row: Row) -> list[Retrieved]:
    """The chunks that fitted into the prompt."""
    return [Retrieved(**c) for c in [*row["retrieved"], *row["deps"]]][: row["in_context"]]


def _retrieval_scores(q: Question, row: Row) -> dict[str, float]:
    top = [Retrieved(**c) for c in row["retrieved"]]
    context = _context(row)
    return {
        "hit@5": hit_at_k(top, q.expected, 5, q.all_required),
        "hit@10": hit_at_k(top, q.expected, 10, q.all_required),
        "MRR@10": reciprocal_rank(top, q.expected, 10),
        "Context hit": hit_at_k(context, q.expected, len(context), q.all_required),
    }


def _answer_scores(runs: list[Row], context: list[Retrieved] | None) -> dict[str, float]:
    """The mean over the runs of one question; no grounded score without a context.

    Runs without a verdict don't count for Correct and Both. If no run has one, those two
    are missing from the result.
    """
    judged = [r for r in runs if r["facts"] is not None]
    correct = [correctness(r["facts"], r["contradicts"]) for r in judged]
    scores = {"Correct": fmean(correct)} if judged else {}
    if context is not None:
        scores["Grounded"] = fmean(is_grounded(r["answer"], context) for r in runs)
        if judged:
            both = (c * is_grounded(r["answer"], context) for c, r in zip(correct, judged))
            scores["Both"] = fmean(both)
    return scores


def _columns(per_question: list[dict[str, float]]) -> Scores:
    metrics = {metric: None for s in per_question for metric in s}
    return {metric: [s[metric] for s in per_question if metric in s] for metric in metrics}


def _table(header: Iterable[str], rows: Iterable[Iterable[str]]) -> list[str]:
    head = list(header)
    lines = [head, ["---"] * len(head), *rows]
    return ["| " + " | ".join(cells) + " |" for cells in lines] + [""]


def _count_line(what: str, counts: dict[str, int], total: int) -> list[str]:
    """E.g. "Empty answers: rrf 2 of 180.", or nothing if every count is 0."""
    found = ", ".join(f"{config} {n} of {total}" for config, n in counts.items() if n)
    return [f"{what}: {found}.", ""] if found else []


def _diff_table(
    title: str, pairs: dict[str, tuple[Scores, Scores]], metrics: tuple[str, ...]
) -> list[str]:
    """Paired differences (first - second) of each config, with 95% intervals."""

    def diff(a: list[float] | None, b: list[float] | None) -> str:
        if a is None or b is None:
            return "—"
        return "{:+.2f} [{:+.2f}, {:+.2f}]".format(*paired_bootstrap(a, b))

    rows = ([c, *(diff(a.get(m), b.get(m)) for m in metrics)] for c, (a, b) in pairs.items())
    return [f"## {title}", "", *_table(["Config", *metrics], rows)]


def _score_tables(
    title: str, scores: dict[str, Scores], metrics: tuple[str, ...], extra: dict[str, list[str]]
) -> list[str]:
    """One table of means and one of paired differences, each with 95% intervals."""

    def mean(values: list[float] | None) -> str:
        return "—" if values is None else "{:.2f} [{:.2f}, {:.2f}]".format(*bootstrap_ci(values))

    others = {c: (s, scores[BASELINE]) for c, s in scores.items() if c != BASELINE}
    lines = [f"## {title}", ""]
    lines += _table(
        ["Config", *metrics, *(["p50", "p95"] if extra else [])],
        ([c, *(mean(s.get(m)) for m in metrics), *extra.get(c, [])] for c, s in scores.items()),
    )
    if others:
        lines += _diff_table(f"{title}: difference from {BASELINE}", others, metrics)
    return lines


def _slice_scores(retrieval: list[Row], name: str, questions: list[Question]) -> dict[str, Scores]:
    rows = _by_config((r for r in retrieval if r["slice"] == name), questions)
    return {
        config: _columns([_retrieval_scores(q, r[0]) for q, r in zip(questions, by_q)])
        for config, by_q in rows.items()
    }


def report(qs: QuestionSet, retrieval: list[Row], answers: list[Row]) -> str:
    """The headline tables, on ``test`` questions only."""
    test = [q for q in qs.questions if q.split == "test"]
    lines = [f"{qs.corpus.name}: {len(test)} test questions. 95% bootstrap intervals.", ""]

    prefix = qs.corpus.library_prefix
    library = [q for q in test if prefix and q.is_under(prefix)]
    for name, title, questions in (
        ("full", "Retrieval, full corpus", test),
        ("exact", "Retrieval, full corpus, exact search", test),
        ("library", "Retrieval, library only", library),
    ):
        rows = _by_config((r for r in retrieval if r["slice"] == name), questions)
        if not rows:
            continue
        scores = _slice_scores(retrieval, name, questions)
        latency = {}
        if name == "full":  # the slice uses an exact scan, so its timing says nothing
            for config, by_q in rows.items():
                seconds = [r[0]["latency_s"] for r in by_q]
                latency[config] = [f"{percentile(seconds, p) * 1000:.0f} ms" for p in (50, 95)]
        lines += _score_tables(title, scores, METRICS, latency)
        empty = {c: sum(not r[0]["retrieved"] for r in by_q) for c, by_q in rows.items()}
        lines += _count_line("Questions with no result at all", empty, len(questions))
        if name == "full":
            embed = [r[0]["embed_s"] for r in rows[BASELINE]]
            lines += [
                "Latency is search, plus rerank and expansion where used. Embedding the question "
                f"adds p50 {percentile(embed, 50):.2f} s, p95 {percentile(embed, 95):.2f} s, "
                "including the embedder's fixed 3 s pacing sleep.",
                "",
                "## By group (hit@10, full corpus)",
                "",
            ]
            groups: dict[str, list[int]] = defaultdict(list)
            for i, q in enumerate(test):
                groups[q.type].append(i)
                groups[q.phrasing].append(i)
            lines += _table(
                ["Group", "Questions", *scores],
                (
                    [g, str(len(ids))]
                    + [f"{fmean(s['hit@10'][i] for i in ids):.2f}" for s in scores.values()]
                    for g, ids in sorted(groups.items())
                ),
            )

    for title, a, b, questions in (
        ("Library only: difference from exact search", "library", "exact", library),
        ("Exact search: difference from the approximate index", "exact", "full", test),
    ):
        first, second = (_slice_scores(retrieval, name, questions) for name in (a, b))
        if both := {c: (first[c], second[c]) for c in first if c in second}:
            lines += _diff_table(title, both, METRICS)

    by_config = _by_config(answers, test)
    if by_config:
        n_runs = len(by_config[BASELINE][0])
        contexts = {
            (r["config"], r["question"]): _context(r) for r in retrieval if r["slice"] == "full"
        }
        per_question = {
            c: [_answer_scores(r, contexts.get((c, q.id))) for q, r in zip(test, by_q)]
            for c, by_q in by_config.items()
        }
        # The configs are compared question by question, so all need the same questions.
        left_out = [
            i for i in range(len(test)) if any("Correct" not in s[i] for s in per_question.values())
        ]
        for rows in per_question.values():
            for i in left_out:
                rows[i].pop("Correct", None)
                rows[i].pop("Both", None)
        scores = {c: _columns(rows) for c, rows in per_question.items()}
        lines += _score_tables(f"Answers ({n_runs} runs)", scores, ANSWER_METRICS, {})
        runs = {c: [r for by_run in by_q for r in by_run] for c, by_q in by_config.items()}
        blank = {c: sum(not r["answer"] for r in rs) for c, rs in runs.items()}
        missing = {c: sum(r["facts"] is None for r in rs) for c, rs in runs.items()}
        lines += _count_line("Empty answers, scored 0", blank, len(test) * n_runs)
        lines += _count_line("Answers without a usable verdict", missing, len(test) * n_runs)
        if left_out:
            ids = ", ".join(test[i].id for i in left_out)
            lines += [
                "Left out of Correct and Both for every configuration, because one of them has no "
                f"verdict at all: {len(left_out)} of {len(test)} questions ({ids}).",
                "",
            ]
    return "\n".join(lines)
