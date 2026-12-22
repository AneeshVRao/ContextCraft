"""The benchmark question schema, and a check of the ground truth against the corpus."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal, Self

from metrics import Location
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Question(BaseModel):
    """One question with its ground truth; see eval/fastapi/PROTOCOL.md for the rules."""

    model_config = ConfigDict(extra="forbid")

    id: Text
    split: Literal["test", "dev"]
    question: Annotated[Text, Field(max_length=500)]  # security.sanitize_query cuts there
    source: Annotated[str, Field(pattern=r"^(own|https://github\.com/\S+)$")]
    type: Literal[
        "where-is-it-defined",
        "how-does-it-work",
        "what-calls-it",
        "why-does-it-do-this",
        "multi-hop",
    ]
    phrasing: Literal["everyday", "code-terms"]
    expected: Annotated[list[Location], Field(min_length=1)]
    all_required: bool = False  # every expected location is needed, not just one
    answer: Annotated[list[Text], Field(min_length=2, max_length=4)]  # key facts
    notes: str = ""

    @model_validator(mode="after")
    def posix_paths(self) -> Self:
        if any("\\" in loc.file for loc in self.expected):
            raise ValueError("use / in file paths")
        return self

    def is_under(self, folder: str) -> bool:
        """Whether every expected location is in *folder* (the library-only slice)."""
        return all(loc.file.startswith(folder) for loc in self.expected)


class Corpus(BaseModel):
    """The indexed repository the questions are about."""

    model_config = ConfigDict(extra="forbid")

    name: str
    commit: str | None  # the index must be at this commit; None = any (own repo)
    library_prefix: str | None  # folder of the library-only slice; None = no slice


class QuestionSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    corpus: Corpus
    questions: Annotated[list[Question], Field(min_length=1)]

    @model_validator(mode="after")
    def unique(self) -> Self:
        for field in ("id", "question"):
            values = [getattr(q, field) for q in self.questions]
            if repeated := {v for v in values if values.count(v) > 1}:
                raise ValueError(f"repeated {field}: {sorted(repeated)}")
        return self


def load_questions(path: Path) -> QuestionSet:
    return QuestionSet.model_validate_json(path.read_text(encoding="utf-8"))


def checklist_line(q: Question, commit: str) -> str:
    """The line of VERIFY.md after its checkbox: everything that is asked and scored."""
    code = f"https://github.com/fastapi/fastapi/blob/{commit}"
    places = []
    for loc in q.expected:
        if loc.lines is None:
            places.append(f"[`{loc.file}`]({code}/{loc.file})")
            continue
        first, last = loc.lines
        link = f"{code}/{loc.file}#L{first}-L{last}"
        places.append(f"[`{loc.file}:{first}-{last}`]({link}) `{loc.symbol}`")
    facts = " ".join(f"({i}) {fact}." for i, fact in enumerate(q.answer, start=1))
    source = "own" if q.source == "own" else f"[thread]({q.source})"
    note = f" **Note:** {q.notes}" if q.notes else ""
    return (
        f"**{q.id}** ({source}) {q.question} **Open:** "
        f"{(' and ' if q.all_required else ' or ').join(places)} **Facts:** {facts}{note}"
    )


def _symbols(node: ast.AST, cls: str | None = None) -> Iterator[tuple[str, int, int]]:
    """(name, first line, last line) of functions, classes, ``Class.method`` and
    module-level names. Nested functions belong to the function around them."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
            name = f"{cls}.{child.name}" if cls else child.name
            yield name, child.lineno, child.end_lineno or child.lineno
        elif isinstance(child, ast.ClassDef):
            yield child.name, child.lineno, child.end_lineno or child.lineno
            yield from _symbols(child, child.name)
        elif isinstance(child, ast.Assign | ast.AnnAssign) and cls is None:
            targets = child.targets if isinstance(child, ast.Assign) else [child.target]
            for name_node in (n for t in targets for n in ast.walk(t)):
                if isinstance(name_node, ast.Name):
                    yield name_node.id, child.lineno, child.end_lineno or child.lineno
        else:
            yield from _symbols(child, cls)


def check_corpus(qs: QuestionSet, root: Path) -> list[str]:
    """Expected locations that don't exist in the checkout at *root* (Python files only).

    Uses only ``ast``, so the ground truth is checked without ContextCraft's own parser.
    """
    problems = []
    for q in qs.questions:
        for loc in q.expected:
            where = f"{q.id}: {loc.file}"
            path = root / loc.file
            if not path.is_file():
                problems.append(f"{where} does not exist")
                continue
            if loc.symbol is None or loc.lines is None:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            spans = [(s, e) for name, s, e in _symbols(tree) if name == loc.symbol]
            first, last = loc.lines
            if not spans:
                problems.append(f"{where}: no symbol {loc.symbol}")
            elif not any(s <= first and last <= e for s, e in spans):
                at = ", ".join(f"{s}-{e}" for s, e in spans)
                problems.append(f"{where}: lines {first}-{last} are outside {loc.symbol} (at {at})")
    return problems
