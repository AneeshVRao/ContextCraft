"""eval/bench.py with fakes: no database, no API calls."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import bench
import pytest
from bench import Budget, BudgetReachedError, answer, open_repo, retrieve
from questions import load_questions

from contextcraft.cli.main import LLM_SYSTEM_PROMPT
from contextcraft.embeddings.base import embedding_fingerprint
from contextcraft.models import ChunkType, CodeChunk, Language, Repository, SearchResult
from contextcraft.reranker.cohere import RerankerUnavailableError

FIXTURE = Path(__file__).parent / "fixtures" / "eval_questions.json"
QS = load_questions(FIXTURE)
RETRIEVAL_CALLS_FULL = 4  # questions
LIBRARY_QUESTIONS = 3  # fake-003 also expects docs/example.py
SEARCHES = 2 * RETRIEVAL_CALLS_FULL + LIBRARY_QUESTIONS  # per config: full, exact, library


def _chunk(file: str, name: str, start: int, end: int, parent: str | None = None) -> CodeChunk:
    return CodeChunk(
        file_path=file,
        chunk_type=ChunkType.FUNCTION,
        name=name,
        parent_name=parent,
        content=f"def {name}(): ...",
        start_line=start,
        end_line=end,
        language=Language.PYTHON,
    )


LOAD = _chunk("toylib/io.py", "load", 10, 14)
READ = _chunk("toylib/io.py", "read", 30, 35, "Reader")
MAIN = _chunk("docs/example.py", "main", 1, 4)
CHUNKS = {c.id: c for c in (LOAD, READ, MAIN)}


class FakeEmbedder:
    def __init__(self) -> None:
        self.asked: list[str] = []

    async def embed_query(self, text: str) -> list[float]:
        self.asked.append(text)
        return [float(len(text))]


class FakeReranker:
    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    async def rerank(
        self, query: str, results: list[SearchResult], top_n: int
    ) -> list[SearchResult]:
        self.calls += 1
        if self.fail:
            raise RerankerUnavailableError("down")
        return [
            SearchResult(chunk=r.chunk, score=1 / i, rank=i)
            for i, r in enumerate(reversed(results), start=1)
        ][:top_n]


class FakeLLM:
    """Answers with a citation; the judge finds the first fact only."""

    def __init__(self, verdict: Callable[[int], str] | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.verdict = verdict or (
            lambda n: json.dumps({"facts": [True] + [False] * (n - 1), "contradicts": False})
        )

    async def generate(self, system_prompt: str, user_message: str) -> str:
        self.calls.append((system_prompt, user_message))
        if system_prompt == bench.JUDGE_PROMPT:
            facts = user_message.split("KEY FACTS:")[1].split("ANSWER:")[0]
            return self.verdict(facts.count("\n1. ") + facts.count("\n2. ") + facts.count("\n3. "))
        return "See toylib/io.py:12."


@pytest.fixture(autouse=True)
def product(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    """Fake search, expansion and chunk lookup; returns the search calls."""
    searches: list[dict[str, Any]] = []

    async def hybrid_search(
        query_embedding: list[float], query_text: str, repo_ids: list[Any], **kw: Any
    ) -> list[SearchResult]:
        searches.append({"text": query_text, "repo_ids": repo_ids, **kw})
        return [SearchResult(chunk=c, score=0.1, rank=i) for i, c in enumerate((LOAD, READ), 1)]

    async def expand_with_deps(chunk_ids: list[Any], **kw: Any) -> list[CodeChunk]:
        return [MAIN]

    async def fetch_chunks(ids: list[Any]) -> dict[Any, CodeChunk]:
        return {i: CHUNKS[i] for i in ids}

    monkeypatch.setattr(bench, "hybrid_search", hybrid_search)
    monkeypatch.setattr(bench, "expand_with_deps", expand_with_deps)
    monkeypatch.setattr(bench, "fetch_chunks", fetch_chunks)
    monkeypatch.setattr(bench, "code_version", lambda: "tree-1")
    monkeypatch.setattr(bench, "CACHE", tmp_path / "cache.json")
    return searches


def _repo(**kw: Any) -> Repository:
    fields: dict[str, Any] = {
        "name": "toylib",
        "local_path": "/nowhere/toylib",
        "chunk_count": 3,
        "embedded_chunks": 3,
        "embedding_fingerprint": embedding_fingerprint(),
        "last_commit_hash": "aaaa",
    }
    return Repository(**(fields | kw))


REPO = _repo()


def _rows(out: Path, name: str) -> list[dict[str, Any]]:
    path = out / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def _retrieve(out: Path, **kw: Any) -> tuple[FakeEmbedder, FakeReranker]:
    embedder = kw.pop("embedder", FakeEmbedder())
    reranker = kw.pop("reranker", FakeReranker())
    budgets = {
        "embed_budget": kw.pop("embed_budget", Budget("embed", 100)),
        "rerank_budget": kw.pop("rerank_budget", Budget("rerank", 100)),
    }
    await retrieve(QS, kw.pop("repo", REPO), out, embedder, reranker, **budgets, **kw)
    return embedder, reranker


async def _answer(out: Path, llm: FakeLLM, limit: int = 1000, **kw: Any) -> None:
    await answer(QS, REPO, out, llm, Budget("LLM", limit), **kw)


# --- retrieve ---------------------------------------------------------------


async def test_retrieve_runs_every_config_on_every_slice(
    tmp_path: Path, product: list[dict[str, Any]]
) -> None:
    await _retrieve(tmp_path)
    rows = _rows(tmp_path, "retrieval")
    configs = ["fts", "vector", "rrf", "rerank", "rerank_deps"]
    assert len(rows) == 5 * SEARCHES
    assert list(dict.fromkeys(r["config"] for r in rows)) == configs
    first = {c: next(r for r in rows if r["config"] == c) for c in configs}
    assert [c["name"] for c in first["rrf"]["retrieved"]] == ["load", "read"]
    assert first["rrf"]["deps"] == []
    assert [c["name"] for c in first["rerank"]["retrieved"]] == ["read", "load"]
    assert first["rerank_deps"]["retrieved"] == first["rerank"]["retrieved"]
    assert [c["name"] for c in first["rerank_deps"]["deps"]] == ["main"]
    assert first["rerank_deps"]["in_context"] == 3

    modes = {(s["mode"], s["top_k"]) for s in product}
    assert modes == {("fts", 10), ("vector", 10), ("hybrid", 10), ("hybrid", 20)}


async def test_library_slice_skips_questions_outside_it(
    tmp_path: Path, product: list[dict[str, Any]]
) -> None:
    await _retrieve(tmp_path)
    rows = [r for r in _rows(tmp_path, "retrieval") if r["slice"] == "library"]
    assert {r["question"] for r in rows} == {"fake-001", "fake-002", "fake-004"}
    # "" matches every path: the whole corpus, but with an exact scan like the library's.
    assert {s["path_prefix"] for s in product} == {None, "", "toylib/"}


async def test_rerank_is_called_once_for_both_rerank_configs(tmp_path: Path) -> None:
    _, reranker = await _retrieve(tmp_path)
    assert reranker.calls == SEARCHES


async def test_question_embeddings_are_cached(tmp_path: Path) -> None:
    embedder, _ = await _retrieve(tmp_path / "a")
    assert len(embedder.asked) == 4
    again, _ = await _retrieve(tmp_path / "b")
    assert again.asked == []


async def test_retrieve_resumes_without_repeating_calls(tmp_path: Path) -> None:
    with pytest.raises(BudgetReachedError):
        await _retrieve(tmp_path, rerank_budget=Budget("rerank", 2))
    partial = _rows(tmp_path, "retrieval")
    assert sum(r["config"] == "rerank" for r in partial) == 2
    _, reranker = await _retrieve(tmp_path)
    assert reranker.calls == SEARCHES - 2
    rows = _rows(tmp_path, "retrieval")
    assert rows[: len(partial)] == partial
    keys = [(r["slice"], r["config"], r["question"]) for r in rows]
    assert len(keys) == len(set(keys)) == 5 * SEARCHES


async def test_rerank_failure_records_nothing(tmp_path: Path) -> None:
    with pytest.raises(RerankerUnavailableError):
        await _retrieve(tmp_path, reranker=FakeReranker(fail=True))
    assert {r["config"] for r in _rows(tmp_path, "retrieval")} == {"fts", "vector", "rrf"}


async def test_pacing_is_not_counted_as_latency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]

    async def sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(bench.asyncio, "sleep", sleep)
    monkeypatch.setattr(bench.time, "perf_counter", lambda: now[0])
    await _retrieve(tmp_path, rerank_budget=Budget("rerank", 100, per_minute=10))
    assert now[0] == pytest.approx(6.0 * (SEARCHES - 1))  # calls are 6 s apart
    assert {r["latency_s"] for r in _rows(tmp_path, "retrieval")} == {0.0}


# --- answer -----------------------------------------------------------------


async def test_answer_uses_the_product_prompt_and_context(tmp_path: Path) -> None:
    await _retrieve(tmp_path)
    llm = FakeLLM()
    await _answer(tmp_path, llm, configs=("rrf",), runs=1)
    system, user = llm.calls[0]
    assert system == LLM_SYSTEM_PROMPT
    assert user.startswith("## Code Context\n\n── toylib/io.py:10-14")
    assert user.endswith("## Question\n\nWhere does toylib load a banana file?")
    row = _rows(tmp_path, "answers")[0]
    assert (row["question"], row["config"], row["run"]) == ("fake-001", "rrf", 1)
    assert row["facts"] == [True, False]
    assert row["contradicts"] is False
    assert row["answer"] == "See toylib/io.py:12."


async def test_no_scores_are_stored(tmp_path: Path) -> None:
    """Runs span days: a metric changed in between must apply to all of them."""
    await _retrieve(tmp_path)
    await _answer(tmp_path, FakeLLM(), configs=("rrf",), runs=1)
    assert set(_rows(tmp_path, "answers")[0]) == {
        "question",
        "config",
        "run",
        "answer",
        "facts",
        "contradicts",
    }


async def test_closed_book_sees_no_code(tmp_path: Path) -> None:
    await _retrieve(tmp_path)
    llm = FakeLLM()
    await _answer(tmp_path, llm, configs=("closed_book",), runs=1)
    system, user = llm.calls[0]
    assert "toylib 1.0" in system
    assert "provided code context" not in system
    assert user == "Where does toylib load a banana file?"


async def test_answer_stops_at_the_budget_and_resumes(tmp_path: Path) -> None:
    await _retrieve(tmp_path)
    llm = FakeLLM()
    with pytest.raises(BudgetReachedError):
        await _answer(tmp_path, llm, limit=5, configs=("rrf",), runs=2)
    assert len(llm.calls) == 4  # an answer is not started without a call left to judge it
    assert len(_rows(tmp_path, "answers")) == 2
    await _answer(tmp_path, llm, configs=("rrf",), runs=2)
    assert len(llm.calls) == 2 * 4 * 2
    keys = [(r["config"], r["run"], r["question"]) for r in _rows(tmp_path, "answers")]
    assert len(keys) == len(set(keys)) == 8


@pytest.mark.parametrize(
    "reply",
    [
        "PASS",
        '{"facts": [true]}',
        '{"facts": [true], "contradicts": false}',  # wrong number of facts
        '{"facts": ["yes", "no"], "contradicts": false}',
        '{"facts": [true, true], "contradicts": "no"}',
    ],
)
async def test_unusable_judge_reply_is_not_scored(tmp_path: Path, reply: str) -> None:
    await _retrieve(tmp_path)
    await _answer(tmp_path, FakeLLM(lambda n: reply), configs=("rrf",), runs=1)
    assert "fake-001" not in {r["question"] for r in _rows(tmp_path, "answers")}


async def test_fenced_judge_reply_is_read(tmp_path: Path) -> None:
    await _retrieve(tmp_path)

    def verdict(n: int) -> str:
        return "```json\n" + json.dumps({"facts": [True] * n, "contradicts": True}) + "\n```"

    await _answer(tmp_path, FakeLLM(verdict), configs=("rrf",), runs=1)
    rows = _rows(tmp_path, "answers")
    assert len(rows) == 4
    assert {r["contradicts"] for r in rows} == {True}


async def test_empty_answer_is_not_judged_or_stored(tmp_path: Path) -> None:
    """A blocked Gemini reply has no text; it is retried on the next run, not scored 0."""
    await _retrieve(tmp_path)

    class Blocked(FakeLLM):
        async def generate(self, system_prompt: str, user_message: str) -> str:
            self.calls.append((system_prompt, user_message))
            return " "

    llm = Blocked()
    await _answer(tmp_path, llm, configs=("rrf",), runs=1)
    assert len(llm.calls) == 4  # no judge calls
    assert _rows(tmp_path, "answers") == []


async def test_answer_needs_retrieval_first(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="retrieve"):
        await _answer(tmp_path, FakeLLM(), configs=("rrf",), runs=1)


def test_only_flash_lite_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench.settings, "gemini_chat_model", "gemini-4-hydrogen")
    monkeypatch.setattr(bench.settings, "gemini_api_key", "fake")
    assert bench.make_llm().model == "gemini-3.5-flash-lite"


# --- guards -----------------------------------------------------------------


async def test_changed_setup_refuses_the_same_out_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _retrieve(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["chunks"] == 3
    with pytest.raises(SystemExit, match="chunks"):
        await _retrieve(tmp_path, repo=_repo(chunk_count=4, embedded_chunks=4))
    monkeypatch.setattr(bench, "code_version", lambda: "tree-2")
    with pytest.raises(SystemExit, match="code"):
        await _answer(tmp_path, FakeLLM())


async def test_report_refuses_answers_judged_on_other_questions(tmp_path: Path) -> None:
    await _retrieve(tmp_path)
    changed = QS.model_copy(deep=True)
    changed.questions[0].split = "dev"  # moving a question to dev is not a new setup
    bench.check_questions(tmp_path, changed)
    changed.questions[0].answer[0] = "another fact"
    with pytest.raises(SystemExit, match="questions"):
        bench.check_questions(tmp_path, changed)
    with pytest.raises(SystemExit, match=r"meta\.json"):
        bench.check_questions(tmp_path / "empty", QS)


@pytest.fixture
def indexed(monkeypatch: pytest.MonkeyPatch) -> list[Repository]:
    repos: list[Repository] = []

    async def list_repositories() -> list[Repository]:
        return repos

    async def noop() -> None:
        return None

    monkeypatch.setattr(bench.chunks_repo, "list_repositories", list_repositories)
    monkeypatch.setattr(bench, "run_migrations", noop)
    monkeypatch.setattr(bench, "check_corpus", lambda qs, root: [])
    monkeypatch.setattr(bench, "git_head", lambda path: "aaaa")
    return repos


async def test_open_repo_finds_it_by_name(indexed: list[Repository]) -> None:
    indexed += [_repo(name="other"), REPO]
    assert (await open_repo(QS, FIXTURE, "toylib")) is REPO
    with pytest.raises(SystemExit, match="nope"):
        await open_repo(QS, FIXTURE, "nope")


@pytest.mark.parametrize(
    ("repo", "message"),
    [
        (_repo(embedded_chunks=1), "1/3 chunks embedded"),
        (_repo(embedding_fingerprint="old:model:v1"), "different embedding model"),
        (_repo(last_commit_hash="bbbb"), "aaaa"),
    ],
)
async def test_partial_stale_or_wrong_commit_repo_is_refused(
    indexed: list[Repository], repo: Repository, message: str
) -> None:
    indexed.append(repo)
    with pytest.raises(SystemExit, match=message):
        await open_repo(QS, FIXTURE, "toylib")


async def test_checkout_at_another_commit_is_refused(
    indexed: list[Repository], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The context builder reads lines around each chunk from the checkout."""
    indexed.append(REPO)
    monkeypatch.setattr(bench, "git_head", lambda path: "cccc")
    with pytest.raises(SystemExit, match="cccc"):
        await open_repo(QS, FIXTURE, "toylib")


async def test_own_repo_index_must_match_its_checkout(
    indexed: list[Repository], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a pinned commit the index can still be older than the files on disk."""
    indexed.append(REPO)
    own = QS.model_copy(deep=True)
    own.corpus.commit = None
    assert (await open_repo(own, FIXTURE, "toylib")) is REPO
    monkeypatch.setattr(bench, "git_head", lambda path: "cccc")
    with pytest.raises(SystemExit, match=r"contextcraft index"):
        await open_repo(own, FIXTURE, "toylib")


async def test_wrong_ground_truth_is_refused(
    indexed: list[Repository], monkeypatch: pytest.MonkeyPatch
) -> None:
    indexed.append(REPO)
    monkeypatch.setattr(bench, "check_corpus", lambda qs, root: ["fake-001: x does not exist"])
    with pytest.raises(SystemExit, match="fake-001: x does not exist"):
        await open_repo(QS, FIXTURE, "toylib")


async def test_unticked_verify_file_is_refused(indexed: list[Repository], tmp_path: Path) -> None:
    indexed.append(REPO)
    questions = tmp_path / "questions.json"
    verify = tmp_path / "VERIFY.md"
    verify.write_text("- [x] fake-001\n- [ ] fake-002\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="1 question"):
        await open_repo(QS, questions, "toylib")
    verify.write_text("- [x] fake-001\n- [X] fake-002\n", encoding="utf-8")
    assert (await open_repo(QS, questions, "toylib")) is REPO


def test_the_protocol_quotes_the_judge_prompt_exactly() -> None:
    protocol = (bench.EVAL / "fastapi" / "PROTOCOL.md").read_text(encoding="utf-8")
    assert bench.JUDGE_PROMPT in protocol
