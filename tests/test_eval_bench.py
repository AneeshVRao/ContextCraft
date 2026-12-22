"""eval/bench.py with fakes: no database, no API calls."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import bench
import pytest
from bench import Budget, BudgetReachedError, answer, open_repo, retrieve
from google.genai import errors
from google.genai.models import AsyncModels
from metrics import Location
from questions import checklist_line, load_questions
from tenacity import RetryError, wait_none

from contextcraft.cli.main import LLM_SYSTEM_PROMPT
from contextcraft.embeddings.base import embedding_fingerprint
from contextcraft.embeddings.gemini import GeminiEmbedder
from contextcraft.embeddings.openai import OpenAIEmbedder
from contextcraft.llm.gemini import GeminiLLM
from contextcraft.models import ChunkType, CodeChunk, Language, Repository, SearchResult
from contextcraft.reranker.cohere import CohereReranker, RerankerUnavailableError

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
    """The fakes take from the budget themselves, like a provider under `count_requests`."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.budget = Budget("embed", 100)

    async def embed_query(self, text: str) -> list[float]:
        await self.budget.take()
        self.asked.append(text)
        return [float(len(text))]


class FakeReranker:
    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail
        self.budget = Budget("rerank", 100)

    async def rerank(
        self, query: str, results: list[SearchResult], top_n: int
    ) -> list[SearchResult]:
        await self.budget.take()
        self.calls += 1
        if self.fail:
            raise RerankerUnavailableError("down")
        return [
            SearchResult(chunk=r.chunk, score=1 / i, rank=i)
            for i, r in enumerate(reversed(results), start=1)
        ][:top_n]


class FakeLLM:
    """Answers with a citation; the judge finds the first fact only."""

    def __init__(
        self, verdict: Callable[[int], str] | None = None, answers: tuple[str, ...] = ()
    ) -> None:
        self.calls: list[tuple[str, str]] = []
        self.budget = Budget("LLM", 1000)
        self.answers = list(answers)  # the first replies; then the default one
        self.verdict = verdict or (
            lambda n: json.dumps({"facts": [True] + [False] * (n - 1), "contradicts": False})
        )

    async def generate(self, system_prompt: str, user_message: str) -> str:
        await self.budget.take()
        self.calls.append((system_prompt, user_message))
        if system_prompt == bench.JUDGE_PROMPT:
            facts = user_message.split("KEY FACTS:")[1].split("ANSWER:")[0]
            return self.verdict(facts.count("\n1. ") + facts.count("\n2. ") + facts.count("\n3. "))
        return self.answers.pop(0) if self.answers else "See toylib/io.py:12."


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

    async def embedded_chunks(repo_id: Any, folder: str) -> int:
        return 2

    monkeypatch.setattr(bench, "hybrid_search", hybrid_search)
    monkeypatch.setattr(bench, "embedded_chunks", embedded_chunks)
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
    embedder.budget = kw.pop("embed_budget", embedder.budget)
    reranker.budget = kw.pop("rerank_budget", reranker.budget)
    budgets = {"embed_budget": embedder.budget, "rerank_budget": reranker.budget}
    await retrieve(QS, kw.pop("repo", REPO), out, embedder, reranker, **budgets, **kw)
    return embedder, reranker


async def _answer(out: Path, llm: FakeLLM, limit: int = 1000, **kw: Any) -> None:
    llm.budget = Budget("LLM", limit)
    await answer(QS, REPO, out, llm, llm.budget, **kw)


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


@pytest.mark.parametrize(
    ("config", "slice_"),
    [("vector", "exact"), ("rrf", "exact"), ("rerank", "exact"), ("vector", "library")],
)
async def test_short_exact_result_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str, slice_: str
) -> None:
    """An exact scan returns every chunk there is, so a short result is a fault, not a miss."""

    async def embedded_chunks(repo_id: Any, folder: str) -> int:
        return 3 if (folder == "") == (slice_ == "exact") else 2

    monkeypatch.setattr(bench, "embedded_chunks", embedded_chunks)
    reranker = FakeReranker()
    with pytest.raises(SystemExit, match=rf"{slice_} {config} fake-001.*2.*3"):
        await _retrieve(tmp_path, configs=(config,), reranker=reranker)
    rows = _rows(tmp_path, "retrieval")
    assert slice_ not in {r["slice"] for r in rows}
    assert reranker.calls == sum(r["config"] == "rerank" for r in rows)  # none for the short one


async def test_short_full_text_result_is_a_real_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def embedded_chunks(repo_id: Any, folder: str) -> int:
        return 3

    monkeypatch.setattr(bench, "embedded_chunks", embedded_chunks)
    await _retrieve(tmp_path, configs=("fts",))
    assert len(_rows(tmp_path, "retrieval")) == SEARCHES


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


async def test_pacing_of_a_retry_is_not_counted_as_latency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]

    async def sleep(seconds: float) -> None:
        now[0] += seconds

    class Retrying(FakeReranker):
        async def rerank(
            self, query: str, results: list[SearchResult], top_n: int
        ) -> list[SearchResult]:
            await self.budget.take()  # the request that fails
            now[0] += 0.5  # what the requests themselves take
            return await super().rerank(query, results, top_n)

    monkeypatch.setattr(bench.asyncio, "sleep", sleep)
    monkeypatch.setattr(bench.time, "perf_counter", lambda: now[0])
    budget = Budget("rerank", 100, per_minute=10)
    await _retrieve(tmp_path, rerank_budget=budget, reranker=Retrying(), configs=("rerank",))
    latencies = [r["latency_s"] for r in _rows(tmp_path, "retrieval")]
    assert latencies == pytest.approx([0.5] * SEARCHES)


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
async def test_three_unusable_verdicts_are_stored_as_missing(tmp_path: Path, reply: str) -> None:
    """Otherwise one question the judge can't handle would keep the report from ever running."""
    await _retrieve(tmp_path)
    replies = iter([reply] * 3)
    good = {"contradicts": False}
    llm = FakeLLM(lambda n: next(replies, json.dumps(good | {"facts": [True] * n})))
    await _answer(tmp_path, llm, configs=("rrf",), runs=1)
    rows = _rows(tmp_path, "answers")
    assert rows[0] == {
        "question": "fake-001",
        "config": "rrf",
        "run": 1,
        "answer": "See toylib/io.py:12.",
        "facts": None,
        "contradicts": None,
    }
    assert [r["facts"] is None for r in rows] == [True, False, False, False]
    assert len(llm.calls) == 1 + 3 + 3 * 2
    assert llm.calls[1] == llm.calls[2] == llm.calls[3]  # the same answer is judged again
    again = FakeLLM()
    await _answer(tmp_path, again, configs=("rrf",), runs=1)
    assert again.calls == []


async def test_a_usable_verdict_after_two_unusable_ones_counts(tmp_path: Path) -> None:
    await _retrieve(tmp_path)
    replies = iter(["", "PASS"])
    llm = FakeLLM(lambda n: next(replies, json.dumps({"facts": [True] * n, "contradicts": False})))
    await _answer(tmp_path, llm, configs=("rrf",), runs=1)
    assert _rows(tmp_path, "answers")[0]["facts"] == [True, True]
    assert len(llm.calls) == 2 + 4 * 2


async def test_asking_the_judge_again_stays_within_the_budget(tmp_path: Path) -> None:
    await _retrieve(tmp_path)
    llm = FakeLLM(lambda n: "PASS")
    with pytest.raises(BudgetReachedError):
        await _answer(tmp_path, llm, limit=3, configs=("rrf",), runs=1)
    assert len(llm.calls) == 3
    assert not (tmp_path / "answers.jsonl").exists()  # not missing yet: only 2 tries were made


async def test_fenced_judge_reply_is_read(tmp_path: Path) -> None:
    await _retrieve(tmp_path)

    def verdict(n: int) -> str:
        return "```json\n" + json.dumps({"facts": [True] * n, "contradicts": True}) + "\n```"

    await _answer(tmp_path, FakeLLM(verdict), configs=("rrf",), runs=1)
    rows = _rows(tmp_path, "answers")
    assert len(rows) == 4
    assert {r["contradicts"] for r in rows} == {True}


async def test_an_empty_answer_is_asked_again(tmp_path: Path) -> None:
    """A blocked Gemini reply has no text."""
    await _retrieve(tmp_path)
    llm = FakeLLM(answers=(" ", ""))
    await _answer(tmp_path, llm, configs=("rrf",), runs=1)
    first = _rows(tmp_path, "answers")[0]
    assert (first["question"], first["answer"]) == ("fake-001", "See toylib/io.py:12.")
    assert first["facts"] == [True, False]
    assert len(llm.calls) == 2 + 4 * 2


async def test_three_empty_answers_are_stored_as_empty_with_no_fact_stated(tmp_path: Path) -> None:
    """Otherwise one question that is always blocked would keep the report from ever running."""
    await _retrieve(tmp_path)
    llm = FakeLLM(answers=("", " ", "\n"))
    await _answer(tmp_path, llm, configs=("rrf",), runs=1)
    rows = _rows(tmp_path, "answers")
    assert rows[0] == {
        "question": "fake-001",
        "config": "rrf",
        "run": 1,
        "answer": "",
        "facts": [False, False],
        "contradicts": False,
    }
    assert len(rows) == 4
    assert len(llm.calls) == 3 + 3 * 2  # an empty answer is not judged
    again = FakeLLM()
    await _answer(tmp_path, again, configs=("rrf",), runs=1)
    assert again.calls == []


async def test_answer_needs_retrieval_first(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="retrieve"):
        await _answer(tmp_path, FakeLLM(), configs=("rrf",), runs=1)


# --- request budgets --------------------------------------------------------


OVERLOADED = errors.ServerError(503, {"error": {"message": "overloaded"}})


@pytest.fixture
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    async def sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr(bench.asyncio, "sleep", sleep)
    monkeypatch.setattr(GeminiLLM.generate.retry, "wait", wait_none())  # type: ignore[attr-defined]


def _gemini(monkeypatch: pytest.MonkeyPatch, method: str, *replies: Any) -> list[str]:
    """Answer the SDK's requests with *replies*; returns the models that were asked."""
    asked: list[str] = []

    async def request(self: AsyncModels, *, model: str, **kw: Any) -> Any:
        reply = replies[len(asked)]
        asked.append(model)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(AsyncModels, method, request)
    return asked


async def test_llm_retries_use_up_the_budget(
    monkeypatch: pytest.MonkeyPatch, no_waiting: None
) -> None:
    ok = SimpleNamespace(text="fine")
    asked = _gemini(monkeypatch, "generate_content", OVERLOADED, OVERLOADED, ok, OVERLOADED, ok)
    llm, budget = GeminiLLM(api_key="fake"), Budget("LLM", 4)
    bench.count_requests(llm, budget)
    assert await llm.generate("system", "user") == "fine"
    assert budget.used == len(asked) == 3
    with pytest.raises(RetryError):  # one request left, and it fails
        await llm.generate("system", "user")
    assert budget.used == len(asked) == 4


async def test_embedding_retries_use_up_the_budget(
    monkeypatch: pytest.MonkeyPatch, no_waiting: None
) -> None:
    ok = SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0])])
    asked = _gemini(monkeypatch, "embed_content", OVERLOADED, ok, OVERLOADED, ok)
    embedder, budget = GeminiEmbedder(api_key="fake"), Budget("embedding", 3)
    bench.count_requests(embedder, budget)
    assert await embedder.embed_query("q") == [1.0]
    assert budget.used == len(asked) == 2
    with pytest.raises(BudgetReachedError):
        await embedder.embed_query("q")
    assert budget.used == len(asked) == 3


async def test_retries_inside_the_cohere_and_openai_sdks_use_up_the_budget(
    monkeypatch: pytest.MonkeyPatch, no_waiting: None
) -> None:
    """Both SDKs repeat a failed request by themselves, below the product's code."""
    monkeypatch.setattr(bench.settings, "cohere_api_key", "fake")
    replies = {
        "api.cohere.com": {"id": "x", "results": [{"index": 0, "relevance_score": 0.9}]},
        "api.openai.com": {
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [1.0]}],
            "model": "m",
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        },
    }
    sent: list[str] = []

    reranker, embedder = CohereReranker(), OpenAIEmbedder(api_key="fake")
    budget = Budget("any", 100)
    for provider in (reranker, embedder):
        client = bench._http_client(provider)
        http = import_module(type(client._transport).__module__.split(".")[0])  # httpx or httpx2

        def respond(request: Any, http: Any = http) -> Any:
            """Every first request fails, every second one works."""
            sent.append(request.url.host)
            if len(sent) % 2:
                return http.Response(503)
            return http.Response(200, json=replies[request.url.host])

        client._transport = http.MockTransport(respond)
        bench.count_requests(provider, budget)

    found = await reranker.rerank("q", [SearchResult(chunk=LOAD, score=0.1, rank=1)], 1)
    assert found[0].score == 0.9
    assert (budget.used, len(sent)) == (2, 2)
    assert await embedder.embed_query("q") == [1.0]
    assert (budget.used, len(sent)) == (4, 4)


async def test_run_counts_the_requests_of_its_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_waiting: None
) -> None:
    async def open_repo(*args: Any) -> Repository:
        return REPO

    async def fake_retrieve(
        qs: Any,
        repo: Any,
        out: Any,
        embedder: Any,
        reranker: Any,
        embeds: Any,
        reranks: Any,
        *a: Any,
    ) -> None:
        await embedder.embed_query("q")
        assert (embeds.used, reranks.used) == (1, 0)
        with pytest.raises(RerankerUnavailableError):
            await reranker.rerank("q", [SearchResult(chunk=LOAD, score=0.1, rank=1)], 1)
        assert (embeds.used, reranks.used) == (1, 0)  # --max-rerank 0: nothing was sent

    async def fake_answer(qs: Any, repo: Any, out: Any, llm: Any, budget: Any, *a: Any) -> None:
        await llm.generate("system", "user")
        assert budget.used == 1

    for name, value in (
        ("database_url", bench.settings.database_url),  # run() changes it; this restores it
        ("gemini_api_key", "fake"),
        ("cohere_api_key", "fake"),
        ("embedding_provider", "gemini"),
        ("gemini_chat_model", "gemini-4-hydrogen"),
    ):
        monkeypatch.setattr(bench.settings, name, value)
    monkeypatch.setattr(bench, "open_repo", open_repo)
    monkeypatch.setattr(bench, "retrieve", fake_retrieve)
    monkeypatch.setattr(bench, "answer", fake_answer)
    _gemini(
        monkeypatch,
        "embed_content",
        SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0])]),
    )
    asked = _gemini(monkeypatch, "generate_content", SimpleNamespace(text="fine"))
    common = {"questions": FIXTURE, "repo": "toylib", "out": tmp_path, "configs": None}
    await bench.run(
        argparse.Namespace(
            command="retrieve", max_embed=5, max_rerank=0, rerank_rpm=None, **common
        ),
        QS,
    )
    await bench.run(
        argparse.Namespace(command="answer", max_llm=5, llm_rpm=None, runs=1, **common), QS
    )
    assert asked == ["gemini-3.5-flash-lite"]  # whatever the product is set to


async def test_a_budget_used_up_by_retries_is_named_as_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The product's reranker turns every error into "service unavailable"."""

    async def open_repo(*args: Any) -> Repository:
        raise RerankerUnavailableError("unavailable") from BudgetReachedError("rerank budget of 2")

    monkeypatch.setattr(bench.settings, "database_url", bench.settings.database_url)
    monkeypatch.setattr(bench, "open_repo", open_repo)
    args = argparse.Namespace(questions=FIXTURE, repo="toylib", out=tmp_path)
    with pytest.raises(SystemExit, match="Stopped: rerank budget of 2"):
        await bench.run(args, QS)


# --- stored results ---------------------------------------------------------


async def test_the_lines_shown_to_the_model_are_stored(tmp_path: Path) -> None:
    """The prompt has up to 5 more lines on each side of a chunk, if the file is there."""
    source = tmp_path / "repo" / "toylib" / "io.py"
    source.parent.mkdir(parents=True)
    source.write_text("x = 1\n" * 33, encoding="utf-8", newline="\n")
    on_disk = _repo(local_path=str(tmp_path / "repo"))
    await _retrieve(tmp_path / "a", configs=("rrf",), repo=on_disk)
    load, read = _rows(tmp_path / "a", "retrieval")[0]["retrieved"]
    assert (load["start"], load["end"], load["shown"]) == (10, 14, [5, 19])
    assert (read["start"], read["end"], read["shown"]) == (30, 35, [25, 33])
    await _retrieve(tmp_path / "b", configs=("rrf",))  # no file: the stored chunk is shown
    assert _rows(tmp_path / "b", "retrieval")[0]["retrieved"][0]["shown"] == [10, 14]


async def test_a_half_written_last_line_is_dropped_and_done_again(tmp_path: Path) -> None:
    await _retrieve(tmp_path, configs=("fts",))
    path = tmp_path / "retrieval.jsonl"
    whole = path.read_bytes()
    for cut in (1, 40):  # only the line end is missing, or part of the row too
        path.write_bytes(whole[:-cut])
        assert len(bench.read_rows(path)) == SEARCHES - 1
        await _retrieve(tmp_path, configs=("fts",))
        rows = _rows(tmp_path, "retrieval")
        assert len({(r["slice"], r["question"]) for r in rows}) == len(rows) == SEARCHES


def test_a_line_cut_inside_a_character_is_dropped(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'{"a": 1}\n{"a": "\xe2\x80')
    assert bench.read_rows(path) == [{"a": 1}]


def test_a_broken_line_in_the_middle_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n{"a": \n{"a": 3}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        bench.read_rows(path)


def test_rows_keep_unusual_line_separators(tmp_path: Path) -> None:
    row = {"answer": "one\u2028two\x85three\nfour"}
    bench.append_row(tmp_path / "rows.jsonl", row)
    assert bench.read_rows(tmp_path / "rows.jsonl") == [row]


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
    monkeypatch.setattr(bench, "changed_files", lambda root: "")
    monkeypatch.setattr(bench, "unverified", lambda qs, verify: [])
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


@pytest.mark.parametrize(
    ("change", "left"),
    [
        (lambda lines: lines, []),
        (lambda lines: [lines[0].replace("- [x]", "* [X]"), *lines[1:]], []),
        (lambda lines: [], ["fake-001", "fake-002", "fake-003", "fake-004"]),
        (lambda lines: lines[1:], ["fake-001"]),
        (lambda lines: [lines[0].replace("[x]", "[ ]"), *lines[1:]], ["fake-001"]),
        (lambda lines: [lines[0].replace("- [x]", "* [ ]"), *lines[1:]], ["fake-001"]),
        (lambda lines: [lines[0].replace("a Banana", "an Apple"), *lines[1:]], ["fake-001"]),
        (lambda lines: [lines[0].replace(":10-14", ":10-15"), *lines[1:]], ["fake-001"]),
        (lambda lines: [lines[0].replace("banana file", "file"), *lines[1:]], ["fake-001"]),
    ],
    ids=["all", "star", "empty", "missing", "open", "open-star", "fact", "lines", "question"],
)
def test_every_question_needs_a_ticked_line_that_shows_it_as_it_is(
    tmp_path: Path, change: Callable[[list[str]], list[str]], left: list[str]
) -> None:
    verify = tmp_path / "VERIFY.md"
    lines = change([f"- [x] {checklist_line(q, 'aaaa')}" for q in QS.questions])
    verify.write_text("# Checklist\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    assert bench.unverified(QS, verify) == left


@pytest.mark.parametrize(
    "edit",
    [
        lambda q: q.answer.pop(),
        lambda q: q.answer.__setitem__(0, q.answer[0][:-1]),
        lambda q: q.expected.pop(),
        lambda q: q.expected.append(Location(file="docs/other.py")),
        lambda q: q.expected.__setitem__(
            0, Location(file="docs/example.py", symbol="main", lines=(1, 40))
        ),
        lambda q: q.expected.__setitem__(
            0, Location(file="docs/example.py", symbol="mai", lines=(1, 4))
        ),
        lambda q: setattr(q, "all_required", False),
        lambda q: setattr(q, "notes", "a new note"),
    ],
)
def test_a_question_edited_after_ticking_is_not_verified(
    tmp_path: Path, edit: Callable[[Any], None]
) -> None:
    verify = tmp_path / "VERIFY.md"
    lines = [f"- [x] {checklist_line(q, 'aaaa')}" for q in QS.questions]
    verify.write_text("\n".join(lines), encoding="utf-8")
    edited = QS.model_copy(deep=True)
    edit(edited.questions[2])
    assert bench.unverified(edited, verify) == ["fake-003"]


async def test_an_unverified_set_is_refused(
    indexed: list[Repository], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    indexed.append(REPO)
    monkeypatch.undo()  # the real check, on a folder without a VERIFY.md
    with pytest.raises(SystemExit, match=r"VERIFY\.md.*fake-001"):
        await open_repo(QS, tmp_path / "questions.json", "toylib")


async def test_a_set_without_a_pinned_commit_needs_no_checklist(
    indexed: list[Repository], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The own-repo questions are a regression check, not a frozen benchmark."""
    indexed.append(REPO)
    monkeypatch.setattr(bench, "unverified", lambda qs, verify: ["fake-001"])
    own = QS.model_copy(deep=True)
    own.corpus.commit = None
    assert (await open_repo(own, tmp_path / "questions.json", "toylib")) is REPO


async def test_an_edited_checkout_is_refused(
    indexed: list[Repository], monkeypatch: pytest.MonkeyPatch
) -> None:
    indexed.append(REPO)
    monkeypatch.setattr(bench, "changed_files", lambda root: "M toylib/io.py")
    with pytest.raises(SystemExit, match=r"toylib/io\.py"):
        await open_repo(QS, FIXTURE, "toylib")


def test_changed_files_sees_edits_and_new_files_but_not_the_results(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
    git("add", ".")
    git("commit", "-m", "first")
    results = tmp_path / "eval" / "results" / "2027-01-01"
    results.mkdir(parents=True)
    (results / "answers.jsonl").write_text("{}\n", encoding="utf-8")
    assert bench.changed_files(tmp_path) == ""
    (tmp_path / "new.py").write_text("", encoding="utf-8")
    assert "new.py" in bench.changed_files(tmp_path)
    (tmp_path / "new.py").unlink()
    (tmp_path / "a.py").write_text("x = 2\n", encoding="utf-8", newline="\n")
    assert "a.py" in bench.changed_files(tmp_path)


def test_the_protocol_quotes_the_judge_prompt_exactly() -> None:
    protocol = (bench.EVAL / "fastapi" / "PROTOCOL.md").read_text(encoding="utf-8")
    assert bench.JUDGE_PROMPT in protocol
