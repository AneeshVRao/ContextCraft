"""Benchmark runner: retrieval, answers and the report. Protocol: eval/fastapi/PROTOCOL.md.

    python eval/bench.py check    --corpus PATH
    python eval/bench.py retrieve --repo NAME --out eval/results/DATE
    python eval/bench.py answer   --repo NAME --out eval/results/DATE
    python eval/bench.py report   --out eval/results/DATE

Every finished call is appended to the ``--out`` folder at once. A run that stops (budget,
daily quota, network error) continues when the same command is run again.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from metrics import Retrieved
from questions import QuestionSet, check_corpus, load_questions
from report import report
from tenacity import RetryError

from contextcraft.cli.main import LLM_SYSTEM_PROMPT, _get_embedder
from contextcraft.config import settings
from contextcraft.db import chunks_repo
from contextcraft.db.connection import close_pool, get_pool, run_migrations
from contextcraft.embeddings.base import (
    BaseEmbedder,
    EmbeddingQuotaExhaustedError,
    embedding_fingerprint,
    embedding_warnings,
)
from contextcraft.graph.expander import expand_with_deps
from contextcraft.llm.base import BaseLLM
from contextcraft.llm.gemini import GeminiLLM
from contextcraft.models import CodeChunk, Repository, SearchResult
from contextcraft.reranker.base import BaseReranker
from contextcraft.reranker.cohere import CohereReranker, RerankerUnavailableError
from contextcraft.search.context_builder import build_context
from contextcraft.search.hybrid import SearchMode, down_weight_tests, hybrid_search

EVAL = Path(__file__).parent
CACHE = EVAL / ".cache" / "question_embeddings.json"
QUESTIONS = EVAL / "fastapi" / "questions.json"

MODEL = "gemini-3.5-flash-lite"  # answerer and judge; never gemini-4-hydrogen (20 a day)
TOP_K = 10
RERANK_POOL = 20  # candidates sent to the reranker, as `contextcraft ask` does

# rerank_deps starts from the stored rerank result, so it must come after it.
RETRIEVAL_CONFIGS = ("fts", "vector", "rrf", "rerank", "rerank_deps")
ANSWER_CONFIGS = ("rrf", "rerank", "rerank_deps", "closed_book")

# The product prompt says to use only the provided code, so without code it would measure
# refusals. Closed-book asks for what the model remembers.
CLOSED_BOOK_PROMPT = (
    "You answer questions about the source code of {corpus} from memory. "
    "Name files and symbols where you can. Be concise but thorough."
)

JUDGE_PROMPT = """You grade an answer to a question about a codebase against a list of key facts.

For each key fact, decide whether the ANSWER states it correctly. Different wording is fine;
a fact that is missing, vague or only partly stated is false.
Then decide whether the ANSWER contradicts any key fact. Leaving a fact out is not a
contradiction, and neither is extra detail.

Reply with only this JSON, with one true/false per key fact, in order:
{"facts": [true, false], "contradicts": false}"""


class BudgetReachedError(Exception):
    """The run used all the calls it was allowed; run the same command to continue."""


@dataclass
class Budget:
    """Caps the calls to one provider and spaces them out."""

    # ponytail: counts the harness's calls; retries inside the SDK wrappers are not seen,
    # so keep the limit a little below the real quota.
    name: str
    limit: int
    per_minute: float | None = None
    used: int = 0
    _last: float | None = None

    def require(self, calls: int) -> None:
        if self.used + calls > self.limit:
            raise BudgetReachedError(f"{self.name} budget of {self.limit} calls reached")

    async def take(self) -> None:
        """Wait for the next free slot and count one call."""
        self.require(1)
        if self.per_minute and self._last is not None:
            wait = self._last + 60 / self.per_minute - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)
        self._last = time.perf_counter()
        self.used += 1


# --- files and guards -------------------------------------------------------


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def append_row(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _git(*args: str, cwd: Path = EVAL) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def git_head(path: Path) -> str:
    return _git("rev-parse", "HEAD", cwd=path)


def code_version() -> str:
    """Identify the product and runner code; refuses uncommitted changes to either."""
    root = EVAL.parent
    if changed := _git("status", "--porcelain", "--", "src", "eval/bench.py", cwd=root):
        sys.exit(f"Commit these first, so the results can be traced to a commit:\n{changed}")
    return _git("rev-parse", "HEAD:src/contextcraft", "HEAD:eval/bench.py", cwd=root)


def questions_hash(qs: QuestionSet) -> str:
    """Without the splits, so that moving a question to ``dev`` keeps its results valid."""
    text = qs.model_dump_json(exclude={"questions": {"__all__": {"split"}}})
    return hashlib.sha256(text.encode()).hexdigest()


def check_questions(out: Path, qs: QuestionSet) -> None:
    """Exit if the results in *out* were made (and judged) with other questions."""
    path = out / "meta.json"
    if not path.exists():
        sys.exit(f"No results here: {path} is missing")
    if json.loads(path.read_text(encoding="utf-8"))["questions"] != questions_hash(qs):
        sys.exit(f"The questions changed since {out} was made; run them again in a new folder")


def claim_out_dir(out: Path, qs: QuestionSet, repo: Repository) -> None:
    """Record the setup in ``meta.json``, or refuse if *out* holds results of another one."""
    setup = {
        "corpus": qs.corpus.name,
        "corpus_commit": repo.last_commit_hash,
        "indexed_at": str(repo.last_indexed_at),
        "chunks": repo.chunk_count,
        "questions": questions_hash(qs),
        "embedding": repo.embedding_fingerprint,
        "rerank_model": settings.rerank_model,
        "model": MODEL,
        "test_chunk_penalty": settings.test_chunk_penalty,
        "max_context_tokens": settings.max_context_tokens,
        "code": code_version(),
    }
    path = out / "meta.json"
    if not path.exists():
        out.mkdir(parents=True, exist_ok=True)
        meta = setup | {"contextcraft_commit": git_head(EVAL)}
        path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
        return
    before = json.loads(path.read_text(encoding="utf-8"))
    if changed := [k for k, v in setup.items() if before.get(k) != v]:
        sys.exit(
            f"{out} holds results of another setup (changed: {', '.join(changed)}); "
            "use a new --out folder"
        )


async def open_repo(qs: QuestionSet, questions_path: Path, name: str) -> Repository:
    """Return the indexed repo, or exit if a run on it would not be valid."""
    verify = questions_path.with_name("VERIFY.md")
    if verify.exists() and (n := verify.read_text(encoding="utf-8").count("- [ ]")):
        sys.exit(f"{verify}: {n} question(s) not verified yet; the set is not frozen")
    await run_migrations()
    repos = await chunks_repo.list_repositories()
    repo = next((r for r in repos if name in (r.name, r.local_path)), None)
    if repo is None:
        sys.exit(f"No indexed repo {name!r}; indexed: {', '.join(r.name for r in repos)}")
    if warning := embedding_warnings([repo]):
        sys.exit(f"Refusing to evaluate: {warning}")
    root = Path(repo.local_path)
    head = git_head(root)
    if (pin := qs.corpus.commit) and head != pin:
        sys.exit(f"The checkout of {repo.name} is at {head}, the questions are for {pin}")
    if repo.last_commit_hash != head:  # the prompt context is read from the files on disk
        sys.exit(
            f"The index of {repo.name} is at {repo.last_commit_hash}, its files are at {head}; "
            f"run: contextcraft index {root} --incremental"
        )
    if problems := check_corpus(qs, root):
        sys.exit("Ground truth does not match the checkout:\n" + "\n".join(problems))
    return repo


# --- retrieval --------------------------------------------------------------


def to_retrieved(sr: SearchResult) -> Retrieved:
    c = sr.chunk
    return Retrieved(
        str(c.id),
        c.file_path,
        c.chunk_type.value,
        c.name,
        c.parent_name,
        c.start_line,
        c.end_line,
        sr.score,
    )


async def fetch_chunks(ids: list[UUID]) -> dict[UUID, CodeChunk]:
    pool = await get_pool()
    rows = await pool.fetch("SELECT * FROM code_chunks WHERE id = ANY($1::uuid[])", ids)
    return {row["id"]: chunks_repo._row_to_chunk(row) for row in rows}


async def load_results(stored: list[dict[str, Any]]) -> list[SearchResult]:
    """The stored retrieval result, with the chunk contents read back from the index."""
    chunks = await fetch_chunks([UUID(r["id"]) for r in stored])
    return [
        SearchResult(chunk=chunks[UUID(r["id"])], score=r["score"], rank=i)
        for i, r in enumerate(stored, start=1)
    ]


def context_for(
    repo: Repository, results: list[SearchResult], deps: list[SearchResult]
) -> tuple[str, int]:
    """The product's prompt context, and how many chunks fitted into its token budget."""
    context = build_context(
        results, repo_path=repo.local_path, expand_deps=bool(deps), dep_chunks=deps
    )
    return context, int(re.findall(r"^── (\d+) code chunks included", context, re.M)[-1])


async def embed_question(text: str, embedder: BaseEmbedder, budget: Budget) -> dict[str, Any]:
    """``{"vector", "seconds"}`` from the cache, or from the embedder (then cached)."""
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    key = f"{embedding_fingerprint()}|{text}"
    if key not in cache:
        await budget.take()
        start = time.perf_counter()
        vector = await embedder.embed_query(text)
        cache[key] = {"vector": vector, "seconds": time.perf_counter() - start}
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(cache), encoding="utf-8")
    entry: dict[str, Any] = cache[key]
    return entry


async def retrieve(
    qs: QuestionSet,
    repo: Repository,
    out: Path,
    embedder: BaseEmbedder,
    reranker: BaseReranker | None,
    embed_budget: Budget,
    rerank_budget: Budget,
    configs: Sequence[str] = RETRIEVAL_CONFIGS,
) -> None:
    """Search every question under every config, on up to three slices of the corpus.

    ``full`` is the product's search. ``library`` searches one folder, which needs an exact
    scan instead of the approximate index, so ``exact`` does the same on the full corpus:
    library against exact shows the distractors, exact against full the approximation.
    """
    claim_out_dir(out, qs, repo)
    path = out / "retrieval.jsonl"
    done = {(r["slice"], r["config"], r["question"]): r for r in read_rows(path)}
    prefix = qs.corpus.library_prefix
    slices = {"full": None} | ({"exact": "", "library": prefix} if prefix else {})
    todo = [
        (name, folder, config, q)
        for name, folder in slices.items()
        for config in configs
        for q in qs.questions
        if (name, config, q.id) not in done and (folder is None or q.is_under(folder))
    ]
    for name, folder, config, q in todo:
        embedding = await embed_question(q.question, embedder, embed_budget)
        vector = embedding["vector"]
        deps: list[SearchResult] = []
        latency = 0.0
        if config == "rerank_deps":
            base = done.get((name, "rerank", q.id)) or sys.exit("rerank_deps needs rerank first")
            results = await load_results(base["retrieved"])
            start = time.perf_counter()
            found = await expand_with_deps([r.chunk.id for r in results], query_embedding=vector)
            deps = [SearchResult(chunk=c, score=0.0, rank=len(results) + 1) for c in found]
            latency = base["latency_s"]
        else:
            rerank = config == "rerank"
            modes: dict[str, SearchMode] = {"fts": "fts", "vector": "vector"}
            if rerank:
                await rerank_budget.take()  # before the clock starts: pacing is not latency
            start = time.perf_counter()
            results = await hybrid_search(
                vector,
                q.question,
                [repo.id],
                top_k=RERANK_POOL if rerank else TOP_K,
                mode=modes.get(config, "hybrid"),
                path_prefix=folder,
            )
            if rerank:
                assert reranker is not None
                results = await reranker.rerank(q.question, results, TOP_K)
                results = down_weight_tests(results)
        latency += time.perf_counter() - start
        row = {
            "slice": name,
            "config": config,
            "question": q.id,
            "retrieved": [asdict(to_retrieved(r)) for r in results],
            "deps": [asdict(to_retrieved(r)) for r in deps],
            "in_context": context_for(repo, results, deps)[1],
            "latency_s": latency,
            "embed_s": embedding["seconds"],
        }
        append_row(path, row)
        done[(name, config, q.id)] = row
        print(f"{name} {config} {q.id}")


# --- answers ----------------------------------------------------------------


def make_llm() -> GeminiLLM:
    return GeminiLLM(model=MODEL)


def parse_verdict(reply: str, n_facts: int) -> tuple[list[bool], bool] | None:
    """(facts, contradicts) from the judge's reply, or None if it is not what was asked."""
    try:
        verdict = json.loads(reply[reply.index("{") : reply.rindex("}") + 1])
        facts, contradicts = verdict["facts"], verdict["contradicts"]
    except (ValueError, KeyError):
        return None
    if not isinstance(facts, list) or len(facts) != n_facts:
        return None
    if not all(isinstance(v, bool) for v in [*facts, contradicts]):
        return None
    return facts, contradicts


async def answer(
    qs: QuestionSet,
    repo: Repository,
    out: Path,
    llm: BaseLLM,
    budget: Budget,
    configs: Sequence[str] = ANSWER_CONFIGS,
    runs: int = 3,
) -> None:
    """Answer every question from its stored retrieval result and judge the answer."""
    claim_out_dir(out, qs, repo)
    path = out / "answers.jsonl"
    retrieval = {
        (r["config"], r["question"]): r
        for r in read_rows(out / "retrieval.jsonl")
        if r["slice"] == "full"
    }
    done = {(r["config"], r["run"], r["question"]) for r in read_rows(path)}
    todo = [
        (run, config, q)
        for run in range(1, runs + 1)
        for config in configs
        for q in qs.questions
        if (config, run, q.id) not in done
    ]
    for run, config, q in todo:
        budget.require(2)  # an answer without a judge call left would be wasted
        if config == "closed_book":
            system, user = CLOSED_BOOK_PROMPT.format(corpus=qs.corpus.name), q.question
        else:
            row = retrieval.get((config, q.id))
            if row is None:
                sys.exit(f"No {config} result for {q.id}; run `bench.py retrieve` first")
            results, deps = [await load_results(row[k]) for k in ("retrieved", "deps")]
            context, _ = context_for(repo, results, deps)
            # The same message as `contextcraft ask` (cli/main.py:_ask_async).
            system = LLM_SYSTEM_PROMPT
            user = f"## Code Context\n\n{context}\n\n## Question\n\n{q.question}"
        await budget.take()
        text = await llm.generate(system, user)
        if not text.strip():
            print(f"{config} run {run} {q.id}: empty answer, will retry next time")
            continue
        facts = "\n".join(f"{i}. {fact}" for i, fact in enumerate(q.answer, start=1))
        await budget.take()
        reply = await llm.generate(
            JUDGE_PROMPT, f"QUESTION: {q.question}\n\nKEY FACTS:\n{facts}\n\nANSWER:\n{text}"
        )
        verdict = parse_verdict(reply, len(q.answer))
        if verdict is None:
            print(f"{config} run {run} {q.id}: unusable judge reply, will retry next time")
            continue
        # No scores: runs take days, and a metric fixed in between must apply to all of them.
        row = {"question": q.id, "config": config, "run": run, "answer": text}
        append_row(path, row | {"facts": verdict[0], "contradicts": verdict[1]})
        print(f"{config} run {run} {q.id}")


# --- command line -----------------------------------------------------------


async def run(args: argparse.Namespace, qs: QuestionSet) -> None:
    try:
        repo = await open_repo(qs, args.questions, args.repo)
        if args.command == "retrieve":
            configs = args.configs or RETRIEVAL_CONFIGS
            await retrieve(
                qs,
                repo,
                args.out,
                _get_embedder(),
                CohereReranker() if "rerank" in configs else None,
                Budget("embedding", args.max_embed),
                Budget("rerank", args.max_rerank, args.rerank_rpm),
                configs,
            )
        else:
            budget = Budget("LLM", args.max_llm, args.llm_rpm)
            configs = args.configs or ANSWER_CONFIGS
            await answer(qs, repo, args.out, make_llm(), budget, configs, args.runs)
    except (
        BudgetReachedError,
        EmbeddingQuotaExhaustedError,
        RerankerUnavailableError,
        RetryError,
    ) as exc:
        sys.exit(f"Stopped: {exc}. Results so far are saved; run the same command to continue.")
    finally:
        await close_pool()


def main() -> None:
    parser = argparse.ArgumentParser(description="ContextCraft benchmark runner")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "retrieve", "answer"):
        p = commands.add_parser(name)
        p.add_argument("--questions", type=Path, default=QUESTIONS)
        if name == "check":
            p.add_argument("--corpus", type=Path, required=True, help="checkout to check against")
            continue
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--repo", required=True, help="name or path of the indexed repo")
        known = RETRIEVAL_CONFIGS if name == "retrieve" else ANSWER_CONFIGS
        p.add_argument("--configs", nargs="+", choices=known)
        if name == "retrieve":
            p.add_argument("--max-embed", type=int, default=100)
            p.add_argument("--max-rerank", type=int, default=200)
            p.add_argument("--rerank-rpm", type=float, default=10)
        else:
            p.add_argument("--runs", type=int, default=3)
            p.add_argument("--max-llm", type=int, default=480)
            p.add_argument("--llm-rpm", type=float, default=10)
    p = commands.add_parser("report")
    p.add_argument("--questions", type=Path, default=QUESTIONS)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    logging.disable(logging.INFO)
    qs = load_questions(args.questions)
    if args.command == "check":
        problems = check_corpus(qs, args.corpus)
        sys.exit("\n".join(problems) or None)
    if args.command == "report":
        check_questions(args.out, qs)
        print(report(qs, *(read_rows(args.out / f"{f}.jsonl") for f in ("retrieval", "answers"))))
        return
    asyncio.run(run(args, qs))


if __name__ == "__main__":
    main()
