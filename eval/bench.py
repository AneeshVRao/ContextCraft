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
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from metrics import Retrieved
from pydantic import BaseModel, StrictBool
from questions import QuestionSet, check_corpus, checklist_line, load_questions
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
from contextcraft.embeddings.gemini import GeminiEmbedder
from contextcraft.embeddings.openai import OpenAIEmbedder
from contextcraft.graph.expander import expand_with_deps
from contextcraft.llm.base import BaseLLM
from contextcraft.llm.gemini import GeminiLLM
from contextcraft.models import CodeChunk, Repository, SearchResult
from contextcraft.reranker.base import BaseReranker
from contextcraft.reranker.cohere import CohereReranker, RerankerUnavailableError
from contextcraft.search.context_builder import _get_surrounding_lines, build_context
from contextcraft.search.hybrid import SearchMode, down_weight_tests, hybrid_search

EVAL = Path(__file__).parent
CACHE = EVAL / ".cache" / "question_embeddings.json"
QUESTIONS = EVAL / "fastapi" / "questions.json"

MODEL = "gemini-3.5-flash-lite"  # answerer and judge; never gemini-4-hydrogen (20 a day)
TOP_K = 10
RERANK_POOL = 20  # candidates sent to the reranker, as `contextcraft ask` does
TRIES = 3  # for an empty answer, which is then stored as empty, and for an unusable verdict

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
    """Caps the requests one command sends to one provider, and spaces them out.

    ``count_requests`` connects it to the provider, so retries count too. It is not kept
    between commands: each one starts at 0.
    """

    name: str
    limit: int
    per_minute: float | None = None
    used: int = 0
    waited: float = 0.0  # seconds spent on pacing, which is not part of any latency
    _last: float | None = None

    def require(self, calls: int) -> None:
        if self.used + calls > self.limit:
            raise BudgetReachedError(f"{self.name} budget of {self.limit} requests reached")

    async def ready(self) -> None:
        """Wait until the next request may be sent."""
        self.require(1)
        if self.per_minute and self._last is not None:
            wait = self._last + 60 / self.per_minute - time.perf_counter()
            if wait > 0:
                start = time.perf_counter()
                await asyncio.sleep(wait)
                self.waited += time.perf_counter() - start

    async def take(self) -> None:
        """Wait for the next free slot and count one request."""
        await self.ready()
        self._last = time.perf_counter()
        self.used += 1


def _http_client(provider: CohereReranker | OpenAIEmbedder) -> Any:  # of httpx or httpx2
    if isinstance(provider, OpenAIEmbedder):
        return provider._client._client
    return provider.client._client_wrapper.httpx_client.httpx_client


def count_requests(
    provider: GeminiLLM | GeminiEmbedder | OpenAIEmbedder | CohereReranker, budget: Budget
) -> None:
    """Make every request of *provider* take from *budget* first, its retries included."""
    if isinstance(provider, GeminiLLM | GeminiEmbedder):
        # One SDK call is one request; the product's wrappers retry by calling it again.
        # ponytail: with aiohttp installed, the SDK also resends once after a lost connection.
        models = provider.client.aio.models

        def counted(send: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
            async def request(**kw: Any) -> Any:
                await budget.take()
                return await send(**kw)

            return request

        for name in ("generate_content", "embed_content"):
            setattr(models, name, counted(getattr(models, name)))
        return

    # The Cohere and OpenAI SDKs also retry by themselves, so count at the HTTP client.
    async def take(request: Any) -> None:
        await budget.take()

    _http_client(provider).event_hooks["request"].append(take)


# --- files and guards -------------------------------------------------------


def read_rows(path: Path) -> list[dict[str, Any]]:
    """The stored rows, without a last line that a killed run left half-written."""
    if not path.exists():
        return []
    # As bytes: the cut can be inside a character, and str.splitlines() also splits at
    # characters that an answer may contain.
    return [json.loads(line) for line in path.read_bytes().split(b"\n")[:-1]]


def append_row(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _git(*args: str, cwd: Path = EVAL) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def git_head(path: Path) -> str:
    return _git("rev-parse", "HEAD", cwd=path)


def changed_files(root: Path) -> str:
    """Edited and untracked files, except stored results (the own-repo run writes them)."""
    return _git("status", "--porcelain", "--", ".", ":(exclude)eval/results", cwd=root)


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


def unverified(qs: QuestionSet, verify: Path) -> list[str]:
    """Ids of the questions without a ticked line in *verify* that shows them as they are now."""
    text = verify.read_text(encoding="utf-8") if verify.exists() else ""
    ticked = set(re.findall(r"^ *[-*+] \[[xX]\] (.*?) *$", text, re.M))
    return [q.id for q in qs.questions if checklist_line(q, qs.corpus.commit or "") not in ticked]


def claim_out_dir(out: Path, qs: QuestionSet, repo: Repository) -> None:
    """Record the setup in ``meta.json``, or refuse if *out* holds results of another one.

    Also cuts off a half-written last line, or the next row would be appended to it.
    """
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
    for rows in out.glob("*.jsonl"):
        data = rows.read_bytes()
        if not data.endswith(b"\n"):
            rows.write_bytes(data[: data.rfind(b"\n") + 1])


async def open_repo(qs: QuestionSet, questions_path: Path, name: str) -> Repository:
    """Return the indexed repo, or exit if a run on it would not be valid."""
    verify = questions_path.with_name("VERIFY.md")
    if qs.corpus.commit and (left := unverified(qs, verify)):
        sys.exit(
            f"{verify}: {len(left)} question(s) not verified yet, or changed since they were "
            f"ticked; the set is not frozen: {', '.join(left)}"
        )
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
    if changed := changed_files(root):
        sys.exit(f"The checkout of {repo.name} has files that differ from its commit:\n{changed}")
    if problems := check_corpus(qs, root):
        sys.exit("Ground truth does not match the checkout:\n" + "\n".join(problems))
    return repo


# --- retrieval --------------------------------------------------------------


def shown_lines(repo: Repository, c: CodeChunk) -> tuple[int, int]:
    """The lines of *c* in the prompt, which adds a few around it if the file is on disk."""
    excerpt = _get_surrounding_lines(repo.local_path, c.file_path, c.start_line, c.end_line)
    numbers = re.findall(r"^ *(\d+) [│·] ", excerpt, re.M)
    return (int(numbers[0]), int(numbers[-1])) if numbers else (c.start_line, c.end_line)


def to_retrieved(repo: Repository, sr: SearchResult) -> Retrieved:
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
        shown_lines(repo, c),
    )


async def fetch_chunks(ids: list[UUID]) -> dict[UUID, CodeChunk]:
    pool = await get_pool()
    rows = await pool.fetch("SELECT * FROM code_chunks WHERE id = ANY($1::uuid[])", ids)
    return {row["id"]: chunks_repo._row_to_chunk(row) for row in rows}


async def embedded_chunks(repo_id: UUID, folder: str) -> int:
    """How many chunks an exact vector search of *folder* ("" = everything) can return."""
    pool = await get_pool()
    n: int = await pool.fetchval(
        "SELECT count(*) FROM code_chunks "
        "WHERE repo_id = $1 AND embedding IS NOT NULL AND starts_with(file_path, $2)",
        repo_id,
        folder,
    )
    return n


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
        budget.require(1)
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
    available = {
        name: await embedded_chunks(repo.id, folder)
        for name, folder in slices.items()
        if folder is not None
    }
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
            top_k = RERANK_POOL if rerank else TOP_K
            modes: dict[str, SearchMode] = {"fts": "fts", "vector": "vector"}
            if rerank:
                await rerank_budget.ready()  # so that only retries wait during the search
            start, waited = time.perf_counter(), rerank_budget.waited
            results = await hybrid_search(
                vector,
                q.question,
                [repo.id],
                top_k=top_k,
                mode=modes.get(config, "hybrid"),
                path_prefix=folder,
            )
            # Only the approximate index may miss chunks; full-text search may match none.
            wanted = min(top_k, available[name]) if name in available and config != "fts" else 0
            if len(results) < wanted:
                sys.exit(
                    f"{name} {config} {q.id}: the exact search returned {len(results)} chunks "
                    f"instead of {wanted}. This is a fault, so it was not stored"
                )
            if rerank:
                assert reranker is not None
                results = await reranker.rerank(q.question, results, TOP_K)
                results = down_weight_tests(results)
                latency -= rerank_budget.waited - waited
        latency += time.perf_counter() - start
        row = {
            "slice": name,
            "config": config,
            "question": q.id,
            "retrieved": [asdict(to_retrieved(repo, r)) for r in results],
            "deps": [asdict(to_retrieved(repo, r)) for r in deps],
            "in_context": context_for(repo, results, deps)[1],
            "latency_s": latency,
            "embed_s": embedding["seconds"],
        }
        append_row(path, row)
        done[(name, config, q.id)] = row
        print(f"{name} {config} {q.id}")


# --- answers ----------------------------------------------------------------


class Verdict(BaseModel):
    facts: list[StrictBool]
    contradicts: StrictBool


def parse_verdict(reply: str, n_facts: int) -> Verdict | None:
    """The judge's reply, or None if it is not what was asked."""
    try:
        verdict = Verdict.model_validate_json(reply[reply.index("{") : reply.rindex("}") + 1])
    except ValueError:
        return None
    return verdict if len(verdict.facts) == n_facts else None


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
        # Stored after TRIES either way, or one question could block the report for good.
        verdict = None
        for attempt in range(1, TRIES + 1):
            budget.require(2)  # an answer without a judge call left would be wasted
            text = await llm.generate(system, user)
            if text.strip():
                break
            print(f"{config} run {run} {q.id}: empty answer, {attempt} of {TRIES} tries")
        else:
            text, verdict = "", Verdict(facts=[False] * len(q.answer), contradicts=False)
        facts = "\n".join(f"{i}. {fact}" for i, fact in enumerate(q.answer, start=1))
        for attempt in range(1, TRIES + 1):
            if verdict is not None:
                break
            budget.require(1)
            reply = await llm.generate(
                JUDGE_PROMPT,
                f"QUESTION: {q.question}\n\nKEY FACTS:\n{facts}\n\nANSWER:\n{text}",
            )
            verdict = parse_verdict(reply, len(q.answer))
            if verdict is None:
                print(f"{config} run {run} {q.id}: unusable verdict, {attempt} of {TRIES} tries")
        judged = verdict.model_dump() if verdict else {"facts": None, "contradicts": None}
        # No scores: runs take days, and a metric fixed in between must apply to all of them.
        row = {"question": q.id, "config": config, "run": run, "answer": text}
        append_row(path, row | judged)
        print(f"{config} run {run} {q.id}")


# --- command line -----------------------------------------------------------


def use_custom_plans() -> None:
    """Plan every search for its own question, as in `contextcraft ask`, a new process each time.

    On a connection that stays open, Postgres may switch to one shared plan after 5 searches,
    and that plan can be an exact scan instead of the approximate index. Call this before the
    pool opens: asyncpg sends unknown URL options to the server as settings.
    """
    separator = "&" if "?" in settings.database_url else "?"
    settings.database_url += f"{separator}plan_cache_mode=force_custom_plan"


async def run(args: argparse.Namespace, qs: QuestionSet) -> None:
    use_custom_plans()
    try:
        repo = await open_repo(qs, args.questions, args.repo)
        if args.command == "retrieve":
            configs = args.configs or RETRIEVAL_CONFIGS
            embeds = Budget("embedding", args.max_embed)
            reranks = Budget("rerank", args.max_rerank, args.rerank_rpm)
            embedder = _get_embedder()
            count_requests(embedder, embeds)
            reranker = CohereReranker() if "rerank" in configs else None
            if reranker:
                count_requests(reranker, reranks)
            await retrieve(qs, repo, args.out, embedder, reranker, embeds, reranks, configs)
        else:
            budget = Budget("LLM", args.max_llm, args.llm_rpm)
            llm = GeminiLLM(model=MODEL)
            count_requests(llm, budget)
            configs = args.configs or ANSWER_CONFIGS
            await answer(qs, repo, args.out, llm, budget, configs, args.runs)
    except (
        BudgetReachedError,
        EmbeddingQuotaExhaustedError,
        RerankerUnavailableError,
        RetryError,
    ) as exc:
        reason: BaseException | None = exc
        if isinstance(exc, RetryError):
            reason = exc.last_attempt.exception()
        elif isinstance(exc.__cause__, BudgetReachedError):  # hidden by the product's reranker
            reason = exc.__cause__
        sys.exit(f"Stopped: {reason}. Results so far are saved; run the same command to continue.")
    finally:
        await close_pool()


def main() -> None:
    parser = argparse.ArgumentParser(description="ContextCraft benchmark runner")
    limit = "requests this one command may send, retries included (default: %(default)s)"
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
            p.add_argument("--max-embed", type=int, default=100, help=limit)
            p.add_argument("--max-rerank", type=int, default=200, help=limit)
            p.add_argument("--rerank-rpm", type=float, default=10)
        else:
            p.add_argument("--runs", type=int, default=3)
            p.add_argument("--max-llm", type=int, default=480, help=limit)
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
