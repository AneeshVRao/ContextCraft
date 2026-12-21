"""ContextCraft CLI — Typer application.

Commands:
    contextcraft index <repo_path>   Index a codebase
    contextcraft ask "question"      Ask a question about indexed code
    contextcraft status              Show indexed repositories
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from typing import get_args
from uuid import UUID

# Force UTF-8 encoding for standard output to avoid UnicodeEncodeError in Windows
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
if sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[union-attr]


import pathspec
import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from contextcraft.config import GeminiChatModel, settings
from contextcraft.db import chunks_repo
from contextcraft.db.connection import close_pool, get_pool, run_migrations
from contextcraft.embeddings.base import (
    BaseEmbedder,
    EmbeddingQuotaExhaustedError,
    embedding_fingerprint,
    embedding_warnings,
)
from contextcraft.git.async_git import run_git
from contextcraft.git.blame import get_chunk_blame, get_file_blame
from contextcraft.git.history import get_file_history
from contextcraft.llm.base import BaseLLM
from contextcraft.models import (
    CodeChunk,
    Language,
    SearchResult,
)
from contextcraft.parser.ast_parser import detect_language, parse_file_async
from contextcraft.reranker.cohere import RerankerUnavailableError
from contextcraft.search.context_builder import build_context, format_sources
from contextcraft.search.hybrid import down_weight_tests, hybrid_search
from contextcraft.security import is_inside_repo, sanitize_query, validate_repo_path

app = typer.Typer(
    name="contextcraft",
    help="Index any codebase and ask questions with full file + git-history context.",
    add_completion=False,
    rich_markup_mode="rich",
)
console = Console()

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _one_line(error: Exception) -> str:
    """The first line of an error, without the JSON body that API errors append."""
    status = getattr(error, "status", None)  # google-genai: code, status, message
    label = f"{getattr(error, 'code', '')} {status}" if status else type(error).__name__
    text = str(getattr(error, "message", None) or error).strip()
    return f"{label}: {text.splitlines()[0][:300]}" if text else label


def _collect_files(repo_path: Path) -> list[Path]:
    """Walk *repo_path*, skip ignored patterns and escaping symlinks."""
    repo_root = repo_path.resolve()
    # Load .gitignore patterns
    gitignore_path = repo_path / ".gitignore"
    contextignore_path = repo_path / ".contextignore"
    patterns = list(settings.default_ignore_patterns)

    for ignore_file in (gitignore_path, contextignore_path):
        if ignore_file.is_file():
            patterns.extend(
                line.strip()
                for line in ignore_file.read_text().splitlines()
                if line.strip() and not line.startswith("#")
            )

    spec = pathspec.PathSpec.from_lines("gitwildmatch", patterns)

    files: list[Path] = []
    for path in repo_path.rglob("*"):
        if path.is_symlink() and not is_inside_repo(path, repo_root):
            continue
        if not path.is_file():
            continue
        if not is_inside_repo(path, repo_root):
            continue
        try:
            rel = path.relative_to(repo_root)
        except ValueError:
            continue
        rel_str = str(rel).replace("\\", "/")
        if spec.match_file(rel_str):
            continue
        if detect_language(path) is not None:
            files.append(path)

    return sorted(files)


async def _get_changed_files(
    repo_path: Path, last_commit: str | None
) -> tuple[set[str], set[str]] | None:
    """Return ``(changed, removed)`` paths since *last_commit*, or None for a full index.

    A rename counts as its old path removed and its new path changed.
    """
    if not last_commit:
        return None

    try:
        returncode, stdout, _stderr = await run_git(
            ["diff", "-z", "--name-status", "-M", last_commit, "HEAD"],
            cwd=str(repo_path),
            timeout=30.0,
        )
    except FileNotFoundError:
        return None
    if returncode != 0:
        return None
    changed: set[str] = set()
    removed: set[str] = set()
    # -z: NUL-separated and unquoted, so non-ASCII paths come through as-is.
    fields = stdout.split("\0")
    i = 0
    while i < len(fields) and fields[i]:
        status = fields[i]
        n = 2 if status[:1] in ("R", "C") else 1
        paths = fields[i + 1 : i + 1 + n]
        i += 1 + n
        if status[:1] in ("D", "R"):
            removed.add(paths[0])
        if status[:1] != "D":
            changed.add(paths[-1])
    return changed, removed


async def _get_head_commit(repo_path: Path) -> str | None:
    """Return the current HEAD commit hash."""
    try:
        returncode, stdout, _stderr = await run_git(
            ["rev-parse", "HEAD"],
            cwd=str(repo_path),
            timeout=10.0,
        )
        if returncode == 0:
            return stdout.strip()
    except FileNotFoundError:
        pass
    return None


LLM_SYSTEM_PROMPT = """You are ContextCraft, an expert code analysis assistant.
You answer questions about codebases using the provided code context.

Rules:
- Base your answers ONLY on the provided code context
- Reference specific file paths and line numbers when explaining code
- If the context doesn't contain enough information, say so clearly
- Be concise but thorough
- Use markdown formatting for code references

The code context below includes:
- File paths with line numbers
- Git blame information (who last modified each section)
- The actual source code
"""


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command()
def index(
    repo_path: str = typer.Argument(..., help="Path to the repository to index"),
    incremental: bool = typer.Option(
        False, "--incremental", "-i", help="Only re-index files changed since last index"
    ),
    skip_embeddings: bool = typer.Option(
        False, "--skip-embeddings", help="Parse and store chunks without computing embeddings"
    ),
    skip_git: bool = typer.Option(False, "--skip-git", help="Skip git blame and history"),
    re_embed: bool = typer.Option(
        False, "--re-embed", help="Embed every chunk again (after changing the embedding model)"
    ),
    embed_limit: int | None = typer.Option(
        None,
        "--embed-limit",
        min=1,
        help="Embed at most N new chunks this run and save progress, "
        "for indexing across several days of quota",
    ),
) -> None:
    """Index a codebase: parse → git blame → embed → store."""
    if embed_limit is not None and skip_embeddings:
        console.print("[red]Error:[/red] --embed-limit cannot be combined with --skip-embeddings")
        raise typer.Exit(1)
    if embed_limit is not None and re_embed:
        # --re-embed would reset every vector on each run, so progress would never pass N.
        console.print(
            "[red]Error:[/red] --embed-limit cannot be combined with --re-embed; a model "
            "change is detected on its own, so --embed-limit alone re-embeds across runs"
        )
        raise typer.Exit(1)
    try:
        resolved = validate_repo_path(Path(repo_path))
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc

    async def _run() -> None:
        # The pool is closed here, not in _index_async: POST /index shares the API's pool.
        try:
            await _index_async(
                resolved, incremental, skip_embeddings, skip_git, re_embed, embed_limit
            )
        except EmbeddingQuotaExhaustedError as e:
            # With --embed-limit, _embed_missing has already said what was saved.
            if embed_limit is None:
                console.print(f"  [red]✗ {e}[/red]")
            raise typer.Exit(1) from e
        except typer.Exit:
            raise
        except Exception as e:
            logger.debug("Indexing failed", exc_info=True)
            console.print(f"  [red]✗ {escape(_one_line(e))}[/red]", soft_wrap=True)
            raise typer.Exit(1) from e
        finally:
            await close_pool()

    asyncio.run(_run())


async def _index_async(
    repo_path: Path,
    incremental: bool,
    skip_embeddings: bool,
    skip_git: bool,
    re_embed: bool = False,
    embed_limit: int | None = None,
) -> None:
    """Index *repo_path*. All-or-nothing, except that with *embed_limit* the chunks are
    stored first and then at most *embed_limit* missing vectors are embedded, one committed
    batch at a time, so a run stopped by the quota keeps its earlier batches."""
    if not repo_path.is_dir():
        console.print(f"[red]Error:[/red] {repo_path} is not a directory")
        raise typer.Exit(1)

    console.print(f"\n[bold blue]ContextCraft[/bold blue] — Indexing [cyan]{repo_path}[/cyan]\n")

    # --- DB setup ---
    await run_migrations()

    # --- Repository record ---
    head_commit = await _get_head_commit(repo_path)
    repo = await chunks_repo.get_repository_by_path(str(repo_path))

    # Stored vectors made by another model or text format (or of unknown origin, NULL)
    # live in a different vector space: when this run can embed, replace them all.
    fingerprint = embedding_fingerprint()
    will_embed = not skip_embeddings and bool(
        (settings.embedding_provider == "gemini" and settings.gemini_api_key)
        or (settings.embedding_provider == "openai" and settings.openai_api_key)
    )
    if embed_limit is not None and not will_embed:
        console.print("[red]Error:[/red] --embed-limit needs an embedding API key")
        raise typer.Exit(1)
    stale = will_embed and repo is not None and repo.embedding_fingerprint != fingerprint
    if stale:
        console.print(
            "  [yellow]No embeddings recorded for the current model — embedding all chunks "
            "(full index)[/yellow]"
            if repo is not None and repo.embedding_fingerprint is None
            else "  [yellow]Embedding model or text format changed since the last index — "
            "re-embedding all chunks (full index)[/yellow]"
        )
        re_embed = True

    # --- Determine files to process ---
    all_files = _collect_files(repo_path)
    files_to_process = all_files
    removed: set[str] = set()

    if incremental and repo and repo.last_commit_hash and not stale:
        diff = await _get_changed_files(repo_path, repo.last_commit_hash)
        if diff is not None:
            changed, removed = diff
            files_to_process = [
                f for f in all_files if str(f.relative_to(repo_path)).replace("\\", "/") in changed
            ]
            console.print(
                f"  [dim]Incremental mode: {len(files_to_process)}/{len(all_files)} files "
                f"changed, {len(removed)} removed[/dim]"
            )
        else:
            console.print("  [yellow]Could not determine changed files — full re-index[/yellow]")

    if not files_to_process and not removed:
        console.print("  [green]No files to process — index is up to date[/green]")
        if embed_limit is not None and repo is not None:
            await _embed_missing(repo.id, embed_limit)
        return

    # Detect languages (of the whole repo, so an incremental run doesn't drop any)
    languages_seen: set[Language] = set()
    for f in all_files:
        lang = detect_language(f)
        if lang:
            languages_seen.add(lang)

    # Nothing is written until parsing and embedding have succeeded; the DB is
    # then updated in one transaction, so a failure leaves the old index intact.

    # --- Parse files ---
    all_chunks: list[CodeChunk] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        parse_task = progress.add_task("Parsing files…", total=len(files_to_process))

        for file_path in files_to_process:
            rel_path = str(file_path.relative_to(repo_path)).replace("\\", "/")
            chunks = await parse_file_async(file_path, repo_root=repo_path)

            # Attach git context
            if not skip_git and (repo_path / ".git").is_dir():
                file_blame = await get_file_blame(repo_path, rel_path)
                file_hist = await get_file_history(repo_path, rel_path)
                for chunk in chunks:
                    chunk.git_blame = get_chunk_blame(file_blame, chunk.start_line, chunk.end_line)
                    chunk.commit_history = file_hist

            all_chunks.extend(chunks)
            progress.advance(parse_task)

    console.print(
        f"  Parsed [bold]{len(all_chunks)}[/bold] chunks from {len(files_to_process)} files"
    )

    # --- Embed ---
    # Chunks whose content is already embedded for this repo keep that vector, so
    # skipping embeddings (or a missing key) never wipes stored vectors. Reuse is keyed on
    # content only, so after an embedding model change --re-embed must skip it.
    if repo and not re_embed:
        by_hash = await chunks_repo.get_embeddings_by_hash(repo.id)
        for chunk in all_chunks:
            chunk.embedding = by_hash.get(chunk.content_hash)

    if will_embed and embed_limit is None:
        # Embed each content hash not already stored once; copy the vector to every chunk.
        todo = {c.content_hash: c.content for c in all_chunks if c.embedding is None}
        hashes, texts = list(todo), list(todo.values())
        console.print(
            f"  Embedding {len(texts)} new chunks (reusing {len(all_chunks) - len(texts)})…"
        )
        embedder = _get_embedder()
        new_vectors: dict[str, list[float]] = {}

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            embed_task = progress.add_task("Embedding…", total=len(texts))

            # Process in batches
            batch_size = settings.embedding_batch_size
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                try:
                    embeddings = await embedder.embed(batch)
                except EmbeddingQuotaExhaustedError:
                    progress.stop()
                    raise
                new_vectors.update(zip(hashes[i : i + batch_size], embeddings, strict=True))
                progress.advance(embed_task, len(batch))

        for chunk in all_chunks:
            if chunk.embedding is None:
                chunk.embedding = new_vectors.get(chunk.content_hash)
        console.print(f"  [green]✓[/green] Embedded {len(texts)} new chunks")
    elif embed_limit is not None:
        pass  # embedded after the chunks are stored, by _embed_missing
    elif skip_embeddings:
        console.print("  [dim]Skipping embeddings (--skip-embeddings)[/dim]")
    else:
        console.print(
            "  [yellow]⚠ No embedding API key set — skipping embeddings.[/yellow]\n"
            "  Set CONTEXTCRAFT_GEMINI_API_KEY or CONTEXTCRAFT_OPENAI_API_KEY to enable vector search."
        )
    missing = sum(1 for c in all_chunks if c.embedding is None)
    if missing and embed_limit is None:
        console.print(
            f"  [yellow]⚠ {missing} chunks have no embedding; the next full index with a "
            "key embeds them (--incremental only embeds changed files).[/yellow]"
        )

    # --- Resolve dependency graph (in memory) ---
    from contextcraft.db.graph_repo import delete_edges_by_repo, insert_edges, run_graph_migration
    from contextcraft.graph.resolver import build_chunk_registry, resolve_all

    incremental_paths = (
        [str(f.relative_to(repo_path)).replace("\\", "/") for f in files_to_process]
        + sorted(removed)
        if files_to_process is not all_files
        else None
    )
    # Edges are rebuilt over the whole repo: stored chunks of untouched files plus the new ones.
    graph_chunks = all_chunks
    if incremental_paths is not None and repo:
        replaced = set(incremental_paths)
        stored = await chunks_repo.get_chunks_by_repo(repo.id)
        graph_chunks = [c for c in stored if c.file_path not in replaced] + all_chunks
    try:
        edges = resolve_all(graph_chunks, build_chunk_registry(graph_chunks))
    except Exception as e:
        edges = []
        console.print(f"  [yellow]⚠ Dependency graph skipped: {e}[/yellow]")

    # --- Store: replace the old index in one transaction ---
    await run_graph_migration()
    async with (await get_pool()).acquire() as conn, conn.transaction():
        repo_record = await chunks_repo.upsert_repository(
            name=repo_path.name,
            local_path=str(repo_path),
            languages=list(languages_seen),
            last_commit_hash=head_commit,
            conn=conn,
            # Without embedding, the stored vectors (and so their fingerprint) are kept.
            embedding_fingerprint=fingerprint if will_embed else None,
        )
        repo_id = repo_record.id
        for chunk in all_chunks:
            chunk.repo_id = repo_id
        # Deleting chunks cascades to their edges.
        await chunks_repo.delete_chunks_by_repo(repo_id, incremental_paths, conn=conn)
        await chunks_repo.insert_chunks(all_chunks, conn=conn)
        await delete_edges_by_repo(repo_id, conn=conn)
        await insert_edges(edges, conn=conn)
        count = await chunks_repo.update_chunk_count(repo_id, conn=conn)

    if embed_limit is not None:
        await _embed_missing(repo_id, embed_limit)

    # --- Create HNSW index (Pitfall 3: after bulk insert) ---
    if will_embed:
        try:
            await chunks_repo.create_hnsw_index()
            console.print("  [green]✓[/green] HNSW vector index created")
        except Exception as e:
            console.print(f"  [yellow]⚠ HNSW index creation skipped: {e}[/yellow]")

    if edges:
        console.print(
            f"  [green]✓[/green] Resolved {len(edges)} dependency edges "
            f"({sum(1 for e in edges if e.edge_type == 'imports')} imports, "
            f"{sum(1 for e in edges if e.edge_type == 'inherits')} inherits)"
        )
    else:
        console.print("  [dim]No internal dependency edges found[/dim]")

    console.print(
        f"\n  [bold green]Done![/bold green] Indexed {count} chunks from "
        f"[cyan]{repo_path.name}[/cyan]\n"
    )


async def _embed_missing(repo_id: UUID, limit: int) -> None:
    """Embed up to *limit* content hashes that have no vector yet, committing each batch.

    Each batch is stored by one UPDATE (atomic on its own). On any error the batches
    already stored stay, the failed one leaves nothing, and the error is re-raised.
    """
    todo = await chunks_repo.get_unembedded(repo_id, limit)
    embedder = _get_embedder()
    batch_size = settings.embedding_batch_size
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"Embedding (--embed-limit {limit})…", total=len(todo))
            for i in range(0, len(todo), batch_size):
                batch = todo[i : i + batch_size]
                vectors = await embedder.embed([text for _, text in batch])
                by_hash = dict(zip([h for h, _ in batch], vectors, strict=True))
                await chunks_repo.set_embeddings_by_hash(repo_id, by_hash)
                progress.advance(task, len(batch))
    except BaseException as e:
        embedded, total = await chunks_repo.embedding_progress(repo_id)
        # The quota error's own text says "old index kept", which is not true here.
        what, then = (
            ("Daily embedding quota exhausted", "after the quota resets (midnight Pacific)")
            if isinstance(e, EmbeddingQuotaExhaustedError)
            else ("Embedding stopped", "to continue")
        )
        console.print(
            f"  [yellow]✗ {what}. Embedded {embedded:,}/{total:,} chunks; progress saved; "
            f"run the same command {then}[/yellow]"
        )
        raise
    embedded, total = await chunks_repo.embedding_progress(repo_id)
    hint = "; run the same command again to continue" if embedded < total else ""
    console.print(f"  [green]✓[/green] Embedded {embedded:,}/{total:,} chunks{hint}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask about the codebase"),
    repos: str | None = typer.Option(
        None, "--repos", "-r", help="Comma-separated repository paths or names to scope the query"
    ),
    all_repos: bool = typer.Option(
        False, "--all-repos", help="Search across all indexed repositories"
    ),
    top_k: int | None = typer.Option(
        None, "--top-k", "-k", help="Number of code chunks to retrieve"
    ),
    no_rerank: bool = typer.Option(
        False, "--no-rerank", help="Disable Cohere reranker and use pure RRF ranking"
    ),
    with_deps: bool = typer.Option(
        False, "--with-deps", help="Expand context with 1-hop dependency chunks"
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help=f"Gemini chat model for this question: {', '.join(get_args(GeminiChatModel))}",
    ),
    include_tests: bool = typer.Option(
        False, "--include-tests", help="Don't down-weight chunks from test files"
    ),
) -> None:
    """Ask a question about an indexed codebase."""
    asyncio.run(
        _ask_async(question, repos, all_repos, top_k, no_rerank, with_deps, model, include_tests)
    )


async def _ask_async(
    question: str,
    repos_arg: str | None,
    all_repos: bool,
    top_k: int | None,
    no_rerank: bool,
    with_deps: bool,
    model: str | None = None,
    include_tests: bool = False,
) -> None:
    if model is not None:
        if settings.llm_provider != "gemini":
            console.print("[red]--model applies only to the Gemini LLM provider.[/red]")
            raise typer.Exit(1)
        if model not in get_args(GeminiChatModel):
            allowed = ", ".join(get_args(GeminiChatModel))
            console.print(f"[red]Unknown --model {model!r}; choose one of: {allowed}[/red]")
            raise typer.Exit(1)

    question = sanitize_query(question)
    if not question:
        console.print("[red]Question must not be empty.[/red]")
        raise typer.Exit(1)

    top_k = top_k or settings.search_top_k

    await run_migrations()

    # Find the repository
    repos = await chunks_repo.list_repositories()
    if not repos:
        console.print(
            "[red]No repositories indexed yet.[/red] Run `contextcraft index <path>` first."
        )
        await close_pool()
        raise typer.Exit(1)

    target_repos = []
    if all_repos:
        target_repos = repos
    elif repos_arg:
        requested = [r.strip() for r in repos_arg.split(",")]
        for rid in requested:
            found = next((r for r in repos if str(r.id) == rid or r.name == rid), None)
            if found:
                target_repos.append(found)
        if not target_repos:
            console.print("[red]None of the requested repositories were found.[/red]")
            await close_pool()
            raise typer.Exit(1)
    else:
        target_repos = [repos[0]]
        if len(repos) > 1:
            console.print(
                f"[dim]Multiple repos indexed — using '{target_repos[0].name}'. "
                f"Use --repos to specify.[/dim]"
            )

    target_repo_ids = [r.id for r in target_repos]
    primary_repo_path = target_repos[0].local_path

    repo_names = ", ".join(f"[cyan]{r.name}[/cyan]" for r in target_repos)
    chunk_count = sum(r.chunk_count for r in target_repos)
    console.print(
        f"\n[bold blue]ContextCraft[/bold blue] — Searching {repo_names} ({chunk_count} chunks)\n"
    )
    if stale_warning := embedding_warnings(target_repos):
        # soft_wrap: keep the `contextcraft index <path>` command copyable on one line.
        console.print(f"[yellow]⚠ {escape(stale_warning)}[/yellow]\n", soft_wrap=True)

    # Embed the question
    if settings.embedding_provider == "openai" and not settings.openai_api_key:
        console.print(
            "[red]CONTEXTCRAFT_OPENAI_API_KEY is required for search when using OpenAI.[/red]"
        )
        await close_pool()
        raise typer.Exit(1)
    elif settings.embedding_provider == "gemini" and not settings.gemini_api_key:
        console.print(
            "[red]CONTEXTCRAFT_GEMINI_API_KEY is required for search when using Gemini.[/red]"
        )
        await close_pool()
        raise typer.Exit(1)

    embedder = _get_embedder()
    with console.status("Embedding query…"):
        query_embedding = await embedder.embed_query(question)

    # Search
    use_reranker = settings.rerank_enabled and not no_rerank and bool(settings.cohere_api_key)
    fetch_k = 20 if use_reranker else top_k

    with console.status("Searching…"):
        results = await hybrid_search(
            query_embedding=query_embedding,
            query_text=question,
            repo_ids=target_repo_ids,
            top_k=fetch_k,
            include_tests=include_tests,
        )

    if not results:
        console.print("[yellow]No relevant code found.[/yellow]")
        await close_pool()
        return

    # Rerank
    if use_reranker:
        with console.status("Reranking…"):
            from contextcraft.reranker.cohere import CohereReranker

            reranker = CohereReranker()
            try:
                results = await reranker.rerank(question, results, top_k)
                results = down_weight_tests(results, include_tests)
            except RerankerUnavailableError as exc:
                console.print(f"  [yellow]⚠ {exc}[/yellow]")
                results = results[:top_k]

    # Expand with dependency chunks if requested
    dep_results: list[SearchResult] | None = None
    if with_deps:
        try:
            from contextcraft.graph.expander import expand_with_deps

            chunk_ids = [sr.chunk.id for sr in results]
            dep_chunks = await expand_with_deps(chunk_ids, query_embedding=query_embedding)
            if dep_chunks:
                dep_results = [
                    SearchResult(chunk=dc, score=0.0, rank=len(results) + i)
                    for i, dc in enumerate(dep_chunks)
                ]
                console.print(
                    f"  [dim]Expanded context with {len(dep_chunks)} dependency chunks[/dim]"
                )
        except Exception as e:
            console.print(f"  [yellow]⚠ Dependency expansion skipped: {e}[/yellow]")

    # Build context
    context = build_context(
        results,
        repo_path=primary_repo_path,
        repo_paths={r.id: r.local_path for r in target_repos},
        expand_deps=with_deps,
        dep_chunks=dep_results,
    )

    # Build prompt
    user_message = f"## Code Context\n\n{context}\n\n## Question\n\n{question}"

    # Get LLM provider
    llm = _get_llm(model)

    # Stream response
    console.print("[bold]Answer:[/bold]\n")
    full_response = ""

    try:
        async for token in llm.stream(LLM_SYSTEM_PROMPT, user_message):
            console.print(token, end="", highlight=False)
            full_response += token
    except Exception as e:
        console.print(f"\n[red]LLM error: {e}[/red]")

    # Print sources (verified metadata, not from LLM — Pitfall 8)
    console.print("\n")
    sources = format_sources(results)
    console.print(f"[dim]{sources}[/dim]")
    console.print()

    await close_pool()


@app.command()
def status() -> None:
    """Show indexed repositories and their stats."""
    asyncio.run(_status_async())


def _embedded_cell(embedded: int | None, total: int) -> str:
    """``3,000 / 5,581 (53%)``, or ``—`` when unknown or empty."""
    if embedded is None or total == 0:
        return "—"
    return f"{embedded:,} / {total:,} ({embedded * 100 // total}%)"


async def _status_async() -> None:
    await run_migrations()

    repos = await chunks_repo.list_repositories()

    if not repos:
        console.print("[dim]No repositories indexed yet.[/dim]")
        await close_pool()
        return

    table = Table(title="ContextCraft — Indexed Repositories", show_lines=True)
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Path", style="dim")
    table.add_column("Languages", style="green")
    table.add_column("Chunks", justify="right", style="bold")
    table.add_column("Embedded", justify="right")
    table.add_column("Last Indexed", style="yellow")
    table.add_column("Last Commit", style="dim", max_width=12)

    for repo in repos:
        langs = ", ".join(lang.value for lang in repo.languages)
        indexed = repo.last_indexed_at.strftime("%Y-%m-%d %H:%M") if repo.last_indexed_at else "—"
        table.add_row(
            repo.name,
            repo.local_path,
            langs,
            str(repo.chunk_count),
            _embedded_cell(repo.embedded_chunks, repo.chunk_count),
            indexed,
            (repo.last_commit_hash or "—")[:12],
        )

    console.print(table)
    await close_pool()


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------


def _get_llm(model: str | None = None) -> BaseLLM:
    """Return the configured LLM provider; ``model`` overrides the Gemini chat model."""
    if settings.llm_provider == "anthropic":
        from contextcraft.llm.anthropic import AnthropicLLM

        return AnthropicLLM()
    elif settings.llm_provider == "ollama":
        from contextcraft.llm.ollama import OllamaLLM

        return OllamaLLM()
    elif settings.llm_provider == "gemini":
        from contextcraft.llm.gemini import GeminiLLM

        return GeminiLLM(model=model)
    else:
        from contextcraft.llm.openai import OpenAILLM

        return OpenAILLM()


def _get_embedder() -> BaseEmbedder:
    """Return the configured Embedder provider."""
    if settings.embedding_provider == "gemini":
        from contextcraft.embeddings.gemini import GeminiEmbedder

        return GeminiEmbedder()
    else:
        from contextcraft.embeddings.openai import OpenAIEmbedder

        return OpenAIEmbedder()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app()
