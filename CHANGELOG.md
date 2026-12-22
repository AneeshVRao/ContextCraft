# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Evaluation harness** — `eval/bench.py` replaces `eval/run_eval.py`: five retrieval configurations plus a closed-book run, scored on hit@k, MRR@10, answer correctness and grounded citations, with 95% bootstrap intervals. Runs are resumable and stop at a call budget. The ten own-repo questions moved to `eval/own_repo/questions.json`.
- **Multi-day indexing** — `contextcraft index --embed-limit N` stores every chunk, then embeds at most N chunks that have no vector yet, committing each batch (`CONTEXTCRAFT_EMBEDDING_BATCH_SIZE`, default 100) on its own. A run stopped by the daily quota or an error keeps the batches already committed; run the same command the next day to continue. `contextcraft status` shows embedding progress per repo, `ask` and `POST /ask` warn while a searched repo is partly embedded, and the eval refuses to run on one.
- **Releases from tags** — pushing `vX.Y.Z` runs the CI suite, builds and checks the package, publishes to PyPI with trusted publishing (only from a commit on `main`, and only when the tag matches the version) and creates a GitHub Release from the CHANGELOG; `vX.Y.ZrcN` publishes to TestPyPI. CI also reports test coverage of `src/` in each run's summary.

### Fixed
- **Gemini tokens-per-minute limit** — indexing sent requests without counting tokens, so a run of large chunks hit the free tier's 30,000 tokens per minute, and because the API answers with `retryDelay: "0s"`, all retries failed within the same minute. The embedder now keeps the tokens sent in any 60 seconds within `CONTEXTCRAFT_EMBEDDING_TOKENS_PER_MINUTE` (default 27,000), and a per-minute 429 pauses all requests until the minute has passed (at least 10 s, up to 5 tries). A daily-quota 429 still stops at once.
- **Errors while indexing** — any error that stops `contextcraft index` is shown as one line with exit code 1 instead of a traceback (`CONTEXTCRAFT_LOG_LEVEL=DEBUG` shows it in full).
- **Database password in errors** — a password with an unencoded `/`, `#` or `?` was partly shown in the error, and the API printed the whole `CONTEXTCRAFT_DATABASE_URL` when Postgres was down at startup. Neither shows it now, and the error says which characters to percent-encode.

## [0.4.1] — 2026-12-11

### Fixed
- **Source distribution contents** — the 0.4.0 sdist on PyPI included local files that are not part of the project (working notes, internal audit and review files, editor caches) because no sdist file list was set. The sdist is now limited to `src/`, `tests/`, `README.md`, `CHANGELOG.md`, `BENCHMARK.md`, `LICENSE`, `.env.example` and `pyproject.toml`, and CI fails if it holds anything else (`scripts/check_sdist.py`). The wheel was not affected. Use 0.4.1 instead of 0.4.0.
- **README links** — links to `LICENSE` and `BENCHMARK.md` are absolute, so they work on the PyPI project page.

## [0.4.0] — 2026-12-10

### Added
- **Cost guard for `gemini-4-hydrogen`** — `POST /ask` with `model: gemini-4-hydrogen` needs `Authorization: Bearer <CONTEXTCRAFT_API_TOKEN>` (401 otherwise) and is refused with 403 when no token is set. The default model and the CLI are unchanged.
- **Field-group chunks** — a Python class whose body is mostly field assignments (8 or more, outnumbering its other statements, such as `Settings` in `config.py`) is indexed as a header chunk (class line, docstring, first fields) plus one chunk per comment-separated group of fields, so a question about one setting retrieves that group instead of the whole class.
- **Test-file down-weighting** — chunks from test files (`tests/`, `test_*.py`, `*_test.go`, `*.test.ts`, `conftest.py`, …) are tagged at index time (`code_chunks.is_test`, migration `003`) and their RRF score is multiplied by `CONTEXTCRAFT_TEST_CHUNK_PENALTY` (default 0.5), and again after Cohere reranking, which re-sorts by its own score. `contextcraft ask --include-tests` and `include_tests` on `POST /ask` turn it off. Existing chunks are untagged until the next full `contextcraft index` (not `--incremental`).
- **Stale-embedding warning on `ask`** — `contextcraft ask` and `POST /ask` (as a `warning` event) name any searched repository whose vectors came from a different embedding model or text format, with the `contextcraft index <path>` command that re-embeds it.
- **Per-question Gemini model** — `contextcraft ask --model gemini-4-hydrogen` and a `model` field on `POST /ask` opt one question into `gemini-4-hydrogen`. Only `gemini-3.5-flash-lite` and `gemini-4-hydrogen` are accepted (CLI exits 1, API returns 422), and only with the Gemini LLM provider (API returns 400 otherwise).
- **`POST /index` access control** — requires `Authorization: Bearer <CONTEXTCRAFT_API_TOKEN>` when the token is set; otherwise only paths inside `CONTEXTCRAFT_ALLOWED_INDEX_ROOTS` are accepted. With neither set, `/index` is refused.
- **Gemini provider** — Default embeddings (`gemini-embedding-2`) and chat (`gemini-3.5-flash-lite`) via `google-genai`; zero-cost local dev with a free AI Studio key.
- **Production startup checks** (`startup.py`) — API lifespan verifies PostgreSQL, pgvector extension, provider API keys, and Ollama reachability when configured.
- **Security module** (`security.py`) — Repo path validation (blocks sensitive dirs and symlink escape), query sanitization (500-char cap, control-char strip), Ollama URL SSRF guard (localhost-only unless `CONTEXTCRAFT_OLLAMA_ALLOW_REMOTE=true`).
- **API rate limiting** — `slowapi` on `POST /ask` (10 requests/minute per IP).
- **Configurable CORS** — `CONTEXTCRAFT_ALLOWED_ORIGINS` (comma-separated); defaults to local Next.js dev origins (not `*`).
- **Async git subprocesses** — `git/async_git.py`; blame and log no longer block the event loop during indexing.
- **HTTP timeouts** — Shared `http_timeouts.py` for Ollama and outbound clients (connect/read caps).
- **PyPI packaging** — `py.typed` marker, `slowapi` runtime dependency, hatchling wheel build.
- **Railway deploy config** — `railway.toml` with `/health` check, `restartPolicyType = on_failure`, `$PORT` binding.
- **Docker hardening** — Multi-stage image runs as non-root `appuser`; `PORT` env respected in CMD.

### Changed
- **Docs** — `BENCHMARK.md` holds the 2026-12-10 3-run results (545 chunks, current models, limitations); the README gains a Results section and matches the code again (model defaults, features, `ask` flags, Node.js 20.9+ for the Next.js 16 UI, CI commands). Eval question 3 now asks how git blame is computed per chunk, since the code has no blame cache.
- **Import attachment** — the logic that attaches a file's imports (plus a Python function's lazy imports) to each chunk is its own documented function, `ast_parser._chunk_imports`, so questions about it retrieve a focused chunk.
- **Default reranker** — `rerank-v5.0-pro` replaces `rerank-english-v3.0`; set `CONTEXTCRAFT_RERANK_MODEL=rerank-v5.0-fast` for lower latency. The Cohere `rerank` call is unchanged (Rerank 5 uses the same endpoint and request format).
- **Default Gemini chat model** — `gemini-3.5-flash-lite` replaces `gemini-1.5-flash`.
- **Gemini embedding task instructions** — chunks are embedded as `title: none | text: …` and questions as `task: code retrieval | query: …`, the asymmetric retrieval forms Google documents for `gemini-embedding-2`. This changes every vector; the next index of an existing repo re-embeds it automatically (see the embedding fingerprint entry). The prefixes apply only to `gemini-embedding-2`; a `.env` that still pins `text-embedding-004` gets unprefixed text as before.
- **Default embedding model** — `gemini-embedding-2` replaces `text-embedding-004` (still 1536 dimensions). **Upgrading:** delete `CONTEXTCRAFT_EMBEDDING_MODEL=text-embedding-004` and `CONTEXTCRAFT_GEMINI_CHAT_MODEL=gemini-1.5-flash` from a `.env` copied from the old `.env.example` (they override the new defaults), then run `contextcraft index <path>` once per repo; it re-embeds every chunk because the stored vectors predate the new model.
- **Ranked dependency expansion** — `--with-deps` / `expand_deps` rank dependency chunks by cosine similarity to the question, take at most 2 per source chunk, then keep the top 10 (was an unranked `LIMIT 10`).
- **Default Anthropic model** — `claude-sonnet-5-5` replaces `claude-sonnet-4-20250514` (Opus 5.5 costs twice as much per token; set `CONTEXTCRAFT_ANTHROPIC_MODEL=claude-opus-5-5` to use it).
- **CI** — lint, typecheck and test jobs run on a Python 3.11 / 3.12 matrix.
- **Dependencies** — Provider SDKs (`anthropic`, `openai`, `cohere`, `google-genai`) now have upper bounds; removed unused `structlog`, `gitpython`, `tiktoken`, `pgvector` and the defunct `typer[all]` extra.
- **Default providers** — `embedding_provider` and `llm_provider` default to `gemini` (OpenAI and Anthropic remain swappable).
- **`DATABASE_URL` alias** — Railway/Heroku-style `DATABASE_URL` accepted alongside `CONTEXTCRAFT_DATABASE_URL`.
- **Cohere reranker errors** — Raises `RerankerUnavailableError` with RRF fallback instead of opaque failures; API emits a warning SSE event when reranking is skipped.
- **Tree-sitter parsing** — CPU-bound `parse_file` runs in a thread pool via `parse_file_async` during async indexing.
- **`.gitignore`** — Comprehensive stack coverage (Python, Next.js, Docker, eval outputs, IDE, Railway); `CLAUDE.md` kept local-only (not in public repo).

### Fixed
- **Field-group chunks (PR #7 follow-ups)** — a group chunk's first line keeps its class-body indentation, and group chunks (named after their first field) are no longer inheritance targets, so `class A(api_host)` can't link to a `Settings` field group. The next index re-embeds only the changed group chunks.
- **Test-file detection** — test paths are matched case-insensitively (`Tests/`, `Test_X.py`) and also cover `testdata/` directories and `.mjs`/`.cjs`/`.mts`/`.cts` test and spec files (`a.test.mjs`, `a.spec.cjs`). A full `contextcraft index` re-tags existing chunks.
- **Hydrogen as the server default** — when `CONTEXTCRAFT_GEMINI_CHAT_MODEL=gemini-4-hydrogen`, `POST /ask` without a `model` now needs the API token too (403 with no token set, 401 without the header), so the cost guard can't be bypassed by omitting `model`. Any spelling that contains `gemini-4-hydrogen` (such as `models/gemini-4-hydrogen` or `gemini-4-hydrogen-preview`) counts.
- **Embedding fingerprint follow-ups (PR #6)** — a repo with no recorded fingerprint (never embedded, or indexed before fingerprints) is described as having no vectors from the current model instead of a model change, both on `ask` and on `index`. `upsert_repository` without a fingerprint keeps the stored one. The HNSW index is built only when the run embeds. A `POST /ask` 404 ("No relevant code found") now includes the stale-embedding warning.
- **Gemini 503 during `ask`** — a 503 (model overloaded) before the first streamed token is retried, up to 3 tries with 2 s / 4 s waits. A 503 after tokens have started still ends the stream with the `error` event, so no text is repeated.
- **Embedding fingerprint per repository** — each index records which embedding provider, model and text format made its vectors (`repositories.embedding_fingerprint`, migration `002`). When that changes, or an index predates the column, the next `contextcraft index` re-embeds every chunk instead of reusing stored vectors by content hash, and turns `--incremental` into a full index so unchanged files are re-embedded too. `--skip-embeddings` or a missing key keeps the old vectors and fingerprint.
- **OpenAI embedding default** — with `CONTEXTCRAFT_EMBEDDING_PROVIDER=openai` and no `CONTEXTCRAFT_EMBEDDING_MODEL`, embeddings use `text-embedding-3-small` instead of sending the Gemini model name to OpenAI; an explicit Gemini model (`gemini-*`, `text-embedding-004`, `embedding-001`) with the OpenAI provider is refused at startup.
- **`index --re-embed`** — embeds every chunk again, ignoring stored vectors; use it after changing `CONTEXTCRAFT_EMBEDDING_MODEL` or the embedding provider, since reuse is keyed on chunk content (a model change is now detected without it; see the embedding fingerprint entry). The missing-embeddings warning now says a full index (not `--incremental`) fills them in, and `--incremental` reads `git diff -z` so non-ASCII file names are added and removed correctly.
- **Unresolvable `/index` paths** — a path that cannot be resolved (e.g. one containing a NUL byte) now gets the same 403 as any path outside the allowed roots, instead of HTTP 500.
- **Dead code removed** — `search/vector_search.py`, `search/bm25_search.py` (superseded by `search/hybrid.py`), `get_content_hashes`, `delete_chunks_by_file`, `_get_ts_language`, `_extract_docstring_python`, the empty `api/routes/` package and the unused settings `embedding_dimensions`, `rerank_top_n` and `log_json` (`CONTEXTCRAFT_EMBEDDING_DIMENSIONS`, `CONTEXTCRAFT_RERANK_TOP_N` and `CONTEXTCRAFT_LOG_JSON` had no effect).
- **Gemini network retries** — a timeout or connection reset while embedding now retries that request with exponential backoff (2 s, 4 s; at most 3 tries), separately from the 429 handling, instead of failing the whole index.
- **Web UI warnings** — `warning` SSE events (e.g. "reranker unavailable, using RRF order") are now shown above the answer instead of being dropped.
- **`POST /index` errors** — a path outside `CONTEXTCRAFT_ALLOWED_INDEX_ROOTS` now gets the same 403 whether or not it exists (the roots are checked before the path), and a failed background index is logged with its traceback. The CLI, not `_index_async`, now turns a daily-quota stop into exit code 1.
- **Incremental index** — `index --incremental` reads `git diff --name-status`, drops the chunks (and their edges) of deleted and renamed files, still runs when the only change is a deletion, and rebuilds dependency edges over all of the repo's chunks, so edges from untouched files into re-indexed ones are kept. The repository's languages now come from all files, not just the changed ones.
- **Relative re-exports** — `from .base import Base` (or `..core`) in a package `__init__.py` now links users of `pkg import Base` to `Base` at confidence 0.5, instead of to the `__init__` module chunk at 1.0; an `__init__.py` name that resolves nowhere now links nothing.
- **Embedding reuse** — `index` embeds only chunks whose content hash is not already stored for the repo and copies the stored vector to the rest, so a no-change re-index makes 0 embedding requests (was one per chunk) and identical code is embedded once.
- **Embeddings survive `--skip-embeddings`** — a full index with `--skip-embeddings`, or with no embedding key set, no longer wipes stored vectors: chunks whose content is unchanged keep their embedding, new ones stay unembedded (and are counted in a warning) until the next index with a key.
- **Module chunk span** — top-level assignments form one module chunk per contiguous block instead of one chunk from the first to the last assignment, so context no longer shows most of a file. An import of a module-level name links only to the block that assigns it (offline `src/`: 192 → 199 chunks, 216 → 220 edges).
- **Quota-aware Gemini embedding** — a 429 now retries only the failed request (at most 3 tries), waiting the `retryDelay` the API returns, instead of re-sending the whole batch. When the daily quota is used up, indexing stops at once with "Gemini daily embedding quota exhausted, resets at midnight Pacific; old index kept".
- **Atomic indexing** — `index` parses, embeds and resolves edges first, then replaces the repo's chunks and edges (and updates the repository row) in one transaction. A failure partway, e.g. an embedding quota error, leaves the old index untouched instead of an empty repo. A full re-index now also drops chunks of deleted files.
- **Module-level code** — top-level assignments in Python files that also define functions/classes (e.g. `settings = Settings()`) now form the file's module chunk, so imports of them resolve (offline `src/`: 164 → 192 chunks, 180 → 216 edges).
- **Lazy imports** — imports inside a Python function body are added to that function's chunk only, so they form dependency edges (offline `src/` import edges: 154 → 172).
- `CONTEXTCRAFT_ALLOWED_ORIGINS` written comma-separated (as in `.env.example`) no longer crashes settings loading with `SettingsError`.
- **Web UI version footer** — shows the API version from `GET /health` (via a new `/api/health` proxy route) instead of a hardcoded `v0.1.0`.
- **Multi-repo context** — surrounding lines are read from each chunk's own repository (`repo_id → local_path`) in both the CLI and the API, instead of always from the first repo.
- **LLM errors mid-stream** — `POST /ask` now sends `{type: "error", content}` with a safe message, then `done` (the raw error is only logged); the web UI shows it instead of hanging.
- **Precise import edges** — an edge now goes only from chunks that use an imported name to the chunk that defines it (`from x import foo` → `foo`; modules → the `x.<name>` defs used, else the module chunk). Offline edges on `src/`: 2,098 → 162.
- `POST /index` no longer closes the API's shared DB pool when indexing finishes; only the CLI `index` command closes it.
- BM25 leg of hybrid search orders by rank before `LIMIT 60`, so the top matches are guaranteed rather than relying on window-function output order. Adds the first DB-backed test (uses the CI Postgres service).
- Git blame no longer stores `summary`/`previous` as commit hashes: only `<sha> <orig> <final>` header lines set the hash.
- `.tsx` files are parsed with the `tsx` tree-sitter grammar (JSX caused parse errors and dropped chunks).
- **Import graph** — import edges now resolve on real `src/` (and flat) layouts: module names come from each file's path relative to its source root, with no hardcoded package name (was 0 import edges on this repo).
- **Web UI ↔ API stream** — `POST /ask` SSE `data` is now JSON (`{type, content}` tokens, `{type: "sources", sources: [...]}` with structured chunks); the UI buffers partial lines and shows the last commit per source.
- `POST /ask` no longer fails with HTTP 500 on every call: slowapi needs the `Request` parameter to be named `request`.
- Anthropic provider no longer passes `temperature`, which `anthropic` 2.x removed from `messages.create`/`stream` (fixes the CI mypy failure).
- Datetime defaults use timezone-aware `datetime.now(UTC)` (no deprecated `utcnow()`).
- OpenAI SSE streams close cleanly on client disconnect (`CancelledError`).
- Ollama embedder/LLM use validated base URLs and explicit timeouts.

## [0.3.0] — 2026-05-17

### Added
- **Dependency graph** (`chunk_edges` table) — Static analyzer that resolves direct Python imports and class inheritance, mapping them to source and target chunk IDs with confidence scores.
- **Context expansion** — Expands LLM context with 1-hop dependencies; cycle guard via `visited` set in `graph.expander`. Adds `--with-deps` CLI flag and `expand_deps` API parameter.
- **Ollama LLM provider** (`qwen2.5-coder:7b`) — `OllamaLLM` via `/api/chat` with `/api/tags` connection verification and streaming support.
- **Multi-repo search** — `hybrid_search` performs RRF normalization per repo before merging, so large repos do not drown out small ones.
- **Multi-repo Web UI** — Repo multi-select and “Expand Graph Context” toggle in `web/src/app/page.tsx`.
- **Multi-repo CLI/API** — `--repos` / `--all-repos` CLI flags; `repo_ids` / `all_repos` on `/ask`.
- **Benchmark harness** — `BENCHMARK.md` and eval tooling for source hit rate and latency.
- **Testing** — `tests/fixtures/import_ground_truth.txt` and `test_graph.py` for dependency edge generation.

## [0.2.0] — 2026-05-17

### Added
- **Cohere reranker** (`rerank-english-v3.0`) — cross-encoder reranking via `reranker/` module with abstract `BaseReranker` interface. Increases retrieval pool to 60 candidates, reranks down to requested `top_k`.
- **`--no-rerank` CLI flag** on `contextcraft ask` to bypass reranking when speed is preferred over precision.
- **Reranker in FastAPI** — `/ask` endpoint automatically reranks when `CONTEXTCRAFT_COHERE_API_KEY` is set.
- **RAG evaluation harness** (`eval/`) — `run_eval.py` measures source hit rate, LLM-as-a-judge faithfulness, and p50 latency across 10 benchmark queries. Includes `test_cases.json` and `README.md`.
- **Next.js Web UI** (`web/`) — App Router, TypeScript, vanilla CSS dark-mode design:
  - Chat interface with SSE streaming (token-by-token rendering)
  - Repository selector dropdown
  - Source citations with Shiki syntax highlighting, line ranges, relevance scores, and git blame metadata
  - API proxy routes (`/api/ask`, `/api/repos`) to avoid CORS
  - Multi-stage Dockerfile for production builds
  - `web` service in `docker-compose.yml`
- **Background task tracking** in FastAPI — strong references to `asyncio.Task` objects prevent GC of indexing tasks.

### Changed
- Hybrid search now fetches 60 candidates (up from 20) when reranker is enabled.
- `pyproject.toml` — added `cohere>=5.0.0` dependency, mypy overrides, ruff ignore rules for `E501`, `W293`, `UP042`, `B905`.

### Fixed
- All `ruff check` lint errors across 36 source files.
- All `ruff format` formatting inconsistencies across 15 files.
- All `mypy --strict` type-check errors (21 → 0).
- Fixed `test_imports_extracted` test after ruff removed unused import from fixture.
- Replaced ambiguous EN DASH with hyphen in `context_builder.py`.

## [0.1.0] — 2026-05-17

### Added
- **Tree-sitter AST parser** for Python, JavaScript/TypeScript, and Go — extracts functions, classes, and modules as semantic chunks (not fixed-size splits).
- **PostgreSQL + pgvector** storage with async connection pool (asyncpg), retry logic, and full CRUD for repositories and code chunks.
- **Hybrid search** via Reciprocal Rank Fusion (RRF) combining pgvector cosine similarity and PostgreSQL tsvector full-text search in a single SQL query.
- **Git blame + commit history** per chunk — runs `git blame --porcelain` once per file (not per chunk) for 50x speedup.
- **CLI** (`contextcraft index`, `contextcraft ask`, `contextcraft status`) built with Typer and Rich progress bars.
- **FastAPI API server** with `/health`, `/repos`, `/index`, and `/ask` (SSE streaming) endpoints.
- **Embeddings pipeline** with OpenAI `text-embedding-3-small` and Ollama support via abstract `BaseEmbedder` interface.
- **LLM providers**: OpenAI and Anthropic Claude, swappable via config, with streaming support.
- **Docker Compose** for local pgvector, multi-stage Dockerfile for production.
- **GitHub Actions CI**: ruff format → ruff check → mypy `--strict` → pytest.
- **Incremental indexing**: `--incremental` flag re-indexes only files changed since last commit.
- **`.gitignore` / `.contextignore` support**: skips binary files, `node_modules`, etc.
