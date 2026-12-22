# ContextCraft

**CLI + API + Web UI that indexes any codebase with tree-sitter, stores semantic chunks in pgvector, reranks with Cohere, and answers engineering questions with full file and git-history context.**

[![CI](https://github.com/AneeshVRao/ContextCraft/actions/workflows/ci.yml/badge.svg)](https://github.com/AneeshVRao/ContextCraft/actions)
[![PyPI](https://img.shields.io/pypi/v/contextcraft-py.svg)](https://pypi.org/project/contextcraft-py/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/AneeshVRao/ContextCraft/blob/main/LICENSE)

---

## What it does

ContextCraft turns any codebase into a searchable knowledge base that understands
code structure — not just text.

1. **Parses** source with [tree-sitter](https://tree-sitter.github.io/) — functions,
   classes, and modules as semantic chunks, never mid-function splits. Field-heavy Python
   classes (like a settings class) are split into one chunk per group of fields.
2. **Builds a dependency graph** — usage-checked Python import edges (a chunk links only
   to the definitions it actually uses, on any `src/` or flat layout, following
   `__init__.py` re-exports) plus class inheritance, stored in `chunk_edges`.
3. **Enriches** every chunk with `git blame` author metadata and per-file commit history.
4. **Embeds** chunks (default: Gemini `gemini-embedding-2`, 1536 dimensions, with Google's
   code-retrieval task instruction on questions) and stores vectors in
   PostgreSQL + [pgvector](https://github.com/pgvector/pgvector) with an HNSW index.
   Vectors are reused by content hash, and a repo is re-embedded automatically when the
   embedding model or text format changes.
5. **Indexes atomically** — parsing, embedding and edge resolution finish before one
   transaction replaces the old index, so a failure (such as a used-up embedding quota)
   leaves the previous index untouched.
6. **Searches** with hybrid Reciprocal Rank Fusion — vector cosine similarity and
   PostgreSQL full-text search merged without raw score normalization.
   Supports simultaneous **multi-repo** queries with per-repo RRF normalization
   to prevent large codebases from drowning out smaller ones. Chunks from test files are
   down-weighted so they don't crowd source code out of the context.
7. **Reranks** with [Cohere](https://cohere.com/) `rerank-v5.0-pro` when an
   API key is configured — fetches 20 candidates, reranks to top 10.
8. **Answers** via Gemini (default `gemini-3.5-flash-lite`), OpenAI, Anthropic, or local
   **Ollama**, grounded in retrieved code with file paths, line numbers, and git author
   context.
9. **Streams** responses over SSE to both the CLI and the Next.js web UI.

---

## Results

Measured on ContextCraft's own codebase with 10 questions and the default RRF
configuration. "Now" is 3 runs on 2026-12-10 at 545 chunks.

| | Before | Now |
|---|---|---|
| Source hit rate | 80.0%¹ | **95.0%** |
| Faithful answers | 73.3%¹ | **90.0%** |
| Test-file chunks in the top 5 | 15 / 50² | **1 / 50** |
| Embedding calls to re-index unchanged code | one per chunk³ | **0** |

¹ May 2026, v0.3.0, 3 runs, about 270 chunks, older reranker and LLM.
² Before the test-file penalty: 1 run on 2026-12-10 at `d9e3ffc`, 494 chunks.
³ Before content-hash reuse of stored vectors.

Ten questions is a small set and faithfulness is judged by an LLM, so read these as
direction, not precision. Models, latency, the rerank configurations and the limitations:
[BENCHMARK.md](https://github.com/AneeshVRao/ContextCraft/blob/main/BENCHMARK.md).

---

## Install

### From PyPI (recommended)

```bash
pip install contextcraft-py
```

### From source (development)

```bash
git clone https://github.com/AneeshVRao/ContextCraft.git
cd ContextCraft
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

---

## Quick start

### Prerequisites

| Requirement | Purpose |
|---|---|
| Python 3.11+ | CLI, API, indexing |
| Docker | PostgreSQL 16 + pgvector |
| Git | Blame and history during index |
| [Gemini API key](https://aistudio.google.com/app/apikey) | Default embeddings + LLM (free tier) |
| [Cohere API key](https://dashboard.cohere.com/api-keys) | Optional — enables reranking |
| Node.js 20.9+ | Web UI only (Next.js 16) |

### 1. Start the database

```bash
docker compose -f docker/docker-compose.yml up -d postgres
```

### 2. Configure environment

```bash
cp .env.example .env
```

Set at minimum:

```env
CONTEXTCRAFT_GEMINI_API_KEY=your_key_here

# Optional — enables Cohere reranking
# CONTEXTCRAFT_COHERE_API_KEY=your_key_here
```

### 3. Index and ask

```bash
contextcraft index ./path/to/your/project
contextcraft status
contextcraft ask "How does authentication work?"
```

### 4. Full stack (API + Web UI)

**Terminal 1 — API server**

```bash
uvicorn contextcraft.api.main:app --reload --host 0.0.0.0 --port 8000
```

Startup verifies Postgres, pgvector, and configured provider keys.
Health check: `GET http://localhost:8000/health`

**Terminal 2 — Web UI**

```bash
cd web
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

---

## CLI reference

### `contextcraft index <repo_path>`

Parse → git metadata → embed → store. Rejects sensitive paths (`~/.ssh`, `/etc`)
and symlink escapes outside the repo root.

```bash
contextcraft index ./my-project
contextcraft index ./my-project --incremental     # only changed files
contextcraft index ./my-project --skip-git        # skip blame/history
contextcraft index ./my-project --skip-embeddings # parse and store; keeps stored vectors
contextcraft index ./my-project --re-embed        # embed everything again, ignoring stored vectors
contextcraft index ./big-repo --embed-limit 950   # embed at most 950 new chunks, save progress; run again tomorrow
```

Re-indexing embeds only chunks whose content is not already embedded for the repo,
so a re-index with no code changes makes no embedding requests. When the embedding
model or provider changes, the next index re-embeds the whole repo on its own (and
`--incremental` becomes a full index). `--incremental` reads the git diff since the last
index, so it also drops chunks of deleted and renamed files.

A repo too large for one day's embedding quota can be indexed over several days with
`--embed-limit`: each run stores every chunk, then embeds up to N of the missing ones and
commits every batch of 100 as it goes, so hitting the quota keeps the batches already done.
While a repo is only partly embedded, `contextcraft status` shows the progress and `ask`
warns that vector search sees only the embedded chunks.

### `contextcraft ask "question"`

Streams an answer to the terminal. Queries are sanitized (max 500 characters,
control characters stripped).

```bash
contextcraft ask "Where is authentication handled?"
contextcraft ask "Explain the DB pool" --all-repos
contextcraft ask "Caching layer" --repos repo-a,repo-b
contextcraft ask "Database client setup" --with-deps   # expand 1-hop imports
contextcraft ask "Quick lookup" --no-rerank            # skip Cohere, lower latency
contextcraft ask "Tricky refactor" --model gemini-4-hydrogen  # stronger Gemini model for one question
contextcraft ask "Where are the fixtures?" --include-tests     # don't down-weight test files
contextcraft ask "Pool sizing" -k 5                            # retrieve 5 chunks (default 10)
```

### `contextcraft status`

Lists indexed repositories, languages, chunk counts, and last index time.

---

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | `{"status":"ok","version":"…"}` |
| `GET` | `/repos` | List indexed repositories |
| `POST` | `/index` | Start background indexing (needs a token or an allowed root, see below) |
| `POST` | `/ask` | SSE stream of JSON events: `token`, `sources`, `warning`, `error`, `done` |

`POST /ask` is rate-limited to **10 requests/minute per IP**.

`POST /index` is disabled by default. Set `CONTEXTCRAFT_API_TOKEN` to require
`Authorization: Bearer <token>`, or set `CONTEXTCRAFT_ALLOWED_INDEX_ROOTS` to allow
unauthenticated indexing only of paths inside those directories.

```bash
curl http://localhost:8000/health
```

---

## Configuration

All settings use the `CONTEXTCRAFT_` prefix. Full list in `.env.example`.

| Variable | Default | Description |
|---|---|---|
| `CONTEXTCRAFT_DATABASE_URL` | `postgresql://contextcraft:…@localhost:5432/contextcraft` | Postgres connection string |
| `CONTEXTCRAFT_GEMINI_API_KEY` | — | Gemini embeddings + LLM (default provider) |
| `CONTEXTCRAFT_GEMINI_CHAT_MODEL` | `gemini-3.5-flash-lite` | Gemini LLM model. One question can opt into `gemini-4-hydrogen` with `ask --model` or `"model"` on `POST /ask`. The API needs `Authorization: Bearer <CONTEXTCRAFT_API_TOKEN>` whenever hydrogen would answer, including when it is set here as the default (the web UI sends no token, so it can't use a hydrogen default) |
| `CONTEXTCRAFT_ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Anthropic LLM model |
| `CONTEXTCRAFT_EMBEDDING_MODEL` | `gemini-embedding-2` (Gemini), `text-embedding-3-small` (OpenAI) | Leave unset to use the provider's default. After a change, the next `index` re-embeds every chunk (each repo stores which model made its vectors), and `ask` warns until it has |
| `CONTEXTCRAFT_EMBEDDING_PROVIDER` | `gemini` | `gemini` or `openai` |
| `CONTEXTCRAFT_EMBEDDING_TOKENS_PER_MINUTE` | `27000` | Gemini embeddings: estimated tokens sent in any 60 seconds (90% of the free tier's 30,000). Raise it on a paid tier to index faster |
| `CONTEXTCRAFT_LLM_PROVIDER` | `gemini` | `gemini`, `openai`, `anthropic`, `ollama` |
| `CONTEXTCRAFT_OPENAI_API_KEY` | — | Required when using OpenAI provider |
| `CONTEXTCRAFT_COHERE_API_KEY` | — | Enables Cohere reranking |
| `CONTEXTCRAFT_RERANK_ENABLED` | `true` | Toggle reranker on/off |
| `CONTEXTCRAFT_RERANK_MODEL` | `rerank-v5.0-pro` | `rerank-v5.0-fast` for lower latency |
| `CONTEXTCRAFT_OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `CONTEXTCRAFT_OLLAMA_MODEL` | `qwen2.5-coder:7b` | Ollama model for local inference |
| `CONTEXTCRAFT_OLLAMA_ALLOW_REMOTE` | `false` | Allow non-localhost Ollama URLs |
| `CONTEXTCRAFT_ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | CORS origins (comma-separated) |
| `CONTEXTCRAFT_API_TOKEN` | — | Bearer token for `POST /index` and for `gemini-4-hydrogen` on `POST /ask` |
| `CONTEXTCRAFT_ALLOWED_INDEX_ROOTS` | — | Without a token, `POST /index` only accepts paths inside these roots (comma-separated) |
| `CONTEXTCRAFT_SEARCH_TOP_K` | `10` | Chunks returned after search/rerank |
| `CONTEXTCRAFT_TEST_CHUNK_PENALTY` | `0.5` | Score multiplier for chunks from test files (`1.0` turns it off) |
| `CONTEXTCRAFT_API_PORT` | `8000` | API listen port |

### Alternative providers

**OpenAI** (embeddings + LLM; embeddings default to `text-embedding-3-small`):

```env
CONTEXTCRAFT_EMBEDDING_PROVIDER=openai
CONTEXTCRAFT_LLM_PROVIDER=openai
CONTEXTCRAFT_OPENAI_API_KEY=sk-...
```

**Ollama** (fully local, no API keys):

```bash
ollama serve
ollama pull qwen2.5-coder:7b
```

```env
CONTEXTCRAFT_LLM_PROVIDER=ollama
CONTEXTCRAFT_OLLAMA_MODEL=qwen2.5-coder:7b
```

Ollama is restricted to `localhost` by default. Set
`CONTEXTCRAFT_OLLAMA_ALLOW_REMOTE=true` only if you understand the SSRF risk.

---

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  tree-sitter │────▶│   CodeChunks     │────▶│    pgvector     │
│  AST parse   │     │  + git blame     │     │  PostgreSQL     │
└──────────────┘     └────────┬─────────┘     └────────┬────────┘
                               │                        │
                      ┌────────▼─────────┐              │
                      │   chunk_edges    │              │
                      │  (imports /      │              │
                      │   inherits)      │              │
                      └────────┬─────────┘              │
                               │                        │
                      ┌────────▼─────────┐    ┌─────────▼───────┐
                      │   Hybrid RRF     │◀───│  Vector + BM25  │
                      │  (per-repo norm) │    └─────────────────┘
                      └────────┬─────────┘
                               │
                      ┌────────▼─────────┐
                      │  Cohere rerank   │  (optional)
                      └────────┬─────────┘
                               │
                      ┌────────▼─────────┐     ┌──────────────┐
                      │  Context + LLM   │────▶│  Next.js UI  │
                      │  (SSE stream)    │     │  CLI         │
                      └──────────────────┘     └──────────────┘
```

**Design decisions**

- AST chunking at function and class boundaries preserves semantic units — the LLM
  never receives partial functions or broken syntax.
- Single PostgreSQL instance serves metadata, vectors (pgvector), and full-text
  search (tsvector) — no separate vector database service required.
- Per-repo RRF normalization prevents large codebases from crowding out smaller ones
  in multi-repo queries.
- Git blame runs once per file (not per chunk) via async subprocess — blame metadata
  adds negligible indexing overhead.
- Dependency expansion (`--with-deps`) uses a single SQL query that ranks 1-hop
  dependencies by similarity to the question, keeps at most 2 per retrieved chunk and
  returns the top 10.

---

## Supported languages

| Language | Extensions |
|---|---|
| Python | `.py` |
| JavaScript | `.js`, `.jsx` |
| TypeScript | `.ts`, `.tsx` |
| Go | `.go` |

`.tsx` files use the TSX grammar. Import edges are resolved for Python only; inheritance
edges for Python classes. ContextCraft pins `tree-sitter<0.22.0` for compatibility with
`tree-sitter-languages`. To add a language, extend `Language` and the extension and
grammar maps in `src/contextcraft/models.py` and the node-type tables in
`src/contextcraft/parser/ast_parser.py`.

---

## Evaluation

```bash
python eval/bench.py retrieve --questions eval/own_repo/questions.json --repo contextcraft --out eval/results/DATE
python eval/bench.py answer --questions eval/own_repo/questions.json --repo contextcraft --out eval/results/DATE
python eval/bench.py report --questions eval/own_repo/questions.json --out eval/results/DATE
```

Measures whether the right code is retrieved (hit@5, hit@10, MRR@10), whether the
answer states the key facts and cites its sources correctly, and latency (P50/P95).
How it works:
[eval/README.md](https://github.com/AneeshVRao/ContextCraft/blob/main/eval/README.md).
The latest published results, from the previous version of the harness: [BENCHMARK.md](https://github.com/AneeshVRao/ContextCraft/blob/main/BENCHMARK.md).

---

## Development

CI runs these on Python 3.11 and 3.12 (strict mypy settings come from `pyproject.toml`):

```bash
ruff format --check src/ tests/
ruff check src/ tests/
mypy src/contextcraft/ --ignore-missing-imports
pytest -q    # DB-backed tests skip when Postgres is not running
```

DB-backed tests use their own `contextcraft_test` database, created on the server that
`CONTEXTCRAFT_DATABASE_URL` names, so they never touch your index.

To auto-fix formatting and lint:

```bash
ruff format src/ tests/
ruff check --fix src/ tests/
```

CI also measures test coverage of `src/` (`pytest --cov=contextcraft`) and shows the total in
each run's summary; it was 78% when this was written.

### Releasing

Releases are made by pushing a tag; `.github/workflows/release.yml` runs the full CI suite,
builds, checks the package (`twine check`, `scripts/check_sdist.py`), publishes with PyPI
trusted publishing (no stored token) and creates a GitHub Release from the CHANGELOG section.

1. On `next`: set the version in `pyproject.toml` and `src/contextcraft/config.py`, and move
   the CHANGELOG `[Unreleased]` entries to a dated `## [X.Y.Z]` section.
2. Merge `next` into `main`.
3. Tag `main` and push the tag: `git tag vX.Y.Z && git push origin vX.Y.Z`.

A final tag must match both version lines and point at a commit on `main`, or the workflow
publishes nothing. (That check runs from the tagged commit's own workflow file, so it guards
against mistakes; the `pypi` environment's required reviewer and a `v*` tag ruleset guard
against anyone else who can push tags.) A release candidate tag (`vX.Y.ZrcN`, cut from `next`) goes to TestPyPI instead,
with that version set only inside the workflow and the `[Unreleased]` notes.

---

## Project structure

```
contextcraft/
├── src/contextcraft/
│   ├── cli/main.py           # Typer CLI — index, ask, status
│   ├── api/main.py           # FastAPI + SSE + rate limiting
│   ├── parser/ast_parser.py  # tree-sitter → CodeChunk
│   ├── graph/                # Import resolver + 1-hop expander
│   ├── embeddings/           # Gemini and OpenAI embedders
│   ├── git/                  # Async blame + commit history
│   ├── db/                   # asyncpg pool + SQL migrations
│   ├── search/               # Vector, BM25, hybrid RRF
│   ├── reranker/             # Cohere cross-encoder
│   ├── llm/                  # Gemini, OpenAI, Anthropic, Ollama
│   ├── security.py           # Path traversal + query sanitization
│   └── startup.py            # API startup health checks
├── web/                      # Next.js 16 UI (App Router + SSE)
├── eval/                     # RAG evaluation harness + test cases
├── tests/                    # pytest unit tests
├── docker/
│   ├── Dockerfile            # Production image (non-root user)
│   └── docker-compose.yml    # PostgreSQL 16 + pgvector
├── railway.toml              # Railway deployment config
├── pyproject.toml
├── BENCHMARK.md              # Measured retrieval quality and latency
├── CHANGELOG.md
├── LICENSE
└── .env.example
```

---

## Deployment

### Railway (one click)

`railway.toml` is included. Set the following environment variables in the
Railway dashboard:

```
DATABASE_URL
CONTEXTCRAFT_GEMINI_API_KEY
CONTEXTCRAFT_COHERE_API_KEY        # optional
CONTEXTCRAFT_ALLOWED_ORIGINS       # set to your frontend URL
PORT                               # Railway sets this automatically
```

### Docker

```bash
docker build -f docker/Dockerfile -t contextcraft .
docker run -p 8000:8000 --env-file .env contextcraft
```

The production image runs as a non-root user and reads the port from `$PORT`.

> **Note:** A public hosted demo is not maintained to avoid uncontrolled API costs.
> The full stack runs locally with a free Gemini key — see Quick Start above.

---

## Roadmap

- [x] Phase 1: Core pipeline — tree-sitter parser, pgvector, hybrid RRF search
- [x] Phase 2: Cohere reranker, eval harness, Next.js web UI
- [x] Phase 3: Dependency graph, multi-repo search with per-repo RRF normalization
- [x] Phase 4: Eval benchmarks, PyPI publish (`pip install contextcraft-py`), Railway deploy
- [ ] Phase 5: File watcher for live re-indexing on save
- [ ] Phase 6: VS Code extension

---

## License

MIT