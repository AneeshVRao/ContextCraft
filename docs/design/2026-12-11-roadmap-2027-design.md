# ContextCraft 2027 roadmap: design

Status: approved by the owner, 2026-12-11. Owner: the repo owner. This document is kept up to
date as milestones land and becomes the source for `docs/DESIGN.md` (M6).

## 1. Intent

ContextCraft is the owner's flagship project for AI Engineer internship and PPO interviews in
2027 (companies with offices in India and the EU). "Top 0.1%" means:

- an engineer who looks at the repo for 5 minutes concludes "this person knows how to build
  AND evaluate retrieval systems";
- an interviewer who digs in for 30 minutes finds a solid answer to every "why" and every
  "how do you know".

Judges, in priority order: (1) recruiters and hiring engineers (README, demo GIF, headline
numbers, CI badge, a working PyPI install); (2) technical interviewers (trade-offs, evaluation
method, failure stories, code quality); (3) developers who might use it (install to first
answer, editor integration). Optimise for 1 and 2; adoption is a bonus.

## 2. Success criteria

All of these are true at the end:

- BENCHMARK.md has an external-repo section with baselines and confidence intervals.
- Releases are tag-triggered and cannot leak files.
- The MCP server works in Claude Code.
- The README has a demo GIF, and its results match BENCHMARK.md.
- `docs/DESIGN.md` is complete.
- CI is green and reports test coverage of `src/`.

## 3. Non-goals and anti-goals

Non-goals (not in these 6 weeks): more programming languages, a hosted SaaS, auth or
multi-tenancy, a web UI redesign, paid models.

Anti-goals (would hurt the project even if it "works"):

- inflated or cherry-picked numbers, or any claim not backed by BENCHMARK.md;
- tuning the code against the external eval set;
- features that are not tested or documented;
- anything that leaks local files or secrets into a package or a commit.

## 4. Constraints and budgets

- About 6 weeks part-time (10-15 h/week), alongside the semester. Windows 11, Python 3.12
  venv, Docker Postgres + pgvector.
- One PR per milestone, CI green, the owner merges. No direct pushes to `main` or `next`
  (ruleset).
- **Branches.** `main` stays exactly what is on PyPI (0.4.1) until all milestones are done.
  - Each milestone branches from `next` (`git checkout next && git pull`) and its PR targets
    `next` (`gh pr create --base next`). This design doc's PR targets `next` too.
  - Urgent 0.4.x fixes go to `main` first, then `main` is merged into `next`.
  - rc tags for the M2 TestPyPI test are cut from `next`.
  - README results and the version bump to 0.5.0 happen only in the final PR, `next` →
    `main`, after M6.
  The owner tags and publishes; agents never do.
- Never print `.env` or API keys.

Free-tier limits (as given by the owner, Cohere checked against docs.cohere.com on
2026-12-11; re-check on the dashboards before each run day):

| Service | Limit | Used for |
|---|---|---|
| Gemini `gemini-embedding-2` | 1,000 requests/day | indexing, question embeddings |
| Gemini `gemini-3.5-flash-lite` | 500 requests/day (RPM not stated; the harness paces) | answers and the judge |
| Gemini `gemini-4-hydrogen` | 20/day | **never used in evals** |
| Cohere trial key | rerank **10 requests/min**; **1,000 calls/month** across all endpoints | reranking |

Budget for M1 (60 questions; numbers for the 40-question floor in brackets):

| Step | Gemini embed | Flash-lite | Cohere | Days |
|---|---|---|---|---|
| Index FastAPI 0.167.0 (5,581 unique chunks) | 5,581 | 0 | 0 | 6 at ~950/day |
| Question embeddings (cached once, plus 10 own-repo) | 70 | 0 | 0 | part of a day |
| Retrieval, 5 configs, full corpus + library-only slice (deterministic, 1 pass) | 0 | 0 | 120 (80) | 1 (Cohere ≥ 12 min at 10/min) |
| LLM: 4 configs (hybrid RRF, RRF + rerank, RRF + rerank + deps, closed-book) × 3 runs × 2 calls; full-text-only and vector-only are retrieval-only | 0 | 1,440 (960) | 0 | 3 (2) |
| Own-repo regression: retrieval for all configs; RRF answers, 3 runs (my call: on a 4th day, so it never squeezes the external run) | 0 | 60 | 20 | part of a day |
| M4 re-run: re-embed split chunks; retrieval for all 5 configs on the full corpus; RRF answers, 3 runs | ~900 (estimate) | 360 (240) | 60 (40) | 2 |

Cohere total over the 6 weeks stays well under 1,000 (≈ 240 for runs + development).

## 5. Approaches considered (M1 sequencing and scope)

- **A. FastAPI, real-user questions, embed while writing questions. Chosen.**
  FastAPI 0.167.0 is 7,015 chunks (5,581 unique): mid-range, recognisable to recruiters,
  and its library code (580 chunks) is a small target among ~6,400 distractors (4,931 test
  chunks, 1,346 doc-example chunks), which is a realistic test of the test-file penalty.
  Six days of embedding overlap with question writing and M2.
- **B. Pydantic.** 14,674 chunks (12,835 unique, ~13 days of quota): half the timeline goes
  to embedding, and metaclass / pydantic-core internals make ground truth slow to write.
- **C. A less famous repo (httpx-sized).** No LLM memorisation problem and quick to index,
  but below the 5K floor and not recognisable.

The owner picked A with the changes recorded in section 6.

Measured on shallow clones from 2026-12-10 with ContextCraft's own parser and ignore rules.
FastAPI tag `0.167.0` = commit `db70c3c1a3369c2a0ae26ceb92239abaf305e17b` (also the latest
PyPI release on that date).

## 6. Milestones

Order (owner's decision): **M1a → M2 → M1b → M1 run and write-up → M1c and
re-run → M3 → M4 and re-run → M5 → M6.** One PR each. Every code milestone: failing test first, CI suite green,
ponytail audit, fresh code review, then a PR the owner merges.

### M1a. Resumable embedding: `index --embed-limit N`

Why: today a quota stop rolls back the whole index (by design), so a repo that needs more
than one day of quota can never finish.

Decided by the owner:

- Each batch is committed atomically. A quota stop mid-batch keeps the earlier batches and
  rolls back only the current one.
- The repo is marked partially embedded (embedded/total). `ask` warns, the eval refuses,
  and `status` shows the progress.
- A test covers a quota stop on day 2 of 3.

Design (my calls, with reasons):

- **Two phases when `--embed-limit` is given.** Phase 1 is today's single transaction
  (upsert the repo, replace chunks and edges, reuse stored vectors by content hash), except
  that chunks with no stored vector are written with `embedding = NULL` instead of being
  embedded first. Phase 2 picks at most N content hashes whose chunks have no vector (stable
  order: `file_path`, `start_line`), embeds them in batches of `embedding_batch_size` (100),
  and commits each batch in its own transaction (`UPDATE code_chunks SET embedding = …
  WHERE repo_id = … AND content_hash = …`).
  - **"Batch" = a 100-request batch, not the whole day.** Reason: if the whole day were one
    transaction, a quota stop late in the day would throw away up to ~950 paid-for requests.
    With 100-request batches the loss is at most 99. (Owner confirmed.)
- **Without `--embed-limit` nothing changes.** The all-or-nothing guarantee and its tests
  stay as they are.
- **Embedding fingerprint.** On a fingerprint mismatch, phase 1 drops old vectors (as a full
  re-embed does today) and records the new fingerprint, so vectors from two models never mix
  in one repo.
- **Partial state is derived, not stored.** embedded = chunks with a vector; total = all
  chunks. No migration. Empty-content chunks need no exclusion: the Gemini embedder gives them
  an all-zero vector without an API call. pgvector's cosine distance to a zero vector is NaN,
  which Postgres sorts after every number, so such a chunk never outranks a real one in
  vector search (pinned by a test).
- **Surfaces.** `status` gets an "Embedded" column (`3,000 / 5,581 (53%)`, floored). `ask` and
  `POST /ask` warn (a `warning` event, like the stale-embedding warning) when a searched repo
  is partial. Vector search already skips NULL rows, so answers still work, with weaker
  recall. The eval exits 1 on a partial repo.
- **Flags.** `--embed-limit` with `--skip-embeddings` is an error. With `--incremental`,
  phase 2 embeds any missing vectors in the repo, not just those of changed files.
- **Exit and message.** A quota stop exits 1 with "Embedded X/Y; run the same command after
  the quota resets (midnight Pacific)". Reaching the limit exits 0 with the same progress line.

Tests (DB-backed; CI has Postgres):

- `test_embed_limit_quota_stop_on_day_2_of_3`: a fake embedder raises
  `EmbeddingQuotaExhaustedError` partway through day 2. After day 1, embedded = N. After the
  day-2 stop, embedded = N + the completed 100-batches, and the failing batch left nothing.
  After day 3, everything is embedded, the vectors equal those of a one-shot index, and the
  partial warning is gone.
- The limit is respected exactly, and a second run with nothing missing makes 0 calls.
- A fingerprint change with `--embed-limit` never mixes models.
- `status`, the `ask` warning and the eval refusal each have a test.

Done when the tests pass and FastAPI indexing can start (day 1 of 6).

### M2. Automated, safe releases (+ coverage in CI)

Decided by the owner: on a `v*` tag, a GitHub Actions workflow runs the full test suite,
builds, runs `scripts/check_sdist.py` and `twine check`, and only then uploads to PyPI via
trusted publishing (OIDC, no stored token). It creates a GitHub Release whose notes are that
version's CHANGELOG section. Done when a test tag publishes end to end on TestPyPI and the
README's release instructions say "push a tag". CI reports coverage of `src/`.

Design (my calls):

- **Workflow.** `.github/workflows/release.yml` on `push: tags: ["v*"]`.
  - Jobs: `test` (calls `ci.yml` as a reusable workflow; add a `workflow_call` trigger to
    it) → `build` → `publish` (GitHub environment `pypi` or `testpypi`,
    `permissions: id-token: write`, `pypa/gh-action-pypi-publish`) → `release`
    (`gh release create`).
  - The artifact is built once and passed between jobs. Action versions get checked against
    current docs at plan time.
- **Tag routing.**
  - `vX.Y.Z` → PyPI, and the job fails unless the tag equals the version in `pyproject.toml`
    and `config.py`, and the tagged commit is on `main` (my call: with the `next` workflow, a
    final tag cut from `next` by mistake must not publish).
  - A PEP 440 pre-release tag (`vX.Y.ZrcN`) → TestPyPI. For these, the job writes the tag's
    version into `pyproject.toml` in the runner before building, so the end-to-end test
    (`v0.4.2rc1`) needs no version-bump commit on `main`. The GitHub Release for an rc tag is
    a prerelease.
- **Release notes.** The CHANGELOG section between `## [X.Y.Z]` and the next `## [`; an rc
  tag uses `[Unreleased]`. Done with a ~10-line script plus a unit test, not a marketplace
  action.
- **Coverage.** `pytest --cov=contextcraft --cov-report=term-missing`, and the total goes to
  the job summary. No third-party coverage service (no extra token or account). The README
  states the number; a badge is out of scope.
- **Owner's manual steps** (listed in the PR): create the `pypi` and `testpypi` environments
  on GitHub (the `pypi` one with a required reviewer), add a `v*` tag ruleset, and add a
  trusted publisher naming `release.yml` and the environment: on pypi.org under the existing
  project's Publishing settings, on test.pypi.org as a "pending" publisher if the project
  does not exist there yet. Then push `v0.4.2rc1`.
- **As built (M2):** tag logic is in `scripts/release.py` (`prepare TAG`: tag check, version
  check or rc version write, `notes.md`), unit-tested; `release.yml` jobs are `test` (reuses
  `ci.yml`) → `build` (final tags: `git merge-base --is-ancestor` against `origin/main`) →
  `publish` (environment chosen by the prerelease flag) → `release`. Coverage was 78% when
  added. rc tags are not restricted to `next`; only final tags are checked.

### M1b. Evaluation harness v2 and the frozen question set

Decided by the owner:

- **Ground truth.**
  - Claude (Claude Code) drafts every question, its expected locations and its key facts, using
    only grep and reading the code at the pinned commit, never ContextCraft, Gemini, Cohere or
    another retrieval tool. The owner then checks each one against the code with a checklist
    (`eval/fastapi/VERIFY.md`). (Changed 2026-12-21; the owner was to write them.)
  - At least 40 questions are based on real FastAPI GitHub issues or discussions.
  - Per question: source (GitHub issue or discussion URL, or "own"), type, phrasing
    (everyday / code-terms), and expected file(s) + symbol(s) + line ranges at the pinned SHA.
  - Questions taken from GitHub are paraphrased but keep the asker's vocabulary, with the
    source URL stored.
  - PROTOCOL.md and BENCHMARK.md disclose who drafted and who verified the set.
- **Size.** Aim for 60 questions, 40 at minimum.
  - Types: where-is-it-defined, how-does-it-work, what-calls-it, why-does-it-do-this,
    multi-hop.
  - At least 30% phrased in everyday language, not using the code's names.
- **Configs.** Full-text only, vector only, hybrid RRF, RRF + rerank, RRF + rerank + deps.
  Plus a closed-book run (no retrieved code), scored on answer correctness.
- **Metrics.**
  - hit@5, hit@10 and MRR@10, plus answer correctness, grounded, and p50/p95 latency.
  - Configs are compared with a **paired bootstrap** on the same questions (the CI of the
    difference). LLM configs run 3 times.
  - "Grounded": the answer cites at least one retrieved chunk correctly.
  - The word "faithfulness" is dropped: the two LLM-side metrics are named for what they measure.
- **Corpus.** FastAPI 0.167.0 in full (tests and doc examples included), plus a
  library-code-only slice.
- **The tuning rule.** Never tune against this set. A question whose failure drives a code
  change moves to a `dev` split, and the headline uses only untouched (`test`) questions. The
  10 own-repo questions stay as a regression suite.

Design (my calls):

- **Files.**
  - `eval/fastapi/questions.json`: the question set.
  - `eval/fastapi/PROTOCOL.md`: corpus pin, configs, metrics, splits, a log of every
    test→dev move with its reason, and the date and commit at which the set was frozen.
  - `eval/metrics.py`: pure functions, unit-tested, each under about 30 lines, each with a
    docstring giving the formula and a small worked example (owner's requirement, so it can
    be reviewed and explained in interviews). The M1b PR description has a "metrics.py
    walkthrough" section: hit@k, MRR@10, symbol hit matching and the paired bootstrap in
    plain language, each with 3 likely interviewer questions and their answers.
  - `eval/questions.py`: the question schema and the check of the ground truth against a
    checkout. `eval/report.py`: the tables for BENCHMARK.md.
  - `eval/bench.py`: the runner, replacing `run_eval.py`.
  - Raw per-question results go to `eval/results/<date>/*.jsonl`, committed so every number
    can be traced.
  - Question embeddings are cached in `eval/.cache/` (gitignored), keyed by embedding
    fingerprint and question text.
- **Question schema.**

  ```json
  {"id": "fa-017", "split": "test", "question": "…", "source": "https://github.com/fastapi/fastapi/discussions/…",
   "type": "how-does-it-work", "phrasing": "everyday",
   "expected": [{"file": "fastapi/routing.py", "symbol": "APIRoute.__init__", "lines": [431, 512]}],
   "answer": ["key fact 1", "key fact 2", "key fact 3"], "notes": ""}
  ```

  `expected` lists acceptable locations. `"all_required": true` marks a multi-hop question
  that needs every location. The own-repo set keeps file-only ground truth (`lines` optional).
- **What counts as a hit.**
  - A retrieved chunk matches an expected location when the file is equal and either:
    - the chunk is that symbol: name equal, with `Class.method` matching `name` +
      `parent_name`, and lines overlapping (so of a split function only the piece with the
      expected lines counts); or
    - (module-level code only) the line ranges overlap.
  - Only library code under `fastapi/` counts. Doc examples and tests that answer a question are
    misses: the questions ask how the library itself works, and a list of every test and example
    that answers one could never be complete. (Owner's decision, 2026-12-22.)
  - Inside `fastapi/`, an expected location is code that implements the behaviour. Docstrings and
    `Doc()` text don't count on their own, except where only documentation states a key fact
    (fa-060). This can understate retrieval. (Owner's decision, 2026-12-22.)
  - Reason for matching symbols: plain line overlap would let a whole-class chunk "hit" every method question
    and inflate scores. The questions record symbols anyway.
- **Metric definitions.**
  - hit@k = some expected location matched in the top k (for `all_required`: all of them).
  - MRR@10 = 1/rank of the first match, 0 if none in the top 10.
  - Deps are appended after position 10, so the deps config equals RRF + rerank on
    hit@5/@10/MRR by construction. For it, report **context hit**: a match anywhere in the
    final context, deps included.
- **Configs use the product's own SQL.**
  - `_search_one_repo` gets a `mode` parameter (`hybrid` | `vector` | `fts`) that drops one
    arm of the RRF, plus an optional `path_prefix` filter for the library-only slice. The
    defaults leave product behaviour unchanged; tests pin both.
  - The benchmark's pool forces custom plans, because Postgres may switch a long-lived connection
    to a shared plan after 5 runs of a query, and `contextcraft ask` never gets that far.
    **To check in M1c:** `POST /ask` keeps one pool, so it probably does switch, and then
    searches exactly and more slowly instead of through the HNSW index. Not tested yet.
  - Full-text is Postgres `ts_rank` with the `english` configuration, not true BM25
    (no BM25 term saturation or length normalisation), so it is reported as "full-text
    (ts_rank)". DESIGN.md explains the difference.
- **Library-code-only slice** (owner confirmed: a filter on the same index, no extra quota): the same index,
  with retrieval restricted to chunks under `fastapi/`, scored on the questions whose
  expected locations are all under `fastapi/`. Retrieval metrics only, since the point is
  the effect of the distractors. The folder filter needs an exact scan (HNSW filters after
  picking its candidates), so an `exact` slice runs the same scan on the full corpus as the
  control.
- **Statistics.**
  - 10,000 bootstrap resamples of question indices, fixed seed, 95% percentile intervals,
    stdlib `random` only (no numpy).
  - LLM metrics are averaged over the 3 runs per question before resampling.
  - Each config is compared with hybrid RRF, the default without a Cohere key, and closed-book is compared with
    RRF on answer correctness. Each config's own CI is shown too.
- **Answer correctness** (owner's rubric, written into `PROTOCOL.md`).
  - Each question's `answer` is a list of 2-4 key facts, drafted by Claude and
    checked by the owner.
  - The judge (`gemini-3.5-flash-lite`) gets the question, the key facts and the generated
    answer, and returns, per fact, whether the answer states it correctly, plus whether the
    answer contradicts any fact. Score = facts stated correctly / number of facts, and 0 if
    the answer contradicts a fact.
  - The answerer uses the product's system prompt, unchanged. Closed-book uses the same
    model with no retrieved code, so the gap shows how much of the score is the model's
    memory of FastAPI. It has its own one-line prompt: the product prompt says to use only the
    provided code, so without code it would measure refusals.
- **Grounded** (deterministic, no LLM): the answer names a file path present in its context and
  no file outside it, and any line numbers it gives were shown to it. A bare name such as
  `main.py`, without a folder or a line number, doesn't count either way. Closed-book has no
  context, so it gets no grounded score.
- Reported per config: answer correctness, grounded, and both together.
- **Quota safety.**
  - The runner is resumable: it skips (config, run, question) results already on disk.
  - It counts requests per provider, retries included, against
    `--max-embed/--max-llm/--max-rerank` and stops cleanly at the budget. The budget is per
    command.
  - It paces to configurable per-minute limits (Cohere 10/min).
  - It refuses a partially embedded repo (M1a).
- **Latency.**
  - Retrieval latency = search (+ rerank) time with the cached question embedding.
  - Question embedding latency is reported separately once, since the embedder's fixed
    3 s pacing sleep would otherwise swamp the numbers.
- **Corpus setup.** A full clone of FastAPI at tag `0.167.0`, checked against the SHA above,
  indexed with git metadata on. `PROTOCOL.md` records the chunk count and the ContextCraft
  commit used.
- **Freeze.** The owner has ticked every box in `VERIFY.md` (the runner refuses a set with
  unticked boxes), and the question set and `PROTOCOL.md` are committed and merged (as part of this
  PR or a small one before the run) before any external run. The freeze commit SHA is quoted
  in BENCHMARK.md.

Tests: unit tests for the metrics, the bootstrap (a known toy case), the hit matching
(including the class-vs-method case), question-schema validation, the resume and budget
logic with fakes, and the `mode`/`path_prefix` SQL (DB-backed).

### M1. Run and write-up

- Retrieval pass on day 1, LLM passes over 2-3 days, own-repo regression in the same window.
- BENCHMARK.md gets an external-repo section:
  - corpus and pin, freeze SHA, models, method;
  - the table per config with CIs and the paired differences;
  - closed-book; the library-only slice;
  - per-type and per-phrasing breakdowns (descriptive only: groups are small);
  - limitations: only library code counts as a hit, a single repo, ground truth drafted by one model and checked by one
    person, the judge being the same
    model as the answerer, ts_rank vs BM25, and how ties are ordered.
- The README results come only from BENCHMARK.md, and land on `main` in the final
  `next` → `main` PR.
- Done when BENCHMARK.md has that section, with baselines, CIs, method and honest limits.

### M1c. Search fixes, then a re-run

Decided by the owner on 2026-12-22, before any benchmark result: the M1 baseline runs with the
code as it is. These known issues are fixed only after it, and the benchmark is then run again
on the same frozen set. `PROTOCOL.md` pre-registers them.

- **Full-text search needs every word of the question in one chunk** (`plainto_tsquery`) and
  returns nothing for 43 of the 60 questions, so hybrid search is close to vector-only. The fix
  needs real OR matching; `websearch_to_tsquery` also joins words with AND by default.
- **`hnsw.ef_search` is at its default, 40.** That caps a vector search at 40 distinct vectors,
  while the query asks for 60 candidates.
- **All repositories share one HNSW index, and the repository filter comes after it.** Results from
  other repositories are dropped, not replaced. Measured on the main database: FastAPI, the biggest
  repository, gets a median of 48 of 60 results for queries close to its own code and 1 of 60 for
  queries close to another repository's. Small repositories don't run short, because Postgres scans
  them exactly. The numbers are in `PROTOCOL.md`.
  - **Candidate fix, also for the cap above:** pgvector's iterative scan
    (`hnsw.iterative_scan = strict_order`, from 0.8.0 on). In a copy of the database every one of
    285 FastAPI queries then got all 60 results. With FastAPI only partly embedded (356 chunks), 1%
    of its own queries still ran short, with 28 at worst, and 4 times the scan memory
    (`hnsw.scan_mem_multiplier`) didn't change that. Still to find out: why, how fast it is, and
    what `relaxed_order` does.
  - pgvector 1.0 turns it on by default, and the image tag in `docker/docker-compose.yml` and CI
    isn't tied to a version. Pin it as part of this milestone, and don't pull it before the re-run.
- **The reranker may not read long chunks to the end** (part of known issue 5). Raise its limit: call
  Cohere's v2 API (`AsyncClientV2`) with `max_tokens_per_doc=32000`. (Owner's decision, 2026-12-22;
  the value is my call.)
  - 4,096 is only the default of that parameter. `rerank-v5.0-pro` has a context of 32,768 tokens for
    the question and one document together, so 32,000 leaves 768 for the question.
  - The product calls the v1 API, which doesn't have the parameter. What v1 does with a long document
    is not clear from Cohere's docs.
  - Still to check: the cost. Cohere's pricing page counts a document over 500 tokens as several.
- **To check:** whether `POST /ask` switches to a shared plan (see M1b, "Configs use the product's
  own SQL").

Not part of it: the parser gap that leaves the library code for fa-009 and fa-042 in no stored
chunk.

### M3. MCP server

Decided by the owner: `contextcraft mcp` exposes at least `search_code(query, k,
include_tests)`, `ask(question)`, `get_chunk(id)` and `list_repos`. It works with Claude
Code and Cursor, and the README has a copy-paste config for both. Done when tests cover the
tool schemas and handlers and a manual check shows Claude Code calling `search_code` on this
repo.

Design (my calls):

- **Dependency.** The official MCP Python SDK as an optional extra
  (`pip install "contextcraft-py[mcp]"`). The API and the config syntax for both editors are
  checked against current docs at plan time. Transport: stdio.
- **Stdout.** Nothing may write to stdout except the protocol (no `rich` console output),
  so logs go to stderr.
- **No duplicated logic.** M3 adds one shared module for "search a repo" and "answer a
  question" (provider factories + system prompt). MCP uses it, and M4 moves the CLI and API
  onto it. This avoids a third copy of the factories. (Owner confirmed. It pulls part of
  M4 forward.)
- **Tools.**
  - `list_repos()`
  - `search_code(query, k=10, include_tests=false, repo=null)` returns chunks with file,
    lines, name, score and content.
  - `get_chunk(id)`
  - `ask(question, repo=null)` returns the answer plus a sources list.
  - The default model only (no hydrogen), and no `index` tool: an agent should not trigger
    indexing cost.
- **Tests.** Snapshot of tool names, parameters and required fields; handlers with fake
  search and LLM; a stdout-cleanliness test.

### M4. Engineering debt, then a re-run

Decided by the owner: enforce `max_chunk_tokens` by splitting oversized functions and classes
into PARTIAL chunks at statement boundaries; let the prompt builder skip a chunk that doesn't fit
instead of dropping everything after it; merge the duplicated provider factories and system
prompt. Done when the M1 benchmark re-run shows no regression.

Design (my calls):

- **Tokens.** Estimated as `len(content) / 4`; no tokenizer dependency. Marked with a
  `ponytail:` comment naming the ceiling.
- **Splitting.**
  - Function and method bodies over the limit are split into consecutive groups of
    top-level statements under the limit.
  - Classes over the limit are split as well, so no chunk holds a whole long class (owner's
    decision, 2026-12-22). In FastAPI that is 27 classes, among them `FastAPI` (about 37,000 tokens)
    and `APIRouter` (about 34,000). Methods already have chunks of their own. Whether the parts of
    the class repeat their code is decided in the M4 plan, before its re-run.
  - Part 1 keeps the signature and docstring. Every part keeps exact line numbers, the
    function's name and `parent_name`, and `chunk_type = partial`.
  - A single statement over the limit stays whole.
- **Prompt builder.** It skips a chunk that doesn't fit into the budget and tries the next one
  (owner's decision, 2026-12-22). The benchmark counts the chunks that fitted as the first
  `in_context` of the list, so it must then store which ones fitted.
- **Expected cost.** FastAPI has 303 chunks over ~800 tokens, so re-embedding the new parts
  is roughly one day of quota.
- **Long chunks are a known issue of the baseline** (number 5 in `PROTOCOL.md`). Splitting
  `FastAPI.__init__` gives the lines that three questions need a chunk of their own. One thing is
  still open for the M4 plan: part 1 keeps the whole signature, which for `FastAPI.__init__` is about
  5,900 tokens, far over the limit.
- **Pre-registered.** M4 is planned before any external results exist, so it is not tuning
  against the set. `PROTOCOL.md` records that.
- **"No regression".**
  - On the `test` split, for hit@5, hit@10 and MRR@10 on the full corpus, the
    paired-bootstrap 95% CI of (after − before) is not entirely below 0.
  - The same holds for RRF answer correctness (3 runs), and the own-repo regression hit rate does
    not drop.
  - Only RRF answers are re-run, to save LLM quota.
  - Gating configs (my call): hybrid RRF (the default) and RRF + rerank. The other configs and
    the library-only slice are re-run and reported, but don't gate. Reason: those two are what
    users run; the others are baselines.

### M5. Demo

- An asciinema recording or GIF under 60 s: `pip install contextcraft-py` →
  `contextcraft index` → `contextcraft ask` with sources, embedded at the top of the README.
  Optionally a second one of the MCP server in Claude Code.
- My calls:
  - **Recorder.** The tool is chosen at plan time after checking what records cleanly on
    Windows 11 (asciinema under WSL, or VHS).
  - **Indexing in the demo.** It uses a repo that is already embedded, so it shows real
    hash reuse at 0 calls; the caption says so.
  - **No secrets.** Keys come from the environment before recording, and nothing prints
    them.

### M6. `docs/DESIGN.md`

- **Architecture diagram.** In Mermaid, which renders on GitHub (my call).
- **Every major trade-off, with the alternatives rejected:**
  - AST chunks vs fixed windows
  - RRF vs learned fusion
  - usage-checked import edges
  - the test-file penalty
  - content-hash reuse
  - atomic indexing and `--embed-limit`
  - ts_rank vs BM25
- **The evaluation method,** and why own-repo scores were inflated, including the
  answer-correctness judge rubric (key facts, fraction stated correctly, 0 on a
  contradiction) and the deterministic "grounded" citation check (owner's requirement).
- **Failure stories and what each taught:**
  - the 0-edge graph
  - the DB wiped on quota errors
  - the 0.4.0 sdist leak
- **Style.** Plain language, no hype, written to become a blog post. Built from this
  document and BENCHMARK.md.

### Later work, not scheduled

From the independent check of 2026-12-22. None of it affects the benchmark.

- **`ask` can wait about 4 minutes** when Gemini's per-minute quota is used up, and very
  token-dense text (3 times the estimate) can still stop an indexing run. Fix: fewer tries for a
  question, and a higher estimate after a 429. (Finding 16.)
- **An invalid setting value gives a traceback.** Fix: catch `ValidationError` at the CLI entry
  point. (Finding 17.)
- **The published package contains tests that need `eval/`**, which it leaves out, so they fail to
  load from the unpacked package. Fix: leave `tests` out of the package, or skip those. (Finding
  21.)

## 7. Schedule (weeks start Monday)

| Week | Dates | Work | Owner's time |
|---|---|---|---|
| 1 | Dec 14-20 | M1a PR; indexing days 1-6 start after merge; M2 PR | – |
| 2 | Dec 21-27 | M1b PR; trusted publisher setup; rc tag test | check the questions, freeze the set |
| 3 | Dec 28-Jan 3 | M1 run (retrieval day 1, LLM 2-3 days) and write-up PR | review results |
| 4 | Jan 4-10 | M3 PR; manual Claude Code check | config check in Cursor |
| 5 | Jan 11-17 | M4 PR; re-embed (1 day); re-run (2 days) | |
| 6 | Jan 18-24 | M5, M6 PRs | record demo, edit DESIGN.md |

Slack: the end-of-year holidays fall in weeks 2-3. If checking the questions slips, the 40-question
floor applies and M1 moves a week; M5 and M6 are the buffer.

## 8. Risks

- **LLM memorisation of FastAPI** inflates answer correctness. The closed-book run measures it,
  and retrieval metrics are unaffected.
- **Duplicate names across `docs_src/`** make "where is X defined" ambiguous. Expected
  locations list every acceptable place under `fastapi/`; the examples themselves don't count.
- **The judge is the same small model as the answerer.** Mitigated by 3 runs, the
  deterministic citation check, and a stated limitation.
- **Tie order depends on chunk UUIDs**, which change on re-index. Ties are rare and the
  raw results are committed; stated as a limitation.
- **The quota is shared with day-to-day use.** The runner is resumable with hard budgets,
  and indexing days avoid run days.
- **The Cohere trial's monthly cap** (1,000 across all endpoints). The budget uses about
  360; check the dashboard before each run.

## 9. Left to the builder

- Exact module layout inside `eval/`, CLI wording, and SQL parameter style.
- Which GitHub Actions versions to use, and the exact MCP SDK API (checked at plan time).
- The demo recording tool (checked on Windows 11).

## 10. Changes to this document

- 2026-12-11: first draft.
- 2026-12-11: approved by the owner, with these changes:
  - "Faithfulness" is replaced by two honestly named metrics: answer correctness (a
    key-fact rubric judged against the owner's 2-4 facts; closed-book is compared on it) and
    grounded (the deterministic citation check).
  - The library-only slice is a filter on the same index.
  - An `--embed-limit` batch is 100 requests.
  - M3 builds the shared module for MCP, and M4 moves the CLI and API onto it.
  - `eval/metrics.py` gets small, documented pure functions plus a walkthrough in the PR.
  - DESIGN.md's evaluation section covers the rubric and the citation check.
  - Accepted calls: symbol hit matching, "full-text (ts_rank)", rc tags to TestPyPI, and the
    len/4 token estimate.
  - Branch workflow: milestone PRs target `next`, and `main` stays at 0.4.1 until the final
    PR. Added: PyPI publishes only from a commit on `main`.
- 2026-12-11 (M1a): empty chunks are not excluded from the progress counts (they get a zero
  vector without an API call, and rank last in vector search); the status percentage is
  floored.
- 2026-12-12 (M2): as-built note; rc tags are not restricted to commits on `next`.
- 2026-12-21 (M1b): **decision change by the owner:** Claude drafts the FastAPI questions and
  their ground truth, and the owner verifies each one, instead of the owner writing them. The set
  is frozen only after every box in `VERIFY.md` is ticked. Also: closed-book gets its own prompt,
  and the schema and the report have their own modules. From the code review: an `exact` slice
  as the control for the library slice; scores are computed by the report, not stored; and
  PROTOCOL.md states that full-text search needs every word of the question in one chunk, so
  `fts` returns nothing for many questions.
- 2026-12-22 (M1b, after an independent check of the harness): folder search is exact by the way
  its query is written; the citation check, the split-function rule and the request budgets are
  stricter; an answer that is empty 3 times is stored and scores 0.
- 2026-12-22: **decision by the owner:** the baseline runs with the code as it is. Fixes for the
  AND-only full-text search and the `hnsw.ef_search` cap become a separate milestone after it (M1c),
  with a re-run on the same frozen set. Both are pre-registered in PROTOCOL.md. The schedule in
  section 7 has no slot for M1c yet.
- 2026-12-22: **decisions by the owner:** only library code under `fastapi/` counts as a hit; the
  shared vector index is measured, pre-registered and added to M1c, not fixed now; findings 16, 17
  and 21 of the independent check are later work. The question set gained the library locations it
  was missing.
- 2026-12-22: **decision by the owner:** expected locations are code that implements the behaviour.
  Documentation doesn't count on its own, so 65 documentation-only places, one error message and one
  helper (fa-013) left the question set. Very long chunks are pre-registered as known issue 5, to be
  fixed in M4.
- 2026-12-22: **decisions by the owner:** M4 also splits long classes, and the prompt builder skips a
  chunk that doesn't fit; M1c raises the reranker's limit per document. All pre-registered in
  PROTOCOL.md, before any benchmark result.
