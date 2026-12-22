# ContextCraft — Benchmark Results

Evaluated against ContextCraft's own codebase.

| | |
|---|---|
| Date | 2026-12-10 |
| Commit | `82ea2de` (main, after PR #7) |
| Corpus | 545 chunks (312 from test files), all embedded |
| Embeddings | `gemini-embedding-2` (1536 dimensions) |
| Answer LLM and judge | `gemini-3.5-flash-lite` |
| Reranker | Cohere `rerank-v5.0-pro` |
| Test-chunk penalty | 0.5 (`CONTEXTCRAFT_TEST_CHUNK_PENALTY`) |
| Eval set | 10 hand-curated questions, `eval/test_cases.json` |
| Runs | 3 per configuration (`eval/run_eval.py --runs 3`, unmodified) |

---

## Results

| Configuration | Source hit rate | Faithful answers | P50 | P95 |
|---|---|---|---|---|
| RRF only | **95.0%** | **90.0%** | 3,911 ms | 4,556 ms |
| RRF + rerank¹ | 95.0% | 80.0% | 5,423 ms | 6,917 ms² |
| RRF + rerank + deps¹ | 95.0% | 86.7% | 5,558 ms | 6,343 ms |

Spread across the 3 runs (min–max per run):

| Configuration | Hit rate | Faithful | P50 | P95 |
|---|---|---|---|---|
| RRF only | 95.0–95.0 | 90.0–90.0 | 3,860–4,280 | 4,400–4,614 |
| RRF + rerank | 95.0–95.0 | 80.0–80.0 | 5,370–5,500 | 6,076–8,870² |
| RRF + rerank + deps | 95.0–95.0 | 80.0–90.0 | 5,340–5,910 | 6,316–6,634 |

*Source hit rate: share of questions where an expected source file appears in the
retrieved context (position-agnostic); a question with two expected files and one found
counts as half. Faithful answers: share of answers a second LLM call judged to cover the
ground truth. Latency is retrieval only (query embedding to final ranked list) and
includes the embedder's fixed 3 s pacing sleep; LLM generation is not timed.*

¹ Since `82ea2de` the test-file penalty is applied again after Cohere reranking, as
`contextcraft ask` does. The rerank configurations are therefore not like-for-like with
the May 2026 numbers below.
² One outlier: question 1 of run 1 took 7.97 s. It is the first Cohere call of the
process (the warm-up never calls Cohere), so it most likely pays connection setup.

Retrieval was deterministic: every configuration returned the same top 10 in all 3 runs
(ties aside, e.g. RRF Q10 positions 4–5 swapped).
All the faithfulness spread comes from the answer and judge LLM.

### Compared with May 2026

| Configuration | Metric | May 2026 (3 runs) | Now (3 runs) |
|---|---|---|---|
| RRF only | Hit rate | 80.0% | **95.0%** |
| | Faithful | 73.3% | **90.0%** |
| | P50 | 3,876 ms | 3,911 ms |
| RRF + rerank¹ | Hit rate | 75.0% | **95.0%** |
| | Faithful | 60.0% | **80.0%** |
| | P50 | 5,121 ms | 5,423 ms |
| RRF + rerank + deps¹ | Hit rate | 75.0% | **95.0%** |
| | Faithful | 53.3% | **86.7%** |
| | P50 | 4,993 ms | 5,558 ms |

May used v0.3.0, about 270 chunks, `rerank-english-v3.0` and `gemini-3.1-flash-lite`,
so the comparison shows the direction, not a controlled A/B.

---

## Test files in the top 5

Test chunks used to crowd source code out of the context. Counts are test-file chunks in
the top 5 over all 10 questions (50 slots), before the test-file penalty (one run at
`d9e3ffc`, 494 chunks) and now (identical in all 3 runs):

| Configuration | Before | Now |
|---|---|---|
| RRF only | 15 / 50 | **1 / 50** |
| RRF + rerank | 13 / 50 | **0 / 50** |
| RRF + rerank + deps | 13 / 50 | **0 / 50** |

In the top 10: RRF 34 → 1 of 100, rerank 41 → 2 of 100. The one remaining RRF test chunk
in the top 5 (question 10, rank 2) is a test named after the function it checks.

---

## What changed for the two old misses

- **Q2 "What is the token limit for a single code chunk?"** (expects `config.py` and
  `ast_parser.py`): miss in May, now a **half hit** in every run. Field-group chunks give
  `config.py:max_chunk_tokens` its own small chunk, which ranks first. `ast_parser.py` is
  still not retrieved.
- **Q10 "How are file imports attached to code chunks?"** (expects `ast_parser.py`): miss
  in May, now a **hit** in every run. Import attachment is its own documented function,
  `_chunk_imports`, which ranks first; dependency expansion is no longer needed for it.

## Remaining failures

- **Q3** failed faithfulness in all 9 answers although `blame.py` was retrieved: it asked
  how "the git blame cache" works, and there is no cache. The answers said so correctly.
  Q3 has since been reworded (see `eval/README.md`), so later Q3 scores are not comparable.
- Q5 (rerank, 2 of 3 failed): the answer describes `BaseReranker` but does not name
  `CohereReranker`, although it is at rank 3.
- Q1 (rerank, 1 of 3) and Q4 (rerank + deps, 1 of 3): single judge flips.
- Dependency expansion now fires on all 10 questions (1–7 dependency chunks each) but
  changes no hit, since every hit is already in the top 10.

**Default stays RRF only.** All three configurations reach the same 95% hit rate, and
RRF alone has the best faithfulness at about 1.6 s lower P50.

---

## Limitations

- **10 questions.** One question is 10 percentage points (a half hit is 5), so small
  differences between configurations are noise. 95% leaves no room to show whether
  reranking or dependency expansion helps; that needs a larger corpus or a harder set.
- **LLM-judge variance.** Faithfulness is judged by `gemini-3.5-flash-lite`, the same
  small model that writes the answers. Retrieval was identical across runs, yet
  faithfulness for rerank + deps ranged from 80% to 90%.
- **Rerank configurations are not like-for-like with May.** The penalty is now
  re-applied after reranking, and the reranker, LLM and corpus all changed.
- **Self-evaluation.** The corpus is ContextCraft's own code, and the ground truth was
  written by its author.
- **One wrong premise at the time of the run** (Q3, see above).
- Latency includes a fixed 3 s pacing sleep in the Gemini embedder, so absolute numbers
  overstate the search itself.

---

## FastAPI benchmark (no results yet)

A larger benchmark on code this project was not built on: 60 questions about FastAPI 0.167.0. The
method and rules are in `eval/fastapi/PROTOCOL.md`.

> Questions drafted by Claude (Claude Code) from real FastAPI GitHub threads; ground truth verified
> line by line by the author.

The author's check is pending (`eval/fastapi/VERIFY.md`), and nothing is run before it is done. 44
of the questions come from GitHub threads; the other 16 are Claude's own.

Limitations known before the run:

- **Only library code under `fastapi/` counts as a hit.** The index also holds FastAPI's tests and
  doc examples. One that answers a question is still a miss, because the questions ask how the
  library itself works, and because nobody could list every test and example that answers one. So
  the retrieval scores are stricter than what a user would call useful. Answer correctness doesn't
  depend on this.
- **Documentation inside the library doesn't count either.** An expected location is code that
  implements the behaviour. A docstring or the description of a parameter that answers the question
  is a miss, which can understate retrieval. One question (fa-060) lists a docstring, because no code
  states that fact.
- **Five known issues are left as they are for the first run,** in search, the parser and the
  handling of very long chunks. They are pre-registered in the protocol, with a re-run planned after
  the search fixes and another after long functions and classes are split.

---

## Reproducing

These numbers are for commit `82ea2de`. Later commits change some chunks (field-group
indentation) and reword Q3, so a run on a later commit will differ; check out `82ea2de`
to reproduce them exactly. `eval/run_eval.py` and `eval/test_cases.json` have since been
replaced by `eval/bench.py` and `eval/own_repo/questions.json` (see `eval/README.md`).

```bash
cp .env.example .env    # set CONTEXTCRAFT_GEMINI_API_KEY and CONTEXTCRAFT_COHERE_API_KEY
docker compose -f docker/docker-compose.yml up -d postgres
contextcraft index .
python eval/run_eval.py --runs 3
python eval/run_eval.py --rerank --runs 3
python eval/run_eval.py --rerank --deps --runs 3
```

The run above used 93 embedding requests (31 per configuration, including warm-up),
181 LLM requests and 60 Cohere requests. On the Gemini free tier, the embedding requests
count against the 1,000-per-day quota.
