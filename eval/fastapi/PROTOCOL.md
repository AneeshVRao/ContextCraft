# FastAPI benchmark protocol

What is measured, how, and the rules that keep the result honest. The code is in
[`eval/`](../README.md).

**Status: not frozen.** No configuration has been run on this question set.

| | |
|---|---|
| Frozen on | not yet |
| Freeze commit | not yet |

> Questions drafted by Claude (Claude Code) from real FastAPI GitHub threads; ground truth verified
> line by line by the author.

The second half of that sentence is **pending**: it holds once every box in [`VERIFY.md`](VERIFY.md)
is ticked. 44 of the 60 questions come from GitHub threads; the other 16 are Claude's own.

## Corpus

- FastAPI 0.167.0, commit `db70c3c1a3369c2a0ae26ceb92239abaf305e17b`, from a full clone.
- Everything ContextCraft indexes by default, including FastAPI's tests and doc examples. They
  are realistic distractors, and never count as a hit (see [below](#what-counts-as-a-hit)).
- Every search runs on three slices of the same index:
  - `full`: the product's search. All headline numbers come from here.
  - `library`: only files under `fastapi/`. Searching one folder needs an exact scan instead of
    the approximate vector index.
  - `exact`: everything again, with that same exact scan.

  `library` against `exact` shows what the distractors cost. `exact` against `full` shows what the
  approximate index costs. `library` against `full` mixes the two. The report gives both paired
  differences. If an exact or library-only search returns fewer chunks than it must, the run stops
  with an error: that is a fault, not a miss.
- Postgres plans every search for its own question (`plan_cache_mode = force_custom_plan`), as it
  does for `contextcraft ask`, which is a new process each time. On a connection that stays open
  it may switch to a shared plan after 5 searches, which can be an exact scan.

The runner refuses to start if the index or the checkout is at another commit, if the checkout has
edited or untracked files, or if the repo is not fully embedded. `meta.json` in each results folder records the chunk count, the models, the
settings and the ContextCraft commit.

## Questions

60 questions, all in the `test` split.

| Type | Questions | everyday | code-terms |
|---|---|---|---|
| where-is-it-defined | 7 | 3 | 4 |
| how-does-it-work | 25 | 17 | 8 |
| why-does-it-do-this | 14 | 6 | 8 |
| what-calls-it | 7 | 0 | 7 |
| multi-hop | 7 | 2 | 5 |
| **Total** | **60** | **28** | **32** |

- **Who writes them:** Claude (Claude Code) drafts each question, its expected locations and its
  key facts. The author then checks each one against the code, using a checklist (`VERIFY.md`).
- **Sources:** at least 40 come from real FastAPI GitHub issues and discussions, with the URL
  stored. They are paraphrased but keep the asker's vocabulary; code names the asker didn't use
  are not added. The rest are marked `own`.
- **Types:** where-is-it-defined, how-does-it-work, what-calls-it, why-does-it-do-this,
  multi-hop.
- **Phrasing:** at least 30% `everyday`, with no code identifiers. The others are `code-terms`.
- **Ground truth:** found only by reading the code at the pinned commit and with grep. Never with
  ContextCraft, Gemini, Cohere or another retrieval tool.
- **Skipped threads:** those whose answer isn't clearly in `fastapi/` at that commit, or is about
  Starlette or Pydantic internals.

Each question lists its expected locations (file, symbol, line range) and 2-4 key facts. The facts
cover only what the question asks, so a complete answer can score 1. Any
expected location is enough, unless the question is marked `all_required`.

## What counts as a hit

**Only library code, the files under `fastapi/`, counts.** A doc example or a test is a miss, even
when it answers the question.

- **Why:** the questions ask how FastAPI itself works, and that is decided in the library. A test
  or an example shows what happens, not where or why. There are also far too many of them to check
  by hand, so a list of the ones that answer would never be complete, and a gap in it would look
  like a miss.
- **What it costs:** the retrieval scores are lower than what a user would call useful, and
  `library` against `exact` counts a chunk that pushes library code down as a distractor even if it
  answers the question. Correct is not affected: it scores the answer, wherever it came from.

**Inside `fastapi/`, an expected location is code that implements what the question asks about.**

- **Documentation doesn't count on its own:** no docstring, no `Doc()` text of a parameter, no error
  message that only describes the behaviour. The reason is the one for doc examples: it says what
  happens, not where or why.
- A place with both code and documentation is listed for its code. The default value of a parameter
  is code, but it is listed only where the value is the answer (fa-002).
- A helper that no key fact is about is not listed, such as the function that builds the cache key
  in fa-013.
- **Exception:** if no code implements a key fact and only documentation states it, one such place
  is listed. That is so for fa-060: only the docstring and the deprecation message of
  `ORJSONResponse` say why it is deprecated. In fa-044 and fa-045 the reason is in a comment inside
  the code that is listed anyway.

**This rule can understate retrieval.** A search that finds the documentation of the right parameter
has found something a user could use, and it still scores as a miss. It matters most for fa-016,
fa-027 and fa-037, whose answers are also in the parameter docs of the app, the router and every
route method (58 places, all misses).

`FastAPI.__init__` is one chunk of almost 1,000 lines, so finding it says little about finding the
right lines. It still counts for fa-017 and fa-036, and fa-051 needs it.

A retrieved chunk matches an expected location when the file is the same and:

- **function, method or class:** the qualified name (`Class.method`) is the same and the lines
  overlap;
- **a piece of a split function or class:** the same, so only the piece with the expected lines counts;
- **a group of fields of a class:** the class is expected and the lines overlap;
- **module-level code:** the lines overlap.
- **A method without its class:** in files the parser can't read fully, methods are stored without
  their class. Then the method name and overlapping lines are enough.

Line overlap alone is not enough for named code: a chunk of a whole class would then "hit" every
question about its methods.

## Configurations

| Name | Search |
|---|---|
| `fts` | full-text only: Postgres `ts_rank` with the `english` configuration. This is **not BM25**, and a chunk only matches if it contains **every** word of the question (except stop words) |
| `vector` | embeddings only |
| `rrf` | both, merged with reciprocal rank fusion. The product's default without a Cohere key (with one, `ask` reranks), and the baseline here |
| `rerank` | the top 20 of `rrf`, reordered by Cohere, top 10 kept |
| `rerank_deps` | `rerank`, plus the code those chunks depend on |
| `closed_book` | no search and no code: what the model remembers of FastAPI |

- They run the product's own SQL, prompt and context builder. The halved score for test files
  (`CONTEXTCRAFT_TEST_CHUNK_PENALTY`) applies to `fts` and `vector` too, so the configurations
  differ only in the search itself.
- The answerer and the judge are both `gemini-3.5-flash-lite`.
- `closed_book` has its own one-line prompt (`CLOSED_BOOK_PROMPT` in `bench.py`). The product
  prompt says to use only the provided code, so without code it would measure refusals.

## Metrics

Definitions with worked examples are in [`metrics.py`](../metrics.py).

| Metric | Meaning |
|---|---|
| hit@5, hit@10 | an expected location is in the first 5 or 10 chunks (all of them for `all_required`) |
| MRR@10 | 1 / rank of the first match, 0 if there is none in the top 10 |
| Context hit | a match anywhere in the code given to the model, dependencies included |
| Correct | key facts the answer states correctly / all key facts; 0 if it contradicts one |
| Grounded | the answer cites a file from its context, no file outside it, and only lines the model was shown. No LLM involved |
| Both | Correct × Grounded |
| p50, p95 | time for search, reranking and expansion. Embedding the question is reported apart |

`rerank_deps` adds its chunks after position 10, so its hit@k and MRR always equal those of
`rerank`. Context hit is the number to compare there.

### Grounded

The check reads file names, and line numbers in the usual forms: `a.py:12-14`, `a.py#L12`,
`a.py (12-14)`, `line 12`, `lines 12-14 and 40`, `L12-L14`. Lines belong to the nearest file named
before them, also on an earlier line of the answer; `lines 12-14 of a.py` belong to `a.py`. If that
nearest file is a bare name on an earlier line of the answer, the lines may instead belong to the
last path with a folder before them.

- **A bare file name is not a citation:** a name with no folder and no line number, such as
  `main.py`, neither helps nor hurts. It is often only an example ("save this as `main.py`"). A
  path with a folder, or any name with a line number in one of the forms above, is a citation.
- At least one file must be cited by its full path. After that, `io.py:12` may stand for
  `toylib/io.py:12`.
- The lines shown are those of the chunks in the prompt plus the few lines the product adds around
  each one.
- Citing a code file or a `.md`, `.rst`, `.toml`, `.cfg` or `.ini` file outside the context makes
  the answer ungrounded.
- Not read as files: web addresses, `.json`, `.yaml` and `.html` names (often URL paths, such as
  `/openapi.json`), and `.js` names without a folder (`Node.js`).
- Not read as lines: a number in another form (`a.py, 12`), a last number in a list that is
  followed by a word (`lines 12 and 40 show`), and lines before the first file name in the answer,
  unless that name is on the same line of text.

### Empty answers

Gemini sometimes blocks a reply, which then has no text. The question is asked up to 3 times; after
that the answer is stored as empty and scores 0 on every answer metric. The report counts them.

### Judge prompt

The judge gets the question, the numbered key facts and the answer, with this system prompt:

```text
You grade an answer to a question about a codebase against a list of key facts.

For each key fact, decide whether the ANSWER states it correctly. Different wording is fine;
a fact that is missing, vague or only partly stated is false.
Then decide whether the ANSWER contradicts any key fact. Leaving a fact out is not a
contradiction, and neither is extra detail.

Reply with only this JSON, with one true/false per key fact, in order:
{"facts": [true, false], "contradicts": false}
```

### Missing verdicts

A reply in any other form is unusable. The judge gets 3 tries on the same answer. (A run stopped
between them starts that question over, with a new answer.) After the third:

- The run is stored without a verdict. Its correctness is missing, not 0, because the fault is the
  judge's and not the answer's. Correct and Both are averaged over the question's other runs.
- If a configuration has no verdict for any run of a question, that question is left out of Correct
  and Both for **every** configuration, so that all are compared on the same questions.
- Grounded needs no judge, so it keeps every run.
- The report counts the missing verdicts and names the questions left out.

## Statistics

- Every score is per question. The answer metrics are averaged over 3 runs first (over fewer if a
  verdict is missing).
- Intervals are 95% percentile bootstrap intervals: 10,000 resamples of the questions, fixed seed.
- Each configuration is compared with `rrf` by a **paired** bootstrap of the per-question
  differences. A difference counts only if its interval excludes 0.
- Results by question type and phrasing are descriptive: the groups are small.

## Rules

1. **Freeze first.** The set is frozen once the author has ticked every box in `VERIFY.md` and
   this file and the questions are merged. The runner refuses the set unless every question has a
   ticked line there that shows exactly what `questions.json` says now. The freeze commit is quoted in `BENCHMARK.md`.
2. **Never tune against this set.** If a question's failure leads to a code change, it moves from
   the `test` split to `dev` and is logged below. Headline numbers use `test` only.
3. **Corrections after the freeze** (a wrong line or fact) are logged below too, and every
   configuration is scored again.
4. **Raw results are committed** in `eval/results/<date>/`, one JSON line per question.

### Log

| Date | Question | Change | Reason |
|---|---|---|---|
| | | none so far | |

One thing was looked at before the freeze, on 2026-12-22, after the questions were written: how many
chunks contain every word of a question, which is what `fts` needs. It is none for 43 of the 60. No
search was run and no ranking was seen, and no question was changed because of it.

## Known issues, pre-registered

Known on 2026-12-22, before any configuration was run on these questions:

1. **Full-text search needs every word of the question in one chunk.** The product builds the
   query with `plainto_tsquery`, which joins the words with AND. It returns nothing for 43 of
   these 60 questions and for 9 of the 10 own-repo questions. For those, `rrf` is the same as
   `vector`, so hybrid search is close to vector-only. The report counts them. Beating `fts` here
   says little about beating a good keyword search.
2. **Vector search can return fewer than the 60 candidates it asks for.** pgvector's
   `hnsw.ef_search` is at its default, 40, which caps a search at 40 distinct vectors. Chunks with
   identical code share a vector, so the number of chunks varies. A rebuilt index can return slightly different candidates, so a
   small before/after difference in `full` can come from that; `exact` doesn't have this problem.
3. **fa-009 and fa-042 can't score a hit.** The library code that answers them is in no stored
   chunk: the parser fails on one file and skips `try:` blocks in the other. Test chunks do answer
   fa-009, for example the two in `tests/test_security_http_bearer.py`, lines 26-37, but tests don't
   count. Both
   questions stay in the set, because the product can't find that library code for a user either.
4. **All repositories share one vector index, and the filter on the repository comes after it.**
   The index picks its nearest vectors from the whole database. Those of other repositories are
   then dropped, not replaced. Measured on 2026-12-22 with the default search, stored vectors as
   queries, and 60 results asked for:

   | Repository (embedded chunks) | Queries from | Results: min / median / max | No result at all |
   |---|---|---|---|
   | FastAPI (2,806 of 7,015) | its own chunks | 15 / 48 / 60 | 0% |
   | FastAPI (2,806 of 7,015) | other repositories | 0 / 1 / 60 | 45% |
   | two small ones (550 and 99) | either | 60 / 60 / 60 | 0% |
   | the smallest (25) | either | all 25 | 0% |

   So it is the big repository that runs short, not the small ones: Postgres scans a small
   repository exactly and leaves the index alone. That depends on its estimate of the cost. In a
   copy of the database, a repository with 2,000 embedded chunks was still scanned exactly, but a
   partly embedded one (356 of about 4,600) used the index and got a median of 8.

   For this benchmark the effect is smaller. With FastAPI alone in the index, its own queries still
   got only 40 / 50 / 60, so most of its shortfall is issue 2. The benchmark needs FastAPI fully
   embedded; a copy with made-up vectors for the missing chunks gave much the same: 36 / 44 / 60 for
   its own queries, 0 / 5 / 60 for the others. Real questions may differ: code vectors stood in for
   them in all of this.
5. **Very long chunks are cut or left out.** The parser splits no function by size, and stores a
   class whole besides its methods. Measured on 2026-12-22 on the stored chunks. Gemini's and
   Cohere's tokenizers were not at hand, so the sizes are from two GPT tokenizers, which differ by
   about 1% here:

   | Chunk in `fastapi/` | Tokens | Embedding (limit 8,192) | Reranker (4,096 by default in v2) | Prompt (budget 20,000) |
   |---|---|---|---|---|
   | class `FastAPI`, 5,077 lines | about 37,000 | cut to the first fifth or so | over | never fits |
   | class `APIRouter`, 4,582 lines | about 34,000 | cut to the first quarter or so | over | never fits |
   | `FastAPI.__init__`, 988 lines | about 7,200 | probably fits, but it is close | over | fits if it comes early |

   - **Embedding:** `gemini-embedding-2` drops what is over its limit without an error, according to
     its docs. Both classes do have a stored vector.
   - **Reranker:** how much it reads of a long chunk is not known. The product calls Cohere's older
     v1 API, whose docs state no token limit per document and disagree on how many pieces of a
     document it scores. In the v2 API a document is cut at 4,096 tokens by default
     (`max_tokens_per_doc`). With such a cut, the reranker would never see the lines listed for
     fa-017, fa-036 and fa-051: in `FastAPI.__init__` they start after token 6,900. The 4,096 is not
     the model's limit. `rerank-v5.0-pro` has a context of 32,768 tokens for the question and one
     document together.
   - **Prompt:** a chunk is never cut there. The first one that doesn't fit is left out, **together
     with every chunk ranked after it**. If the class `FastAPI` or `APIRouter` is ranked first, the
     model gets no code at all. The prompt counts characters / 4, line numbers included, which
     makes `FastAPI.__init__` 11,197 of the 20,000: it is left out if the chunks before it use more
     than 8,803.
   - Hit and MRR don't show what is left out of the prompt. Context hit does.

**Plan:** the baseline runs with the code as it is. Fixes for 1, 2 and 4 are a separate milestone
after it (M1c in the design doc), followed by a re-run on the same frozen set. They were decided
before any result, so rule 2 doesn't move questions to `dev` for them. Fix 1 needs real OR
matching: `websearch_to_tsquery` also joins words with AND by default. The candidate for 2 and 4 is
pgvector's iterative scan, which goes on searching when the filter leaves too few rows, up to a
limit.
Issue 3 is not part of it. Issue 5 is fixed in two steps:

- **M1c:** the reranker is called through Cohere's v2 API with `max_tokens_per_doc` at 32,000. That
  leaves 768 tokens of the model's context for the question. The two whole classes are still too long
  for it.
- **M4 (below):** long functions and classes are split, and the prompt skips a chunk that doesn't fit.

**Keep the database as it is until the re-run is done:** pgvector 0.8.2, and the same other
repositories. pgvector 1.0 turns iterative scans on by default, and the Docker image tag
(`pgvector/pgvector:pg16`) isn't tied to a version, so pulling it could change the search between
two runs. `meta.json` doesn't record the pgvector version.

## Planned before any result (M4)

Three changes, all planned before any result existed, so they are not tuning against this set:

- **Functions** over `max_chunk_tokens` are split into parts (planned on 2026-12-11).
- **Classes** over it are split too, so that no chunk holds a whole long class (2026-12-22).
- **The prompt builder skips a chunk that doesn't fit** and goes on with the next one, instead of
  dropping everything ranked after it (2026-12-22).

They are measured together, so the re-run doesn't show what each one does. M4 passes if, on the
`test` split over the full corpus:

- for `rrf` and `rerank`, the 95% interval of (after − before) is not entirely below 0 for
  hit@5, hit@10 and MRR@10;
- the same holds for Correct with `rrf` (3 runs);
- the hit rate on ContextCraft's own 10 questions does not drop.

## Running it

```bash
python eval/bench.py check --corpus ../eval-corpora/fastapi        # free: checks the ground truth
python eval/bench.py retrieve --repo fastapi --out eval/results/DATE
python eval/bench.py answer --repo fastapi --out eval/results/DATE
python eval/bench.py report --out eval/results/DATE
```

The results hold the answers and verdicts, not scores: `report` computes every score, so a fixed
metric applies to all runs. It refuses results made with other questions.

`retrieve` and `answer` use API quota. They stop at a request budget (`--max-embed`,
`--max-rerank`, `--max-llm`) and continue where they stopped when the same command is run again.

- **Every request counts, retries included**, also those the SDKs make by themselves.
- **A budget is per command, not per day.** Running the same command again starts a new count, so
  three runs with `--max-llm 480` can send 1,440 requests. Check the provider's dashboard before
  you continue on the same day.
- With 60 questions, a full run needs 60 embedding, up to 180 rerank and 1,440 LLM requests, plus
  retries, repeated empty answers and unusable verdicts.

## Known limits

- The five "Known issues, pre-registered" above.
- Only code in the library counts as a hit, so a test, a doc example or the documentation of a
  parameter that answers a question is a miss.
- One repository, and ground truth drafted by one model and checked by one person.
- The model has probably seen FastAPI in training. `closed_book` shows how much that is worth.
- The judge is the same small model as the answerer.
- Chunks with equal scores are ordered by an id that changes when the repo is indexed again.
