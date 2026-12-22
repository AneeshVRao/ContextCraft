# Evaluation

Measures how well ContextCraft finds the right code, and how good the answers are.

- **FastAPI benchmark** (`fastapi/`): questions about a repository ContextCraft was not built on.
  The rules, metrics and configurations are in [fastapi/PROTOCOL.md](fastapi/PROTOCOL.md).
- **Own-repo regression** (`own_repo/`): 10 questions about ContextCraft itself, to notice when a
  change makes things worse. Tuning against these is fine.

| File | |
|---|---|
| `bench.py` | runs the searches and answers |
| `metrics.py` | the metrics, each with its formula and a worked example |
| `questions.py` | the question format and the check of the ground truth against the code |
| `report.py` | turns results into the tables of `BENCHMARK.md` |

## Own-repo regression run

Needs Postgres, a Gemini key and a Cohere key. Index first, then:

```bash
python eval/bench.py retrieve --questions eval/own_repo/questions.json --repo contextcraft --out eval/results/DATE-own
python eval/bench.py answer --questions eval/own_repo/questions.json --repo contextcraft --out eval/results/DATE-own
python eval/bench.py report --questions eval/own_repo/questions.json --out eval/results/DATE-own
```

`--configs rrf` limits a run to one configuration, which needs no Cohere key. A run that stops
(budget, daily quota, network) continues when the same command is run again. Every request uses API
quota. `--help` lists the limits: they include retries, and count per command, not per day.

The checkout must be clean, apart from `eval/results/`: the prompt is built from the files on disk.

## Question format

```json
{
  "id": "fa-017",
  "split": "test",
  "type": "how-does-it-work",
  "phrasing": "everyday",
  "question": "…",
  "source": "https://github.com/fastapi/fastapi/discussions/…",
  "expected": [{"file": "fastapi/routing.py", "symbol": "APIRouter.app", "lines": [2981, 3012]}],
  "answer": ["key fact 1", "key fact 2"],
  "notes": ""
}
```

`expected` lists the acceptable locations; `"all_required": true` asks for all of them. `symbol`
is a function, a class, `Class.method` or a module-level name. For a function inside a function,
name the outer one and narrow `lines`. `python eval/bench.py check --corpus PATH` checks every
location against the code, without a database or API calls.

## Changes to the own-repo questions

- **2026-12-22:** `ast_parser.py` is no longer an accepted location for own-002 (the 800-token
  limit): it never mentions the limit, so finding it was a false hit.
- **2026-12-21:** the ground truths became lists of key facts, scored by the answer-correctness
  rubric in the protocol. The Q4 ground truth was wrong and is corrected: `--incremental` compares
  with the last indexed commit, not with `HEAD`. Answer scores are not comparable with the
  "faithful answers" of the 2026-12-10 run in `BENCHMARK.md`.
- **After the 2026-12-10 benchmark:** Q3 asked "How is the git blame cache implemented?", but
  there is no cache: blame runs once per file and is sliced per chunk. Every answer correctly said
  so and the judge failed all 9 of them. It now asks "How is git blame computed for each code
  chunk?". Q3 scores from before this change are not comparable with later runs.
