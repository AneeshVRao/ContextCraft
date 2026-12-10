# ContextCraft Evaluation Harness

This directory contains a lightweight RAGAS-style evaluation harness to measure the retrieval quality of ContextCraft on its own codebase.

## Metrics Measured

1. **Source Hit Rate**: Does the exact file containing the answer appear in the top-K retrieved chunks?
2. **Faithfulness**: Does the LLM-generated answer accurately reflect the provided "ground truth" (evaluated by an LLM-as-a-judge)?
3. **Latency**: p50 retrieval latency.

## Running the Eval

Make sure your local ContextCraft instance is indexed (`contextcraft index .`).

To evaluate baseline RRF performance (no reranker):
```bash
python eval/run_eval.py
```

To evaluate with the Cohere reranker enabled:
```bash
python eval/run_eval.py --rerank
```

## Changes to the eval set

- **Q3 reworded after the 2026-12-10 benchmark.** It asked "How is the git blame cache implemented?", but there is no cache: blame runs once per file and is sliced per chunk. Every answer correctly said so and the judge failed all 9 of them. It now asks "How is git blame computed for each code chunk?" with a ground truth that describes `get_file_blame` and `get_chunk_blame`. Q3 scores from before this change are not comparable with later runs.

## Adding Test Cases

Open `test_cases.json` and add an object:

```json
{
  "question": "What does the get_pool function do?",
  "expected_sources": ["src/contextcraft/db/connection.py"],
  "ground_truth": "It returns a global asyncpg connection pool, creating it with exponential backoff on the first call."
}
```
