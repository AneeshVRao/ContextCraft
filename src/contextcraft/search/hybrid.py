"""Reciprocal Rank Fusion (RRF) hybrid search.

Combines vector search and BM25 full-text search results using RRF:
    score = Σ  1 / (k + rank)
where k = 60 (standard RRF constant).

Can also execute the fused query entirely in SQL for maximum efficiency.
"""

from __future__ import annotations

import logging
from typing import Any, Literal
from uuid import UUID

from contextcraft.config import settings
from contextcraft.db.chunks_repo import _row_to_chunk
from contextcraft.db.connection import get_pool
from contextcraft.models import SearchResult

logger = logging.getLogger(__name__)

RRF_K = 60  # Standard RRF constant

# Both arms fused (the product), or one arm alone (baselines for the eval).
SearchMode = Literal["hybrid", "vector", "fts"]


async def _search_one_repo(
    query_embedding: list[float],
    query_text: str,
    repo_id: UUID,
    top_k: int = 10,
    test_penalty: float = 1.0,
    mode: SearchMode = "hybrid",
    path_prefix: str | None = None,
) -> list[SearchResult]:
    """Execute the full RRF query in a single SQL statement for one repo.

    Test-file chunks (``is_test``) get their RRF score multiplied by *test_penalty*.
    *mode* drops one arm; *path_prefix* keeps only chunks whose path starts with it.
    """
    pool = await get_pool()
    vec_str = "[" + ",".join(str(v) for v in query_embedding) + "]"

    # Fixed fragments only, empty by default so the product's query stays as it is.
    in_folder = "" if path_prefix is None else "AND starts_with(file_path, $6)"
    vector_filter = in_folder if mode != "fts" else "AND FALSE"
    fts_filter = in_folder if mode != "vector" else "AND FALSE"
    distance = "embedding <=> $1::vector"
    if path_prefix is not None:
        # The HNSW index caps a search at hnsw.ef_search (40) distinct vectors and only then
        # applies the filters, so a folder could come back nearly empty. An index can only
        # serve the exact expression it was built for: "+ 0" makes this an exact scan.
        distance = f"({distance}) + 0"

    sql = f"""
        WITH vector_results AS (
            SELECT id,
                   ROW_NUMBER() OVER (
                       ORDER BY {distance}
                   ) AS rank
            FROM code_chunks
            WHERE repo_id = $2
              AND embedding IS NOT NULL
              {vector_filter}
            ORDER BY {distance}
            LIMIT 60
        ),
        bm25_results AS (
            SELECT id,
                   ROW_NUMBER() OVER (
                       ORDER BY ts_rank(
                           to_tsvector('english', content),
                           plainto_tsquery('english', $3)
                       ) DESC
                   ) AS rank
            FROM code_chunks
            WHERE repo_id = $2
              AND to_tsvector('english', content)
                  @@ plainto_tsquery('english', $3)
              {fts_filter}
            ORDER BY rank
            LIMIT 60
        ),
        rrf AS (
            SELECT COALESCE(v.id, b.id) AS id,
                   COALESCE(1.0 / (60 + v.rank), 0)
                   + COALESCE(1.0 / (60 + b.rank), 0) AS rrf_score
            FROM vector_results v
            FULL OUTER JOIN bm25_results b ON v.id = b.id
        ),
        weighted AS (
            SELECT cc.*,
                   r.rrf_score * CASE WHEN cc.is_test THEN $5::float8 ELSE 1 END AS score
            FROM rrf r
            JOIN code_chunks cc ON cc.id = r.id
        )
        SELECT * FROM weighted
        ORDER BY score DESC, id ASC
        LIMIT $4
        """
    args: list[Any] = [vec_str, repo_id, query_text, top_k, test_penalty]
    if path_prefix is not None:
        args.append(path_prefix)
    rows = await pool.fetch(sql, *args)

    results: list[SearchResult] = []
    for rank_idx, row in enumerate(rows, start=1):
        chunk = _row_to_chunk(row)
        results.append(
            SearchResult(
                chunk=chunk,
                score=float(row["score"]),
                rank=rank_idx,
            )
        )
    return results


def down_weight_tests(
    results: list[SearchResult], include_tests: bool = False
) -> list[SearchResult]:
    """Re-apply the test-file penalty to scores from another ranker (the Cohere reranker
    re-sorts by its own relevance score, which would undo the RRF penalty)."""
    if include_tests:
        return results
    for sr in results:
        if sr.chunk.is_test:
            sr.score *= settings.test_chunk_penalty
    results.sort(key=lambda sr: sr.score, reverse=True)
    for i, sr in enumerate(results, start=1):
        sr.rank = i
    return results


async def hybrid_search(
    query_embedding: list[float],
    query_text: str,
    repo_ids: list[UUID],
    top_k: int = 10,
    include_tests: bool = False,
    mode: SearchMode = "hybrid",
    path_prefix: str | None = None,
) -> list[SearchResult]:
    """Run hybrid vector + BM25 search with per-repo RRF fusion.

    Computes RRF scores independently within each repo to prevent large repos
    from dominating the rank positions, then merges the per-repo top-K lists.

    Parameters
    ----------
    query_embedding:
        Embedding vector for the query.
    query_text:
        Raw query text for full-text search.
    repo_ids:
        List of repositories to search across.
    top_k:
        Number of final results to return.
    include_tests:
        Rank test-file chunks like any other instead of applying
        ``settings.test_chunk_penalty``.
    mode:
        ``"vector"`` or ``"fts"`` ranks by that arm alone; ``"hybrid"`` fuses both.
    path_prefix:
        Search only files whose path starts with this (e.g. ``"src/"``), exactly
        rather than through the approximate vector index.

    Returns
    -------
    list[SearchResult]
        Ranked chunks merged across repos.
    """
    if not repo_ids:
        return []

    # Fetch RRF-ranked results for each repo independently
    all_results: list[SearchResult] = []
    for repo_id in repo_ids:
        repo_results = await _search_one_repo(
            query_embedding=query_embedding,
            query_text=query_text,
            repo_id=repo_id,
            top_k=top_k,  # fetch full top_k per repo so we have enough candidates
            test_penalty=1.0 if include_tests else settings.test_chunk_penalty,
            mode=mode,
            path_prefix=path_prefix,
        )
        all_results.extend(repo_results)

    # Sort merged results by RRF score descending
    all_results.sort(key=lambda sr: sr.score, reverse=True)

    # Take global top K and reassign ranks
    final_results = all_results[:top_k]
    for i, sr in enumerate(final_results, start=1):
        sr.rank = i

    logger.info(
        "Hybrid search returned %d cross-repo results (query: '%s…')",
        len(final_results),
        query_text[:50],
    )
    return final_results
