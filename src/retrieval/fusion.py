"""Result fusion: Reciprocal Rank Fusion (default) and weighted score fusion."""

from __future__ import annotations

from src.core.models import ChunkResult


def _merge_into(target: ChunkResult, other: ChunkResult) -> None:
    if other.dense_score is not None:
        target.dense_score = max(target.dense_score or float("-inf"), other.dense_score)
    if other.sparse_score is not None:
        target.sparse_score = max(target.sparse_score or float("-inf"), other.sparse_score)
    for m in other.retrieval_methods:
        if m not in target.retrieval_methods:
            target.retrieval_methods.append(m)


def reciprocal_rank_fusion(
    rankings: dict[str, list[ChunkResult]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[ChunkResult]:
    """RRF: score(d) = sum over lists of w_list / (k + rank_list(d)), rank starting at 1.

    Deduplicates by chunk id; per-method scores are preserved in
    ``dense_score`` / ``sparse_score`` and the fused value is ``fusion_score``.
    """
    fused: dict[str, ChunkResult] = {}
    totals: dict[str, float] = {}
    for name, results in rankings.items():
        w = (weights or {}).get(name, 1.0)
        seen_in_list: set[str] = set()
        for rank, r in enumerate(results, start=1):
            cid = r.chunk.id
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)
            if cid not in fused:
                fused[cid] = r.model_copy(deep=True)
                totals[cid] = 0.0
            else:
                _merge_into(fused[cid], r)
            totals[cid] += w / (k + rank)
    out = []
    for cid, res in fused.items():
        res.fusion_score = totals[cid]
        res.score = totals[cid]
        out.append(res)
    out.sort(key=lambda r: (-r.score, r.chunk.id))
    return out


def weighted_fusion(
    rankings: dict[str, list[ChunkResult]], weights: dict[str, float]
) -> list[ChunkResult]:
    """Min-max normalise each list's scores to [0, 1], then take the weighted sum."""
    fused: dict[str, ChunkResult] = {}
    totals: dict[str, float] = {}
    for name, results in rankings.items():
        if not results:
            continue
        scores = [r.score for r in results]
        lo, hi = min(scores), max(scores)
        span = hi - lo
        w = weights.get(name, 1.0)
        for r in results:
            norm = (r.score - lo) / span if span > 0 else 1.0
            cid = r.chunk.id
            if cid not in fused:
                fused[cid] = r.model_copy(deep=True)
                totals[cid] = 0.0
            else:
                _merge_into(fused[cid], r)
            totals[cid] += w * norm
    out = []
    for cid, res in fused.items():
        res.fusion_score = totals[cid]
        res.score = totals[cid]
        out.append(res)
    out.sort(key=lambda r: (-r.score, r.chunk.id))
    return out
