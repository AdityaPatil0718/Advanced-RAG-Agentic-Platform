"""Retrieval metrics. Precision@K / Recall@K need explicit relevance judgments.

MMS: no definition has been confirmed, so it is registered as *pending* and
returns N/A. Provide the real definition with ``register_metric("MMS", fn)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from src.core.errors import EvaluationError
from src.core.models import MetricResult, MetricStatus

MetricFn = Callable[[Sequence[str], set[str], int], float]


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Relevant documents among the top-k / k."""
    if k <= 0:
        raise EvaluationError("k must be positive")
    hits = sum(1 for cid in list(dict.fromkeys(retrieved))[:k] if cid in relevant)
    return hits / k


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Relevant documents in the top-k / total relevant documents."""
    if k <= 0:
        raise EvaluationError("k must be positive")
    if not relevant:
        raise EvaluationError("Recall@K is undefined without at least one relevant document")
    hits = sum(1 for cid in list(dict.fromkeys(retrieved))[:k] if cid in relevant)
    return hits / len(relevant)


class MetricRegistry:
    def __init__(self) -> None:
        self._fns: dict[str, MetricFn] = {
            "precision": precision_at_k,
            "recall": recall_at_k,
        }
        self._pending: dict[str, str] = {
            "MMS": "MMS has no confirmed definition in the project requirements, so no score is "
                   "computed. Register its definition with register_metric('MMS', fn) once confirmed."
        }

    def register_metric(self, name: str, fn: MetricFn) -> None:
        self._fns[name] = fn
        self._pending.pop(name, None)

    def is_pending(self, name: str) -> bool:
        return name in self._pending

    def compute(self, name: str, retrieved: Sequence[str], relevant: set[str], k: int) -> MetricResult:
        if name in self._pending:
            return MetricResult(
                metric=f"{name}@{k}", score=None, status=MetricStatus.NOT_AVAILABLE,
                explanation=self._pending[name],
            )
        if name not in self._fns:
            raise EvaluationError(f"Unknown metric '{name}'")
        return MetricResult(
            metric=f"{name}@{k}", score=self._fns[name](retrieved, relevant, k), status=MetricStatus.OK
        )


registry = MetricRegistry()
register_metric = registry.register_metric
