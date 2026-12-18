"""Retrieval evaluation against explicit relevance judgments, with strategy comparison."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
import uuid
from collections.abc import Callable
from datetime import datetime
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from src.config.app_config import RetrievalConfig, VectorStoreConfig
from src.core.errors import EvaluationError
from src.core.interfaces import LLMClient
from src.core.models import Chunk, MetricResult, MetricStatus
from src.evaluation.metrics import MetricRegistry, registry
from src.monitoring.logger import logger
from src.retrieval.pipeline import RetrievalPipeline
from src.vector_store.base import VectorStore
from src.vector_store.faiss_store import FaissVectorStore

DEFAULT_KS = (1, 3, 5, 10)


class LabelSource(str, Enum):
    GROUND_TRUTH = "ground_truth"  # user-provided dataset
    MANUAL = "manual"  # labelled in the UI
    LLM_ESTIMATED = "llm_estimated"  # LLM judge: an estimate, not ground truth


class PageRef(BaseModel):
    source: str
    page: int


class EvalQuery(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    question: str
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    relevant_documents: list[str] = Field(default_factory=list)  # file names: all their chunks
    relevant_pages: list[PageRef] = Field(default_factory=list)  # all chunks on these pages
    relevant_substrings: list[str] = Field(default_factory=list)  # chunks containing any
    reference_answer: str | None = None

    def has_labels(self) -> bool:
        return bool(self.relevant_chunk_ids or self.relevant_documents
                    or self.relevant_pages or self.relevant_substrings)


class EvalDataset(BaseModel):
    name: str = "dataset"
    label_source: LabelSource = LabelSource.GROUND_TRUTH
    queries: list[EvalQuery]

    def fingerprint(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]

    @classmethod
    def load(cls, path: Path) -> EvalDataset:
        return cls.model_validate(json.loads(Path(path).read_text("utf-8")))

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.model_dump_json(indent=2), "utf-8")


def resolve_relevant(q: EvalQuery, chunks: list[Chunk]) -> tuple[set[str], list[str]]:
    """Expand a query's labels to concrete chunk ids; returns (ids, warnings)."""
    by_id = {c.id: c for c in chunks}
    relevant: set[str] = set()
    warnings: list[str] = []
    for cid in q.relevant_chunk_ids:
        if cid in by_id:
            relevant.add(cid)
        else:
            warnings.append(f"labelled chunk '{cid}' is not in the current index")
    docs = set(q.relevant_documents)
    pages = {(p.source, p.page) for p in q.relevant_pages}
    subs = [s.lower() for s in q.relevant_substrings]
    for c in chunks:
        span = range(c.page_num, (c.page_end or c.page_num) + 1)
        if (c.source in docs
                or any((c.source, p) in pages for p in span)
                or (subs and any(s in c.text.lower() for s in subs))):
            relevant.add(c.id)
    return relevant, warnings


class StrategySpec(BaseModel):
    name: str
    retrieval: RetrievalConfig
    faiss_index: VectorStoreConfig | None = None  # benchmark a different FAISS index


class QueryEval(BaseModel):
    query_id: str
    question: str
    retrieved_ids: list[str]
    relevant_count: int
    precision: dict[int, float] = Field(default_factory=dict)
    recall: dict[int, float] = Field(default_factory=dict)
    latency_ms: float = 0.0
    skipped_reason: str = ""


class StrategyResult(BaseModel):
    name: str
    precision: dict[int, float] = Field(default_factory=dict)  # mean over queries
    recall: dict[int, float] = Field(default_factory=dict)
    mms: MetricResult
    mean_latency_ms: float = 0.0
    mean_retrieved: float = 0.0
    index_note: str = ""
    queries: list[QueryEval] = Field(default_factory=list)


class EvalRun(BaseModel):
    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    timestamp: datetime = Field(default_factory=datetime.now)
    dataset: str
    dataset_fingerprint: str
    label_source: LabelSource
    estimated: bool = False  # True when labels come from an LLM judge
    ks: list[int]
    store_version: str
    results: list[StrategyResult]
    warnings: list[str] = Field(default_factory=list)


class EvalHistory:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, run: EvalRun) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(run.model_dump_json() + "\n")

    def load(self) -> list[EvalRun]:
        if not self.path.exists():
            return []
        runs = []
        for line in self.path.read_text("utf-8").splitlines():
            if line.strip():
                try:
                    runs.append(EvalRun.model_validate_json(line))
                except ValueError:
                    logger.warning("Skipping unreadable evaluation history line")
        return runs

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)


JUDGE_PROMPT = (
    "You judge whether passages are relevant to a question (they contain information that helps "
    'answer it). Return ONLY JSON: {{"relevant": [<passage numbers>]}}.\n\n'
    "Question: {question}\n\n{passages}"
)


class LLMRelevanceJudge:
    """Estimates relevance by pooling candidates. Results are estimates, NOT ground truth."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def label(self, question: str, candidates: list[Chunk]) -> set[str]:
        relevant: set[str] = set()
        for i in range(0, len(candidates), 10):
            batch = candidates[i : i + 10]
            passages = "\n\n".join(f"Passage {j + 1}: {c.text[:700]}" for j, c in enumerate(batch))
            raw = await self.llm.generate(
                JUDGE_PROMPT.format(question=question, passages=passages),
                temperature=0.0, json_mode=True, purpose="relevance_judge",
            )
            for n in json.loads(raw).get("relevant", []):
                if 1 <= int(n) <= len(batch):
                    relevant.add(batch[int(n) - 1].id)
        return relevant


PipelineFactory = Callable[[VectorStore], RetrievalPipeline]


class RetrievalEvaluator:
    def __init__(
        self,
        store: VectorStore,
        pipeline_factory: PipelineFactory,
        history: EvalHistory | None = None,
        judge: LLMRelevanceJudge | None = None,
        metric_registry: MetricRegistry | None = None,
    ) -> None:
        self.store = store
        self.pipeline_factory = pipeline_factory
        self.history = history
        self.judge = judge
        self.metrics = metric_registry or registry

    async def evaluate(
        self,
        dataset: EvalDataset,
        strategies: list[StrategySpec],
        ks: tuple[int, ...] = DEFAULT_KS,
        *,
        use_llm_judge: bool = False,
    ) -> EvalRun:
        if not strategies:
            raise EvaluationError("Select at least one strategy")
        chunks = self.store.get_all()
        if not chunks:
            raise EvaluationError("The index is empty; ingest documents before evaluating")
        ks = tuple(sorted(set(ks)))
        max_k = max(ks)
        warnings: list[str] = []
        label_source = dataset.label_source

        relevance: dict[str, set[str]] = {}
        if use_llm_judge:
            if self.judge is None:
                raise EvaluationError("No LLM judge configured")
            label_source = LabelSource.LLM_ESTIMATED
            relevance = await self._judge_labels(dataset, strategies, max_k)
            warnings.append(
                "Relevance labels were produced by an LLM judge over pooled candidates. "
                "Precision/Recall are ESTIMATES, not ground truth."
            )
        else:
            for q in dataset.queries:
                ids, warns = resolve_relevant(q, chunks)
                relevance[q.id] = ids
                warnings.extend(f"[{q.id}] {w}" for w in warns)

        results = []
        for spec in strategies:
            results.append(await self._run_strategy(spec, dataset, relevance, ks, max_k))
        run = EvalRun(
            dataset=dataset.name, dataset_fingerprint=dataset.fingerprint(),
            label_source=label_source, estimated=label_source == LabelSource.LLM_ESTIMATED,
            ks=list(ks), store_version=self.store.version, results=results, warnings=warnings,
        )
        if self.history:
            self.history.append(run)
        return run

    def _strategy_pipeline(self, spec: StrategySpec) -> tuple[RetrievalPipeline, str]:
        if spec.faiss_index is None:
            return self.pipeline_factory(self.store), ""
        if not isinstance(self.store, FaissVectorStore):
            raise EvaluationError("FAISS index comparison requires the FAISS backend")
        clone = self.store.clone(spec.faiss_index)
        note = "; ".join(clone.info().notes)
        return self.pipeline_factory(clone), note

    async def _run_strategy(
        self, spec: StrategySpec, dataset: EvalDataset, relevance: dict[str, set[str]],
        ks: tuple[int, ...], max_k: int,
    ) -> StrategyResult:
        pipeline, note = self._strategy_pipeline(spec)
        cfg = spec.retrieval.model_copy(update={
            "top_k": max_k, "candidate_k": max(max_k, spec.retrieval.candidate_k),
            "dense_k": max(max_k, spec.retrieval.dense_k), "bm25_k": max(max_k, spec.retrieval.bm25_k),
        })
        per_query: list[QueryEval] = []
        for q in dataset.queries:
            rel = relevance.get(q.id, set())
            if not rel:
                per_query.append(QueryEval(query_id=q.id, question=q.question, retrieved_ids=[],
                                           relevant_count=0, skipped_reason="no relevant labels"))
                continue
            t = time.perf_counter()
            trace = await pipeline.retrieve(q.question, cfg)
            latency = (time.perf_counter() - t) * 1000
            ids = [r.chunk.id for r in trace.final]
            qe = QueryEval(query_id=q.id, question=q.question, retrieved_ids=ids,
                           relevant_count=len(rel), latency_ms=latency)
            for k in ks:
                qe.precision[k] = self.metrics.compute("precision", ids, rel, k).score or 0.0
                qe.recall[k] = self.metrics.compute("recall", ids, rel, k).score or 0.0
            per_query.append(qe)
        done = [q for q in per_query if not q.skipped_reason]
        mean = lambda f, k: statistics.fmean(f(q)[k] for q in done) if done else float("nan")  # noqa: E731
        return StrategyResult(
            name=spec.name,
            precision={k: mean(lambda q: q.precision, k) for k in ks} if done else {},
            recall={k: mean(lambda q: q.recall, k) for k in ks} if done else {},
            mms=self.metrics.compute("MMS", [], set(), ks[0]),
            mean_latency_ms=statistics.fmean(q.latency_ms for q in done) if done else 0.0,
            mean_retrieved=statistics.fmean(len(q.retrieved_ids) for q in done) if done else 0.0,
            index_note=note, queries=per_query,
        )

    async def _judge_labels(
        self, dataset: EvalDataset, strategies: list[StrategySpec], max_k: int
    ) -> dict[str, set[str]]:
        assert self.judge is not None
        out: dict[str, set[str]] = {}
        for q in dataset.queries:
            pool: dict[str, Chunk] = {}
            for spec in strategies:
                pipeline, _ = self._strategy_pipeline(spec)
                cfg = spec.retrieval.model_copy(update={"top_k": max_k, "candidate_k": max_k})
                trace = await pipeline.retrieve(q.question, cfg)
                for r in trace.final:
                    pool.setdefault(r.chunk.id, r.chunk)
            out[q.id] = await self.judge.label(q.question, list(pool.values()))
        return out


def mean_metric_table(run: EvalRun) -> list[dict]:
    """Flat rows for charts: strategy x K."""
    rows = []
    for r in run.results:
        for k in run.ks:
            rows.append({
                "strategy": r.name, "k": k,
                "precision": r.precision.get(k), "recall": r.recall.get(k),
                "latency_ms": r.mean_latency_ms,
            })
    return rows


__all__ = [
    "DEFAULT_KS", "EvalDataset", "EvalHistory", "EvalQuery", "EvalRun", "LLMRelevanceJudge",
    "LabelSource", "PageRef", "RetrievalEvaluator", "StrategySpec", "mean_metric_table",
    "resolve_relevant", "MetricStatus",
]


def preset_strategies(base: RetrievalConfig, store_cfg: VectorStoreConfig) -> list[StrategySpec]:
    """Named strategies for the comparison dashboard.

    FAISS index variants (Flat/IVF/HNSW) are only offered for the FAISS backend; they are
    FAISS-specific and have no ChromaDB equivalent.
    """
    plain = base.model_copy(update={
        "hyde_enabled": False, "multi_query_enabled": False, "rerank_enabled": False,
        "dense_enabled": True, "bm25_enabled": True})
    specs = [
        StrategySpec(name="Dense", retrieval=plain.model_copy(update={"bm25_enabled": False})),
        StrategySpec(name="BM25", retrieval=plain.model_copy(update={"dense_enabled": False})),
        StrategySpec(name="Hybrid (RRF)", retrieval=plain),
        StrategySpec(name="Hybrid + rerank", retrieval=plain.model_copy(update={"rerank_enabled": True})),
        StrategySpec(name="Hybrid, HyDE off", retrieval=plain),
        StrategySpec(name="Hybrid, HyDE on", retrieval=plain.model_copy(update={"hyde_enabled": True})),
    ]
    # "Hybrid (RRF)" and "Hybrid, HyDE off" are identical by design; keep one.
    specs = [s for s in specs if s.name != "Hybrid, HyDE off"]
    if store_cfg.backend == "faiss":
        dense_only = plain.model_copy(update={"bm25_enabled": False})
        for t in ("flat", "ivf", "hnsw"):
            specs.append(StrategySpec(
                name=f"FAISS {t.upper() if t != 'flat' else 'Flat'} (dense)",
                retrieval=dense_only,
                faiss_index=store_cfg.model_copy(update={"faiss_index_type": t}),
            ))
    return specs
