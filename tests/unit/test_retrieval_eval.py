from __future__ import annotations

import json

import pytest
from conftest import make_pdf

from src.core.errors import EvaluationError
from src.core.models import MetricStatus
from src.evaluation.retrieval_evaluator import (
    EvalDataset,
    EvalQuery,
    LabelSource,
    PageRef,
    preset_strategies,
    resolve_relevant,
)


@pytest.fixture
async def pipeline(make_pipeline, tmp_path):
    p = make_pipeline("faiss", chunking__chunk_size=60, chunking__overlap=0)
    await p.ingest_pdf(make_pdf(tmp_path / "animals.pdf", [
        "Cats purr softly and sleep most of the day. Cats groom themselves often. " * 6,
        "Dogs bark loudly and love long walks outside. Dogs are loyal companions. " * 6]))
    await p.ingest_pdf(make_pdf(tmp_path / "space.pdf", [
        "Stars shine bright in the night sky. Galaxies contain billions of stars. " * 6]))
    return p


def _dataset(**kw):
    return EvalDataset(name="t", queries=[
        EvalQuery(id="q1", question="why do cats purr", relevant_substrings=["cats purr"]),
        EvalQuery(id="q2", question="do dogs bark", relevant_documents=["animals.pdf"], **kw),
    ])


class TestLabelResolution:
    async def test_all_label_kinds_resolve(self, pipeline):
        chunks = pipeline.store.get_all()
        q = EvalQuery(question="x", relevant_chunk_ids=[chunks[0].id, "missing"],
                      relevant_pages=[PageRef(source="space.pdf", page=1)], relevant_substrings=["galaxies"])
        ids, warns = resolve_relevant(q, chunks)
        assert chunks[0].id in ids and any("missing" in w for w in warns)
        assert any(c.source == "space.pdf" and c.id in ids for c in chunks)

    def test_unlabelled_query_detected(self):
        assert not EvalQuery(question="x").has_labels()


class TestEvaluation:
    async def test_metrics_for_each_strategy(self, pipeline):
        run = await pipeline.retrieval_evaluator().evaluate(
            _dataset(), preset_strategies(pipeline.config.retrieval, pipeline.config.vector_store), (1, 3))
        names = [r.name for r in run.results]
        assert {"Dense", "BM25", "Hybrid (RRF)"} <= set(names)
        for r in run.results:
            assert all(0 <= v <= 1 for v in [*r.precision.values(), *r.recall.values()])
            assert r.mms.status == MetricStatus.NOT_AVAILABLE and r.mms.score is None
        bm25 = next(r for r in run.results if r.name == "BM25")
        assert bm25.precision[1] == 1.0  # lexical match on the labelled phrase
        assert run.label_source == LabelSource.GROUND_TRUTH and run.estimated is False

    async def test_faiss_index_variants_are_offered_only_for_faiss(self, pipeline):
        faiss = [s.name for s in preset_strategies(pipeline.config.retrieval, pipeline.config.vector_store)]
        assert {"FAISS Flat (dense)", "FAISS IVF (dense)", "FAISS HNSW (dense)"} <= set(faiss)
        cfg = pipeline.config.vector_store.model_copy(update={"backend": "chroma"})
        assert not any("FAISS" in s.name for s in preset_strategies(pipeline.config.retrieval, cfg))

    async def test_faiss_variants_run_and_report_fallback(self, pipeline):
        specs = [s for s in preset_strategies(pipeline.config.retrieval, pipeline.config.vector_store)
                 if s.faiss_index is not None]
        run = await pipeline.retrieval_evaluator().evaluate(_dataset(), specs, (3,))
        ivf = next(r for r in run.results if "IVF" in r.name)
        assert "flat" in ivf.index_note.lower()  # tiny corpus: IVF cannot train, and it says so

    async def test_llm_judge_results_are_flagged_estimated(self, pipeline, llm):
        llm.handlers["relevance_judge"] = lambda p: json.dumps({"relevant": [1]})
        ds = EvalDataset(name="j", queries=[EvalQuery(question="cats")])
        spec = [s for s in preset_strategies(pipeline.config.retrieval, pipeline.config.vector_store)
                if s.name == "Dense"]
        run = await pipeline.retrieval_evaluator().evaluate(ds, spec, (3,), use_llm_judge=True)
        assert run.estimated and run.label_source == LabelSource.LLM_ESTIMATED
        assert any("ESTIMATE" in w for w in run.warnings)

    async def test_empty_index_and_no_strategies_raise(self, make_pipeline):
        p = make_pipeline("faiss")
        with pytest.raises(EvaluationError):
            await p.retrieval_evaluator().evaluate(_dataset(), preset_strategies(
                p.config.retrieval, p.config.vector_store), (1,))
        with pytest.raises(EvaluationError):
            await p.retrieval_evaluator().evaluate(_dataset(), [], (1,))

    async def test_history_and_dataset_roundtrip(self, pipeline, tmp_path):
        ds = _dataset()
        path = tmp_path / "ds.json"
        ds.save(path)
        assert EvalDataset.load(path).fingerprint() == ds.fingerprint()
        spec = [s for s in preset_strategies(pipeline.config.retrieval, pipeline.config.vector_store)
                if s.name == "BM25"]
        await pipeline.retrieval_evaluator().evaluate(ds, spec, (1,))
        hist = pipeline.eval_history.load()
        assert len(hist) >= 1 and hist[-1].dataset == "t"
        pipeline.eval_history.clear()
        assert pipeline.eval_history.load() == []
