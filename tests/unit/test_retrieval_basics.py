from __future__ import annotations

import math

import pytest
from conftest import make_chunks

from src.cache.base import SqliteCache, stable_hash
from src.core.errors import EvaluationError
from src.core.models import Chunk, ChunkResult, MetricStatus, SourceType, WebResult
from src.evaluation.metrics import MetricRegistry, precision_at_k, recall_at_k
from src.generation.citation_manager import CitationManager
from src.retrieval.bm25_retriever import BM25Index, bm25_text, tokenize
from src.retrieval.fusion import reciprocal_rank_fusion, weighted_fusion


def _cr(cid: str, score: float = 1.0, **kw) -> ChunkResult:
    return ChunkResult(chunk=Chunk(id=cid, document_id="d", text=cid, source="a.pdf", page_num=1),
                       score=score, distance=0.0, **kw)


class TestBM25:
    def test_score_matches_hand_computation(self):
        idx = BM25Index(k1=1.5, b=0.75)
        idx.build(["cat sat", "dog ran far", "cat cat dog"])
        n, n_t = 3, 2
        idf = math.log(1 + (n - n_t + 0.5) / (n_t + 0.5))
        avgdl = (2 + 3 + 3) / 3

        def part(tf, dl):
            return idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * dl / avgdl))

        scores = idx.score("cat")
        assert scores[0] == pytest.approx(part(1, 2))
        assert scores[2] == pytest.approx(part(2, 3))
        assert 1 not in scores

    def test_rare_terms_outweigh_common_ones(self):
        idx = BM25Index()
        idx.build(["apple banana", "apple cherry", "apple durian"])
        assert idx.idf("durian") > idx.idf("apple")

    def test_metadata_is_indexed(self):
        c = Chunk(id="x", document_id="d", text="body", source="report.pdf", section_title="Revenue")
        assert "report" in tokenize(bm25_text(c)) and "revenue" in tokenize(bm25_text(c))

    def test_invalid_params_rejected(self):
        with pytest.raises(Exception):
            BM25Index(b=2)


class TestFusion:
    def test_rrf_formula_and_dedupe(self):
        out = reciprocal_rank_fusion({"dense": [_cr("a"), _cr("b")], "bm25": [_cr("b"), _cr("c")]}, k=60)
        by = {r.chunk.id: r for r in out}
        assert by["b"].fusion_score == pytest.approx(1 / 62 + 1 / 61)
        assert by["a"].fusion_score == pytest.approx(1 / 61)
        assert [r.chunk.id for r in out][0] == "b" and len(out) == 3

    def test_rrf_preserves_per_method_scores(self):
        out = reciprocal_rank_fusion({
            "dense": [_cr("a", 0.9, dense_score=0.9, retrieval_methods=["dense"])],
            "bm25": [_cr("a", 4.0, sparse_score=4.0, retrieval_methods=["bm25"])],
        })
        r = out[0]
        assert r.dense_score == 0.9 and r.sparse_score == 4.0
        assert set(r.retrieval_methods) == {"dense", "bm25"}

    def test_rrf_does_not_mutate_inputs(self):
        src = [_cr("a", 0.5)]
        reciprocal_rank_fusion({"x": src})
        assert src[0].score == 0.5 and src[0].fusion_score is None or src[0].fusion_score == 0

    def test_weighted_fusion_normalises(self):
        out = weighted_fusion({"dense": [_cr("a", 0.9), _cr("b", 0.1)], "bm25": [_cr("b", 10), _cr("a", 0)]},
                              {"dense": 0.7, "bm25": 0.3})
        by = {r.chunk.id: r.fusion_score for r in out}
        assert by["a"] == pytest.approx(0.7) and by["b"] == pytest.approx(0.3)


class TestMetrics:
    def test_precision_recall_known_values(self):
        retrieved = ["a", "b", "c", "d", "e"]
        relevant = {"a", "c", "z"}
        assert precision_at_k(retrieved, relevant, 5) == pytest.approx(2 / 5)
        assert recall_at_k(retrieved, relevant, 5) == pytest.approx(2 / 3)
        assert precision_at_k(retrieved, relevant, 1) == 1.0
        assert recall_at_k(retrieved, relevant, 1) == pytest.approx(1 / 3)

    def test_recall_undefined_without_relevant(self):
        with pytest.raises(EvaluationError):
            recall_at_k(["a"], set(), 1)

    def test_mms_is_pending_and_not_invented(self):
        reg = MetricRegistry()
        res = reg.compute("MMS", ["a"], {"a"}, 5)
        assert res.status == MetricStatus.NOT_AVAILABLE and res.score is None
        assert reg.is_pending("MMS")

    def test_registering_mms_enables_it(self):
        reg = MetricRegistry()
        reg.register_metric("MMS", lambda r, rel, k: 0.5)
        assert reg.compute("MMS", ["a"], {"a"}, 5).score == 0.5

    def test_unknown_metric_raises(self):
        with pytest.raises(EvaluationError):
            MetricRegistry().compute("nope", [], set(), 1)


class TestSqliteCache:
    def test_hit_miss_stats(self):
        c = SqliteCache("t")
        assert c.get_json("k") is None
        c.set_json("k", {"a": 1})
        assert c.get_json("k") == {"a": 1}
        s = c.stats()
        assert s.hits == 1 and s.misses == 1 and s.entries == 1

    def test_ttl_expiry(self, monkeypatch):
        import src.cache.base as base
        c = SqliteCache("t", ttl_seconds=10)
        c.set_json("k", 1)
        real = base.time.time
        monkeypatch.setattr(base.time, "time", lambda: real() + 60)
        assert c.get_json("k") is None

    def test_clear_records_invalidation_event(self):
        c = SqliteCache("t")
        c.set_json("k", 1)
        assert c.clear("documents changed") == 1
        assert c.get_json("k") is None
        assert c.stats().invalidations[-1]["reason"] == "documents changed"

    def test_persists_on_disk(self, tmp_path):
        p = tmp_path / "c.db"
        SqliteCache("t", p).set_json("k", [1, 2])
        assert SqliteCache("t", p).get_json("k") == [1, 2]

    def test_namespaces_are_isolated(self, tmp_path):
        p = tmp_path / "c.db"
        SqliteCache("one", p).set_json("k", 1)
        assert SqliteCache("two", p).get_json("k") is None

    def test_stable_hash_is_order_insensitive_for_dicts(self):
        assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
        assert stable_hash("x", 1) != stable_hash("x", 2)


class TestEmbeddingCache:
    def test_key_depends_on_model_and_task(self, tmp_path):
        from src.cache.embedding_cache import EmbeddingCache
        persistent = SqliteCache("emb", tmp_path / "e.db")
        cache = EmbeddingCache(persistent=persistent)
        cache.set("hello", [0.5, 0.25], model="m1", task="doc")
        assert cache.get("hello", model="m1", task="doc") == [0.5, 0.25]
        assert cache.get("hello", model="m2", task="doc") is None
        assert cache.get("hello", model="m1", task="query") is None

    def test_persistent_layer_survives_new_instance(self, tmp_path):
        from src.cache.embedding_cache import EmbeddingCache
        EmbeddingCache(persistent=SqliteCache("emb", tmp_path / "e.db")).set("t", [0.5, 1.0], model="m")
        fresh = EmbeddingCache(persistent=SqliteCache("emb", tmp_path / "e.db"))
        assert fresh.get("t", model="m") == [0.5, 1.0]

    def test_lru_capacity_and_disable(self):
        from src.cache.embedding_cache import EmbeddingCache
        c = EmbeddingCache(capacity=2)
        for t in "abc":
            c.set(t, [1.0], model="m")
        assert c.get("a", model="m") is None and c.get("c", model="m") == [1.0]
        off = EmbeddingCache(enabled=False)
        off.set("a", [1.0])
        assert off.get("a") is None


class TestCitations:
    def _cits(self):
        chunks = [ChunkResult(chunk=c, score=1, distance=0) for c in make_chunks(2)]
        web = [WebResult(title="Site", snippet="snip", url="https://x.test")]
        return CitationManager().build(chunks, web)

    def test_build_orders_pdf_then_web_with_metadata(self):
        c = self._cits()
        assert [x.id for x in c] == [1, 2, 3]
        assert c[0].source_type == SourceType.PDF and c[0].label == "a.pdf, Page 1"
        assert c[2].source_type == SourceType.WEB and c[2].url == "https://x.test"

    def test_validate_and_strip(self):
        cm, c = CitationManager(), self._cits()
        v = cm.validate("Fact [1]. Other [9]. Both [2, 3].", c)
        assert v.invalid_ids == [9] and v.cited_ids == [1, 2, 3] and v.uncited_ids == []
        cleaned, removed = cm.strip_invalid("Fact [1] and bad [9].", c)
        assert removed == [9] and "[9]" not in cleaned and "bad." in cleaned

    def test_sources_block_labels_types(self):
        block = CitationManager.sources_block(self._cits())
        assert "(PDF)" in block and "(WEB)" in block
