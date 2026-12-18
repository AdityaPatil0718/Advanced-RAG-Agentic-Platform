from __future__ import annotations

import json
import os

import numpy as np
import pytest

from src.config.app_config import VectorStoreConfig
from src.core.errors import IndexConfigurationError, IndexCorruptionError, VectorStoreError
from src.core.models import Chunk
from src.vector_store import create_vector_store
from src.vector_store.faiss_store import FaissVectorStore

DIM = 16


def _data(n=200):
    rng = np.random.default_rng(1)
    vecs = rng.normal(size=(n, DIM))
    chunks = [Chunk(id=f"c{i}", document_id=f"d{i % 4}", text=f"text {i}", source=f"s{i % 4}.pdf",
                    page_num=i % 5, chunk_index=i, metadata={"k": i}) for i in range(n)]
    return chunks, vecs.tolist()


CONFIGS = {
    "faiss-flat": VectorStoreConfig(backend="faiss", faiss_index_type="flat"),
    "faiss-ivf": VectorStoreConfig(backend="faiss", faiss_index_type="ivf", ivf_nlist=4, ivf_nprobe=4),
    "faiss-hnsw": VectorStoreConfig(backend="faiss", faiss_index_type="hnsw", hnsw_m=16,
                                    hnsw_ef_construction=64, hnsw_ef_search=64),
    "chroma": VectorStoreConfig(backend="chroma"),
}


@pytest.fixture(params=list(CONFIGS))
def store_and_root(request, tmp_path):
    cfg = CONFIGS[request.param]
    return create_vector_store(cfg, "m", root=tmp_path), cfg, tmp_path


class TestStoreContract:
    """Every backend/index passes the same behavioural contract."""

    def test_add_search_roundtrip(self, store_and_root):
        store, _, _ = store_and_root
        chunks, vecs = _data()
        assert store.add(chunks, vecs) == [c.id for c in chunks]
        hits = store.search(vecs[7], 5)
        assert hits[0].chunk.id == "c7" and hits[0].score == pytest.approx(1.0, abs=1e-3)
        assert hits[0].dense_score == hits[0].score and hits[0].chunk.metadata == {"k": 7}
        assert hits[0].chunk.source == "s3.pdf" and hits[0].chunk.document_id == "d3"
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    def test_metadata_filtering(self, store_and_root):
        store, _, _ = store_and_root
        chunks, vecs = _data()
        store.add(chunks, vecs)
        hits = store.search(vecs[7], 10, {"source": "s1.pdf"})
        assert hits and all(h.chunk.source == "s1.pdf" for h in hits)
        hits = store.search(vecs[7], 10, {"document_id": ["d0", "d1"], "page_num": [0, 1]})
        assert hits and all(h.chunk.document_id in ("d0", "d1") and h.chunk.page_num in (0, 1) for h in hits)

    def test_delete_and_update(self, store_and_root):
        store, _, _ = store_and_root
        chunks, vecs = _data()
        store.add(chunks, vecs)
        assert store.delete_documents(["d0"]) == 50 and store.count() == 150
        assert all(h.chunk.document_id != "d0" for h in store.search(vecs[0], 20))
        assert store.delete_chunks(["c1"]) == 1
        new = chunks[2].model_copy(update={"text": "updated text"})
        fresh = (np.random.default_rng(99).normal(size=DIM)).tolist()
        assert store.update([new], [fresh]) == 1
        assert store.search(fresh, 1)[0].chunk.id == "c2"
        assert any(c.text == "updated text" for c in store.get_all())
        with pytest.raises(VectorStoreError):
            store.update([Chunk(id="nope", document_id="x", text="t")], [vecs[0]])

    def test_persistence_and_reload(self, store_and_root):
        store, cfg, root = store_and_root
        chunks, vecs = _data()
        store.add(chunks, vecs)
        before = [h.chunk.id for h in store.search(vecs[3], 3)]
        v = store.version
        reopened = create_vector_store(cfg, "m", root=root)
        assert reopened.count() == 200 and reopened.version == v
        assert [h.chunk.id for h in reopened.search(vecs[3], 3)] == before

    def test_version_changes_on_mutation(self, store_and_root):
        store, _, _ = store_and_root
        chunks, vecs = _data(20)
        v0 = store.version
        store.add(chunks, vecs)
        v1 = store.version
        store.delete_chunks(["c0"])
        assert len({v0, v1, store.version}) == 3

    def test_embedding_model_mismatch_is_rejected(self, store_and_root):
        store, cfg, root = store_and_root
        chunks, vecs = _data(10)
        store.add(chunks, vecs)
        with pytest.raises(IndexConfigurationError):
            create_vector_store(cfg, "another-model", root=root)

    def test_dimension_mismatch_is_rejected(self, store_and_root):
        store, _, _ = store_and_root
        chunks, vecs = _data(10)
        store.add(chunks, vecs)
        with pytest.raises(IndexConfigurationError):
            store.add([Chunk(id="x", document_id="x", text="t")], [[0.1] * (DIM + 1)])

    def test_clear_and_empty_search(self, store_and_root):
        store, _, _ = store_and_root
        assert store.search([0.1] * DIM, 3) == []
        chunks, vecs = _data(10)
        store.add(chunks, vecs)
        store.clear()
        assert store.count() == 0 and store.search(vecs[0], 3) == []


class TestFaissSpecific:
    def test_ivf_falls_back_to_flat_on_tiny_data(self):
        store = FaissVectorStore(VectorStoreConfig(faiss_index_type="ivf", ivf_nlist=50), None, "m")
        chunks, vecs = _data(10)
        store.add(chunks, vecs)
        info = store.info()
        assert info.index_type == "ivf" and info.effective_index_type == "flat"
        assert "needs" in info.notes[0]
        assert store.search(vecs[2], 1)[0].chunk.id == "c2"

    def test_ivf_trains_and_reduces_nlist(self):
        store = FaissVectorStore(VectorStoreConfig(faiss_index_type="ivf", ivf_nlist=100, ivf_nprobe=100), None, "m")
        chunks, vecs = _data(200)
        store.add(chunks, vecs)
        info = store.info()
        assert info.effective_index_type == "ivf" and info.index_params["nlist"] == 200 // 39
        assert info.index_params["nprobe"] <= info.index_params["nlist"]

    def test_hnsw_params_applied(self):
        cfg = VectorStoreConfig(faiss_index_type="hnsw", hnsw_m=8, hnsw_ef_construction=50, hnsw_ef_search=20)
        store = FaissVectorStore(cfg, None, "m")
        chunks, vecs = _data(50)
        store.add(chunks, vecs)
        assert store.info().index_params == {"M": 8, "efConstruction": 50, "efSearch": 20}

    def test_flat_is_exact_baseline_for_recall(self):
        chunks, vecs = _data(300)
        flat = FaissVectorStore(CONFIGS["faiss-flat"], None, "m")
        flat.add(chunks, vecs)
        hnsw = flat.clone(CONFIGS["faiss-hnsw"])
        hits = 0
        for i in range(0, 300, 10):
            exact = {h.chunk.id for h in flat.search(vecs[i], 5)}
            approx = {h.chunk.id for h in hnsw.search(vecs[i], 5)}
            hits += len(exact & approx)
        assert hits / (30 * 5) > 0.8

    def test_reconfigure_rebuilds_without_reembedding(self, tmp_path):
        store = create_vector_store(CONFIGS["faiss-flat"], "m", root=tmp_path)
        chunks, vecs = _data(100)
        store.add(chunks, vecs)
        v = store.version
        store.reconfigure(CONFIGS["faiss-hnsw"])
        assert store.info().effective_index_type == "hnsw" and store.version != v
        assert store.search(vecs[4], 1)[0].chunk.id == "c4"

    def test_corrupt_index_file_is_rebuilt(self, tmp_path):
        store = create_vector_store(CONFIGS["faiss-flat"], "m", root=tmp_path)
        chunks, vecs = _data(20)
        store.add(chunks, vecs)
        (tmp_path / "faiss" / "index.faiss").write_bytes(b"garbage")
        reopened = create_vector_store(CONFIGS["faiss-flat"], "m", root=tmp_path)
        assert reopened.count() == 20 and reopened.search(vecs[1], 1)[0].chunk.id == "c1"

    def test_records_vectors_out_of_sync_is_corruption(self, tmp_path):
        store = create_vector_store(CONFIGS["faiss-flat"], "m", root=tmp_path)
        chunks, vecs = _data(20)
        store.add(chunks, vecs)
        (tmp_path / "faiss" / "records.json").write_text(json.dumps([]))
        with pytest.raises(IndexCorruptionError):
            create_vector_store(CONFIGS["faiss-flat"], "m", root=tmp_path)

    def test_missing_manifest_is_corruption(self, tmp_path):
        store = create_vector_store(CONFIGS["faiss-flat"], "m", root=tmp_path)
        chunks, vecs = _data(5)
        store.add(chunks, vecs)
        os.remove(tmp_path / "faiss" / "manifest.json")
        with pytest.raises(IndexCorruptionError):
            create_vector_store(CONFIGS["faiss-flat"], "m", root=tmp_path)


class TestChromaSpecific:
    def test_ef_search_applied_and_reported(self, tmp_path):
        cfg = VectorStoreConfig(backend="chroma", chroma_ef_search=33, chroma_max_neighbors=24)
        store = create_vector_store(cfg, "m", root=tmp_path)
        params = store.info().index_params
        assert params["ef_search"] == 33 and params["max_neighbors"] == 24

    def test_changing_creation_time_params_rebuilds_collection(self, tmp_path):
        store = create_vector_store(CONFIGS["chroma"], "m", root=tmp_path)
        chunks, vecs = _data(30)
        store.add(chunks, vecs)
        store.reconfigure(VectorStoreConfig(backend="chroma", chroma_max_neighbors=32))
        assert store.count() == 30 and store.info().index_params["max_neighbors"] == 32
        assert store.search(vecs[5], 1)[0].chunk.id == "c5"


def test_backends_never_share_data(tmp_path):
    chunks, vecs = _data(20)
    faiss_store = create_vector_store(CONFIGS["faiss-flat"], "m", root=tmp_path)
    chroma_store = create_vector_store(CONFIGS["chroma"], "m", root=tmp_path)
    faiss_store.add(chunks, vecs)
    assert chroma_store.count() == 0 and faiss_store.count() == 20
    assert create_vector_store(CONFIGS["faiss-flat"], "m", root=tmp_path).count() == 20
