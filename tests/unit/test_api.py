from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.security import rate_limiter
from src.app_state import set_pipeline
from src.config.settings import settings

PDF = b"%PDF-1.4\n" + b"x" * 100


@pytest.fixture
def client(make_pipeline, monkeypatch):
    set_pipeline(make_pipeline("faiss"))
    monkeypatch.setattr(settings, "ENABLE_AUTH", False)
    monkeypatch.setattr(settings, "API_RATE_LIMIT", 0)
    rate_limiter.reset()
    with TestClient(app) as c:
        yield c
    set_pipeline(None)


@pytest.fixture
def pdf_bytes(sample_pdf):
    return open(sample_pdf, "rb").read()


def upload(client, data, name="notes.pdf", headers=None):
    return client.post("/api/v1/ingest/upload", files=[("files", (name, data, "application/pdf"))], headers=headers or {})


class TestHealthAndIngest:
    def test_health_is_public(self, client):
        assert client.get("/api/v1/admin/health").status_code == 200

    def test_upload_query_roundtrip(self, client, pdf_bytes):
        r = upload(client, pdf_bytes)
        assert r.status_code == 200 and r.json()["results"][0]["status"] == "success"
        q = client.post("/api/v1/query", json={"query": "What is machine learning?"})
        body = q.json()
        assert q.status_code == 200 and body["citations"] and body["answer"]
        assert client.get("/api/v1/documents").status_code == 200

    def test_rejects_non_pdf_bytes(self, client):
        assert upload(client, b"just text, not a pdf").status_code == 400

    def test_rejects_bad_extension(self, client):
        assert upload(client, PDF, "evil.exe").status_code == 415

    def test_rejects_empty_file(self, client):
        assert upload(client, b"").status_code == 400

    def test_enforces_size_cap(self, client, monkeypatch):
        monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 0)
        assert upload(client, PDF).status_code == 413

    def test_enforces_file_count(self, client, monkeypatch):
        monkeypatch.setattr(settings, "MAX_UPLOAD_FILES", 1)
        files = [("files", (f"{i}.pdf", PDF, "application/pdf")) for i in range(2)]
        assert client.post("/api/v1/ingest/upload", files=files).status_code == 413

    def test_filename_is_sanitised(self):
        from api.routes.ingest import safe_filename
        assert safe_filename("../../etc/passwd") == "passwd"
        assert "/" not in safe_filename("a/b\\c.pdf") and safe_filename("") == "upload"


class TestQuery:
    def test_query_without_documents_reports_no_evidence(self, client):
        r = client.post("/api/v1/query", json={"query": "anything"})
        assert r.status_code == 200 and r.json()["citations"] == []

    def test_validation_errors(self, client):
        assert client.post("/api/v1/query", json={"query": ""}).status_code == 422
        assert client.post("/api/v1/query", json={"query": "x", "top_k": 0}).status_code == 422
        assert client.post("/api/v1/query", json={"query": "x", "session_id": "bad id!"}).status_code == 422

    def test_stream_emits_tokens_then_final(self, client, pdf_bytes):
        upload(client, pdf_bytes)
        with client.stream("POST", "/api/v1/query/stream", json={"query": "What is machine learning?"}) as r:
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
            events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
        assert events[-1]["type"] == "final" and any(e["type"] == "token" for e in events)
        assert events[-1]["response"]["citations"]

    def test_evaluate_flag_returns_evaluation(self, client, pdf_bytes, llm):
        upload(client, pdf_bytes)
        llm.handlers.update({
            "eval_claims": json.dumps({"claims": []}),
            "eval_relevance": json.dumps({"score": 0.9, "explanation": "ok"}),
            "eval_correct_evid": json.dumps({"score": 0.9, "explanation": "ok"}),
        })
        r = client.post("/api/v1/query", json={"query": "What is machine learning?", "evaluate": True})
        assert r.status_code == 200 and r.json()["evaluation"]["answer_relevance"]["score"] == 0.9


class TestConfig:
    def test_get_and_update(self, client):
        cfg = client.get("/api/v1/config").json()
        cfg["retrieval"]["top_k"] = 3
        assert client.put("/api/v1/config", json=cfg).status_code == 200
        assert client.get("/api/v1/config").json()["retrieval"]["top_k"] == 3

    def test_invalid_config_rejected(self, client):
        cfg = client.get("/api/v1/config").json()
        cfg["chunking"]["chunk_size"] = -5
        assert client.put("/api/v1/config", json=cfg).status_code == 422

    def test_eval_strategies_listed(self, client):
        names = [s["name"] if isinstance(s, dict) else s for s in client.get("/api/v1/evaluation/strategies").json()]
        assert names and any("FAISS" in n for n in names)


class TestAdmin:
    def test_metrics_and_cache(self, client, pdf_bytes):
        upload(client, pdf_bytes)
        client.post("/api/v1/query", json={"query": "What is machine learning?"})
        assert client.get("/api/v1/admin/metrics").status_code == 200
        assert "retrieval" in client.get("/api/v1/admin/cache").json()
        assert client.delete("/api/v1/admin/cache").status_code == 200


class TestAuthAndIsolation:
    @pytest.fixture(autouse=True)
    def _auth(self, client, monkeypatch):
        monkeypatch.setattr(settings, "ENABLE_AUTH", True)
        monkeypatch.setattr(settings, "API_KEYS", "alice:key-a,bob:key-b")
        monkeypatch.setattr(settings, "API_KEY", "")

    def test_missing_and_wrong_key_rejected(self, client):
        assert client.get("/api/v1/sessions").status_code == 401
        assert client.get("/api/v1/sessions", headers={"X-API-Key": "nope"}).status_code == 401

    def test_valid_keys_accepted_both_header_styles(self, client):
        assert client.get("/api/v1/sessions", headers={"X-API-Key": "key-a"}).status_code == 200
        assert client.get("/api/v1/sessions", headers={"Authorization": "Bearer key-b"}).status_code == 200

    def test_users_cannot_touch_each_others_sessions(self, client):
        a, b = {"X-API-Key": "key-a"}, {"X-API-Key": "key-b"}
        sid = client.post("/api/v1/sessions", json={"session_id": "alice-session-1"}, headers=a).json()["session_id"]
        assert client.get(f"/api/v1/sessions/{sid}", headers=b).status_code == 403
        assert client.get(f"/api/v1/sessions/{sid}/messages", headers=b).status_code == 403
        assert client.delete(f"/api/v1/sessions/{sid}/memory", headers=b).status_code == 403
        assert client.post("/api/v1/query", json={"query": "hello", "session_id": sid}, headers=b).status_code == 403
        assert client.get("/api/v1/sessions", headers=b).json() == []
        assert client.get(f"/api/v1/sessions/{sid}", headers=a).status_code == 200

    def test_unknown_session_is_404(self, client):
        assert client.get("/api/v1/sessions/does-not-exist", headers={"X-API-Key": "key-a"}).status_code == 404

    def test_upload_requires_auth(self, client):
        assert upload(client, PDF).status_code == 401

    def test_rate_limit(self, client, monkeypatch):
        monkeypatch.setattr(settings, "API_RATE_LIMIT", 2)
        rate_limiter.reset()
        h = {"X-API-Key": "key-a"}
        codes = [client.get("/api/v1/sessions", headers=h).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        assert client.get("/api/v1/sessions", headers={"X-API-Key": "key-b"}).status_code == 200
