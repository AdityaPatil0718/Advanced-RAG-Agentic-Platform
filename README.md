<div align="center">

# 📚 Advanced RAG + Agentic Platform for PDFs

**Ask your documents anything — with answers you can actually verify.**

![Python](https://img.shields.io/badge/python-3.12%20|%203.13-3776AB?logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/LLM-Gemini-4285F4?logo=google&logoColor=white)
![FAISS](https://img.shields.io/badge/vectors-FAISS%20·%20ChromaDB-00A67E)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Local first](https://img.shields.io/badge/runs-100%25%20local-success)

Layout-aware chunking · FAISS & ChromaDB · hybrid dense + BM25 · HyDE · multi-query · reranking ·
tool-using agent · per-user memory · layered caching · validated citations · built-in evaluation

</div>

---

## ✨ Why it's different

| | |
|---|---|
| 🔎 **Retrieval you can inspect** | Every stage (dense, BM25, fusion, rerank, compression) leaves a trace with its own score. Nothing is hidden behind one opaque number. |
| 🧾 **Citations that can't lie** | Every `[n]` is checked against real sources. Invented ones are stripped and logged. HyDE text is never treated as evidence. |
| 📐 **Measure, don't guess** | Compare Dense vs BM25 vs Hybrid vs FAISS Flat/IVF/HNSW on *your* documents with Precision@K / Recall@K. |
| 🛡️ **Honest failures** | When a step fails you get `N/A`, `ERROR` or a flagged fallback with the reason — never a fabricated score. |
| 🔒 **Isolated sessions** | Memory is per user and per session. Another user gets a 403, never your data. |
| 🏠 **Runs on your laptop** | No Docker, no cloud infra. Indexes, caches and sessions live in a local `data/` folder. |

---

## 🚀 Quick start

<details open>
<summary><b>🪟 Windows (PowerShell)</b></summary>

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements\dev.txt
copy .env.example .env          # then open .env and set GEMINI_API_KEY
python scripts\list_models.py   # confirms your key can use the configured models
streamlit run ui\app.py
```
</details>

<details>
<summary><b>🍎 macOS / 🐧 Linux</b></summary>

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/dev.txt
cp .env.example .env            # then set GEMINI_API_KEY
python scripts/list_models.py
streamlit run ui/app.py
```
</details>

Prefer clicking? Open the **Run and Debug** panel in VS Code (`.vscode/launch.json` is included):

| ▶️ Configuration | Starts |
|---|---|
| **Streamlit UI** | the dashboard at <http://localhost:8501> |
| **FastAPI (uvicorn)** | the REST API at <http://localhost:8000> (interactive docs at `/docs`) |
| **Pytest (unit)** | the offline test suite |

> The dashboard talks to the pipeline directly, so you **don't** need the API running to use it.
> All state lives in `data/` and survives restarts.

---

## 🖥️ The dashboard

| Tab | What you get |
|---|---|
| ⚙️ **Configuration** | Only the controls that apply to your selection — pick HNSW and IVF settings disappear; pick ChromaDB and FAISS index types never show. Validated, saved to disk, applied on **Save**. |
| 📁 **Documents** | Upload, then **preview the chunks before ingesting**: count, avg/min/max tokens, measured overlap, page→chunk map and a per-chunk inspector. Plus live vector-DB stats and index fallback notes. |
| 💬 **Chat** | Streamed answers, citations with 📄 PDF / 🌐 Web badges, retrieved context with per-stage scores, tool calls, web results, memory used, and the full retrieval trace. |
| 📊 **Retrieval evaluation** | Precision@K / Recall@K across strategies, charts, saved history. |
| 🧪 **Answer evaluation** | Faithfulness, hallucination rate, relevance, correctness and citation correctness — each with explanation and evidence. |
| 📈 **Monitoring & caches** | Latency per stage, token usage, tool stats, errors, cache hit rates and invalidation history, with clear buttons. |

---

## 🧠 How it works

```mermaid
flowchart LR
    subgraph Ingest
      A[PDF / TXT / MD] --> B[Extract layout,<br/>tables, images]
      B --> C[Chunking<br/>fixed · structure-aware · semantic · …]
      C --> D[Embeddings]
      D --> E[(Vector store<br/>FAISS or Chroma)]
    end
    subgraph Query
      Q[Question] --> P[Preprocess +<br/>follow-up rewrite]
      P --> H[HyDE / multi-query]
      H --> V[Dense search]
      H --> K[BM25 search]
      V --> F[Fusion<br/>RRF or weighted]
      K --> F
      F --> R[LLM rerank]
      R --> X[Compression +<br/>token packing]
      X --> G[Answer]
      G --> Z[Citation validation]
    end
    E -.-> V
    E -.-> K
    M[(Memory)] -.-> P
    T[Tool agent<br/>document + web search] -.-> X
```

The store carries a **version string that changes on every write**. It is the identity for the BM25 index
and every cache, so stale results can't survive an ingest, delete or index change.

<details>
<summary><b>✂️ Chunking strategies</b></summary>

- **Fixed-size** – token windows with overlap over the whole document, with a per-token page map so chunks that span pages record `page_num`…`page_end`.
- **Structure-aware** – reads PyMuPDF layout blocks, detects headings (font size, boldness, numbering), builds a section tree, keeps tables and lists atomic, merges tiny chunks and embeds the section path with the text. With no detectable headings it falls back to paragraphs and records `structure_fallback` in the chunk metadata (shown in the UI).
- **Semantic** – embeds sentences and starts a new chunk where neighbouring-sentence similarity drops below a threshold, within min/max token bounds.
- **Recursive / hierarchical / paragraph** – size-based splitters at different granularities.
</details>

<details>
<summary><b>⚡ FAISS index types: the accuracy / latency trade-off</b></summary>

Vectors are unit-normalised and searched by inner product (= cosine).

| Index | How it searches | Strength | Cost |
|---|---|---|---|
| **Flat** | compares against every vector | exact | query time grows linearly |
| **IVF** | clusters vectors (`nlist`), searches the `nprobe` nearest clusters | fast | can miss a neighbour in an unsearched cluster — raise `nprobe` for recall |
| **HNSW** | walks a layered proximity graph | fast, usually high recall | more memory and build time; `efSearch` trades recall for latency |

IVF needs training data (about 39+ vectors per cluster). On small corpora it reduces `nlist` or falls back
to Flat **and tells you so**. ChromaDB has its own HNSW index (`max_neighbors`, `ef_construction`,
`ef_search`); FAISS index types are not Chroma options. Changing Chroma's creation-time parameters rebuilds
the collection from stored vectors without re-embedding. **Measure it on your data** in the Retrieval
evaluation tab rather than trusting defaults.
</details>

<details>
<summary><b>🔀 Hybrid retrieval, HyDE & reranking</b></summary>

- **BM25** is a real inverted-index Okapi implementation over chunk text plus source/section metadata, rebuilt whenever the store version changes.
- **Fusion** is Reciprocal Rank Fusion (`score = Σ w / (k + rank)`) or a min-max-normalised weighted sum.
- **HyDE** writes a hypothetical answer and embeds it to find real passages. That text is *only* a search query: never added to evidence, never cited, never sent to the answer prompt (covered by a test).
- **Reranking** stores its score separately from the retrieval score. If it fails, the original order is returned, flagged `reranked=False` with the reason, and the degraded result is not cached.
</details>

<details>
<summary><b>🗜️ Compression, citations & memory</b></summary>

- **Compression:** near-duplicates are removed (provenance kept), adjacent chunks merged, optionally only query-relevant sentences kept, then packed into the token budget at sentence boundaries.
- **Citations:** evidence is numbered `[1]…` (PDF first, then web). Afterwards every `[n]` is validated; markers without a real source are removed and recorded in the trace. Memory is not citable.
- **Memory:** sessions are stored per `user_id` with ownership checks on every access. Past a token threshold, older turns are summarised into a rolling summary and archived — only if summarisation succeeds. Summaries of the same user's *other* sessions can be retrieved by similarity.
- **Caching:** three application-level caches (embeddings, retrieval, answers) keyed on store version, strategy, filters, model and memory fingerprint, with TTL. Ingesting/deleting documents or changing index settings invalidates them. Answers that used web results are never cached.
</details>

---

## 🌐 REST API

Prefix `/api/v1` · docs at `/docs`. Auth is off by default (single local user). To enable it, set
`ENABLE_AUTH=true` and either `API_KEY` or `API_KEYS="alice:key1,bob:key2"`, then send `X-API-Key` or
`Authorization: Bearer`. Each key maps to a user, which is what isolates sessions.

| Endpoint | Purpose |
|---|---|
| `POST /ingest/upload` | upload PDF/TXT/MD (size, count, extension and `%PDF-` checks) |
| `GET /documents` · `DELETE /documents/{id}` | list / remove |
| `POST /query` · `POST /query/stream` (SSE) | answer; `evaluate: true` adds answer evaluation |
| `POST /query/evaluate` | evaluate a given answer |
| `POST/GET/DELETE /sessions…` | sessions and memory |
| `GET/PUT /config` | read / change configuration |
| `GET /evaluation/strategies` · `POST /evaluation/retrieval` · `GET /evaluation/retrieval/history` | retrieval benchmark |
| `GET /admin/health` · `/admin/metrics` · `/admin/cache` (`DELETE` clears) | operations |

Command-line helpers:

```bash
python scripts/ingest_batch.py <dir|file>
python scripts/eval_run.py retrieval dataset.json --faiss-indexes
python scripts/eval_run.py answers cases.json
python scripts/list_models.py          # which Gemini models your key can use
```

---

## 📏 Evaluation

**Retrieval.** Labels can be chunk ids, whole documents, pages or substrings.
`P@K = relevant in top K ÷ K` · `R@K = relevant in top K ÷ all relevant`. An LLM can label relevance for you,
but those runs are flagged **ESTIMATED** everywhere they appear. Queries without labels are skipped with a reason.

**Answers.** The answer is split into claims and each is checked against the retrieved evidence. A
"supported" verdict needs a quote that is verified verbatim against that evidence, otherwise it is
downgraded. Correctness is reference-based when you supply a reference answer, otherwise labelled
"evidence-based LLM assessment". All answer metrics are LLM-assisted estimates.

**Comparing performance.** Ingest the same documents into each backend/index, write a labelled dataset
for your own questions, run the strategy comparison, and read recall@K together with latency.

---

## 🧪 Testing

```bash
pytest tests/unit            # offline: fakes replace Gemini and Serper (200+ tests)
pytest tests/integration     # live; each test skips unless its API key is set
ruff check . && mypy src api ui
```

GitHub Actions (`.github/workflows/ci.yml`) runs lint, type-checking and the unit tests on Ubuntu **and
Windows**; integration tests run on pushes to `main` when the `GEMINI_API_KEY` secret exists.

---

## 🩺 Troubleshooting

| Symptom | Fix |
|---|---|
| `404 models/gemini-pro is not found` | That model is retired. Run `python scripts/list_models.py` and set `LLM_MODEL`, `VISION_MODEL`, `RERANKING_MODEL`, `EMBEDDING_MODEL` in your **existing** `.env` (it isn't updated automatically). |
| `Embedding failed` during ingest | Usually the same cause: `text-embedding-004` was shut down. Use `models/gemini-embedding-001` and re-ingest. |
| `IndexCorruptionError … unreadable` | Delete `data\faiss` (FAISS) or `chroma_db\` (ChromaDB) and re-ingest. Your PDFs are untouched. |
| `…was built with embedding model '…' but the …` | The index was built with a different embedding model. Delete the index folder and re-ingest, or switch back. |
| mypy/ruff errors about files like `hybrid_retriever.py` | Leftovers from an older version of the project. Remove files that are no longer part of the project. |
| Token counts look approximate | tiktoken data couldn't be downloaded, so a regex fallback is used (the UI warns you). |

---

## ⚠️ Known limitations

<details open>
<summary>Please read before relying on it</summary>

- **MMS is not implemented.** It was named in the requirements without a definition, so it shows as N/A everywhere. Provide the definition and register it with `src.evaluation.metrics.register_metric("MMS", fn)`.
- **Live Gemini and Serper calls were not exercised in development.** Unit tests use deterministic fakes; integration tests exist but need your keys.
- **`google-generativeai` is deprecated** by Google and kept to reuse the existing integration. Migrating to `google-genai` only touches `src/generation/llm_client.py` and `src/embedding/gemini_embedder.py`.
- **Model names** change over time; `scripts/list_models.py` shows what your key supports. Changing the embedding model requires re-ingesting — the store refuses to mix models or dimensions.
- **No KV-cache.** Gemini exposes no transformer KV-cache controls, so none is claimed. Only the application-level caches above exist.
- **Web search** calls Serper's REST API directly with `httpx` (no LangChain) and needs `SERPER_API_KEY`.
- **Scale.** Single-process and file-based (SQLite, local FAISS files): built for a workstation or small team, not a multi-node deployment.
- **Scanned PDFs** (no text layer) are OCR'd and embedded images described with the Gemini vision model; that path is inherited from the original code.
</details>

---

<div align="center">

**Key modules:** `src/chunking` · `src/vector_store` + `src/indexing` · `src/retrieval` · `src/optimization` ·
`src/agents` · `src/memory` · `src/cache` · `src/generation` · `src/evaluation` · `src/rag_pipeline.py` · `api/` · `ui/`

</div>
