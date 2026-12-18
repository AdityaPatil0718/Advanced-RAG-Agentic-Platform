# Advanced RAG + Agentic Platform for PDFs (v3)

A local-first RAG system for PDFs: layout-aware chunking, two vector databases (FAISS and ChromaDB),
hybrid dense + BM25 retrieval, HyDE, multi-query, LLM reranking, context compression, a tool-using
agent (document search + web search), per-user conversation memory, layered caching, citations
that are validated against real evidence, and built-in retrieval and answer evaluation.

It runs entirely on your machine from VS Code. There is no Docker, Makefile or batch-file setup.

## Quick start (VS Code)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements/dev.txt     # or requirements.txt for runtime only
cp .env.example .env                    # then put your GEMINI_API_KEY in .env
```

Run from the **Run and Debug** panel (`.vscode/launch.json` is included):

| Configuration | What it starts |
|---|---|
| **Streamlit UI** | the dashboard at http://localhost:8501 |
| **FastAPI (uvicorn)** | the REST API at http://localhost:8000 (docs at `/docs`) |
| **Pytest (unit)** | the offline test suite |

Or from a terminal: `streamlit run ui/app.py`, `uvicorn api.main:app --reload`, `pytest tests/unit`.

Before first use, run `python scripts/list_models.py` to confirm your key can use the configured models.

The UI and API share one pipeline implementation. The UI calls it directly (no HTTP hop), so you do
not need the API running to use the dashboard. All state lives under `data/` (indexes, caches,
sessions, evaluation history, saved configuration) and survives restarts.

## What each dashboard tab does

- **Configuration** – only the controls that apply to the selected backend/strategy are shown
  (e.g. nothing about IVF appears when HNSW is selected, and ChromaDB never shows FAISS index types).
  Values are validated, saved to `data/config/app_config.json`, and applied on *Save*.
- **Documents** – upload, **preview chunks before ingesting** (count, avg/min/max tokens, measured
  overlap, page→chunk mapping, per-chunk inspector), then ingest. Shows vector-DB stats, effective
  index type, index parameters and any fallback notes.
- **Chat** – streamed answers, session id, citations with PDF/Web badges, retrieved context with
  per-stage scores, tool calls, web results, memory used, retrieval trace and timings.
- **Retrieval evaluation** – Precision@K / Recall@K across strategies (Dense, BM25, Hybrid,
  Hybrid+rerank, HyDE, and FAISS Flat/IVF/HNSW), charts, saved history.
- **Answer evaluation** – faithfulness, hallucination rate, relevance, correctness, citation
  correctness, each with explanation and evidence.
- **Monitoring & caches** – latency percentiles per stage, token usage, tool stats, errors, cache
  hit rates/sizes/invalidation history, and clear buttons.

## Architecture

```
PDF/TXT/MD ──► ingestion ──► chunking ──► embeddings ──► vector store (FAISS | Chroma)
 (PyMuPDF layout,            (fixed | structure-aware |        ▲
  tables, images)             semantic | recursive | …)        │ version string changes on every write
                                                               │ → cache + BM25 index identity
question ─► preprocess ─► [rewrite follow-up] ─► HyDE / multi-query ─► dense ┐
                                                                     BM25  ├─► fusion (RRF | weighted)
                                                                           ┘        │
                         answer ◄─ citations ◄─ token packing ◄─ compression ◄─ rerank
                            ▲
   tool agent (document_search always first; web_search only when the model decides) + memory
```

Key modules: `src/chunking/`, `src/vector_store/` + `src/indexing/`, `src/retrieval/`,
`src/optimization/`, `src/agents/`, `src/memory/`, `src/cache/`, `src/generation/`,
`src/evaluation/`, `src/rag_pipeline.py` (orchestrator), `api/`, `ui/`.

## How the main algorithms work

**Chunking.**
*Fixed-size* slides a token window with overlap over the whole document, keeping a per-token page map
so chunks spanning pages record `page_num`…`page_end`.
*Structure-aware* reads PyMuPDF layout blocks, detects headings from font size/boldness/numbering
patterns, builds a section tree, keeps tables and lists as atomic units, merges tiny chunks, and
stores the section path (embedded with the text). When no headings can be detected it falls back to
paragraphs and records `structure_fallback` in chunk metadata (shown in the UI).
*Semantic* embeds sentences and starts a new chunk where neighbouring-sentence similarity falls below
a threshold, within min/max token bounds.

**FAISS index types and the accuracy/latency trade-off.** Vectors are unit-normalised and searched by
inner product (= cosine). *Flat* compares against every vector: exact, but query time grows linearly.
*IVF* clusters vectors (`nlist`) and searches only the `nprobe` nearest clusters: faster, but a true
neighbour in an unsearched cluster is missed (raise `nprobe` for recall). IVF needs training data
(about 39+ vectors per cluster); on small corpora it reduces `nlist` or falls back to Flat and says
so. *HNSW* walks a layered proximity graph: fast and usually high recall, at the cost of memory and
build time; `efSearch` trades recall for latency, `M`/`efConstruction` shape the graph. Use the
**Retrieval evaluation** tab to measure this on your own data instead of trusting defaults.
ChromaDB has its own HNSW index (`max_neighbors`, `ef_construction`, `ef_search`); the FAISS index
types are not Chroma options. Changing Chroma's creation-time parameters rebuilds the collection from
stored vectors (no re-embedding).

**Hybrid retrieval.** BM25 is a real inverted-index Okapi implementation over chunk text plus
source/section metadata (rebuilt when the store version changes). Dense and BM25 rankings are fused by
Reciprocal Rank Fusion, `score = Σ w / (k + rank)`, or by min-max-normalised weighted sum.

**HyDE.** The LLM writes a hypothetical answer that is embedded to find real passages. That text is
*only* a search query: it is never added to the evidence, never cited, and never sent to the answer
prompt (covered by a test).

**Reranking.** The LLM scores candidates; the rerank score is stored separately from the retrieval
score. If reranking fails the original order is returned, flagged `reranked=False` with the reason,
and degraded results are not cached.

**Compression and token packing.** Near-duplicates are removed (provenance of removed chunks is kept),
adjacent chunks merged, optionally only query-relevant sentences kept, then chunks are packed into the
token budget with sentence-boundary truncation.

**Citations.** Evidence is numbered `[1]…`, PDF sources first, then web. After generation every `[n]`
is validated; markers that do not match a real source are removed and recorded in the trace. Memory
is not citable.

**Memory.** Sessions are stored per `user_id`; every access verifies ownership (another user gets a
403, never data). When a session exceeds a token threshold, older turns are summarised into a rolling
summary and archived — only if summarisation succeeds. Summaries of the same user's *other* sessions
can be retrieved by similarity.

**Caching.** Three application-level caches (embeddings, retrieval results, answers), keyed on store
version, strategy, filters, model and memory fingerprint, with TTL. Ingesting or deleting documents or
changing index settings invalidates retrieval and answer caches. Answers that used web results are
not cached.

## API

Prefix `/api/v1`. Authentication is off by default (single local user). Set `ENABLE_AUTH=true` and
`API_KEY` or `API_KEYS="alice:key1,bob:key2"`; send `X-API-Key` or `Authorization: Bearer`. Each
key maps to a user, which is what isolates sessions.

| Endpoint | Purpose |
|---|---|
| `POST /ingest/upload` | upload PDF/TXT/MD (size, count, extension and `%PDF-` checks) |
| `GET /documents`, `DELETE /documents/{id}` | list / remove |
| `POST /query`, `POST /query/stream` (SSE) | answer; `evaluate: true` adds answer evaluation |
| `POST /query/evaluate` | evaluate a given answer |
| `POST/GET/DELETE /sessions…` | sessions and memory |
| `GET/PUT /config` | read / change configuration |
| `GET /evaluation/strategies`, `POST /evaluation/retrieval`, `GET /evaluation/retrieval/history` | retrieval benchmark |
| `GET /admin/health`, `/admin/metrics`, `/admin/cache` (`DELETE` clears) | operations |

Command-line helpers: `python scripts/ingest_batch.py <dir|file>` and
`python scripts/eval_run.py retrieval dataset.json --faiss-indexes` / `answers cases.json`.

## Evaluation

*Retrieval:* labels can be chunk ids, whole documents, pages, or substrings. P@K = relevant in top K ÷ K;
R@K = relevant in top K ÷ all relevant. You can have an LLM label relevance, but those runs are
flagged **ESTIMATED** everywhere they appear. Queries without labels are skipped with a reason.

*Answers:* the answer is split into claims; each is checked against the retrieved evidence, and a
"supported" verdict needs a quote that is verified verbatim against that evidence (otherwise it is
downgraded). Correctness is reference-based when you supply a reference answer, otherwise labelled
"evidence-based LLM assessment". Any step that fails yields **N/A** or **ERROR** with the reason, never
a made-up score. All answer metrics are LLM-assisted estimates.

*Comparing performance:* ingest the same documents into each backend/index, write a labelled dataset
for your own questions, and run the strategy comparison. Look at recall@K and latency together.

## Testing

```bash
pytest tests/unit                 # offline: fakes replace Gemini and Serper
pytest tests/integration          # live; each test skips unless its key is set
ruff check . && mypy src
```

## Known limitations — please read

- **MMS is not implemented.** The requirements named a metric called MMS without defining it, so it is
  shown as N/A everywhere. Provide the definition and register it with
  `src.evaluation.metrics.register_metric("MMS", fn)`.
- **Live Gemini and Serper calls are untested here.** The unit tests use deterministic fakes; the
  integration tests exist but need your keys. Expect to tune model names in `.env`.
- **`google-generativeai` is deprecated** by Google. It is kept to reuse the existing integration;
  migrating to `google-genai` only touches `src/generation/llm_client.py` and
  `src/embedding/gemini_embedder.py`.
- **Model names.** `gemini-pro` and `text-embedding-004` are shut down. Defaults are now
  `gemini-2.5-flash` and `models/gemini-embedding-001`, but which models your key can use varies, so run
  `python scripts/list_models.py` — it lists what your key supports and flags any configured model that is
  missing. Set the ones you want in `.env` (**an existing `.env` is not updated automatically**). Changing the
  embedding model requires re-ingesting; the store refuses to mix models or dimensions.
- **No KV-cache.** Gemini exposes no transformer KV-cache controls, so none is claimed. Only the
  application-level caches above exist.
- **Web search** calls Serper's REST API directly with `httpx` (no LangChain dependency) and needs
  `SERPER_API_KEY`.
- **Token counts** use tiktoken when its data can be downloaded, otherwise a regex approximation (the
  UI warns when this is active). Counts are approximate for Gemini either way.
- **Scale.** Everything is single-process and file-based (SQLite, local FAISS files). It is built for a
  personal/team workstation, not a multi-node deployment.
- **Scanned PDFs** (no text layer) are OCR'd and embedded images are described with the Gemini vision model. That path is
  inherited from the original code and, like all live calls, was not exercised here.
