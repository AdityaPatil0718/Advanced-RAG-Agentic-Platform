# RAG PDF System v2

Industry-grade RAG (Retrieval-Augmented Generation) pipeline for PDFs — powered by **Gemini**, **ChromaDB**, and advanced **token optimisation** strategies.

## Token Optimisation Architecture

```
PDF Upload (N pages, M images)
    │
    ▼
┌─────────────────────────────────────────────┐
│            INGESTION LAYER                    │
│  • PDF text extraction (PyMuPDF)             │
│  • Image extraction → Gemini Vision desc     │
│  • OCR fallback for scanned PDFs             │
│  • Table detection & summarisation           │
└──────────────┬──────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│            CHUNKING LAYER                    │
│  • Semantic  (paragraph/sentence bounds)     │
│  • Recursive (multi-level separator split)   │
│  • Hierarchical (parent + child chunks)      │
│  • All strategies preserve context overlap   │
└──────────────┬──────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│            EMBEDDING LAYER                   │
│  • Gemini text-embedding-004                 │
│  • LRU cache (10k entries, thread-safe)      │
│  • Rate-limit handling with exponential backoff│
└──────────────┬──────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│            VECTOR STORE                      │
│  • ChromaDB (persistent, cosine distance)    │
│  • Document-level metadata tracking          │
└──────────────┬──────────────────────────────┘
               │
    User asks a question
               │
               ▼
┌─────────────────────────────────────────────┐
│            RETRIEVAL LAYER                   │
│  • Dense retrieval (vector similarity)       │
│  • Hybrid retrieval (dense + BM25, RRF fuse) │
│  • Multi-query expansion (3 sub-queries)     │
│  • LLM-based re-ranking (relevance scoring)  │
└──────────────┬──────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│            OPTIMISATION LAYER                │
│  • Context window packing (token budget)     │
│  • Adjacent chunk merging (reduce count)     │
│  • Extractive compression (LLM-guided)       │
│  • Query expansion & intent detection        │
└──────────────┬──────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│            GENERATION LAYER                  │
│  • Gemini 1.5 Flash                          │
│  • Semantic caching (cosine similarity)      │
│  • Streaming support                         │
│  • Source citation in answers                │
└─────────────────────────────────────────────┘
```

## Key features

| Layer | Feature | Token savings |
|---|---|---|
| **Ingestion** | Image → text description | Avoids 100s-1000s of image tokens |
| **Chunking** | Semantic boundary split | Maximises info per token |
| **Embedding** | LRU cache | Zero cost on repeat texts |
| **Retrieval** | Top-K vector search | Only ~5% of total tokens retrieved |
| **Hybrid** | Dense + BM25 fusion | Better recall → fewer missed chunks |
| **Multi-query** | 3 query expansions | 2-3× recall improvement |
| **Re-ranking** | LLM relevance scoring | Discards 50% of low-value chunks |
| **Context packing** | Token budget enforcement | Never exceeds 8K context window |
| **Compression** | Extractive summarisation | ~30-50% token reduction per chunk |
| **Generation** | Semantic caching | Zero cost on similar queries |

## Project structure

```
rag-pdf-system/
├── src/                          # Core library
│   ├── core/                     #   Models, interfaces, errors
│   ├── ingestion/                #   PDF, image, OCR processors
│   ├── chunking/                 #   Semantic / recursive / hierarchical
│   ├── embedding/                #   Gemini embedder + LRU cache
│   ├── retrieval/                #   Vector / hybrid / multi-query / reranker
│   ├── generation/               #   Gemini LLM + semantic cache
│   ├── optimization/             #   Token budget, compression, query opt
│   ├── evaluation/               #   RAGAS-style metrics
│   ├── monitoring/               #   Structured logging
│   ├── config/                   #   Pydantic settings
│   ├── vector_store.py           #   ChromaDB wrapper
│   ├── rag_pipeline.py           #   Orchestrator
│   └── app_state.py              #   Shared singleton
├── api/                          # FastAPI backend
│   ├── main.py                   #   App factory
│   ├── routes/                   #   Ingest, query, admin
│   └── schemas/                  #   Request/response models
├── ui/                           # Streamlit frontend
│   └── app.py
├── tests/                        # Unit + integration tests
├── scripts/                      # Batch ingest + eval runner
├── .github/workflows/            # CI/CD pipeline
├── requirements/                 # base / dev / prod
├── pyproject.toml
├── Makefile
└── README.md
```

## Quick start

```bash
# Install
cd rag-pdf-system
pip install -r requirements/base.txt

# Set API key
echo "GEMINI_API_KEY=your_key_here" > .env

# Run UI
streamlit run ui/app.py

# Or run API
uvicorn api.main:app --reload
```

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/ingest/upload` | Upload PDF(s) |
| `DELETE` | `/api/v1/ingest/clear` | Clear all data |
| `GET` | `/api/v1/ingest/stats` | System statistics |
| `POST` | `/api/v1/query` | Ask a question |
| `POST` | `/api/v1/query/stream` | Streaming answer |
| `GET` | `/api/v1/admin/health` | Health check |

## Evaluation

```bash
python scripts/eval_run.py --queries "What is ML?" "Explain NLP"
python scripts/ingest_batch.py ./pdfs/
```

## Testing

```bash
make test           # unit + integration
make test-unit      # unit only (no API key needed)
make lint           # ruff + mypy
```
