from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from api.schemas.query import QueryRequest, QueryResponse, RetrievedChunk
from src.app_state import get_pipeline
from src.core.errors import RAGError

router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    pipeline = get_pipeline()
    try:
        result = await pipeline.aquery(request.query)
        return QueryResponse(
            answer=result.answer,
            context_chunks=len(result.chunks),
            total_tokens_used=result.total_tokens_used,
            sources=result.sources,
            latency_ms=f"{result.latency_ms:.0f}",
            retrieved_chunks=[
                RetrievedChunk(
                    source=c.chunk.source,
                    page=c.chunk.page_num,
                    relevance=f"{c.relevance_score:.2f}",
                    text_preview=c.chunk.text_preview,
                )
                for c in result.chunks[:5]
            ],
        )
    except RAGError as e:
        return QueryResponse(answer=f"Error: {e}")


@router.post("/stream")
async def query_stream(request: QueryRequest):
    pipeline = get_pipeline()

    async def generate():
        from src.core.models import QueryRequest as CoreQueryRequest
        req = CoreQueryRequest(query=request.query, top_k=request.top_k, stream=True)
        resp = await pipeline.aquery(req)
        yield resp.answer

    return StreamingResponse(generate(), media_type="text/plain")
