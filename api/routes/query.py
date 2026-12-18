from __future__ import annotations

import json

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from api.schemas.query import AnswerEvalRequest, QueryRequest, QueryResponse, RetrievedChunk
from api.security import current_user
from src.app_state import get_pipeline
from src.core.errors import RAGError
from src.core.models import AnswerEvaluation
from src.core.models import QueryRequest as CoreRequest
from src.core.models import QueryResponse as CoreResponse

router = APIRouter(prefix="/query", tags=["query"])


def _core(req: QueryRequest, user: str) -> CoreRequest:
    return CoreRequest(
        query=req.query, top_k=req.top_k, session_id=req.session_id, user_id=user,
        filters=req.filters, reference_answer=req.reference_answer, stream=req.stream,
    )


def _to_api(result: CoreResponse, evaluation: AnswerEvaluation | None = None) -> QueryResponse:
    return QueryResponse(
        answer=result.answer,
        context_chunks=len(result.chunks),
        total_tokens_used=result.total_tokens_used,
        sources=result.sources,
        latency_ms=f"{result.latency_ms:.0f}",
        retrieved_chunks=[
            RetrievedChunk(
                chunk_id=c.chunk.id, source=c.chunk.source, page=c.chunk.page_label,
                relevance=f"{(c.rerank_score if c.rerank_score is not None else c.score):.2f}",
                retrieval_score=c.score, rerank_score=c.rerank_score,
                methods=c.retrieval_methods, text_preview=c.chunk.text_preview,
            )
            for c in result.chunks
        ],
        citations=result.citations, web_results=result.web_results, tool_calls=result.tool_calls,
        session_id=result.session_id, cached=result.cached,
        fallbacks=result.trace.get("fallbacks", []), memory_context=result.memory_context,
        evaluation=evaluation,
    )


@router.post("", response_model=QueryResponse)
async def query_documents(request: QueryRequest, user: str = Depends(current_user)):
    pipeline = get_pipeline()
    result = await pipeline.aquery(_core(request, user))
    evaluation = None
    if request.evaluate:
        evaluation = await pipeline.evaluate_answer(result, request.query, request.reference_answer)
    return _to_api(result, evaluation)


@router.post("/stream")
async def query_stream(request: QueryRequest, user: str = Depends(current_user)):
    """Server-Sent Events: ``token`` events carry text as Gemini streams it; the last
    ``final`` event carries citations and metadata. Cached / no-evidence answers are sent as a
    single token event with ``streamed: false``."""
    pipeline = get_pipeline()
    core = _core(request, user)

    async def events():
        try:
            async for ev in pipeline.astream(core):
                if ev["type"] == "token":
                    yield f"data: {json.dumps({'type': 'token', 'text': ev['text'], 'streamed': ev['streamed']})}\n\n"
                else:
                    payload = _to_api(ev["response"]).model_dump(mode="json")
                    yield f"data: {json.dumps({'type': 'final', 'response': payload})}\n\n"
        except RAGError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/evaluate", response_model=AnswerEvaluation, tags=["evaluation"])
async def evaluate_answer(request: AnswerEvalRequest, _: str = Depends(current_user)):
    return await get_pipeline().answer_evaluator.evaluate(
        request.question, request.answer, request.citations, request.reference_answer
    )
