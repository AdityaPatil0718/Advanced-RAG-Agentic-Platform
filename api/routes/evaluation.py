from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from api.security import current_user
from src.app_state import get_pipeline
from src.evaluation.retrieval_evaluator import DEFAULT_KS, EvalDataset, EvalRun, preset_strategies

router = APIRouter(prefix="/evaluation", tags=["evaluation"], dependencies=[Depends(current_user)])


class RetrievalEvalRequest(BaseModel):
    dataset: EvalDataset
    strategies: list[str] | None = Field(default=None, description="Preset names; default all")
    ks: list[int] = Field(default_factory=lambda: list(DEFAULT_KS))
    use_llm_judge: bool = False


@router.get("/strategies")
async def list_strategies():
    p = get_pipeline()
    return [s.name for s in preset_strategies(p.config.retrieval, p.config.vector_store)]


@router.post("/retrieval", response_model=EvalRun)
async def run_retrieval_eval(req: RetrievalEvalRequest):
    p = get_pipeline()
    presets = preset_strategies(p.config.retrieval, p.config.vector_store)
    chosen = presets if req.strategies is None else [s for s in presets if s.name in req.strategies]
    if not chosen:
        raise HTTPException(400, "No matching strategies")
    return await p.retrieval_evaluator().evaluate(
        req.dataset, chosen, tuple(req.ks), use_llm_judge=req.use_llm_judge
    )


@router.get("/retrieval/history", response_model=list[EvalRun])
async def retrieval_history():
    return get_pipeline().eval_history.load()
