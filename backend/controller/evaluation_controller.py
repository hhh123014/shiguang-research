from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.service.evaluation import evaluation

router = APIRouter()


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[dict] = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=20, strict=True)


@router.post("/research/evaluations", summary="用固定问题集的逐题记录算命中率、漏答率、引用支持、耗时与费用")
def evaluate_question_set(request: EvaluationRequest):
    try:
        return evaluation.evaluate_records(request.records, request.top_k)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/research/evaluations/question-set", summary="查看当前评估问题集（题目与预期出处标识）")
def evaluation_question_set():
    return {"items": evaluation.load_fixed_set()}


@router.get("/research/evaluation-experiment", summary="查看第26步质量实验的真实量化指标")
def evaluation_experiment():
    try:
        return evaluation.load_experiment()
    except FileNotFoundError:
        raise HTTPException(404, "还没有质量实验报告。") from None
