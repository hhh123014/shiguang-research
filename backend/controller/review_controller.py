from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.service.workflows import human_review_graph
from backend.service.workflows.integrated_report import resume_integrated_report

router = APIRouter()


class ReviewGraphStartRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    topic: str = Field(min_length=1, max_length=200)
    draft: str | None = Field(default=None, max_length=20000)


class ReviewGraphResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject", "edit"]
    feedback: str = Field(default="", max_length=500)
    draft: str | None = Field(default=None, max_length=20000)


@router.post("/research/review-graph/start", summary="启动带 LangGraph 原生检查点的人工审批图：到确认点 interrupt，等 Command(resume) 才继续")
def start_review_graph(request: ReviewGraphStartRequest):
    return human_review_graph.start_review(request.topic, request.draft)


@router.get("/research/review-graph/{thread_id}", summary="查看人工审批图的持久检查点、下一个节点与中断内容")
def get_review_graph(thread_id: str):
    try:
        return human_review_graph.get_review(thread_id)
    except KeyError:
        raise HTTPException(404, "没有这个 thread_id。") from None


@router.post("/research/review-graph/{thread_id}/resume", summary="用 LangGraph 的 Command(resume=...) 把人工决定送回中断的图：批准、退回或改稿")
def resume_review_graph(thread_id: str, request: ReviewGraphResumeRequest):
    if request.decision == "edit" and request.draft is None:
        raise HTTPException(422, "改稿必须带 draft。")
    try:
        return human_review_graph.resume_review(thread_id, request.model_dump())
    except KeyError:
        raise HTTPException(404, "没有这个 thread_id。") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.post("/research/report/full/approvals/{thread_id}/resume", summary="一体化审批恢复：approve 后从已存大纲续跑逐节生成，reject 终止，edit 改稿后再暂停")
def resume_integrated_approval(thread_id: str, request: ReviewGraphResumeRequest):
    try:
        return resume_integrated_report(thread_id, request.decision, request.feedback, request.draft)
    except KeyError:
        raise HTTPException(404, "没有这个 thread_id。") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
