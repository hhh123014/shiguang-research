from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.service import revision

router = APIRouter()


class TaskPauseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position: str = Field(pattern=r"^(?:outline|section:S\d+)$", description="暂停在大纲处或某一节")


class RevisionProposeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    target_type: Literal["outline", "section"]
    target_id: str = Field(min_length=1, max_length=50)
    proposed_text: str = Field(min_length=1, max_length=20000)
    reason: str = Field(min_length=1, max_length=500)


class RevisionDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["accept", "reject"]
    note: str = Field(default="", max_length=500)


@router.post("/research/tasks/{task_id}/pause", summary="在研究任务的大纲或章节处暂停，等待人工修改")
def pause_research_task(task_id: str, request: TaskPauseRequest):
    try:
        return revision.pause(task_id, request.position)
    except revision.RevisionError as exc:
        raise HTTPException(422, str(exc)) from None


@router.post("/research/tasks/{task_id}/unpause", summary="继续已暂停的研究任务")
def unpause_research_task(task_id: str):
    return revision.unpause(task_id)


@router.post("/research/revisions", summary="提交一条人工修订提案（暂停后、未确认前不改原报告）")
def propose_revision(request: RevisionProposeRequest):
    try:
        return revision.propose(**request.model_dump())
    except revision.RevisionError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/research/revisions", summary="查看修订记录；可按 task_id 过滤")
def list_revisions(task_id: str | None = None):
    items = revision.get_book().history(task_id)
    return {"count": len(items), "items": items}


@router.post("/research/revisions/{revision_id}/decision", summary="确认或退回修订；确认章节正文前重新检查引用编号")
def decide_revision(revision_id: int, request: RevisionDecisionRequest):
    try:
        return revision.get_book().decide(revision_id, request.decision, request.note)
    except revision.RevisionError as exc:
        raise HTTPException(422, str(exc)) from None
