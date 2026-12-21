from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.service import task_service

router = APIRouter()


class TaskCreateRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    topic: str = Field(min_length=1, max_length=200)


class TaskResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm_cost: bool = Field(default=False, strict=True, description="确认重新调用 DeepSeek 生成已保存大纲的报告；已完成步骤不需要")


class TaskUsageCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["not_executed", "executed", "unknown"]
    note: str = Field(default="", max_length=500)


@router.post("/research/tasks", summary="创建可断点恢复的研究任务（只记主题，不调用模型）")
def create_research_task(request: TaskCreateRequest):
    return task_service.create(request.topic)


@router.get("/research/tasks", summary="列出本机保存的研究任务，服务重启后仍可找到")
def list_research_tasks(limit: int = 50):
    return task_service.list_tasks(limit)


@router.get("/research/tasks/{task_id}", summary="查看研究任务保存的进度快照")
def get_research_task(task_id: str):
    return task_service.get(task_id)


@router.post("/research/tasks/{task_id}/resume", summary="查看下一步或按已保存大纲继续；默认免费预览，确认后才调用模型")
def resume_research_task(task_id: str, request: TaskResumeRequest):
    return task_service.resume(task_id, request.confirm_cost)


@router.post("/research/tasks/{task_id}/usage-check", summary="登记人工用量的核对结论：未执行/已执行/仍不明")
def settle_task_usage_check(task_id: str, request: TaskUsageCheckRequest):
    try:
        return task_service.settle_usage(task_id, request.outcome, request.note)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
