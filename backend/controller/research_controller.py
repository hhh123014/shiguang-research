from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from backend.service import research_service
from backend.service.workflows.research_workflow import WorkflowMode

router = APIRouter()


class ResearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    topic: str = Field(min_length=1, examples=["瑞幸咖啡和库迪咖啡的价格对比"])


@router.post("/research", summary="提交研究主题")
def submit_research(request: ResearchRequest):
    return {"message": "已接收研究主题", "topic": request.topic}


class PlanRequest(ResearchRequest):
    confirm_cost: bool = Field(default=False, strict=True, description="同意本次发送给 DeepSeek 并消耗额度")


@router.post("/research/plan", summary="预览提示词或调用 DeepSeek 生成研究计划")
def research_plan(request: PlanRequest):
    return research_service.plan(request.topic, request.confirm_cost)


class WorkflowRequest(PlanRequest):
    search_concurrency: int = Field(
        default=2, ge=1, le=3, strict=True, description="一批搜索同时处理的问题数上限，1 为串行"
    )
    mode: WorkflowMode = Field(
        default="template", description="template 按模板补题，auto 自动拆题，search 搜索已有问题"
    )
    questions: list[str] = Field(default_factory=list, description="search 模式需提供 1 至 3 个不同问题")
    confirm_search: bool = Field(
        default=False, strict=True,
        description="同意将问题发给 Tavily，每批最多三次基础搜索，并发时可能同时消耗额度",
    )


@router.post("/research/workflow", summary="研究规划、并发搜索与资料去重，默认仅预览")
async def run_workflow(request: WorkflowRequest):
    return await research_service.run(request.model_dump())
