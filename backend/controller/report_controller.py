from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from backend.service import report_service
from backend.service.reports import charts
from backend.service.reports.claim_review import take_claim_review
from backend.service.reports.reporting import generate_report
from backend.service.workflows.integrated_report import run_integrated_report

router = APIRouter()


class ReportOutlineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preview_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="多问题逐题融合返回的一次性 preview_id")
    task_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", description="可选：把生成的大纲快照存入断点任务")


class ReportGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="研报大纲返回的 report_id")
    confirm_cost: bool = Field(default=False, strict=True, description="确认把大纲中的章节问题和资料来源发给 DeepSeek")


@router.post("/research/report/outline", summary="消费逐题预览生成研报大纲：全局资料编号、研究范围、章节与局限，不调用模型")
def report_outline(request: ReportOutlineRequest):
    return report_service.outline(request.preview_id, request.task_id)


@router.post("/research/report/generate", summary="确认大纲后逐节生成研报、校验引用并汇总摘要与资料目录")
def report_generate(request: ReportGenerationRequest):
    return generate_report(request.report_id, request.confirm_cost)


class ReportReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="研报生成返回的一次性 claim review 编号")


@router.post("/research/report/review", summary="读取研报生成后的待人工复核线索，不调用模型")
def report_review(request: ReportReviewRequest):
    return take_claim_review(request.review_id)


@router.get("/research/tasks/{task_id}/report", summary="查看完整研报：结构、正文、引用、局限和全部修订记录")
def view_research_report(task_id: str):
    return report_service.view(task_id)


@router.get("/research/tasks/{task_id}/export", summary="导出完整研报：markdown、html 或 json，直接从保存结果生成")
def export_research_report(task_id: str, fmt: Literal["markdown", "html", "json"] = "markdown"):
    item = report_service.export(task_id, fmt)
    extension = {"markdown": "md", "html": "html", "json": "json"}[fmt]
    filename = f"report-{task_id[:8]}.{extension}"
    return Response(content=item["content"], media_type=item["media_type"],
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


class ReportChartRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    chart_id: str | None = Field(default=None, max_length=20)
    title: str = Field(min_length=1, max_length=200)
    unit: str = Field(min_length=1, max_length=20)
    section_id: str | None = None
    labels: list[str] = Field(min_length=2, max_length=8)
    values: list[float] = Field(min_length=2, max_length=8)
    reference_ids: list[int] = Field(min_length=1, max_length=8)


@router.post("/research/tasks/{task_id}/charts", summary="用已引用原句中的数字为完整研报添加柱状图（校验不通过不添加）")
def add_report_chart(task_id: str, request: ReportChartRequest):
    try:
        return report_service.add_chart(task_id, request.model_dump())
    except charts.ChartError as exc:
        raise HTTPException(422, str(exc)) from None


class IntegratedReportRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    topic: str = Field(min_length=1, max_length=200)
    confirm_cost: bool = Field(default=False, strict=True)
    confirm_search: bool = Field(default=False, strict=True)
    top_k: int = Field(default=5, ge=2, le=8, strict=True)
    web_query: str | None = Field(default=None, max_length=400)
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    require_approval: bool = Field(default=False, strict=True)


@router.post("/research/report/full", summary="一体化研报工作流：一个入口从主题自动拆题、搜索、大纲、逐节生成并保存任务")
async def integrated_report_workflow(request: IntegratedReportRequest):
    return await run_integrated_report(**request.model_dump())
