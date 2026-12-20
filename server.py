import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

import charts
import evaluation
import human_review_graph
import observability
import usage_ledger
import report_output
from integrated_report import run_integrated_report, resume_integrated_report
from pydantic import BaseModel, ConfigDict, Field, field_validator

from deepseek_client import MODEL, build_messages, generate_plan
from claim_review import take_claim_review
import task_store
from task_store import TaskNotFound
import revision
from multi_fusion import answer_multi_fusion, build_multi_fusion_preview
from reporting import generate_report, report_outline_from_preview
from document_parser import MAX_BYTES, document_asset
from research_workflow import RetrievalStrategy, WorkflowMode, workflow
from text_chunking import DEFAULT_SIZE

app = FastAPI(
    title="拾光研报",
    description="研究规划与联网搜索分别确认。文档解析、BGE-M3 向量化与 Milvus 检索在本机运行。",
)
app.mount("/assets", StaticFiles(directory=str(Path(__file__).with_name("frontend") / "dist" / "assets")), name="frontend-assets")

observability.install_observability(app)


class ResearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    topic: str = Field(min_length=1, examples=["瑞幸咖啡和库迪咖啡的价格对比"])


@app.post("/research", summary="提交研究主题")
def submit_research(request: ResearchRequest):
    return {"message": "已接收研究主题", "topic": request.topic}


class PlanRequest(ResearchRequest):
    confirm_cost: bool = Field(default=False, strict=True, description="同意本次发送给 DeepSeek 并消耗额度")


@app.post("/research/plan", summary="预览提示词或调用 DeepSeek 生成研究计划")
def research_plan(request: PlanRequest):
    if not request.confirm_cost:
        return {"preview": True, "model": MODEL, "messages": build_messages(request.topic)}

    result = generate_plan(request.topic)
    return {"preview": False, "topic": request.topic, **result}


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


@app.post("/research/workflow", summary="研究规划、并发搜索与资料去重，默认仅预览")
async def run_workflow(request: WorkflowRequest):
    # 最长正常路径为 9 步，另设总步数保护，防止以后改图时意外循环。
    state = await workflow.ainvoke(request.model_dump(), config={"recursion_limit": 12})
    return {
        "mode": state["mode"],
        "topic": state["topic"],
        "questions": state["questions"],
        "rounds": state["rounds"],
        "steps": state["steps"],
        **state["result"],
    }


@app.post("/research/documents", summary="本地解析、清洗和分块，可选向量化（文字版 PDF，最多 10 MB、20 页）")
async def upload_document(
    file: UploadFile,
    topic: str = Form("文档研究"),
    chunk_size: int = Form(DEFAULT_SIZE, ge=64, le=2000, description="正文块大小，按字符计"),
    chunk_overlap: int | None = Form(None, ge=0, description="重叠目标，默认块大小的十分之一，最多一半"),
    embed: bool = Form(False, description="分块后继续使用本地 BGE-M3 生成向量"),
    index_vectors: bool = Form(False, description="自动向量化并写入本机 Milvus，包含生成向量这一步"),
):
    overlap = chunk_size // 10 if chunk_overlap is None else chunk_overlap
    try:
        if overlap > chunk_size // 2:
            raise HTTPException(422, "重叠长度不能超过块大小的一半。")
        data = await file.read(MAX_BYTES + 1)
    finally:
        await file.close()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "练习版每份文档最大 10 MB。")
    # 文件名只用作引用标签，绝不拿它拼接本地存储路径。
    name = (file.filename or "").replace("\\", "/").split("/")[-1].strip()
    state = await workflow.ainvoke({
        "topic": topic.strip() or "文档研究", "pdf_data": data, "embed": embed,
        "index_vectors": index_vectors,
        "source_name": name[:255] or "document.pdf", "chunk_size": chunk_size, "chunk_overlap": overlap,
    })
    return {"topic": state["topic"], "steps": state["steps"], **state["result"]}


@app.post("/research/documents/{doc_id}/embed", summary="复用已有分块，在本机生成 BGE-M3 向量")
async def embed_existing_document(doc_id: str):
    state = await workflow.ainvoke({"topic": "已有文档向量化", "existing_document_id": doc_id})
    return {"steps": state["steps"], **state["result"]}


@app.post("/research/documents/{doc_id}/index", summary="将第十二步的向量清单写入本机 Milvus")
async def index_existing_document(doc_id: str):
    state = await workflow.ainvoke({
        "topic": "已有向量入库", "existing_document_id": doc_id, "index_vectors": True,
    })
    return {"steps": state["steps"], **state["result"]}


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=1000, examples=["两家店的拿铁实际各付多少钱？"])
    strategy: RetrievalStrategy = Field(
        default="rerank", description="vector 向量，keyword 关键词，hybrid 混合，rerank 混合后重排序",
    )
    top_k: int = Field(default=3, ge=1, le=20, strict=True, description="最多返回几块资料")
    document_id: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{32}$", description="留空检索所有已入库文档",
    )


@app.post("/research/retrieve", summary="用自然语言检索本机已入库的文档，返回原文和出处")
async def retrieve(request: RetrieveRequest):
    state = await workflow.ainvoke({
        "topic": request.question, "retrieve": True, "top_k": request.top_k,
        "filter_document_id": request.document_id, "strategy": request.strategy,
    })
    return {"steps": state["steps"], **state["result"]}


class AnswerRequest(RetrieveRequest):
    top_k: int = Field(default=5, ge=1, le=20, strict=True, description="最多检索几块资料，默认五块")
    confirm_cost: bool = Field(
        default=False, strict=True, description="同意本次把问题及检索到的编号原文发给 DeepSeek 并消耗额度",
    )


@app.post("/research/answer", summary="知识库问答，默认只在本机预览，确认后发送问题与资料给 DeepSeek")
async def answer_from_knowledge(request: AnswerRequest):
    state = await workflow.ainvoke({
        "topic": request.question, "answer_from_sources": True, "top_k": request.top_k,
        "strategy": request.strategy,
        "filter_document_id": request.document_id, "confirm_cost": request.confirm_cost,
    })
    return {"steps": state["steps"], **state["result"]}


class FusionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=1000, description="用于本地检索、统一排序和问答的完整问题")
    web_query: str = Field(min_length=1, max_length=400, description="单独填写的公开搜索词，仅此字段发给 Tavily")
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", description="留空检索所有已入库文档")
    top_k: int = Field(default=5, ge=2, le=8, strict=True, description="最多选几段，尽量保留两种来源")
    confirm_search: bool = Field(default=False, strict=True, description="确认仅发送公开搜索词做一次基础搜索")


class FusionConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preview_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="双来源预览返回的一次性编号，最长有效十五分钟")
    confirm_cost: bool = Field(default=False, strict=True, description="确认把预览中的问题和编号资料发给 DeepSeek")


class MultiFusionQuestion(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question_id: int = Field(ge=1, le=3, strict=True, description="沿用拆题返回的原始题号，1 至 3")
    question: str = Field(min_length=1, max_length=1000, description="完整问题，用于本地检索、排序和问答")
    web_query: str = Field(min_length=1, max_length=400, description="仅此字段的公开搜索词会发给 Tavily")
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", description="本题指定的本地文档；留空用请求级默认值")


class MultiFusionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    topic: str = Field(min_length=1, max_length=200, description="本轮研究主题")
    questions: list[MultiFusionQuestion] = Field(min_length=3, max_length=3, description="固定三个问题，各自配对公开搜索词")
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", description="三个问题共同默认的本地文档编号，可被题目单独覆盖")
    top_k: int = Field(default=5, ge=2, le=8, strict=True, description="每题最多选几段，尽量保留两种来源")
    confirm_search: bool = Field(default=False, strict=True, description="确认仅把去重后的公开搜索词发给 Tavily，同一词只搜一次")

    @field_validator("questions")
    @classmethod
    def distinct_question_ids_and_text(cls, questions: list[MultiFusionQuestion]) -> list[MultiFusionQuestion]:
        if len({item.question_id for item in questions}) != 3:
            raise ValueError("三个问题的 question_id 必须各不相同")
        seen = set()
        for item in questions:
            key = "".join(item.question.split()).casefold().rstrip("?？")
            if not key or key in seen:
                raise ValueError("问题不能为空或重复")
            seen.add(key)
        return questions


@app.post("/research/fusion", summary="多来源检索与融合预览，默认不联网，始终不调用问答模型")
async def fusion_preview(request: FusionRequest):
    state = await workflow.ainvoke({
        "topic": request.question, "fusion": True, "strategy": "rerank", "top_k": request.top_k,
        "filter_document_id": request.document_id, "web_query": request.web_query,
        "confirm_search": request.confirm_search,
    })
    return {"steps": state["steps"], **state["result"]}


@app.post("/research/fusion/answer", summary="确认已预览的双来源资料，生成并校验回答，不再联网搜索")
async def fusion_answer(request: FusionConfirmation):
    state = await workflow.ainvoke({"topic": "确认融合回答", **request.model_dump()})
    return {"steps": state["steps"], **state["result"]}


@app.post("/research/multi-fusion", summary="多问题逐题融合预览：每题独立证据，同一公开词只搜一次，默认不联网")
async def run_multi_fusion(request: MultiFusionRequest):
    return await build_multi_fusion_preview(
        request.topic, [item.model_dump() for item in request.questions], top_k=request.top_k,
        confirm_search=request.confirm_search, document_id=request.document_id,
    )


@app.post("/research/multi-fusion/answer", summary="确认逐题预览后生成并校验回答，不再联网搜索")
def multi_fusion_answer(request: FusionConfirmation):
    return answer_multi_fusion(request.preview_id, request.confirm_cost)


class ReportOutlineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preview_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="多问题逐题融合返回的一次性 preview_id")
    task_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", description="可选：把生成的大纲快照存入断点任务")


class ReportGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="研报大纲返回的 report_id")
    confirm_cost: bool = Field(default=False, strict=True, description="确认把大纲中的章节问题和资料来源发给 DeepSeek")


@app.post("/research/report/outline", summary="消费逐题预览生成研报大纲：全局资料编号、研究范围、章节与局限，不调用模型")
def report_outline(request: ReportOutlineRequest):
    if request.task_id:
        try:
            task_store.STORE.get_task(request.task_id)
        except TaskNotFound:
            raise HTTPException(404, "研究任务不存在。")
    result = report_outline_from_preview(request.preview_id)
    if request.task_id:
        snapshot = dict(result, kind="report_outline")
        task_store.STORE.save_outline(request.task_id, snapshot)
    return result


@app.post("/research/report/generate", summary="确认大纲后逐节生成研报、校验引用并汇总摘要与资料目录")
def report_generate(request: ReportGenerationRequest):
    return generate_report(request.report_id, request.confirm_cost)


class ReportReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="研报生成返回的一次性 claim review 编号")


@app.post("/research/report/review", summary="读取研报生成后的待人工复核线索，不调用模型")
def report_review(request: ReportReviewRequest):
    return take_claim_review(request.review_id)


@app.get("/research/documents/{doc_id}/{asset}", summary="获取解析包、分块清单、向量清单或单张图片")
def download_document_asset(doc_id: str, asset: str):
    return document_asset(doc_id, asset)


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


def _get_task_or_404(task_id: str):
    try:
        return task_store.STORE.get_task(task_id)
    except TaskNotFound:
        raise HTTPException(404, "研究任务不存在。")


@app.post("/research/tasks", summary="创建可断点恢复的研究任务（只记主题，不调用模型）")
def create_research_task(request: TaskCreateRequest):
    return task_store.STORE.create_task(request.topic)


@app.get("/research/tasks", summary="列出本机保存的研究任务，服务重启后仍可找到")
def list_research_tasks(limit: int = 50):
    items = task_store.STORE.list_tasks(max(1, min(limit, 200)))
    return {"count": len(items), "items": items}


@app.get("/research/tasks/{task_id}", summary="查看研究任务保存的进度快照")
def get_research_task(task_id: str):
    return _get_task_or_404(task_id)


@app.post("/research/tasks/{task_id}/resume", summary="查看下一步或按已保存大纲继续；默认免费预览，确认后才调用模型")
def resume_research_task(task_id: str, request: TaskResumeRequest):
    task = _get_task_or_404(task_id)
    if not request.confirm_cost:
        return task_store.STORE.resume_task(task_id)
    if task["status"] == "completed" or "report_generate" in task["state"].get("completed_steps", []):
        return {"task_id": task_id, "status": "completed", "already_completed": True, "result": task["state"].get("result")}
    gate = task_store.STORE.begin_report_generate(task_id)
    if not gate["allowed"]:
        raise HTTPException(409, gate["message"])
    try:
        snapshot = dict(task["state"]["outline"], kind="report_outline")
        from fusion import save_preview
        from reporting import generate_report
        new_report_id = save_preview(snapshot)
        result = generate_report(new_report_id, True)
    except Exception as exc:
        task_store.STORE.mark_report_unknown(task_id, str(exc))
        raise HTTPException(502, "继续生成时外部调用结果不明，请先核对用量，不要自动重试。") from None
    model_warnings = [w for section in result.get("sections", []) for w in section.get("warnings", []) if "模型调用失败" in w]
    uncertain = any(("超时" in w or "无法连接" in w) for w in model_warnings)
    if uncertain:
        task_store.STORE.mark_report_unknown(task_id, "模型调用失败，结果可能已产生用量，请核对。")
        return {"task_id": task_id, "status": "awaiting_usage_check", "action": "check_usage_first", "result": result}
    task_store.STORE.complete_report_generate(task_id, result)
    return {"task_id": task_id, "status": "completed", "already_completed": False, "result": result}


@app.post("/research/tasks/{task_id}/usage-check", summary="登记人工用量的核对结论：未执行/已执行/仍不明")
def settle_task_usage_check(task_id: str, request: TaskUsageCheckRequest):
    _get_task_or_404(task_id)
    try:
        return task_store.STORE.settle_usage_check(task_id, request.outcome, request.note)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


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


@app.post("/research/tasks/{task_id}/pause", summary="在研究任务的大纲或章节处暂停，等待人工修改")
def pause_research_task(task_id: str, request: TaskPauseRequest):
    _get_task_or_404(task_id)
    try:
        return revision.get_book().pause(task_id, request.position)
    except revision.RevisionError as exc:
        raise HTTPException(422, str(exc)) from None


@app.post("/research/tasks/{task_id}/unpause", summary="继续已暂停的研究任务")
def unpause_research_task(task_id: str):
    _get_task_or_404(task_id)
    return {"paused": revision.get_book().unpause(task_id)}


@app.post("/research/revisions", summary="提交一条人工修订提案（暂停后、未确认前不改原报告）")
def propose_revision(request: RevisionProposeRequest):
    _get_task_or_404(request.task_id)
    try:
        return revision.get_book().propose(request.task_id, request.target_type, request.target_id, request.proposed_text, request.reason)
    except revision.RevisionError as exc:
        raise HTTPException(422, str(exc)) from None


@app.get("/research/revisions", summary="查看修订记录；可按 task_id 过滤")
def list_revisions(task_id: str | None = None):
    items = revision.get_book().history(task_id)
    return {"count": len(items), "items": items}


@app.post("/research/revisions/{revision_id}/decision", summary="确认或退回修订；确认章节正文前重新检查引用编号")
def decide_revision(revision_id: int, request: RevisionDecisionRequest):
    try:
        return revision.get_book().decide(revision_id, request.decision, request.note)
    except revision.RevisionError as exc:
        raise HTTPException(422, str(exc)) from None




class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[dict] = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=20, strict=True)


@app.get("/research/tasks/{task_id}/report", summary="查看完整研报：结构、正文、引用、局限和全部修订记录")
def view_research_report(task_id: str):
    task = _get_task_or_404(task_id)
    try:
        return report_output.report_view(task, revision.get_book().history(task_id))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


@app.get("/research/tasks/{task_id}/export", summary="导出完整研报：markdown、html 或 json，直接从保存结果生成")
def export_research_report(task_id: str, fmt: Literal["markdown", "html", "json"] = "markdown"):
    task = _get_task_or_404(task_id); result = task["state"].get("result")
    if not result: raise HTTPException(409, "任务还没有生成的报告。")
    item = report_output.export_report(result, fmt)
    return Response(content=item["content"], media_type=item["media_type"], headers={"Content-Disposition": f'attachment; filename="report-{task_id[:8]}.{ {"markdown":"md","html":"html","json":"json"}[fmt] }"'})


@app.post("/research/evaluations", summary="用固定问题集的逐题记录算命中率、漏答率、引用支持、耗时与费用")
def evaluate_question_set(request: EvaluationRequest):
    try:
        return evaluation.evaluate_records(request.records, request.top_k)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@app.get("/research/evaluations/question-set", summary="查看固定六题评估问题集（题目与预期出处标识）")
def evaluation_question_set():
    return {"items": evaluation.load_fixed_set()}




class ReportChartRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    chart_id: str | None = Field(default=None, max_length=20)
    title: str = Field(min_length=1, max_length=200)
    unit: str = Field(min_length=1, max_length=20)
    section_id: str | None = None
    labels: list[str] = Field(min_length=2, max_length=8)
    values: list[float] = Field(min_length=2, max_length=8)
    reference_ids: list[int] = Field(min_length=1, max_length=8)


@app.post("/research/tasks/{task_id}/charts", summary="用已引用原句中的数字为完整研报添加柱状图（校验不通过不添加）")
def add_report_chart(task_id: str, request: ReportChartRequest):
    task = _get_task_or_404(task_id); result = task["state"].get("result")
    if not result: raise HTTPException(409, "任务还没有生成的报告。")
    from reporting import _render_markdown
    try:
        chart = charts.add_chart(result, request.model_dump())
    except charts.ChartError as exc:
        raise HTTPException(422, str(exc)) from None
    result["markdown"] = _render_markdown(result)
    task_store.STORE.update_result(task_id, result)
    return {"chart": chart, "chart_count": len(result.get("charts", []))}




class IntegratedReportRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    topic: str = Field(min_length=1, max_length=200)
    confirm_cost: bool = Field(default=False, strict=True)
    confirm_search: bool = Field(default=False, strict=True)
    top_k: int = Field(default=5, ge=2, le=8, strict=True)
    web_query: str | None = Field(default=None, max_length=400)
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    require_approval: bool = Field(default=False, strict=True)


@app.post("/research/report/full", summary="一体化研报工作流：一个入口从主题自动拆题、搜索、大纲、逐节生成并保存任务")
async def integrated_report_workflow(request: IntegratedReportRequest):
    return await run_integrated_report(request.topic, confirm_cost=request.confirm_cost, confirm_search=request.confirm_search,
                                       top_k=request.top_k, web_query=request.web_query, document_id=request.document_id, require_approval=request.require_approval)


class ReviewGraphStartRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    topic: str = Field(min_length=1, max_length=200)
    draft: str | None = Field(default=None, max_length=20000)


class ReviewGraphResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject", "edit"]
    feedback: str = Field(default="", max_length=500)
    draft: str | None = Field(default=None, max_length=20000)


@app.post("/research/review-graph/start", summary="启动带 LangGraph 原生检查点的人工审批图：到确认点 interrupt，等 Command(resume) 才继续")
def start_review_graph(request: ReviewGraphStartRequest):
    return human_review_graph.start_review(request.topic, request.draft)


@app.get("/research/review-graph/{thread_id}", summary="查看人工审批图的持久检查点、下一个节点与中断内容")
def get_review_graph(thread_id: str):
    try:
        return human_review_graph.get_review(thread_id)
    except KeyError:
        raise HTTPException(404, "没有这个 thread_id。") from None


@app.post("/research/review-graph/{thread_id}/resume", summary="用 LangGraph 的 Command(resume=...) 把人工决定送回中断的图：批准、退回或改稿")
def resume_review_graph(thread_id: str, request: ReviewGraphResumeRequest):
    if request.decision == "edit" and request.draft is None:
        raise HTTPException(422, "改稿必须带 draft。")
    try:
        return human_review_graph.resume_review(thread_id, request.model_dump())
    except KeyError:
        raise HTTPException(404, "没有这个 thread_id。") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None



FRONTEND_FILE = Path(__file__).with_name("frontend") / "dist" / "index.html"
EVALUATION_EXPERIMENT_FILE = Path(__file__).with_name("reports") / "quality-experiment.json"


@app.get("/", include_in_schema=False)
@app.get("/ui", include_in_schema=False)
def frontend_page():
    return FileResponse(FRONTEND_FILE, media_type="text/html; charset=utf-8")


@app.get("/research/evaluation-experiment", summary="查看第26步质量实验的真实量化指标")
def evaluation_experiment():
    if not EVALUATION_EXPERIMENT_FILE.exists(): raise HTTPException(404, "还没有质量实验报告。")
    return json.loads(EVALUATION_EXPERIMENT_FILE.read_text(encoding="utf-8"))



@app.get("/research/usage", summary="查看调用费用统计：DeepSeek 词元用量、估算人民币与 Tavily 次数")
def usage_summary():
    ledger = usage_ledger.get_default_ledger()
    return {"summary": ledger.summary(), "recent": ledger.recent()}


@app.get("/health", summary="容器健康检查：进程活着就返回 ok")
def health_check():
    return {"status": "ok", "service": "shiguang-report"}


@app.post("/research/report/full/approvals/{thread_id}/resume", summary="一体化审批恢复：approve 后从已存大纲续跑逐节生成，reject 终止，edit 改稿后再暂停")
def resume_integrated_approval(thread_id: str, request: ReviewGraphResumeRequest):
    try:
        return resume_integrated_report(thread_id, request.decision, request.feedback, request.draft)
    except KeyError:
        raise HTTPException(404, "没有这个 thread_id。") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
