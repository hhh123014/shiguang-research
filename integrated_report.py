"""第二十四步：从输入主题到研报的一体化工作流。一个入口串联拆题、一次搜索、大纲、逐节生成和任务保存。"""

import copy

from fastapi import HTTPException

from deepseek_client import MODEL, generate_plan
from multi_fusion import build_multi_fusion_preview
from question_plan import QuestionPlan
from reporting import generate_report, report_outline_from_preview
import task_store


def preview_text(topic: str) -> dict:
    return {"preview": True, "model_called": False, "search_attempted": False, "topic": topic,
            "message": "一体化工作流需要同时确认 confirm_cost=true（DeepSeek 拆题与逐节生成）和 confirm_search=true（一次 Tavily 搜索）。未确认时没有调用外部服务。",
            "plan": ["1 次 DeepSeek 自动拆题", "1 条去重公开词做 1 次 Tavily 基础搜索", "逐题融合预览→大纲→最多 3 次 DeepSeek 逐节生成→保存任务"]}


async def run_integrated_report(topic: str, *, confirm_cost: bool = False, confirm_search: bool = False,
                               top_k: int = 5, web_query: str | None = None, document_id: str | None = None) -> dict:
    """只有两个确认都为 true 才真正运行；否则原样返回预览，零外部调用。"""
    if not (confirm_cost and confirm_search):
        return preview_text(topic)
    topic = topic.strip()
    if not topic:
        raise HTTPException(422, "主题不能为空。")
    steps = []
    reply = generate_plan(f"研究主题：{topic}\n", structured=True)
    try:
        plan = QuestionPlan.model_validate_json(reply["plan"])
    except Exception:
        raise HTTPException(502, "拆题结果校验失败，未继续调用。请先核对用量。") from None
    plan_usage = reply.get("usage", {})
    items = [{"question_id": i, "question": item.question, "web_query": (web_query or topic).strip(), "document_id": document_id}
             for i, item in enumerate(plan.items, 1)]
    steps.append("自动拆题：DeepSeek 1 次，返回并校验 3 个研究问题")
    multi = await build_multi_fusion_preview(topic, items, top_k=top_k, confirm_search=True, document_id=document_id)
    steps.append(f"逐题融合：Tavily 搜索 {multi.get('search_count', 0)} 次，preview {multi.get('status')}")
    if not multi.get("preview_id"):
        return {"preview": False, "status": "insufficient", "topic": topic, "model": MODEL, "model_called": True,
                "usage": {"plan": plan_usage}, "steps": steps, "multi_fusion": multi}
    task = task_store.STORE.create_task(topic); task_id = task["task_id"]
    outline = report_outline_from_preview(multi["preview_id"])
    task_store.STORE.save_outline(task_id, dict(outline, kind="report_outline"))
    gate = task_store.STORE.begin_report_generate(task_id)
    if not gate["allowed"]:
        raise HTTPException(409, gate.get("message", "任务不能继续。"))
    try:
        result = generate_report(outline["report_id"], True)
    except Exception:
        task_store.STORE.mark_report_unknown(task_id, "一体化工作流逐节生成异常")
        raise
    task_store.STORE.complete_report_generate(task_id, result)
    steps.append(f"研报生成：{result.get('model_calls', 0)} 次逐节调用，状态 {result.get('status')}")
    return {"preview": False, "status": result.get("status"), "topic": topic, "task_id": task_id,
            "report_id": outline["report_id"], "title": outline["title"], "abstract": result.get("abstract"),
            "sections": result.get("sections"), "limitations": result.get("limitations"), "references": result.get("references"),
            "claim_review": result.get("claim_review"), "review_id": result.get("review_id"), "markdown": result.get("markdown"),
            "usage": {"plan": plan_usage, "report": result.get("usage", {})}, "model": MODEL, "model_called": True,
            "steps": steps}


def integrated_task_view(task_id: str) -> dict:
    return task_store.STORE.get_task(task_id)
