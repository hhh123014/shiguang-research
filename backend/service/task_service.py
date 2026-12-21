"""校验任务状态，决定是否继续生成、复用结果或等待人工核对用量。"""

from fastapi import HTTPException

from backend.repository import task_store
from backend.repository.task_store import TaskNotFound
from backend.service.reports import reporting
from backend.service.retrieval.fusion import save_preview


def create(topic: str):
    return task_store.STORE.create_task(topic)


def list_tasks(limit: int):
    items = task_store.STORE.list_tasks(max(1, min(limit, 200)))
    return {"count": len(items), "items": items}


def get(task_id: str):
    try:
        return task_store.STORE.get_task(task_id)
    except TaskNotFound:
        raise HTTPException(404, "研究任务不存在。")


def settle_usage(task_id: str, outcome: str, note: str):
    get(task_id)
    return task_store.STORE.settle_usage_check(task_id, outcome, note)


def resume(task_id: str, confirm_cost: bool):
    task = get(task_id)
    if not confirm_cost:
        return task_store.STORE.resume_task(task_id)
    if task["status"] == "completed" or "report_generate" in task["state"].get("completed_steps", []):
        return {"task_id": task_id, "status": "completed", "already_completed": True, "result": task["state"].get("result")}
    gate = task_store.STORE.begin_report_generate(task_id)
    if not gate["allowed"]:
        raise HTTPException(409, gate["message"])
    try:
        snapshot = dict(task["state"]["outline"], kind="report_outline")
        new_report_id = save_preview(snapshot)
        result = reporting.generate_report(new_report_id, True)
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
