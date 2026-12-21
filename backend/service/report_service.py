"""协调大纲保存、报告读取、导出与图表更新。"""

from fastapi import HTTPException

from backend.repository import task_store
from backend.service import revision, task_service
from backend.service.reports import charts, report_output, reporting


def outline(preview_id: str, task_id: str | None):
    if task_id:
        task_service.get(task_id)
    result = reporting.report_outline_from_preview(preview_id)
    if task_id:
        task_store.STORE.save_outline(task_id, dict(result, kind="report_outline"))
    return result


def view(task_id: str):
    task = task_service.get(task_id)
    try:
        return report_output.report_view(task, revision.get_book().history(task_id))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


def _result(task_id: str):
    result = task_service.get(task_id)["state"].get("result")
    if not result:
        raise HTTPException(409, "任务还没有生成的报告。")
    return result


def export(task_id: str, fmt: str):
    return report_output.export_report(_result(task_id), fmt)


def add_chart(task_id: str, spec: dict):
    result = _result(task_id)
    chart = charts.add_chart(result, spec)
    result["markdown"] = reporting._render_markdown(result)
    task_store.STORE.update_result(task_id, result)
    return {"chart": chart, "chart_count": len(result.get("charts", []))}
