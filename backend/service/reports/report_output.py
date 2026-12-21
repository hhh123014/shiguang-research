"""第二十二步：完整研报的查看、导出（文字/网页/结构化数据）。"""

import json

from backend.service.reports.report_html import render_report


def report_view(task: dict, revisions: list[dict]) -> dict:
    """把任务保存的结果和修订历史整理成可读的一件展示包。"""
    result = (task.get("state") or {}).get("result")
    if not result:
        raise ValueError("任务还没有生成的报告。")
    return {"task_id": task["task_id"], "topic": task.get("topic", ""), "status": task.get("status"),
            "task_stage": task.get("stage"), "title": result.get("title", ""), "abstract": result.get("abstract", ""),
            "scope": result.get("scope", {}), "sections": result.get("sections", []),
            "limitations": result.get("limitations", []), "references": result.get("references", []),
            "charts": result.get("charts", []), "markdown": result.get("markdown", ""), "revision_history": revisions}


def export_report(result: dict, fmt: str = "markdown") -> dict:
    """只返回内存里的导出文本，不写硬盘、不调用模型。"""
    if fmt == "json":
        return {"filename": "report.json", "media_type": "application/json; charset=utf-8", "content": json.dumps(result, ensure_ascii=False, indent=2)}
    if fmt == "html":
        return {"filename": "report.html", "media_type": "text/html; charset=utf-8", "content": render_report(result)}
    if fmt == "markdown":
        return {"filename": "report.md", "media_type": "text/markdown; charset=utf-8", "content": result.get("markdown", "")}
    raise ValueError("format 只能是 markdown、html 或 json。")
