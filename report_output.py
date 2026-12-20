"""第二十二步：完整研报的查看、导出（文字/网页/结构化数据）。"""

import html
import json


def _e(value) -> str:
    return html.escape(str(value if value is not None else ""))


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


def _html_report(result: dict) -> str:
    sections = "".join(f"<section><h2>{_e(s.get('section_id'))} {_e(s.get('title'))}</h2><p>{_e(s.get('answer')).replace(chr(10), '<br>')}</p></section>" for s in result.get("sections", []))
    refs = "".join(f"<li>[{_e(r.get('reference_id'))}] {_e(r.get('text'))}</li>" for r in result.get("references", []))
    limits = "".join(f"<li>{_e(x)}</li>" for x in result.get("limitations", []))
    css = "body{max-width:920px;margin:48px auto;padding:0 28px;color:#1f2937;font:16px/1.75 'Microsoft YaHei',Arial,sans-serif}h1{color:#111827;border-bottom:3px solid #2563eb;padding-bottom:14px}h2{margin-top:42px;color:#1d4ed8;border-left:5px solid #2563eb;padding-left:12px}section{background:#f8fafc;border:1px solid #dbeafe;border-radius:10px;padding:14px 22px;margin:18px 0}p{margin:8px 0}li{margin:8px 0}blockquote{border-left:4px solid #93c5fd;background:#eff6ff;padding:8px 14px;color:#334155}.muted{color:#64748b;font-size:14px}"
    return ("<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>" + _e(result.get("title", "")) + "</title><style>" + css + "</style></head><body><h1>" + _e(result.get("title", "")) + "</h1><h2>摘要</h2><p>" + _e(result.get("abstract", "")) + "</p>"
            + "<h2>研究范围</h2><p>" + _e(json.dumps(result.get("scope", {}), ensure_ascii=False)) + "</p>"
            + "<h2>分节论证</h2>" + sections + ("<h2>图表</h2>" + "".join(c.get("svg", "") for c in result.get("charts", [])) if result.get("charts") else "") + "<h2>局限</h2><ul>" + limits + "</ul><h2>资料目录</h2><ul>" + refs + "</ul></body></html>")

def export_report(result: dict, fmt: str = "markdown") -> dict:
    """只返回内存里的导出文本，不写硬盘、不调用模型。"""
    if fmt == "json":
        return {"filename": "report.json", "media_type": "application/json; charset=utf-8", "content": json.dumps(result, ensure_ascii=False, indent=2)}
    if fmt == "html":
        return {"filename": "report.html", "media_type": "text/html; charset=utf-8", "content": _html_report(result)}
    if fmt == "markdown":
        return {"filename": "report.md", "media_type": "text/markdown; charset=utf-8", "content": result.get("markdown", "")}
    raise ValueError("format 只能是 markdown、html 或 json。")
