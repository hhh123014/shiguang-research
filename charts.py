"""第二十三步补充：只从报告中已有引用原句的数字生成柱状图（标准库拼可转义的可缩放矢量图）。"""

import html
import math
import re


class ChartError(ValueError):
    pass


def _num_texts(value: float) -> set[str]:
    return {str(value), format(value, "g"), f"{value:.1f}"}


def validate_chart(report: dict, spec: dict) -> list[dict]:
    """逐对核对 label=value 必须同时出现在某条引用 quote 中；不通过就拒绝。"""
    labels = spec.get("labels") or []; values = spec.get("values") or []; ids = spec.get("reference_ids") or []
    if spec.get("kind", "bar") != "bar": raise ChartError("本次只支持柱状图。")
    if not (2 <= len(labels) <= 8) or len(labels) != len(values): raise ChartError("labels 和 values 必须是 2 至 8 个且一一对应。")
    if not str(spec.get("title", "")).strip() or not str(spec.get("unit", "")).strip(): raise ChartError("chart 需要 title 和 unit。")
    if not ids or any(not isinstance(x, int) for x in ids): raise ChartError("reference_ids 必须是非空整数列表。")
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in values): raise ChartError("values 必须是非负有限数字。")
    section_id = spec.get("section_id")
    sections = [s for s in report.get("sections", []) if section_id is None or s.get("section_id") == section_id]
    quotes = []
    for section in sections:
        for citation in section.get("citations", []):
            if citation.get("reference_id") in ids: quotes.extend(citation.get("quotes", []))
    if not quotes: raise ChartError("找不到指定来源编号的引用原句，不能造图。")
    matched = []
    for label, value in zip(labels, values):
        hits = [q for q in quotes if str(label) in q and any(t in q for t in _num_texts(value))]
        if not hits: raise ChartError(f"数字对「{label}={value}」没有出现在同一条引用原句里，不能造图。")
        matched.append(hits[0])
    return matched


def _esc(x) -> str: return html.escape(str(x), quote=True)


def bar_svg(chart: dict) -> str:
    w, h = 760, 420; left, top, plot_w, plot_h = 70, 70, 640, 250
    maxv = max(chart["values"]) or 1; n = len(chart["labels"]); slot = plot_w / n; bw = min(110, slot * .55)
    parts = [f"<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" role=\"img\" aria-label=\"{_esc(chart['title'])}\" font-family=\"Microsoft YaHei,Arial,sans-serif\">",
             f"<rect width=\"{w}\" height=\"{h}\" fill=\"#ffffff\"/><text x=\"{w/2}\" y=\"32\" text-anchor=\"middle\" font-size=\"22\" font-weight=\"bold\">{_esc(chart['title'])}</text>",
             f"<line x1=\"{left}\" y1=\"{top+plot_h}\" x2=\"{left+plot_w}\" y2=\"{top+plot_h}\" stroke=\"#444\"/><line x1=\"{left}\" y1=\"{top}\" x2=\"{left}\" y2=\"{top+plot_h}\" stroke=\"#444\"/>"]
    colors = ["#3b82f6", "#f97316", "#16a34a", "#a855f7", "#eab308", "#06b6d4", "#ec4899", "#64748b"]
    for i, (label, val) in enumerate(zip(chart["labels"], chart["values"])):
        bh = (val / maxv) * plot_h; x = left + i * slot + (slot - bw) / 2; y = top + plot_h - bh
        parts.append(f"<rect x=\"{x:.1f}\" y=\"{y:.1f}\" width=\"{bw:.1f}\" height=\"{bh:.1f}\" fill=\"{colors[i % len(colors)]}\"/>")
        parts.append(f"<text x=\"{x+bw/2:.1f}\" y=\"{y-8:.1f}\" text-anchor=\"middle\" font-size=\"16\">{_esc(format(val, 'g'))}{_esc(chart['unit'])}</text>")
        parts.append(f"<text x=\"{x+bw/2:.1f}\" y=\"{top+plot_h+26}\" text-anchor=\"middle\" font-size=\"16\">{_esc(label)}</text>")
    parts.append("<text x=\"70\" y=\"35\" font-size=\"13\" fill=\"#666\">数值来自带引用编号的原句，只复述不改写</text></svg>")
    return "".join(parts)


def build_chart(report: dict, spec: dict) -> dict:
    matched = validate_chart(report, spec)
    chart = {"chart_id": spec.get("chart_id") or "", "title": spec["title"], "kind": "bar",
             "labels": list(spec["labels"]), "values": list(spec["values"]), "unit": spec["unit"],
             "section_id": spec.get("section_id"), "reference_ids": list(spec["reference_ids"]),
             "source_quotes": list(dict.fromkeys(matched)), "note": "图表只复述上述引用原句里的数字，不新增事实。"}
    chart["svg"] = bar_svg(chart)
    return chart


def add_chart(report: dict, spec: dict) -> dict:
    chart = build_chart(report, spec)
    charts = report.setdefault("charts", [])
    if not chart["chart_id"]: chart["chart_id"] = f"C{len(charts)+1}"
    if any(c.get("chart_id") == chart["chart_id"] for c in charts): raise ChartError("chart_id 已存在。")
    charts.append(chart); return chart


def charts_markdown(charts: list[dict]) -> list[str]:
    lines = ["", "---", "", "## 图表"]
    for chart in charts:
        lines += ["", f"### 图 {chart['chart_id']}　{chart['title']}", "",
                  f"![{chart['title']}](charts/{chart['chart_id']}.svg)", "",
                  "来源：" + "".join(f"[{i}]" for i in chart["reference_ids"]) + "「" + chart["source_quotes"][0] + "」"
                  + f"　｜　单位：{chart.get('unit', '')}", ""]
    return lines
