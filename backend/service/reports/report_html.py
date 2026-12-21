"""用保存的结构化报告排版。阅读页和下载文件共用一份离线 HTML。"""

import html
import math
import re
from pathlib import Path
from urllib.parse import urlsplit

_STYLE = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
_STATUS = {"answered": "完整回答", "complete": "已完成", "completed": "已完成",
           "partial": "部分回答", "insufficient": "资料不足", "failed": "生成失败"}


def _e(value):
    return html.escape(str(value if value is not None else ""))


def _cited(value, ids):
    """只有资料目录里实际存在的编号才允许跳转。"""
    def link(match):
        key = match[1]
        if key not in ids:
            return match[0]
        return f'<a class="cite" href="#ref-{key}" aria-label="查看资料 {key}">[{key}]</a>'

    return re.sub(r"\[([0-9]+)\]", link, _e(value))


def _landscape():
    # 封面的日出和等高线仅作装饰，不表示数据。
    curves = "".join(
        f'<path d="M0 {158+i*4} C125 {190+i*3} 185 {54+i*7} 315 {131+i*4} S475 {194+i*2} 610 {69+i*6}"/>'
        for i in range(27)
    )
    return f"""<svg class="hills" viewBox="0 0 600 270" aria-hidden="true">
    <defs><linearGradient id="dawn" x2="0" y2="1">
    <stop stop-color="#ffe1a0"/><stop offset="1" stop-color="#d49549"/></linearGradient>
    <linearGradient id="mist"><stop stop-color="#84d7ba" stop-opacity="0"/>
    <stop offset=".55" stop-color="#84d7ba"/><stop offset="1" stop-color="#efc178"/></linearGradient></defs>
    <circle cx="435" cy="104" r="68" fill="url(#dawn)"/>
    <g stroke="#f4dba1" stroke-opacity=".28" fill="none">
    <circle cx="435" cy="104" r="85"/><circle cx="435" cy="104" r="110"/>
    <path d="M215 104H600 M435 0V245"/></g>
    <path fill="#103e37" d="M0 158 C125 190 185 54 315 131 S475 194 610 69 V270H0Z"/>
    <g fill="none" stroke="url(#mist)" stroke-width="1" opacity=".75">{curves}</g></svg>"""


def _chart(chart, number, ids):
    # 只用数值和标签绘制，历史文件中保存的 SVG 不作为 HTML 直接执行。
    values, labels = chart.get("values") or [], chart.get("labels") or []
    title = _e(chart.get("title") or "数据对比")
    if not values or len(labels) != len(values) or not all(
        type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in values
    ):
        return f'<p class="note">{title} · 缺少有效图表数据</p>'
    peak = max(values) or 1
    rows = []
    for label, value in zip(labels, values):
        width = value / peak * 100
        rows.append(f"""<div class="bar"><div><span>{_e(label)}</span>
        <b>{_e(value)}<small>{_e(chart.get('unit'))}</small></b></div>
        <div class="track"><i style="width:{width:.4f}%"></i></div></div>""")
    refs = "".join(_cited(f"[{rid}]", ids) for rid in chart.get("reference_ids", []))
    source = f'<small>数据来源 {refs}</small>' if refs else ""
    return f"""<figure><figcaption><span class="eyebrow">图 {number:02}</span>{title}</figcaption>
    {''.join(rows)}{source}</figure>"""


def _origin(origin):
    if origin.get("kind") == "local":
        page = origin.get("page")
        return _e(origin.get("source") or "本地文档") + (f" · 第 {_e(page)} 页" if page is not None else "")
    url = str(origin.get("url") or "").strip()
    title = _e(origin.get("title") or url or "网页")
    try:
        target = urlsplit(url)
        if target.scheme in ("http", "https") and target.hostname:
            return (f'<a href="{_e(url)}" target="_blank" rel="noopener noreferrer">'
                    f'{title} ↗</a> <small>{_e(target.hostname)}</small>')
    except ValueError:
        pass
    return title


def _reference(ref, section_links):
    key = _e(ref.get("reference_id"))
    names = [_origin(o) for o in ref.get("origins", [])]
    title = "<br>".join(dict.fromkeys(names)) or _e(ref.get("label") or "资料摘录")
    links = "".join(f'<a href="#sec-{section_links[s]}">返回第 {section_links[s]} 节 ↑</a>'
                    for s in ref.get("used_in_sections", []) if s in section_links)
    text = _e(ref.get("text"))
    # 打印时有明确出处的资料保留题名和链接，孤立摘录仍打印全文。
    css = ' class="excerpt"' if any(
        (o.get('kind') == 'local' and o.get('source')) or 'href=' in _origin(o)
        for o in ref.get('origins', [])
    ) else ''
    return f"""<li id="ref-{key}" tabindex="-1"><b>[{key}]</b><div>{title}
    <details{css}><summary>查看原文片段</summary><blockquote>{text}</blockquote></details>
    <small>{links}</small></div></li>"""


def _section(item, number, ids, figures):
    status = _e(_STATUS.get(item.get("status"), ""))
    lines = [s.strip() for s in str(item.get("answer") or "").splitlines() if s.strip()]
    paragraphs = "".join(f"<p>{_cited(s, ids)}</p>" for s in lines)
    notes = []
    for field, label in (("missing_aspects", "尚缺资料"), ("warnings", "核对提示")):
        if item.get(field):
            notes.append(f'<aside><b>{label}</b>{"；".join(_e(x) for x in item[field])}</aside>')
    return f"""<section id="sec-{number}" class="chapter">
    <div class="chapter-label"><span>{number:02}</span><small>{status}</small></div>
    <div><h2>{_e(item.get('title'))}</h2>{paragraphs}{figures}{''.join(notes)}</div></section>"""


def render_report(result):
    sections = result.get("sections") or []
    references = result.get("references") or []
    charts = result.get("charts") or []
    scope = result.get("scope") or {}
    ids = {str(r.get("reference_id")) for r in references}
    section_links = {s["section_id"]: i for i, s in enumerate(sections, 1) if s.get("section_id")}
    title = result.get("title") or scope.get("topic") or "研究报告"
    heading = title.removesuffix(" 研究报告") or title
    status = _STATUS.get(result.get("status"), "")
    stats = [f"{len(sections)} 个章节", f"{len(references)} 份资料"]
    if charts:
        stats.append(f"{len(charts)} 张图表")
    if status:
        stats.append(status)

    lines = [s.strip() for s in str(result.get("abstract") or "").splitlines() if s.strip()]
    lead = _cited(lines[0], ids) if lines else "暂无摘要"
    more = ""
    if len(lines) > 1:
        body_lines = {line.strip() for s in sections for line in str(s.get("answer") or "").splitlines()}
        extra = list(dict.fromkeys(lines))[1:]
        rest = "".join(f"<p>{_cited(line, ids)}</p>" for line in extra)
        if rest:
            css = ' class="repeat"' if all(line in body_lines for line in extra) else ''
            more = f"<details{css}><summary>完整摘要</summary>{rest}</details>"
    # 第一张图与摘要并读，其余图表回到对应章节。未关联章节的图也要保留。
    hero_chart = _chart(charts[0], 1, ids) if charts else ""
    figures = {}
    for i, chart in enumerate(charts[1:], 2):
        pos = section_links.get(chart.get("section_id"), 0)
        figures[pos] = figures.get(pos, "") + _chart(chart, i, ids)

    questions = scope.get("questions") or []
    targets = {qid: i for i, s in enumerate(sections, 1) for qid in s.get("question_ids", [])}
    toc = []
    for i, item in enumerate(questions or sections, 1):
        pos = targets.get(item.get("question_id"), i if i <= len(sections) and not targets else None) if questions else i
        text = _e(item.get("question") or item.get("title"))
        line = f'<span>{i:02}</span><span>{text}</span>'
        toc.append(f'<a href="#sec-{pos}">{line}<span>↘</span></a>' if pos else f'<div>{line}</div>')
    scope_text = _e(scope.get("topic")) if scope.get("topic") and scope["topic"] != heading else ""
    outline = f'<nav aria-label="研究范围"><h2>研究范围</h2>{scope_text}{"".join(toc)}</nav>' if toc or scope_text else ""
    chapters = "".join(_section(s, i, ids, figures.get(i, "")) for i, s in enumerate(sections, 1))
    refs = "".join(_reference(r, section_links) for r in references)
    limits = "".join(f"<li>{_e(line)}</li>" for line in result.get("limitations", []))
    if limits:
        limits = f'<section class="limits"><h2>研究局限</h2><ul>{limits}</ul></section>'
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>{_e(title)}</title>
    <style>{_STYLE}</style></head><body><main id="top">
    <header>{_landscape()}<div class="brand"><i></i>拾光研报</div>
    <h1>{_e(heading)}</h1><div class="stats">{''.join(f'<span>{s}</span>' for s in stats)}</div></header>
    <article><div class="opening{' split' if charts else ''}">
    <div><h2 class="eyebrow">核心发现</h2><p class="lead">{lead}</p>{more}</div>{hero_chart}</div>
    {outline}{chapters}{figures.get(0, '')}{limits}
    <section class="sources" id="sources"><h2>资料目录</h2>
    <p class="note">引用编号可回查资料原文。结论仍需结合原始出处核实。</p>
    <ol>{refs}</ol></section>
    <footer>拾光研报<a href="#top">返回顶部 ↑</a></footer></article></main></body></html>"""
