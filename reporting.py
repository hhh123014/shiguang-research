"""第十八步：从逐题证据生成研报大纲、章节与汇总。只做本机整理，模型生成另行确认。"""

import copy
import json
import unicodedata

from fastapi import HTTPException

from answering import INSUFFICIENT, checked_answer, generate_answer, prompt_values
from claim_review import review_report
from deepseek_client import MODEL
from fusion import PREVIEW_SECONDS, save_preview, take_preview
from source_dedup import page_key

REPORT_TITLE_SUFFIX = " 研究报告"


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _origin_key(origin: dict, text: str):
    """稳定来源身份：本地块用 文档编号+块编号，网页用 规范化网址+正文。"""
    if origin.get("kind") == "local":
        return ("local", str(origin.get("document_id", "")), str(origin.get("chunk_id", "")))
    if origin.get("kind") == "web":
        return ("web", page_key(str(origin.get("url", ""))), _norm(text))
    return ("other", json.dumps(origin, ensure_ascii=False, sort_keys=True))


def _origin_label(origins: list[dict]) -> str:
    labels = []
    for origin in origins[:2]:
        if origin.get("kind") == "local":
            bits = [str(origin.get("source", "本地文档"))]
            if origin.get("page") is not None:
                bits.append(f"第{origin['page']}页")
            if origin.get("chunk_id"):
                bits.append(str(origin["chunk_id"]))
            labels.append(" ".join(bits))
        elif origin.get("kind") == "web":
            labels.append(f"{origin.get('title', '网页')} {origin.get('url', '')}".strip())
    return "；".join(labels) or "来源待查"


def build_reference_registry(question_snapshots: list[dict]) -> tuple[list[dict], dict[int, list[int]]]:
    """把逐题 sources 合并成报告级资料目录，返回(目录, 每题允许的全局编号)。"""
    records = []
    for item in question_snapshots:
        qid = item.get("question_id")
        for source in item.get("sources", []):
            records.append((qid, source))
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    owner = {}
    for index, (_, source) in enumerate(records):
        origins = source.get("origins") or []
        keys = [_origin_key(origin, source.get("text", "")) for origin in origins]
        if not keys:
            keys = [("text", _norm(source.get("text", "")))]
        for key in keys:
            if key in owner:
                union(index, owner[key])
            else:
                owner[key] = index

    groups = {}
    for index in range(len(records)):
        groups.setdefault(find(index), []).append(index)
    references = []
    record_ref = {}
    for members in groups.values():
        first = records[members[0]][1]
        origins = []
        seen = set()
        for index in members:
            for origin in records[index][1].get("origins", []):
                signature = json.dumps(origin, ensure_ascii=False, sort_keys=True)
                if signature not in seen:
                    seen.add(signature)
                    origins.append(copy.deepcopy(origin))
        reference_id = len(references) + 1
        references.append({
            "reference_id": reference_id, "kind": first.get("kind", "text"), "text": first["text"],
            "origins": origins, "used_in_sections": [], "label": _origin_label(origins),
        })
        for index in members:
            record_ref[index] = reference_id

    allowed: dict[int, list[int]] = {}
    cursor = 0
    for item in question_snapshots:
        ids = []
        for _ in item.get("sources", []):
            reference_id = record_ref[cursor]
            cursor += 1
            if reference_id not in ids:
                ids.append(reference_id)
        allowed[item.get("question_id")] = ids
    return references, allowed


def _limitations(sections: list[dict]) -> list[str]:
    result = [
        "本报告只使用已经取得的本地文档和网页片段，不能覆盖未提供的资料；扫描件、复杂跨页表格和网页全文抓取尚未覆盖。",
        "引用校验只能确认编号存在、摘录来自原文，不能证明结论为事实；结论仍需人工复核。",
        "不同来源的数值或说法冲突时保留双方原文，不自动判断哪一方正确。",
        "任务断点恢复、人工交互式修订和自动质量评估尚未实现。",
    ]
    missing = [section["section_id"] for section in sections if section.get("status") == "missing"]
    if missing:
        result.append("没有足够证据的章节：" + "、".join(missing) + "。")
    return result


def build_report_outline(snapshot: dict) -> dict:
    """不调用模型。按原 question_id 生成大纲，并给全部证据编全局参考号。"""
    topic = snapshot.get("topic", "")
    questions = snapshot.get("questions", [])
    references, allowed = build_reference_registry(questions)
    sections = []
    for order, item in enumerate(questions, 1):
        qid = item.get("question_id")
        allowed_ids = allowed.get(qid, [])
        ready = item.get("status") == "preview" and bool(allowed_ids)
        title = item.get("question", "").rstrip("？?") or f"问题 {qid}"
        sections.append({
            "section_id": f"S{order}", "order": order, "title": title,
            "question_ids": [qid], "purpose": "回答：" + item.get("question", ""),
            "status": "ready" if ready else "missing",
            "allowed_reference_ids": allowed_ids, "missing": list(item.get("missing", [])),
            "warnings": list(item.get("warnings", [])),
        })
    covered = [item.get("question_id") for item, section in zip(questions, sections, strict=True) if section["status"] == "ready"]
    missing = [item.get("question_id") for item, section in zip(questions, sections, strict=True) if section["status"] != "ready"]
    return {
        "title": topic + REPORT_TITLE_SUFFIX, "abstract": None,
        "scope": {"topic": topic, "question_count": len(questions),
                  "questions": [{"question_id": item.get("question_id"), "question": item.get("question", "")} for item in questions],
                  "covered_question_ids": covered, "missing_question_ids": missing,
                  "reference_count": len(references)},
        "sections": sections, "limitations": _limitations(sections),
        "references": references, "reference_count": len(references), "used_reference_count": 0,
        "status": "outline",
    }


def report_outline_from_preview(preview_id: str) -> dict:
    """消费一次多问题逐题预览，只做本地汇编，生成可确认的大纲编号 report_id。"""
    snapshot = take_preview(preview_id, expected_kind="multi_fusion")
    outline = build_report_outline(snapshot)
    report_id = save_preview({"kind": "report_outline", **copy.deepcopy(outline)})
    return {"report_id": report_id, "expires_in_seconds": PREVIEW_SECONDS, "model": MODEL,
            "preview": True, "model_called": False, "steps": [
                "消费逐题预览：只读本题证据，不再联网或重新检索",
                f"研报大纲：{len(outline['sections'])} 个章节，{outline['reference_count']} 个全局来源编号",
            ], **outline}


def _reference_sources(references: list[dict], ids: list[int]) -> list[dict]:
    by_id = {item["reference_id"]: item for item in references}
    return [{**by_id[reference_id], "id": reference_id} for reference_id in ids if reference_id in by_id]


def _detail(exc: Exception) -> str:
    return str(exc.detail) if isinstance(exc, HTTPException) else str(exc)


def _add_usage(total: dict, usage) -> None:
    if not isinstance(usage, dict):
        return
    for name, value in usage.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            total[name] = total.get(name, 0) + value


def _status_cn(status: str) -> str:
    return {"answered": "完整回答", "partial": "部分回答", "failed": "生成失败", "insufficient": "资料不足"}.get(status, str(status))


def _split_answer(answer: str) -> tuple[list[str], list[str]]:
    points, notes = [], []
    for line in (answer or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("其余问题缺少足够资料") or line.startswith("未能按编号核对"):
            notes.append(line)
        else:
            points.append(line)
    return points, notes


def _used_text(ids: list[str]) -> str:
    return "、".join("第" + x[1:] + "节" if x.startswith("S") else x for x in ids) if ids else "未引用"


def _render_markdown(report: dict) -> str:
    counts = report.get("status_counts", {})
    lines = ["# " + report["title"], "", "> **报告状态：** " + _status_cn(report.get("status", "")) +
             f"　｜　**研究问题：** {report['scope'].get('question_count', 0)} 个"
             f"　｜　**参考资料：** {report.get('reference_count', len(report.get('references', [])))} 条", "",
             "> 阅读提示：带 `[编号]` 的句子有原文摘录可回查，但引用校验不等于事实已核实。", "", "---", "",
             "## 摘要", ""]
    for line in str(report.get("abstract") or "").splitlines():
        line = line.strip()
        if line and not (line.startswith("其余问题缺少足够资料") or line.startswith("未能按编号核对")):
            lines.append(f"- {line}")
    lines += ["", "> 说明：摘要摘自各节已通过引用核对的句子；`[编号]` 可在文末「资料目录」查到原文。", "", "---", "",
              "## 研究范围", "", f"**研究主题：** {report['scope'].get('topic', '')}　｜　**研究问题：** {report['scope'].get('question_count', 0)} 个", "",
              "| 序号 | 研究问题 |", "| ---: | --- |"]
    for item in report["scope"].get("questions", []):
        lines.append(f"| {item['question_id']} | " + str(item['question']).replace("|", "\\|") + " |")
    lines += ["", "---", "", "## 分节论证"]
    for section in report["sections"]:
        lines += ["", f"### 第 {section['order']} 节　{section['title']}", "",
                  f"**回答状态：** {_status_cn(section.get('status', ''))}", ""]
        if section["status"] in ("answered", "partial"):
            points, notes = _split_answer(section["answer"])
            lines += [f"- {point}" for point in points]
            if notes:
                lines += ["", "> " + " ".join(notes)]
            if section.get("missing_aspects"):
                lines += ["", "> 缺少的方面：" + "；".join(section["missing_aspects"])]
        else:
            lines.append("> " + str(section.get("answer") or INSUFFICIENT))
        if section.get("warnings"):
            lines += ["", "> 警告：" + "；".join(section["warnings"])]
    if report.get("charts"):
        from charts import charts_markdown
        lines += charts_markdown(report["charts"])
    lines += ["", "---", "", "## 局限", ""] + ["- " + text for text in report["limitations"]]
    lines += ["", "---", "", "## 资料目录", ""]
    for ref in report["references"]:
        lines += [f"### [{ref['reference_id']}] {ref.get('label', '')}", "",
                  f"**类型：** {ref.get('kind', 'text')}　｜　**用于：** {_used_text(ref.get('used_in_sections', []))}", "",
                  "> " + " ".join(str(ref["text"]).split()), ""]
    return "\n".join(lines)

def generate_report(report_id: str, confirm_cost: bool) -> dict:
    """确认费用后逐节生成并校验；引用编号使用全局资料目录的 reference_id。"""
    if not confirm_cost:
        raise HTTPException(422, "需要明确确认本次将大纲中的问题和资料发送给 DeepSeek。")
    saved = take_preview(report_id, expected_kind="report_outline")
    references = copy.deepcopy(saved["references"])
    by_reference = {item["reference_id"]: item for item in references}
    results = []
    usage_total: dict = {}
    attempts = 0
    for section in saved["sections"]:
        base = {key: copy.deepcopy(section[key]) for key in (
            "section_id", "order", "title", "question_ids", "purpose", "allowed_reference_ids", "missing", "warnings"
        ) if key in section}
        if section["status"] != "ready":
            results.append({**base, "status": "insufficient", "answer": INSUFFICIENT, "citations": [], "model_called": False})
            continue
        sources = _reference_sources(references, section["allowed_reference_ids"])
        values = prompt_values(section["purpose"].removeprefix("回答："), sources, fusion=True)
        attempts += 1
        try:
            reply = generate_answer(values)
        except Exception as exc:
            results.append({**base, "status": "failed", "answer": "本节没有生成可用回答。", "citations": [],
                            "model_called": False, "warnings": [*base["warnings"], f"模型调用失败：{_detail(exc)}"]})
            continue
        _add_usage(usage_total, reply.get("usage", {}))
        try:
            verified = checked_answer(reply["content"], sources, fusion_question=section["purpose"].removeprefix("回答："))
        except Exception as exc:
            results.append({**base, "status": "failed", "answer": "本节回答未通过引用核对，未展示模型原文。", "citations": [],
                            "model_called": True, "usage": reply.get("usage", {}),
                            "warnings": [*base["warnings"], f"引用核对失败：{_detail(exc)}"]})
            continue
        for citation in verified["citations"]:
            reference = by_reference.get(citation.get("reference_id"))
            if reference is not None and section["section_id"] not in reference["used_in_sections"]:
                reference["used_in_sections"].append(section["section_id"])
        results.append({**base, **verified, "citations": verified["citations"], "model_called": True,
                        "usage": reply.get("usage", {})})

    counts = {"answered": 0, "partial": 0, "insufficient": 0, "failed": 0}
    for row in results:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    if counts["answered"] == len(results):
        overall = "answered"
    elif counts["answered"] or counts["partial"]:
        overall = "partial"
    elif counts["failed"]:
        overall = "failed"
    else:
        overall = "insufficient"
    valid = [row["answer"] for row in results if row["status"] in ("answered", "partial") and row.get("answer")]
    abstract = "\n".join(valid) if valid else INSUFFICIENT
    limitations = list(saved["limitations"])
    missing = [row["section_id"] for row in results if row["status"] == "insufficient"]
    failed = [row["section_id"] for row in results if row["status"] == "failed"]
    if missing:
        limitations.append("未形成论证的章节：" + "、".join(missing) + "。")
    if failed:
        limitations.append("生成失败的章节：" + "、".join(failed) + "。")
    unused = [str(ref["reference_id"]) for ref in references if not ref["used_in_sections"]]
    if unused:
        limitations.append("资料目录中未在论证中引用的条目：" + "、".join(unused) + "。")
    report = {"topic": saved["scope"]["topic"], "title": saved["title"], "status": overall, "preview": False,
              "abstract": abstract, "scope": saved["scope"], "sections": results, "limitations": limitations,
              "references": references, "reference_count": len(references),
              "used_reference_count": sum(bool(ref["used_in_sections"]) for ref in references),
              "status_counts": counts, "model": MODEL, "model_called": attempts > 0, "model_calls": attempts,
              "usage": usage_total}
    report["markdown"] = _render_markdown(report)
    report["claim_review"] = review_report(report)
    report["review_id"] = save_preview({
        "kind": "claim_review", "topic": report["topic"], "review": report["claim_review"],
    })
    report["review_expires_in_seconds"] = PREVIEW_SECONDS
    report["steps"] = [f"逐节生成：{attempts} 节尝试调用 DeepSeek；{counts['answered']} 节通过，{counts['partial']} 节部分，{counts['failed']} 节失败，未自动重试"]
    return report
