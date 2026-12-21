"""第十九步：对研报结论做规则性复核提示。只列可能的问题，不判定事实真假。"""

import re

from backend.service.retrieval.fusion import take_preview

DATE = re.compile(r"(?:19|20)\d{2}\s*年(?:\s*\d{1,2}\s*月)?(?:\s*\d{1,2}\s*日)?|\d{1,2}\s*月|\d{1,2}\s*日")
RELATIVE = ("今年", "去年", "明年", "目前", "当前", "现在", "最近", "如今", "过去", "曾经", "未来")
UNIT = re.compile(r"\d[\d,.]*\s*(%|％|元|块|美元|万元|亿元|杯|件|家|个|天|个月|公里|千克|公斤|毫升|升|岁|小时|分钟)")
ABS = ("所有", "全部", "任何", "总是", "一定", "必然", "绝对")
SCOPE = ("仅", "只", "限", "部分", "某些", "特定", "活动期", "同城", "同一规格", "范围内", "工作日", "周末", "试用", "样本")
NEG = ("不", "没", "未", "无", "非")
CITE = re.compile(r"^(?:第\d+问[　 ])?(.*?)((?:\s*\[\d+\])+)\s*$")


def _claim_lines(answer: str):
    for line in (answer or "").splitlines():
        match = CITE.match(line.strip())
        if match:
            ids = [int(number) for number in re.findall(r"\[(\d+)\]", match.group(2))]
            yield match.group(1).strip(), ids


def _quote_text(section: dict, ids: list[int]) -> str:
    bits = []
    for citation in section.get("citations", []):
        if citation.get("reference_id") in ids:
            bits.extend(citation.get("quotes", []))
            if not citation.get("quotes"):
                bits.append(citation.get("text", ""))
    return " ".join(bits)


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _check_one(sentence: str, quote: str) -> list[dict]:
    checks = []
    date_claim = DATE.findall(sentence)
    if any(word in sentence for word in RELATIVE):
        checks.append({"category": "日期", "code": "relative_date", "message": "句子用了相对日期，必须结合原文的发布日期核对。"})
    for token in date_claim:
        if _norm(token) not in _norm(quote):
            checks.append({"category": "日期", "code": "date_not_in_quote", "message": f"时间说法「{token}」没有出现在引用原文里，请核对日期。"})
    qdates = DATE.findall(quote)
    if qdates and not date_claim:
        checks.append({"category": "日期", "code": "date_omitted", "message": "原文带时间限定，句子没有写出，请核对适用范围。"})

    claim_units = set(UNIT.findall(sentence))
    quote_units = set(UNIT.findall(quote))
    if claim_units - quote_units:
        checks.append({"category": "单位", "code": "unit_not_in_quote", "message": "句子的数字单位在引用原文中找不到，请核对是否换了单位。"})
    if quote_units - claim_units:
        checks.append({"category": "单位", "code": "unit_omitted", "message": "原文的数字带单位，句子没有写出，请补上单位并核对。"})

    neg_claim = any(word in sentence for word in NEG)
    neg_quote = any(word in quote for word in NEG)
    if neg_claim != neg_quote:
        checks.append({"category": "否定词", "code": "negation_change", "message": "句子的否定说法和引用原文不一致，请确认有没有漏掉或加上“不”。"})

    scope_claim = any(word in sentence for word in SCOPE)
    scope_quote = any(word in quote for word in SCOPE)
    if scope_quote and not scope_claim:
        checks.append({"category": "适用范围", "code": "scope_omitted", "message": "原文有范围限定，句子没有保留，请核对适用条件。"})
    if any(word in sentence for word in ABS):
        checks.append({"category": "适用范围", "code": "overgeneralization", "message": "句子用了绝对化说法，请回到原文核对是否说过所有情况。"})
    if scope_claim and not scope_quote:
        checks.append({"category": "适用范围", "code": "scope_not_in_quote", "message": "句子里的范围限定在引用原文中找不到，请核对。"})
    return checks


def _shape(text: str) -> str:
    text = re.sub(r"[0-9０-９]+(?:\.[0-9０-９]+)?", "数", text)
    return re.sub(r'[\s，。、“”"：:；;,.!?！？（）()]', "", text)


def review_report(report: dict) -> dict:
    """扫描已通过引用摘录核验的句子，返回待人工复核的线索；不是事实判定。"""
    records = []
    for section in report.get("sections", []):
        if section.get("status") not in ("answered", "partial"):
            continue
        for number, (sentence, ids) in enumerate(_claim_lines(section.get("answer", "")), 1):
            quote = _quote_text(section, ids)
            checks = _check_one(sentence, quote)
            records.append({"claim_id": f"{section.get('section_id', 'S')}-{number}", "section_id": section.get("section_id"),
                            "sentence": sentence, "reference_ids": ids, "checks": checks})
    shapes = {}
    amounts = {}
    dates = {}
    for record in records:
        text = record["sentence"]
        no_date = DATE.sub("", text)
        amounts[id(record)] = tuple(sorted(set(re.findall(r"\d[\d,]*(?:\.\d+)?", no_date))))
        dates[id(record)] = tuple(sorted(set(_norm(token) for token in DATE.findall(text))))
        shapes[id(record)] = _shape(text)
    for i, left in enumerate(records):
        for right in records[i + 1:]:
            if left["section_id"] == right["section_id"]:
                continue
            if dates[id(left)] != dates[id(right)]:
                continue
            if shapes[id(left)] == shapes[id(right)] and amounts[id(left)] and amounts[id(right)] and amounts[id(left)] != amounts[id(right)]:
                for item, other in ((left, right), (right, left)):
                    item["checks"].append({"category": "相互冲突", "code": "conflict", "message": f"与 {other['claim_id']} 的同一说法数字不同，请人工核对，不能自动裁决。"})
    flagged = [record for record in records if record["checks"]]
    counts = {}
    for record in flagged:
        for category in sorted({check["category"] for check in record["checks"]}):
            counts[category] = counts.get(category, 0) + 1
    return {"status": "pending_human_review", "checked_claim_count": len(records),
            "flagged_claim_count": len(flagged), "counts": counts, "items": flagged,
            "note": "以上只是按规则提出的待复核线索，不是事实判定。即使没有提示，也不能说结论已经核实，仍需人工查看原文。"}


def take_claim_review(review_id: str) -> dict:
    saved = take_preview(review_id, expected_kind="claim_review")
    return {"topic": saved.get("topic", ""), "preview": False, **saved["review"]}
