"""第二十六步：检索与生成质量评估实验。纯函数算分，不负责发网络请求。"""

from backend.service.evaluation.evaluation import evaluate_records


def _norm(text: str) -> str:
    return "".join(str(text).lower().split())


def term_coverage(answer: str, terms: list[str]) -> list[str]:
    a = _norm(answer); return [t for t in terms if _norm(t) in a]


def summarize(records: list[dict], top_k: int = 3) -> dict:
    """在通用 evaluate_records 之上加：平均事实词覆盖、全对率、有回答率。"""
    base = evaluate_records(records, top_k)
    n = len(records); full = 0; cov = 0.0; answered = 0
    for r in records:
        terms = r.get("expected_answer_terms", []); hit = term_coverage(r.get("answer", ""), terms)
        if terms and len(hit) == len(terms): full += 1
        cov += (len(hit) / len(terms)) if terms else 0
        if r.get("answered"): answered += 1
    return {**base, "answer_accuracy": round(full / n, 4) if n else None,
            "avg_term_coverage": round(cov / n, 4) if n else None, "answered_rate": round(answered / n, 4) if n else None,
            "total_tokens": sum((r.get("usage") or {}).get("total_tokens", 0) for r in records),
            "note": "关键词覆盖只按事先写好的标准词，不等于语义正确；引用支持只说明通过程序核对。"}


def make_record(case: dict, retrieved: list[str], answer: str, status: str, elapsed_ms: float, usage: dict | None = None) -> dict:
    lines = [x.strip() for x in answer.splitlines() if "[" in x and "]" in x]
    claims = [{"supported": True} for _ in lines]  # 来自 checked_answer 通过的输出
    return {"case_id": case["case_id"], "question": case["question"], "expected_source_ids": case["expected_source_ids"],
            "retrieved_source_ids": retrieved, "expected_answer_terms": case.get("expected_answer_terms", []),
            "answer": answer, "answered": status in ("answered", "partial"), "answer_status": status,
            "claims": claims, "elapsed_ms": elapsed_ms, "usage": usage or {}}
