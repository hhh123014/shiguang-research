"""第二十二步：用固定问题集做离线质量评估统计，不调用模型、不把统计当事实。"""

import json
from pathlib import Path

FIXED_SET_PATH = Path(__file__).with_name("evaluation_set.json")


def load_fixed_set(path=None) -> list[dict]:
    return json.loads(Path(path or FIXED_SET_PATH).read_text(encoding="utf-8"))


def _rate(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def evaluate_records(records: list[dict], top_k: int = 3) -> dict:
    """每个 record：case_id, expected_source_ids, retrieved_source_ids, answered, claims([{supported}]), elapsed_ms, cost。"""
    if not records: raise ValueError("records 不能为空。")
    n = len(records); hit = {1: 0, 3: 0, 5: 0}
    missed = 0; should_answer = 0; total_claims = 0; supported = 0; latency = []; costs = []
    for row in records:
        got = set(row.get("retrieved_source_ids", [])[:top_k])
        expected = set(row.get("expected_source_ids", []))
        full = row.get("retrieved_source_ids", [])
        for k in hit:
            if expected & set(full[:k]): hit[k] += 1
        if row.get("should_answer", True):
            should_answer += 1
            if not row.get("answered", False): missed += 1
        for claim in row.get("claims", []):
            total_claims += 1; supported += bool(claim.get("supported"))
        if isinstance(row.get("elapsed_ms"), (int, float)): latency.append(float(row["elapsed_ms"]))
        if isinstance(row.get("cost"), (int, float)): costs.append(float(row["cost"]))
    latency_sorted = sorted(latency); p95 = latency_sorted[min(len(latency_sorted) - 1, int((len(latency_sorted) - 1) * 0.95))] if latency else None
    return {"case_count": n, "top_k": top_k, "hit_rate_at_1": _rate(hit[1], n), "hit_rate_at_3": _rate(hit[3], n),
            "hit_rate_at_5": _rate(hit[5], n), "miss_rate": _rate(missed, should_answer), "miss_count": missed,
            "citation_support_rate": _rate(supported, total_claims), "citation_supported": supported, "citation_total": total_claims,
            "avg_latency_ms": round(sum(latency) / len(latency), 1) if latency else None, "p95_latency_ms": p95,
            "total_cost": round(sum(costs), 4) if costs else None, "avg_cost": round(sum(costs) / len(costs), 4) if costs else None,
            "note": "这些只是离线统计口径，不代表事实已核实；没有数据时返回 null，不能当 0 或满分。"}
