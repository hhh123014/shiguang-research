"""从原始检索排名核对每种策略的实验指标。"""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class StrategyResultTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "tests/fixtures/strategy_comparison.json"
        self.report = json.loads(path.read_text(encoding="utf-8"))
        questions = json.loads((ROOT / "backend/repository/evaluation/evaluation_set.json").read_text(encoding="utf-8"))
        self.expected = {q["case_id"]: set(q["expected_source_ids"]) for q in questions}

    def test_twenty_cases_and_four_strategies(self):
        self.assertEqual(len(self.expected), self.report["dataset_size"])
        self.assertEqual(set(self.report["strategies"]), {"vector", "keyword", "hybrid", "rerank"})
        rows = self.report["rows"]
        self.assertEqual(len(rows), 80)
        for name in self.report["strategies"]:
            ids = [r["case_id"] for r in rows if r["strategy"] == name]
            self.assertCountEqual(ids, list(self.expected))

    def test_first_hit_uses_actual_source_ids(self):
        for row in self.report["rows"]:
            expected = self.expected[row["case_id"]]
            first = next((i for i, key in enumerate(row["top5"], 1) if key in expected), None)
            for k in (1, 3, 5):
                self.assertEqual(row[f"hit{k}"], int(first is not None and first <= k))
            self.assertAlmostEqual(row["reciprocal_rank"], 1 / first if first else 0)

    def test_rows_match_summary(self):
        for name, summary in self.report["strategies"].items():
            rows = [row for row in self.report["rows"] if row["strategy"] == name]
            n = len(rows)
            self.assertEqual(summary["n"], n)
            for k in (1, 3, 5):
                rate = sum(row[f"hit{k}"] for row in rows) / n
                self.assertAlmostEqual(summary[f"hit_rate_at_{k}"], rate)
            mrr = sum(row["reciprocal_rank"] for row in rows) / n
            self.assertEqual(summary["mrr"], round(mrr, 4))
            avg = sum(row["elapsed_ms"] for row in rows) / n
            self.assertEqual(summary["avg_latency_ms"], round(avg, 1))
