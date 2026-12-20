"""用已保存的排名验证实验口径。离线执行，不加载模型、不访问外部服务。"""

import json
import unittest

from scripts.annual_experiment import DATA, ROOT, STRATEGIES, documents, score, summarize


class AnnualRetrievalTests(unittest.TestCase):
    def test_two_documents_have_ten_distinct_passages(self):
        docs = dict(documents())
        self.assertEqual(len(docs), 2)
        blocks = [b for group in docs.values() for b in group]
        self.assertEqual(len({b["chunk_id"] for b in blocks}), 10)
        self.assertEqual(len({b["evidence_key"] for b in blocks}), 10)
        self.assertEqual(len({d["url"] for d in DATA["documents"]}), 2)

    def test_need_both_years_for_comparison(self):
        self.assertFalse(score(["23-1", "24-1"], ["23-1", "23-1", "24-2"], 3))
        self.assertTrue(score(["23-1", "24-1"], ["24-1", "23-1"], 3))
        with self.assertRaises(ValueError):
            score([], ["23-1"], 1)

    def test_cases_only_reference_known_evidence(self):
        keys = {b["evidence_key"] for _, rows in documents() for b in rows}
        cases = DATA["cases"]
        self.assertEqual(len({c["id"] for c in cases}), 16)
        self.assertEqual(sum(len(c["requires"]) > 1 for c in cases), 6)
        for case in cases:
            self.assertTrue(set(case["requires"]) <= keys)
            self.assertTrue(case["requires"])
            self.assertEqual(len(case["requires"]), len(set(case["requires"])))

    def test_recompute_from_ranked_keys(self):
        raw = json.loads((ROOT / "tests/fixtures/annual_retrieval.json").read_text(encoding="utf-8"))
        expected = {c["id"]: c for c in DATA["cases"]}
        self.assertEqual(len(raw["rows"]), len(expected) * len(STRATEGIES))
        for name in STRATEGIES:
            rows = [row for row in raw["rows"] if row["strategy"] == name]
            self.assertCountEqual([row["id"] for row in rows], list(expected))
            for row in rows:
                self.assertEqual(row["requires"], expected[row["id"]]["requires"])
                self.assertEqual(row["question"], expected[row["id"]]["question"])
                self.assertEqual(len(set(row["ranked"])), 5)
            self.assertEqual(summarize(rows), raw["summary"][name])
