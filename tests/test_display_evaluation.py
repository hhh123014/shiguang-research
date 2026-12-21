"""第二十二步：展示、导出与质量评估的离线测试，不调用模型或网络。"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx2

from backend.service.evaluation import evaluation
from backend.service.reports import report_output
from backend.service import revision
from backend.repository import task_store
from server import app
from backend.repository.task_store import TaskStore


def make_result():
    return {"title": "咖啡价格报告", "abstract": "摘要。 [1]", "scope": {"topic": "咖啡"},
            "sections": [{"section_id": "S1", "title": "甲店", "status": "answered", "answer": "甲店 12 元。 [1]"}],
            "limitations": ["只供学习"], "references": [{"reference_id": 1, "text": "甲店 12 元。"}],
            "markdown": "# 咖啡价格报告\n\n## 摘要\n摘要。 [1]" }

def record(case_id, expected, got, answered=True, supported=(True, True), elapsed=100.0, cost=0.01):
    return {"case_id": case_id, "expected_source_ids": expected, "retrieved_source_ids": got, "answered": answered,
            "claims": [{"supported": x} for x in supported], "elapsed_ms": elapsed, "cost": cost}


class DisplayEvaluationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "tasks.sqlite3"); self.store = TaskStore(self.path)
        self.book = revision.RevisionBook(self.path, self.store)
        self.enterContext(patch("backend.repository.task_store.STORE", self.store)); self.enterContext(patch("backend.service.revision.BOOK", self.book))
        self.client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.tid = self.store.create_task("咖啡价格报告")["task_id"]; self.store.update_result(self.tid, make_result())

    def test_fixed_set_has_twenty_unique_questions(self):
        items = evaluation.load_fixed_set(); self.assertEqual(len(items), 20)
        self.assertEqual(len({x["case_id"] for x in items}), 20)
        self.assertTrue(all(x["question"] and x.get("expected_source_ids") for x in items))

    def test_evaluate_perfect_and_fields(self):
        recs = [record("E01", ["a"], ["a", "b"]), record("E02", ["c"], ["c"])]
        got = evaluation.evaluate_records(recs, 3)
        self.assertEqual(got["case_count"], 2); self.assertEqual(got["hit_rate_at_1"], 1.0); self.assertEqual(got["hit_rate_at_3"], 1.0)
        self.assertEqual(got["miss_rate"], 0.0); self.assertEqual(got["citation_support_rate"], 1.0)
        self.assertEqual(got["avg_latency_ms"], 100.0); self.assertAlmostEqual(got["total_cost"], 0.02)

    def test_evaluate_mixed_rates_and_miss(self):
        recs = [record("E01", ["a"], ["x", "a", "b"], True, (True, False)), record("E02", ["c"], ["x"], False, (), 300.0, 0.03)]
        got = evaluation.evaluate_records(recs, 3)
        self.assertEqual(got["hit_rate_at_1"], 0.0); self.assertEqual(got["hit_rate_at_3"], 0.5); self.assertEqual(got["miss_rate"], 0.5)
        self.assertEqual(got["citation_support_rate"], 0.5); self.assertEqual(got["avg_latency_ms"], 200.0); self.assertAlmostEqual(got["total_cost"], 0.04)

    def test_evaluate_empty_claims_is_null_not_zero(self):
        got = evaluation.evaluate_records([record("E01", ["a"], ["a"], supported=(), elapsed=None, cost=None)])
        self.assertIsNone(got["citation_support_rate"]); self.assertIsNone(got["total_cost"])
        with self.assertRaises(ValueError): evaluation.evaluate_records([])

    def test_report_view_has_full_report_and_history(self):
        view = report_output.report_view(self.store.get_task(self.tid), [{"id": 1, "status": "accepted"}])
        for key in ("title", "abstract", "scope", "sections", "limitations", "references", "markdown", "revision_history"):
            self.assertIn(key, view)
        self.assertEqual(view["revision_history"][0]["status"], "accepted")
        with self.assertRaises(ValueError): report_output.report_view({"state": {}}, [])

    def test_export_markdown_html_json_and_escape(self):
        md = report_output.export_report(make_result(), "markdown"); self.assertEqual(md["content"], make_result()["markdown"])
        js = report_output.export_report(make_result(), "json"); self.assertEqual(json.loads(js["content"])["title"], "咖啡价格报告")
        r = make_result(); r["abstract"] = "<script>alert(1)</script>"
        htm = report_output.export_report(r, "html"); self.assertIn("&lt;script&gt;", htm["content"]); self.assertNotIn("<script>alert", htm["content"])
        with self.assertRaises(ValueError): report_output.export_report(make_result(), "pdf")

    async def test_view_and_export_endpoints(self):
        v = await self.client.get(f"/research/tasks/{self.tid}/report"); self.assertEqual(v.status_code, 200); self.assertEqual(v.json()["title"], "咖啡价格报告")
        e = await self.client.get(f"/research/tasks/{self.tid}/export", params={"fmt": "markdown"}); self.assertEqual(e.status_code, 200)
        self.assertIn("attachment", e.headers.get("content-disposition", "")); self.assertIn("咖啡价格报告", e.text)
        self.assertEqual((await self.client.get(f"/research/tasks/{self.tid}/export", params={"fmt": "html"})).status_code, 200)

    async def test_evaluation_endpoints(self):
        recs = [record("E01", ["a"], ["a"])]
        r = await self.client.post("/research/evaluations", json={"records": recs, "top_k": 3}); self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["hit_rate_at_1"], 1.0)
        qs = await self.client.get("/research/evaluations/question-set"); self.assertEqual(len(qs.json()["items"]), 20)
        self.assertEqual((await self.client.post("/research/evaluations", json={"records": []})).status_code, 422)
