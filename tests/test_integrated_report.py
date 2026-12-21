"""第二十四步：一体化工作流离线测试：确认闸门、顺序调用、任务保存与失败分支。"""
import json
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx2
from fastapi import HTTPException

from backend.service.workflows import integrated_report
from backend.repository import task_store
from server import app
from backend.repository.task_store import TaskStore

PLAN = {"items": [{"question": "问题一？", "suggested_source": "资料一"}, {"question": "问题二？", "suggested_source": "资料二"}, {"question": "问题三？", "suggested_source": "资料三"}]}
OUTLINE = {"report_id": "a" * 32, "title": "测试主题 研究报告", "status": "outline", "sections": [{"section_id": "S1"}], "references": []}
RESULT = {"status": "partial", "model_calls": 3, "usage": {"total_tokens": 20}, "abstract": "摘要", "sections": [], "limitations": [], "references": [], "claim_review": {"status": "pending_human_review"}, "review_id": "b" * 32, "markdown": "# 测试"}


class IntegratedReportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store = TaskStore(os.path.join(self.tmp.name, "tasks.sqlite3"))
        self.enterContext(patch("backend.repository.task_store.STORE", self.store))
        self.gp = self.enterContext(patch("backend.service.workflows.integrated_report.generate_plan", return_value={"plan": json.dumps(PLAN, ensure_ascii=False), "usage": {"total_tokens": 10}}))
        self.mf = self.enterContext(patch("backend.service.workflows.integrated_report.build_multi_fusion_preview", new=AsyncMock(return_value={"status": "preview", "preview_id": "c" * 32, "search_count": 1})))
        self.outline = self.enterContext(patch("backend.service.workflows.integrated_report.report_outline_from_preview", return_value=dict(OUTLINE)))
        self.gen = self.enterContext(patch("backend.service.workflows.integrated_report.generate_report", return_value=dict(RESULT)))

    async def test_unconfirmed_returns_preview_and_zero_calls(self):
        for kw in ({}, {"confirm_cost": True}, {"confirm_search": True}):
            got = await integrated_report.run_integrated_report("咖啡价格", **kw)
            self.assertTrue(got["preview"]); self.assertFalse(got["model_called"])
        self.gp.assert_not_called(); self.mf.assert_not_called(); self.gen.assert_not_called()

    async def test_confirmed_runs_all_steps_in_order_and_saves_task(self):
        got = await integrated_report.run_integrated_report("咖啡价格", confirm_cost=True, confirm_search=True)
        self.assertFalse(got["preview"]); self.assertEqual(got["status"], "partial"); self.assertEqual(got["task_id"], got["task_id"])
        self.assertTrue(got["task_id"]); self.assertEqual(self.store.get_task(got["task_id"])["status"], "completed")
        self.assertEqual(self.store.get_task(got["task_id"])["state"]["result"]["status"], "partial")
        self.gp.assert_called_once(); args, kwargs = self.mf.call_args; self.assertEqual(kwargs["confirm_search"], True); self.assertEqual(kwargs["top_k"], 5)
        self.assertEqual(len(args[1]), 3); self.assertTrue(all(x["web_query"] == "咖啡价格" for x in args[1]))
        self.outline.assert_called_once_with("c" * 32); self.gen.assert_called_once_with("a" * 32, True)
        self.assertEqual(got["usage"]["plan"]["total_tokens"], 10); self.assertEqual(got["usage"]["report"]["total_tokens"], 20)

    async def test_custom_web_query_used_for_all_three(self):
        await integrated_report.run_integrated_report("咖啡价格", confirm_cost=True, confirm_search=True, web_query="咖啡 价格")
        qs = self.mf.call_args.args[1]; self.assertEqual([q["web_query"] for q in qs], ["咖啡 价格"] * 3)

    async def test_no_preview_returns_insufficient_without_task(self):
        self.mf.return_value = {"status": "insufficient", "search_count": 0}
        got = await integrated_report.run_integrated_report("咖啡价格", confirm_cost=True, confirm_search=True)
        self.assertEqual(got["status"], "insufficient"); self.assertEqual(self.store.list_tasks(), [])
        self.outline.assert_not_called(); self.gen.assert_not_called()

    async def test_invalid_plan_raises_502_before_search(self):
        self.gp.return_value = {"plan": "{}", "usage": {}}
        with self.assertRaises(HTTPException): await integrated_report.run_integrated_report("咖啡价格", confirm_cost=True, confirm_search=True)
        self.mf.assert_not_called()

    async def test_http_endpoint_preview_needs_both_confirmations(self):
        client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver"); self.addAsyncCleanup(client.aclose)
        r = await client.post("/research/report/full", json={"topic": "咖啡价格"}); self.assertEqual(r.status_code, 200); self.assertTrue(r.json()["preview"])
        r = await client.post("/research/report/full", json={"topic": "咖啡价格", "confirm_cost": True}); self.assertTrue(r.json()["preview"])
        self.gp.assert_not_called()
