"""第二十步：断点恢复的离线测试。用临时 SQLite 文件，新 TaskStore 实例模拟服务重启。"""

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import httpx2

from backend.repository import task_store
from backend.service.reports.reporting import build_report_outline
from server import app
from backend.repository.task_store import TaskNotFound, TaskStore

DOC = "a" * 32


def outline():
    return build_report_outline({"topic": "咖啡价格对比", "questions": [{
        "question_id": 1, "question": "甲店价格？", "status": "preview", "missing": [], "warnings": [],
        "sources": [{"id": 1, "kind": "local", "text": "甲店实付 12 元。", "origins": [
            {"kind": "local", "document_id": DOC, "chunk_id": DOC + "-0001"}]}],}]})


class TaskStoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "tasks.sqlite3")
        self.store = TaskStore(self.path)
        self.enterContext(patch("backend.repository.task_store.STORE", self.store))
        self.enterContext(patch("backend.service.retrieval.fusion._previews", {}))
        self.client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)

    def test_create_list_get_survive_new_instance(self):
        task = self.store.create_task("咖啡价格对比")
        again = TaskStore(self.path)
        self.assertEqual(again.get_task(task["task_id"])["topic"], "咖啡价格对比")
        self.assertEqual(again.list_tasks()[0]["task_id"], task["task_id"])
        self.assertEqual(again.get_task(task["task_id"])["status"], "active")
        with self.assertRaises(TaskNotFound): again.get_task("0" * 32)

    def test_outline_snapshot_survives_restart_and_resume_is_free(self):
        task = self.store.create_task("咖啡价格对比")
        self.store.save_outline(task["task_id"], dict(outline(), kind="report_outline"))
        fresh = TaskStore(self.path)
        data = fresh.resume_task(task["task_id"])
        self.assertEqual(data["action"], "continue"); self.assertEqual(data["next_step"], "report_generate")
        self.assertEqual(fresh.get_task(task["task_id"])["stage"], "outline_ready")

    def test_only_one_concurrent_begin_wins_over_two_connections(self):
        task = self.store.create_task("咖啡价格对比"); self.store.save_outline(task["task_id"], outline())
        barrier = __import__("threading").Barrier(2)
        def attempt(_):
            barrier.wait(); return TaskStore(self.path).begin_report_generate(task["task_id"])["allowed"]
        with ThreadPoolExecutor(max_workers=2) as pool: results = list(pool.map(attempt, range(2)))
        self.assertEqual(sorted(results), [False, True])

    def test_completed_step_returns_saved_result_without_second_call(self):
        task = self.store.create_task("咖啡价格对比"); self.store.save_outline(task["task_id"], outline())
        self.assertTrue(self.store.begin_report_generate(task["task_id"])["allowed"])
        self.store.complete_report_generate(task["task_id"], {"status": "answered", "markdown": "# 报告"})
        fresh = TaskStore(self.path); data = fresh.resume_task(task["task_id"])
        self.assertEqual(data["action"], "completed"); self.assertEqual(data["result"]["markdown"], "# 报告")
        gate = fresh.begin_report_generate(task["task_id"])
        self.assertFalse(gate["allowed"]); self.assertEqual(gate["code"], "already_completed")

    def test_dead_process_leaves_unknown_and_blocks_auto_retry(self):
        task = self.store.create_task("咖啡价格对比"); self.store.save_outline(task["task_id"], outline())
        self.assertTrue(self.store.begin_report_generate(task["task_id"])["allowed"])
        fresh = TaskStore(self.path)  # 模拟服务已重启，没有完成写回
        self.assertEqual(fresh.resume_task(task["task_id"])["action"], "check_usage_first")
        gate = fresh.begin_report_generate(task["task_id"])
        self.assertFalse(gate["allowed"]); self.assertEqual(gate["code"], "usage_check_required")

    def test_usage_check_three_outcomes(self):
        task = self.store.create_task("咖啡价格对比"); tid = task["task_id"]
        self.store.save_outline(tid, outline()); self.store.begin_report_generate(tid); self.store.mark_report_unknown(tid, "超时")
        self.assertEqual(self.store.get_task(tid)["status"], "awaiting_usage_check")
        self.store.settle_usage_check(tid, "unknown", "仍不明"); self.assertEqual(self.store.get_task(tid)["status"], "awaiting_usage_check")
        self.store.settle_usage_check(tid, "executed", "已扣费"); self.assertEqual(self.store.get_task(tid)["status"], "manual_result_required")
        self.assertEqual(self.store.resume_task(tid)["action"], "manual_review")
        other = self.store.create_task("第二个任务")["task_id"]; self.store.save_outline(other, outline()); self.store.begin_report_generate(other); self.store.mark_report_unknown(other)
        self.store.settle_usage_check(other, "not_executed", "确认没有发出"); self.assertEqual(self.store.get_task(other)["status"], "active")
        self.assertTrue(self.store.begin_report_generate(other)["allowed"])

    async def test_task_http_create_list_get_and_resume_preview(self):
        r = await self.client.post("/research/tasks", json={"topic": "咖啡价格对比"}); self.assertEqual(r.status_code, 200)
        tid = r.json()["task_id"]; self.assertEqual((await self.client.get("/research/tasks")).json()["count"], 1)
        self.assertEqual((await self.client.get(f"/research/tasks/{tid}")).json()["topic"], "咖啡价格对比")
        self.assertEqual((await self.client.get("/research/tasks/" + "0" * 32)).status_code, 404)
        d = await self.client.post(f"/research/tasks/{tid}/resume", json={"confirm_cost": False})
        self.assertEqual(d.json()["action"], "continue")

    async def test_report_outline_saves_task_then_resume_after_clear_generates_and_second_does_not(self):
        from backend.service.retrieval.fusion import save_preview
        tid = (await self.client.post("/research/tasks", json={"topic": "咖啡价格对比"})).json()["task_id"]
        snap = {"kind": "multi_fusion", "topic": "咖啡价格对比", "search_plan": [], "search_attempted": False, "search_count": 0,
                "questions": [{"question_id": 1, "question": "甲店价格？", "web_query": "甲店价格", "document_id": None, "status": "preview", "warnings": [], "missing": [], "source_kinds": ["local"], "counts": {}, "sources": [{"id": 1, "kind": "local", "text": "甲店实付 12 元。", "origins": [{"kind": "local", "document_id": DOC, "chunk_id": DOC + "-0001"}]}], "answer_values": None}]}
        mid = save_preview(snap)
        r = await self.client.post("/research/report/outline", json={"preview_id": mid, "task_id": tid})
        self.assertEqual(r.status_code, 200, r.text); self.assertEqual(self.store.get_task(tid)["stage"], "outline_ready")
        from backend.service.retrieval import fusion; fusion._previews.clear()  # 模拟服务重启，内存预览全空
        with patch("backend.service.reports.reporting.generate_answer", return_value={"content": json.dumps({"complete": True, "claims": [{"text": "甲店实付 12 元。", "evidence": [{"id": 1, "quote": "甲店实付 12 元。"}]}]}, ensure_ascii=False), "usage": {"total_tokens": 10}}):
            first = await self.client.post(f"/research/tasks/{tid}/resume", json={"confirm_cost": True})
            self.assertEqual(first.status_code, 200, first.text); self.assertEqual(first.json()["status"], "completed")
            calls = first.json()["result"]["model_calls"]
            again = await self.client.post(f"/research/tasks/{tid}/resume", json={"confirm_cost": True})
        self.assertTrue(again.json()["already_completed"]); self.assertEqual(again.json()["result"]["status"], first.json()["result"]["status"])
        self.assertEqual(first.json()["result"]["model_calls"], calls)

    async def test_timeout_failure_marks_usage_unknown_and_blocks(self):
        from backend.service.retrieval.fusion import save_preview
        tid = (await self.client.post("/research/tasks", json={"topic": "咖啡价格对比"})).json()["task_id"]
        self.store.save_outline(tid, dict(outline(), kind="report_outline"))
        with patch("backend.service.reports.reporting.generate_answer", side_effect=__import__("fastapi").HTTPException(504, "等待 DeepSeek 超时，未自动重试。请先核对用量。")):
            r = await self.client.post(f"/research/tasks/{tid}/resume", json={"confirm_cost": True})
        self.assertEqual(r.status_code, 200); self.assertEqual(r.json()["status"], "awaiting_usage_check")
        blocked = await self.client.post(f"/research/tasks/{tid}/resume", json={"confirm_cost": True})
        self.assertEqual(blocked.status_code, 409); self.assertIn("核对用量", blocked.text)
        ack = await self.client.post(f"/research/tasks/{tid}/usage-check", json={"outcome": "not_executed", "note": "控制台无记录"})
        self.assertEqual(ack.json()["status"], "active")
        other2 = self.store.create_task("格式异常任务")["task_id"]; self.store.save_outline(other2, dict(outline(), kind="report_outline"))
        with patch("backend.service.reports.reporting.generate_answer", side_effect=__import__("fastapi").HTTPException(502, "DeepSeek 返回的内容为空或格式异常。")):
            r2 = await self.client.post(f"/research/tasks/{other2}/resume", json={"confirm_cost": True})
        self.assertEqual(r2.json()["status"], "completed"); self.assertEqual(self.store.get_task(other2)["status"], "completed")
