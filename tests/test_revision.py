"""第二十一歩：人工交互式修订测试。临时 SQLite + 假报告，不调用模型。"""

import os
import tempfile
import unittest
from unittest.mock import patch

import httpx2

from backend.repository import task_store
from backend.service import revision
from backend.service.revision import RevisionBook, RevisionError, recheck_section
from server import app
from backend.repository.task_store import TaskStore

BASE = "甲店实付 12 元。 [1]"
NEW = "甲店实付 12 元，到手价与标价一致。 [1]"


def make_result():
    return {"topic": "咖啡价格对比", "title": "原报告标题", "status": "answered",
            "sections": [
                {"section_id": "S1", "order": 1, "title": "甲店价格", "status": "answered", "answer": BASE,
                 "allowed_reference_ids": [1], "references": [1], "citations": [{"reference_id": 1, "text": "甲店实付 12 元。"}], "warnings": []},
                {"section_id": "S2", "order": 2, "title": "乙店价格", "status": "answered", "answer": "乙店实付 14 元。 [1] x",
                 "allowed_reference_ids": [1], "citations": [{"reference_id": 1, "text": "乙店实付 14 元。"}], "warnings": []}],
            "references": [{"reference_id": 1, "kind": "local", "text": "甲店实付 12 元。乙店实付 14 元。"}],
            "limitations": [], "markdown": ""}


class RevisionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "tasks.sqlite3")
        self.store = TaskStore(self.path); self.book = RevisionBook(self.path, self.store)
        self.enterContext(patch("backend.repository.task_store.STORE", self.store)); self.enterContext(patch("backend.service.revision.BOOK", self.book))
        self.enterContext(patch("backend.service.retrieval.fusion._previews", {}))
        self.client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.tid = self.store.create_task("咖啡价格对比")["task_id"]
        self.store.save_outline(self.tid, {"title": "原报告标题", "sections": [{"section_id": "S1"}, {"section_id": "S2"}]})
        self.store.begin_report_generate(self.tid); self.store.complete_report_generate(self.tid, make_result())

    def test_pause_unpause_and_bad_position(self):
        p = self.book.pause(self.tid, "outline"); self.assertEqual(p["position"], "outline")
        self.assertEqual(self.book.get_pause(self.tid)["position"], "outline")
        self.assertIsNone(self.book.unpause(self.tid))
        with self.assertRaises(RevisionError): self.book.pause(self.tid, "somewhere")

    def test_propose_requires_pause_matching_place_and_reason(self):
        with self.assertRaises(RevisionError): self.book.propose(self.tid, "outline", "title", "新标题", "理由")
        self.book.pause(self.tid, "outline")
        with self.assertRaises(RevisionError): self.book.propose(self.tid, "outline", "title", "新标题", " ")
        with self.assertRaises(RevisionError): self.book.propose(self.tid, "section", "S1", NEW, "理由")
        rec = self.book.propose(self.tid, "outline", "title", "新标题", "更准确")
        self.assertEqual(rec["status"], "pending"); self.assertEqual(rec["before_text"], "原报告标题")

    def test_accept_section_rechecks_and_updates_saved_result(self):
        self.book.pause(self.tid, "section:S1"); rec = self.book.propose(self.tid, "section", "S1", NEW, "补充口径")
        got = self.book.decide(rec["id"], "accept", "同意")
        self.assertEqual(got["status"], "accepted"); self.assertTrue(got["recheck"]["ok"]); self.assertEqual(got["affected_sections"], ["S1"])
        self.assertEqual(self.store.get_task(self.tid)["state"]["result"]["sections"][0]["answer"], NEW)
        self.assertEqual(TaskStore(self.path).get_task(self.tid)["state"]["result"]["sections"][0]["answer"], NEW)
        self.assertIsNone(self.book.get_pause(self.tid)); self.assertEqual(self.book.history(self.tid)[0]["note"], "同意")

    def test_reject_keeps_original_and_history(self):
        self.book.pause(self.tid, "section:S1"); rec = self.book.propose(self.tid, "section", "S1", NEW, "尝试")
        got = self.book.decide(rec["id"], "reject", "原文更准确")
        self.assertEqual(got["status"], "rejected"); self.assertEqual(self.store.get_task(self.tid)["state"]["result"]["sections"][0]["answer"], BASE)
        h = RevisionBook(self.path, TaskStore(self.path)).history(self.tid); self.assertEqual(len(h), 1); self.assertEqual(h[0]["reason"], "尝试")

    def test_recheck_fails_when_citation_missing_or_not_allowed(self):
        self.book.pause(self.tid, "section:S1"); rec = self.book.propose(self.tid, "section", "S1", "没有编号的改写。", "省略")
        got = self.book.decide(rec["id"], "accept"); self.assertEqual(got["status"], "recheck_failed"); self.assertFalse(got["recheck"]["ok"])
        self.assertEqual(self.store.get_task(self.tid)["state"]["result"]["sections"][0]["answer"], BASE)
        rec2 = self.book.propose(self.tid, "section", "S1", "乱引别节编号。 [2]", "乱引")
        got2 = self.book.decide(rec2["id"], "accept"); self.assertEqual(got2["status"], "recheck_failed"); self.assertIn("不在本节允许", " ".join(got2["recheck"]["errors"]))

    def test_accept_outline_title_and_cannot_decide_twice(self):
        self.book.pause(self.tid, "outline"); rec = self.book.propose(self.tid, "outline", "title", "新报告标题", "更清楚")
        got = self.book.decide(rec["id"], "accept"); self.assertEqual(got["status"], "accepted")
        self.assertEqual(self.store.get_task(self.tid)["state"]["result"]["title"], "新报告标题")
        with self.assertRaises(RevisionError): self.book.decide(rec["id"], "accept")

    def test_history_keeps_every_attempt(self):
        self.book.pause(self.tid, "section:S1"); a = self.book.propose(self.tid, "section", "S1", NEW, "第一次")
        self.book.decide(a["id"], "reject", "再看看"); b = self.book.propose(self.tid, "section", "S1", "甲店实付 12 元。 [1]", "第二次")
        self.book.decide(b["id"], "accept")
        self.assertEqual([x["status"] for x in self.book.history(self.tid)], ["rejected", "accepted"])

    async def test_http_pause_propose_list_decide(self):
        r = await self.client.post(f"/research/tasks/{self.tid}/pause", json={"position": "section:S1"}); self.assertEqual(r.status_code, 200)
        r = await self.client.post("/research/revisions", json={"task_id": self.tid, "target_type": "section", "target_id": "S1", "proposed_text": NEW, "reason": "接口测试"}); self.assertEqual(r.status_code, 200, r.text)
        rid = r.json()["id"]; listing = await self.client.get("/research/revisions", params={"task_id": self.tid}); self.assertEqual(listing.json()["count"], 1)
        r = await self.client.post(f"/research/revisions/{rid}/decision", json={"decision": "accept", "note": "同意"}); self.assertEqual(r.status_code, 200); self.assertEqual(r.json()["status"], "accepted")
        self.assertEqual((await self.client.post(f"/research/revisions/{rid}/decision", json={"decision": "accept"})).status_code, 422)

    def test_recheck_direct_reports_bad_quote_id(self):
        section = {"allowed_reference_ids": [1]}; refs = [{"reference_id": 1, "text": "原文"}]
        self.assertFalse(recheck_section("没编号", section, refs)["ok"]); self.assertFalse(recheck_section("越权 [2]", section, refs)["ok"]); self.assertTrue(recheck_section("引用 [1]", section, refs)["ok"])
