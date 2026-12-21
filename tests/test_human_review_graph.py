"""第二十五步：LangGraph 原生 interrupt/Command 与 SQLite 检查点测试，全离线。"""
import os, tempfile, unittest
from unittest.mock import patch
import httpx2
from backend.service.workflows import human_review_graph as hrg
from server import app


class ReviewGraphTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.db=os.path.join(self.tmp.name,"lg.sqlite3")
        self.enterContext(patch.object(hrg,"CHECKPOINT_DB",self.db))
        hrg._graph=None; hrg._saver=None
        self.client=httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app),base_url="http://testserver"); self.addAsyncCleanup(self.client.aclose)

    async def test_start_interrupts_at_human_gate(self):
        r=hrg.start_review("咖啡价格","初稿：待确认")
        self.assertTrue(r["is_interrupted"]); self.assertEqual(r["status"],"awaiting_human"); self.assertEqual(r["next"],["human_gate"])
        self.assertEqual(r["interrupt"]["kind"],"approve_report_draft"); self.assertEqual(r["interrupt"]["draft"],"初稿：待确认")

    async def test_checkpoint_survives_new_saver_instance_and_approve_completes(self):
        thread=hrg.start_review("咖啡价格","初稿")["thread_id"]
        hrg._graph=None; hrg._saver=None  # 模拟服务重启，原内存图丢弃
        self.assertTrue(hrg.get_review(thread)["is_interrupted"])
        done=hrg.resume_review(thread,{"decision":"approve","feedback":"可以"})
        self.assertEqual(done["status"],"completed"); self.assertEqual(done["values"]["decision"],"approve"); self.assertFalse(done["is_interrupted"])

    async def test_edit_loops_back_to_interrupt_then_approve(self):
        thread=hrg.start_review("咖啡价格","初稿")["thread_id"]
        r=hrg.resume_review(thread,{"decision":"edit","draft":"改后的稿","feedback":"改清楚点"})
        self.assertTrue(r["is_interrupted"]); self.assertEqual(r["values"]["draft"],"改后的稿"); self.assertEqual(r["values"]["round"],1)
        self.assertEqual(hrg.resume_review(thread,{"decision":"approve"})["status"],"completed")

    async def test_reject_ends_as_rejected(self):
        thread=hrg.start_review("咖啡价格")["thread_id"]
        self.assertEqual(hrg.resume_review(thread,{"decision":"reject","feedback":"不要"})["status"],"rejected")

    async def test_unknown_thread_raises_keyerror(self):
        with self.assertRaises(KeyError): hrg.get_review("0"*32)

    async def test_checkpoint_history_has_multiple_snapshots(self):
        thread=hrg.start_review("咖啡价格")["thread_id"]
        hist=list(hrg.get_graph().get_state_history({"configurable":{"thread_id":thread}}))
        self.assertGreaterEqual(len(hist),2)

    async def test_http_flow_start_get_resume(self):
        r=await self.client.post("/research/review-graph/start",json={"topic":"咖啡价格","draft":"初稿"}); self.assertEqual(r.status_code,200)
        j=r.json(); self.assertTrue(j["is_interrupted"]); tid=j["thread_id"]
        g=await self.client.get(f"/research/review-graph/{tid}"); self.assertTrue(g.json()["is_interrupted"])
        x=await self.client.post(f"/research/review-graph/{tid}/resume",json={"decision":"approve","feedback":"好"}); self.assertEqual(x.status_code,200); self.assertEqual(x.json()["status"],"completed")
        self.assertEqual((await self.client.get("/research/review-graph/"+"0"*32)).status_code,404)
