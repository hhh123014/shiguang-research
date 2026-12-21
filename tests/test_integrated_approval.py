"""第33步：一体化工作流在 human_gate 暂停、批准后从大纲续跑、拒绝终止。"""
import json, os, tempfile, unittest
from unittest.mock import AsyncMock, patch
import httpx2
from backend.service.workflows import integrated_report
from backend.repository import task_store
from server import app
from backend.repository.task_store import TaskStore

PLAN={"items":[{"question":"问题一？","suggested_source":"资料一"},{"question":"问题二？","suggested_source":"资料二"},{"question":"问题三？","suggested_source":"资料三"}]}
OUTLINE={"report_id":"a"*32,"title":"测试主题 研究报告","status":"outline","sections":[{"section_id":"S1","title":"第一节"}],"references":[]}
RESULT={"status":"partial","model_calls":3,"usage":{"total_tokens":20},"abstract":"摘要","sections":[],"limitations":[],"references":[],"claim_review":{},"review_id":"b"*32,"markdown":"# 测试"}

class IntegratedApprovalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store=TaskStore(os.path.join(self.tmp.name,"t.sqlite3")); self.enterContext(patch("backend.repository.task_store.STORE",self.store))
        self.gp=self.enterContext(patch("backend.service.workflows.integrated_report.generate_plan",return_value={"plan":json.dumps(PLAN,ensure_ascii=False),"usage":{"total_tokens":1}}))
        self.mf=self.enterContext(patch("backend.service.workflows.integrated_report.build_multi_fusion_preview",new=AsyncMock(return_value={"status":"preview","preview_id":"c"*32,"search_count":1})))
        self.outline=self.enterContext(patch("backend.service.workflows.integrated_report.report_outline_from_preview",return_value=dict(OUTLINE)))
        self.gen=self.enterContext(patch("backend.service.workflows.integrated_report.generate_report",return_value=dict(RESULT)))
        self.start=self.enterContext(patch("backend.service.workflows.human_review_graph.start_review",return_value={"thread_id":"t1","is_interrupted":True,"interrupt":{"kind":"approve_report_draft"}}))

    async def test_require_approval_pauses_before_generate_and_saves_thread(self):
        got=await integrated_report.run_integrated_report("咖啡",confirm_cost=True,confirm_search=True,require_approval=True)
        self.assertEqual(got["status"],"awaiting_approval"); self.assertEqual(got["thread_id"],"t1"); self.assertTrue(got["is_interrupted"])
        self.gen.assert_not_called(); t=self.store.get_task(got["task_id"]); self.assertEqual(t["status"],"awaiting_approval"); self.assertEqual(t["state"]["approval"]["thread_id"],"t1")

    async def test_approve_resumes_same_task_to_generate(self):
        got=await integrated_report.run_integrated_report("咖啡",confirm_cost=True,confirm_search=True,require_approval=True); tid=got["task_id"]
        with patch("backend.service.workflows.human_review_graph.get_review",return_value={"values":{"task_id":tid},"is_interrupted":True}), patch("backend.service.workflows.human_review_graph.resume_review",return_value={"status":"completed","is_interrupted":False}), patch("backend.service.retrieval.fusion.save_preview",return_value="d"*32):
            out=integrated_report.resume_integrated_report("t1","approve","同意")
        self.assertEqual(out["status"],"partial"); self.gen.assert_called_once_with("d"*32,True); self.assertEqual(self.store.get_task(tid)["status"],"completed")

    async def test_reject_terminates_without_generate(self):
        got=await integrated_report.run_integrated_report("咖啡",confirm_cost=True,confirm_search=True,require_approval=True); tid=got["task_id"]
        with patch("backend.service.workflows.human_review_graph.get_review",return_value={"values":{"task_id":tid}}), patch("backend.service.workflows.human_review_graph.resume_review",return_value={"status":"rejected"}):
            out=integrated_report.resume_integrated_report("t1","reject","不要")
        self.assertEqual(out["status"],"rejected"); self.assertEqual(self.store.get_task(tid)["status"],"rejected"); self.gen.assert_not_called()

    async def test_edit_stays_interrupted(self):
        got=await integrated_report.run_integrated_report("咖啡",confirm_cost=True,confirm_search=True,require_approval=True); tid=got["task_id"]
        with patch("backend.service.workflows.human_review_graph.get_review",return_value={"values":{"task_id":tid}}), patch("backend.service.workflows.human_review_graph.resume_review",return_value={"status":"awaiting_human","is_interrupted":True}):
            out=integrated_report.resume_integrated_report("t1","edit","改一下","新稿")
        self.assertEqual(out["status"],"awaiting_approval"); self.gen.assert_not_called()

    async def test_http_unknown_approval_thread_404(self):
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app),base_url="http://testserver") as c:
            r=await c.post("/research/report/full/approvals/00000000000000000000000000000000/resume",json={"decision":"approve"}); self.assertEqual(r.status_code,404)
