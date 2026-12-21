"""第二十八步：日志、全局异常兜底、调用费用账本的离线测试。"""
import json, os, tempfile, unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
import httpx2
from fastapi import FastAPI
from backend import observability
from backend.repository import usage_ledger
from server import app

BJ=timezone(timedelta(hours=8))


class UsageLedgerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.ledger=usage_ledger.UsageLedger(os.path.join(self.tmp.name,"u.sqlite3"))

    def test_deepseek_cost_peak_and_offpeak(self):
        u={"prompt_tokens":100,"completion_tokens":30,"total_tokens":130,"prompt_cache_hit_tokens":20,"prompt_cache_miss_tokens":80}
        self.assertEqual(usage_ledger.estimate_cost(u,at=datetime(2026,12,21,10,tzinfo=BJ)),0.000401)
        self.assertEqual(usage_ledger.estimate_cost(u,at=datetime(2026,12,20,10,tzinfo=BJ)),0.0002)

    def test_record_and_summary(self):
        self.ledger.record_deepseek("deepseek-flash",{"prompt_tokens":100,"completion_tokens":30,"total_tokens":130,"prompt_cache_hit_tokens":20,"prompt_cache_miss_tokens":80},at=datetime(2026,12,21,10,tzinfo=BJ))
        self.ledger.record_deepseek("deepseek-flash",{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12},request_id="r1")
        self.ledger.record_tavily(); s=self.ledger.summary()
        self.assertEqual(s["deepseek_calls"],2); self.assertEqual(s["tavily_calls"],1); self.assertEqual(s["total_tokens"],142); self.assertIsNone(s["tavily_cost_cny"])
        self.assertGreater(s["estimated_cost_cny"],0); self.assertEqual(len(self.ledger.recent()),3)

    async def test_usage_api_reads_ledger(self):
        self.ledger.record_deepseek("deepseek-flash",{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12})
        with patch.object(usage_ledger,"get_default_ledger",return_value=self.ledger):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app),base_url="http://testserver") as c:
                r=await c.get("/research/usage"); self.assertEqual(r.status_code,200); self.assertEqual(r.json()["summary"]["deepseek_calls"],1)

    async def test_request_middleware_logs_and_adds_request_id(self):
        log=os.path.join(self.tmp.name,"app.jsonl")
        with patch.object(observability,"LOG_PATH",__import__("pathlib").Path(log)):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app),base_url="http://testserver") as c:
                r=await c.get("/research/usage"); self.assertTrue(r.headers.get("x-request-id"))
        text=__import__("pathlib").Path(log).read_text(encoding="utf-8"); rows=[json.loads(x) for x in text.splitlines() if x.strip()]; self.assertTrue(any(x["event"]=="request_completed" and x["path"]=="/research/usage" for x in rows))
        self.assertNotIn("authorization",text.lower())

    async def test_unhandled_exception_returns_json_500_and_logs(self):
        log=os.path.join(self.tmp.name,"err.jsonl"); tiny=FastAPI()
        @tiny.get("/boom")
        async def boom(): raise RuntimeError("kaboom")
        observability.install_observability(tiny)
        with patch.object(observability,"LOG_PATH",__import__("pathlib").Path(log)):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=tiny,raise_app_exceptions=False),base_url="http://t") as c:
                r=await c.get("/boom")
        self.assertEqual(r.status_code,500); j=r.json(); self.assertIn("request_id",j); self.assertEqual(j["detail"],"服务器内部错误，请查看服务端日志。")
        self.assertIn("unhandled_exception",__import__("pathlib").Path(log).read_text(encoding="utf-8"))
