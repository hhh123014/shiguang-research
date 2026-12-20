"""第二十七步：React + Vite 前端页面与托管接口测试。"""
import re, unittest
import httpx2
from server import app


class FrontendTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client=httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app),base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)

    async def test_root_and_ui_serve_react_build(self):
        for path in ("/", "/ui"):
            r=await self.client.get(path); self.assertEqual(r.status_code,200); self.assertIn('<div id="root">',r.text); self.assertIn("/assets/",r.text)
            self.assertIn("text/html",r.headers.get("content-type",""))

    async def test_hashed_assets_are_served(self):
        r=await self.client.get("/"); refs=re.findall(r'/assets/[^"\']+\.(?:js|css)',r.text); self.assertTrue(refs)
        for u in refs: self.assertEqual((await self.client.get(u)).status_code,200)

    async def test_quality_experiment_endpoint(self):
        r=await self.client.get("/research/evaluation-experiment"); self.assertEqual(r.status_code,200); j=r.json(); self.assertEqual(j["retrieval"]["hit_rate_at_1"],1.0); self.assertEqual(j["generation"]["total_tokens"],4260)

    def test_react_source_uses_hooks_not_static_page(self):
        import pathlib
        root=pathlib.Path(__file__).resolve().parents[1]/"frontend"
        src=(root/"src"/"App.jsx").read_text(encoding="utf-8"); self.assertIn("useState",src); self.assertIn("useEffect",src); self.assertIn("/research/report/full",src); self.assertTrue((root/"dist"/"index.html").exists())

