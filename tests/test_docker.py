"""第二十九步：Dockerfile、.dockerignore、compose 与 /health 的静态/接口测试。"""
import unittest
from pathlib import Path
import httpx2
from server import app

ROOT=Path(__file__).resolve().parents[1]


class DockerTests(unittest.IsolatedAsyncioTestCase):
    def test_dockerfile_has_safe_uvicorn_runtime(self):
        t=(ROOT/"Dockerfile").read_text(encoding="utf-8")
        for x in ("FROM python:3.12-slim","WORKDIR /app","USER app","EXPOSE 8000","HEALTHCHECK",'uvicorn", "server:app','--host", "0.0.0.0','--workers", "1'): self.assertIn(x,t)
        self.assertNotIn("root",t.lower())

    def test_dockerignore_excludes_secrets_and_big_local_dirs(self):
        lines=set((ROOT/".dockerignore").read_text(encoding="utf-8").splitlines())
        for x in (".env",".git",".venv/",".models/","output/","frontend/node_modules/"): self.assertIn(x,lines)
        self.assertIn("!.env.example",lines)

    def test_compose_builds_and_mounts_output(self):
        import yaml
        d=yaml.safe_load((ROOT/"docker-compose.yml").read_text(encoding="utf-8"))["services"]["app"]
        self.assertEqual(d["build"],"."); self.assertIn("8000:8000",d["ports"]); self.assertIn("./output:/app/output",d["volumes"]); self.assertIn("healthcheck",d)

    async def test_health_endpoint(self):
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app),base_url="http://testserver") as c:
            r=await c.get("/health"); self.assertEqual(r.status_code,200); self.assertEqual(r.json()["status"],"ok")
