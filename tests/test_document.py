"""离线测试只替换 MinerU 进程，上传、分支、解析包读取和下载使用真实代码。"""

import json
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import httpx2
from fastapi import HTTPException
from pypdf import PdfWriter

from backend.service.knowledge.document_parser import MAX_PAGES, check_pdf, mineru_python, run_mineru
from server import app


def blank_pdf(pages=1, password=None):
    out = BytesIO()
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=500, height=600)
    if password:
        writer.encrypt(password)
    writer.write(out)
    return out.getvalue()


class MineruEnvironmentTests(unittest.TestCase):
    def test_prefer_uv_project_and_support_legacy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            executable = Path("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            legacy = root / ".venv-mineru" / executable
            current = root / "tools" / "mineru" / ".venv" / executable
            legacy.parent.mkdir(parents=True)
            legacy.touch()
            self.assertEqual(mineru_python(root), legacy)
            current.parent.mkdir(parents=True)
            current.touch()
            self.assertEqual(mineru_python(root), current)

    def test_missing_parser_shows_install_command(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "backend.service.knowledge.document_parser.ROOT", Path(folder)
        ):
            with self.assertRaises(HTTPException) as error:
                run_mineru(Path("input.pdf"), Path("parsed.zip"))
            self.assertEqual(error.exception.status_code, 503)
            self.assertIn("uv sync --project tools/mineru --locked", error.exception.detail)


class DocumentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.output = Path(folder)
        self.enterContext(patch("backend.repository.document_store.OUTPUT", self.output))
        self.run = self.enterContext(patch("backend.service.knowledge.document_parser.run_mineru"))
        self.model = self.enterContext(patch("backend.service.workflows.research_workflow.generate_plan"))
        self.search = self.enterContext(patch("backend.service.workflows.research_workflow.search_questions"))
        transport = httpx2.ASGITransport(app=app)
        self.client = httpx2.AsyncClient(transport=transport, base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)

    def tearDown(self):
        self.model.assert_not_called()
        self.search.assert_not_called()

    async def submit(self, data):
        return await self.client.post(
            "/research/documents", data={"topic": " 咖啡价格 "},
            files={"file": ("../report.pdf", data, "application/pdf")},
        )

    async def test_document_branch_content_pages_and_downloads(self):
        def simulate(source, archive):
            self.assertEqual(source.name, "input.pdf")
            self.assertEqual(source.parent.parent, self.output)
            pages = [
                {"page_idx": 0, "blocks": [
                    {"type": "text", "content": "咖啡价格"},
                    {"type": "table", "content": "|单价|", "image_source": "images/page_0_table_2.webp"},
                ]},
                {"page_idx": 1, "blocks": [
                    {"type": "image", "captions": [{"content": "价格图"}],
                     "image_source": "images/page_1_image_0.webp"},
                ]},
            ]
            with ZipFile(archive, "w") as z:
                z.writestr("structured_content.json", json.dumps({"pages": pages}))
                z.writestr("images/page_0_table_2.webp", b"table")
                z.writestr("images/page_1_image_0.webp", b"chart")

        self.run.side_effect = simulate
        reply = await self.submit(blank_pdf(2))
        self.assertEqual(reply.status_code, 200, reply.text)
        result = reply.json()
        self.assertEqual(result["topic"], "咖啡价格")
        doc = result["document"]
        self.assertEqual(doc["pages_without_text"], [2])
        self.assertEqual(doc["table_count"], 1)
        self.assertEqual(doc["image_count"], 1)
        self.assertEqual([b["page"] for b in doc["blocks"]], [1, 1, 2])
        self.assertEqual(doc["blocks"][-1]["captions"], ["价格图"])
        self.assertEqual((await self.client.get(doc["blocks"][-1]["image_url"])).content, b"chart")
        self.assertEqual((await self.client.get(doc["archive_url"])).status_code, 200)
        self.assertEqual((await self.client.get(doc["archive_url"].replace("result.zip", ".env"))).status_code, 404)
        # 原始压缩包和分块清单各一份；不保留临时上传文件。
        self.assertEqual({p.name for p in self.output.iterdir()},
                         {doc["document_id"] + ext for ext in (".zip", ".chunks.json")})
        self.assertEqual(result["source"], "report.pdf")
        self.assertEqual((result["chunk_size"], result["chunk_overlap"]), (400, 40))
        self.assertEqual([c["page"] for c in result["chunks"]], [1, 1, 2])
        self.assertEqual(result["chunks"][-1]["image_url"], doc["blocks"][-1]["image_url"])
        manifest = await self.client.get(result["chunks_url"])
        self.assertEqual(manifest.status_code, 200)
        self.assertEqual(manifest.json()["chunks"], result["chunks"])
        self.assertEqual(result["chunk_count"], 3)
        self.assertIn("MinerU 本地解析", result["steps"][0])
        self.assertIn("文档分块", result["steps"][-1])
        self.run.assert_called_once()

    async def test_reject_invalid_chunk_settings_before_parsing(self):
        for size, overlap in [(63, 0), (2001, 10), (100, -1), (100, 51)]:
            result = await self.client.post(
                "/research/documents", data={"chunk_size": size, "chunk_overlap": overlap},
                files={"file": ("demo.pdf", blank_pdf(), "application/pdf")},
            )
            self.assertEqual(result.status_code, 422)
        self.run.assert_not_called()

    async def test_reject_invalid_input_before_parsing(self):
        for data in [b"", b"wrong", b"%PDF-broken", blank_pdf(MAX_PAGES + 1), blank_pdf(password="test")]:
            self.assertEqual((await self.submit(data)).status_code, 422)
        self.run.assert_not_called()

    def test_size_limit(self):
        with patch("backend.service.knowledge.document_parser.MAX_BYTES", 5), self.assertRaises(HTTPException) as error:
            check_pdf(b"%PDF-too-big")
        self.assertEqual(error.exception.status_code, 413)

    async def test_broken_archive_is_never_published(self):
        self.run.side_effect = lambda source, archive: archive.write_bytes(b"invalid zip")
        result = await self.submit(blank_pdf())
        self.assertEqual(result.status_code, 502)
        self.assertEqual(list(self.output.iterdir()), [])

    async def test_busy_returns_429(self):
        with patch("backend.service.knowledge.document_parser.LOCK") as lock:
            lock.acquire.return_value = False
            self.assertEqual((await self.submit(blank_pdf())).status_code, 429)
        self.run.assert_not_called()

    def test_timeout_does_not_retry_or_leak_details(self):
        with patch("backend.service.knowledge.document_parser.mineru_python", return_value=Path(__file__)), patch("subprocess.run") as command:
            command.side_effect = subprocess.TimeoutExpired("private", 120)
            with self.assertRaises(HTTPException) as error:
                run_mineru(Path("input.pdf"), Path("result.zip"))
            self.assertEqual(error.exception.status_code, 504)
            self.assertNotIn("private", str(error.exception.detail))
            command.assert_called_once()
