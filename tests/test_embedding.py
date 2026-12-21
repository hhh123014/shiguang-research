"""用可控数字测试向量计算和工作流。运行这些测试不需要模型文件。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx2
import numpy as np
from fastapi import HTTPException

from server import app
from backend.service.knowledge.text_embedding import DIMENSION, LOCK, MAX_TOKENS, cosine_similarity, encode_text


class MathTests(unittest.TestCase):
    def test_cosine(self):
        self.assertAlmostEqual(cosine_similarity([3, 4], [4, 3]), 0.96)
        self.assertAlmostEqual(cosine_similarity([3, 4], [6, 8]), 1.0)
        self.assertEqual(cosine_similarity([1, 0], [0, 1]), 0)
        self.assertEqual(cosine_similarity([1, 0], [-1, 0]), -1)

    def test_invalid_vectors(self):
        for bad in ([0, 0], [1], [np.nan, 0], [0, np.inf], [[1, 2]]):
            with self.assertRaises(ValueError):
                cosine_similarity([1, 0], bad)

    def test_first_position_and_normalization(self):
        tokenizer, session = Mock(), Mock()
        tokenizer.encode.return_value = Mock(ids=[0, 8, 2], attention_mask=[1, 1, 1])
        hidden = np.ones((1, 3, DIMENSION))
        hidden[0, 0] = 0
        hidden[0, 0, :2] = [3, 4]
        with patch("backend.service.knowledge.text_embedding.load_model", return_value=(tokenizer, session)):
            session.run.return_value = [hidden]
            vector = encode_text("标价", "第一块")
            self.assertEqual(vector, [0.6, 0.8] + [0.0] * (DIMENSION - 2))
            for invalid in (hidden[:, :, :3], hidden * 0, np.full_like(hidden, np.nan)):
                session.run.return_value = [invalid]
                with self.assertRaises(HTTPException):
                    encode_text("标价", "第一块")

    def test_never_truncate(self):
        tokenizer, session = Mock(), Mock()
        tokenizer.encode.return_value.ids = [1] * (MAX_TOKENS + 1)
        with patch("backend.service.knowledge.text_embedding.load_model", return_value=(tokenizer, session)):
            for text in [" ", "过长的表"]:
                with self.assertRaises(HTTPException) as err:
                    encode_text(text, "第七块")
                self.assertEqual(err.exception.status_code, 422)
                self.assertIn("第七块", str(err.exception.detail))
            session.run.assert_not_called()


class EmbeddingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("backend.repository.document_store.OUTPUT", self.folder))
        self.model = self.enterContext(patch("backend.service.workflows.research_workflow.generate_plan"))
        self.search = self.enterContext(patch("backend.service.workflows.research_workflow.search_questions"))
        self.parse = self.enterContext(patch("backend.service.workflows.research_workflow.parse_pdf"))
        self.encode = self.enterContext(patch("backend.service.knowledge.text_embedding.encode_text"))
        self.encode.return_value = [1.0] + [0.0] * (DIMENSION - 1)
        self.client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.doc = "a" * 32
        self.url = f"/research/documents/{self.doc}/embed"
        self.manifest = self.folder / f"{self.doc}.chunks.json"
        self.vectors = self.folder / f"{self.doc}.vectors.json"
        (self.folder / f"{self.doc}.zip").touch()
        self.parse.return_value = {
            "document_id": self.doc, "table_count": 1, "image_count": 0,
            "page_count": 2, "pages_without_text": [],
            "blocks": [{"page": 1, "type": "text", "content": "门店"},
                       {"page": 2, "type": "table", "content": "|价格|", "image_url": "/table.webp"}],
        }

    def tearDown(self):
        self.model.assert_not_called()
        self.search.assert_not_called()

    async def upload(self, data=None):
        return await self.client.post(
            "/research/documents", data=data, files={"file": ("价格.pdf", b"demo", "application/pdf")}
        )

    async def test_existing_chunks(self):
        original = (await self.upload()).json()
        self.encode.assert_not_called()
        before = self.manifest.read_bytes()
        reply = await self.client.post(self.url)
        self.assertEqual(reply.status_code, 200, reply.text)
        result = reply.json()
        self.assertEqual(len(result["steps"]), 2)
        self.assertEqual((result["dimension"], result["vector_count"]), (1024, 2))
        self.assertNotIn("chunks", result)
        self.assertEqual([call.args[0] for call in self.encode.call_args_list], ["门店", "|价格|"])
        rows = (await self.client.get(result["vectors_url"])).json()["chunks"]
        for row in rows:
            self.assertEqual(len(row.pop("vector")), DIMENSION)
        self.assertEqual(rows, original["chunks"])
        self.parse.assert_called_once()
        self.assertEqual(self.manifest.read_bytes(), before)

    async def test_upload_with_embedding(self):
        result = (await self.upload({"embed": "true"})).json()
        self.assertEqual(len(result["steps"]), 4)
        self.assertEqual(result["chunk_count"], result["vector_count"])
        self.assertEqual(result["document_id"], self.doc)
        self.assertTrue(self.vectors.exists())

    async def test_upload_can_resume_after_model_failure(self):
        self.encode.side_effect = HTTPException(503, "模型未准备好")
        reply = await self.upload({"embed": "true"})
        self.assertEqual(reply.status_code, 503)
        self.assertEqual(reply.json()["detail"]["document_id"], self.doc)
        self.assertTrue(self.manifest.exists())
        self.assertFalse(self.vectors.exists())
        self.encode.side_effect = None
        self.assertEqual((await self.client.post(self.url)).status_code, 200)
        self.parse.assert_called_once()

    async def test_bad_manifest(self):
        for url in (self.url, "/research/documents/invalid/embed"):
            self.assertEqual((await self.client.post(url)).status_code, 404)
        await self.upload()
        wrong = json.loads(self.manifest.read_text(encoding="utf-8"))
        wrong["chunks"][0]["chunk_id"] = "bad"
        for content in ("broken", json.dumps(wrong)):
            self.manifest.write_text(content, encoding="utf-8")
            self.assertEqual((await self.client.post(self.url)).status_code, 422)
        self.encode.assert_not_called()

    async def test_busy_and_failed_retry_keep_old_result(self):
        await self.upload({"embed": "true"})
        before = self.vectors.read_bytes()
        with LOCK:
            self.assertEqual((await self.client.post(self.url)).status_code, 429)
        self.encode.side_effect = [self.encode.return_value, HTTPException(503, "模拟错误")]
        self.assertEqual((await self.client.post(self.url)).status_code, 503)
        self.assertEqual(self.vectors.read_bytes(), before)
        self.assertFalse(LOCK.locked())
