"""第十三步。用临时 Milvus Lite 和可手算向量测试真实接口及工作流。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2
from milvus_lite.server_manager import server_manager_instance

from backend.repository import vector_store
from server import app
from backend.service.knowledge.text_embedding import DIMENSION, MODEL, REVISION

FIRST = "a" * 32
SECOND = "b" * 32
PRICE = [1.0, 0.0] + [0.0] * (DIMENSION - 2)
SOURCE = [0.0, 1.0] + [0.0] * (DIMENSION - 2)


def manifest(doc_id: str = FIRST) -> dict:
    return {
        "model": MODEL, "revision": REVISION, "weights": "model_int8.onnx", "pooling": "cls",
        "dimension": DIMENSION, "normalized": True, "vector_count": 2, "document_id": doc_id,
        "chunks": [
            {"chunk_id": f"{doc_id}-{i:04d}", "document_id": doc_id, "text": text,
             "page": i, "source": "样本.pdf", "vector": vector, "block_numbers": [i],
             "type": "table" if i == 1 else "text", "image_url": "/table.webp" if i == 1 else None}
            for i, (text, vector) in enumerate([("甲店实付 12 元", PRICE), ("教学来源", SOURCE)], 1)
        ],
    }


def close_test_database():
    # Windows 需要先释放本测试的目录锁，再让临时目录自动清理。
    if vector_store.connect.cache_info().currsize:
        vector_store.connect().close()
        vector_store.connect.cache_clear()
    server_manager_instance.release_server(str(vector_store.DATABASE))


class VectorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("backend.repository.document_store.OUTPUT", self.folder))
        self.enterContext(patch("backend.repository.vector_store.DATABASE", self.folder / "test.db"))
        self.addCleanup(close_test_database)
        self.model = self.enterContext(patch("backend.service.workflows.research_workflow.generate_plan"))
        self.search = self.enterContext(patch("backend.service.workflows.research_workflow.search_questions"))
        self.encode = self.enterContext(patch("backend.service.workflows.research_workflow.encode_text", return_value=PRICE))
        self.client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)

    def tearDown(self):
        self.model.assert_not_called()
        self.search.assert_not_called()

    async def write(self, doc_id, data):
        path = self.folder / f"{doc_id}.vectors.json"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return await self.client.post(f"/research/documents/{doc_id}/index")

    async def retrieve(self, **params):
        reply = await self.client.post(
            "/research/retrieve", json={"question": "价格", "strategy": "vector", **params}
        )
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(len(reply.json()["steps"]), 2)
        return reply.json()["matches"]

    async def test_real_store_ranking_reopen_and_filter(self):
        self.assertEqual(await self.retrieve(), [])
        self.encode.reset_mock()
        for doc in (FIRST, FIRST, SECOND):
            reply = await self.write(doc, manifest(doc))
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertEqual(reply.json()["indexed_count"], 2)
        self.encode.assert_not_called()
        self.assertEqual(len(await self.retrieve(top_k=10)), 4)
        rows = await self.retrieve(document_id=FIRST)
        self.assertEqual([r["text"] for r in rows], ["甲店实付 12 元", "教学来源"])
        self.assertTrue(all(r["document_id"] == FIRST and "vector" not in r for r in rows))
        self.assertAlmostEqual(rows[0]["score"], 1.0)
        self.assertAlmostEqual(rows[1]["score"], 0.0)
        self.assertEqual(rows[0]["image_url"], "/table.webp")
        self.assertEqual(await self.retrieve(document_id="c" * 32), [])
        # 关键词检索也必须遵守文档范围，且完全不调用问题向量模型。
        self.encode.reset_mock()
        keyword = await self.client.post("/research/retrieve", json={
            "question": "甲店", "strategy": "keyword", "document_id": SECOND,
        })
        self.assertEqual([r["chunk_id"] for r in keyword.json()["matches"]], [SECOND + "-0001"])
        self.encode.assert_not_called()
        close_test_database()
        self.encode.return_value = SOURCE
        hits = await self.retrieve(document_id=SECOND, top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["chunk_id"], SECOND + "-0002")
        self.assertEqual(hits[0]["page"], 2)

    async def test_validate_entire_manifest_before_write(self):
        bad = [
            {"revision": "other"}, {"vector_count": 1}, {"normalized": False},
            {"document_id": SECOND}, {"weights": "unknown"}, {"dimension": 512},
        ]
        for fields in bad:
            reply = await self.write(FIRST, {**manifest(), **fields})
            self.assertEqual(reply.status_code, 422)
        for field, value in [("vector", [1]), ("vector", [float("nan")] * DIMENSION),
                             ("vector", [0] * DIMENSION), ("chunk_id", FIRST + "-0001"),
                             ("page", 0), ("text", "")]:
            data = manifest()
            data["chunks"][1][field] = value
            self.assertEqual((await self.write(FIRST, data)).status_code, 422)
        self.assertFalse(vector_store.DATABASE.exists())

    async def test_request_limits(self):
        self.assertEqual((await self.client.post(f"/research/documents/{FIRST}/index")).status_code, 404)
        self.assertEqual((await self.client.post("/research/documents/invalid/index")).status_code, 422)
        for fields in [{"question": " "}, {"top_k": 0}, {"top_k": 21}, {"top_k": True},
                       {"document_id": 'x" or true'}, {"document_id": ""}, {"confirm_search": True}]:
            reply = await self.client.post("/research/retrieve", json={"question": "来源", **fields})
            self.assertEqual(reply.status_code, 422)
        self.encode.assert_not_called()

    async def test_upload_all_five_steps(self):
        document = {"document_id": FIRST, "table_count": 0, "image_count": 0, "page_count": 1,
                    "pages_without_text": [], "blocks": [{"page": 1, "type": "text", "content": "咖啡售价"}]}
        with patch("backend.service.workflows.research_workflow.parse_pdf", return_value=document), \
                patch("backend.service.knowledge.text_embedding.encode_text", return_value=PRICE):
            reply = await self.client.post(
                "/research/documents", data={"index_vectors": "true"},
                files={"file": ("咖啡.pdf", b"demo", "application/pdf")},
            )
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(len(reply.json()["steps"]), 5)
        self.assertEqual(reply.json()["indexed_count"], 1)
        self.assertEqual((await self.retrieve())[0]["source"], "咖啡.pdf")
