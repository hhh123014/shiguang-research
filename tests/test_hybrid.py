"""第十五步的离线实验。固定候选和模型得分，检验融合、重排、预览与引用。"""

import json
import unittest
from unittest.mock import patch

import httpx2

from backend.service.retrieval.keyword_search import fuse, keyword_search, terms
from backend.service.retrieval.reranking import ranking_text, rerank
from server import app

DOC = "c" * 32


def row(n, text, kind="text"):
    return {"document_id": DOC, "chunk_id": f"{DOC}-{n:04d}", "text": text, "type": kind,
            "source": "练习.pdf", "page": 1, "block_numbers": [n]}


CAPTION = row(1, "哪个品牌贵？", "image")
PRICE = row(2, "甲店的拿铁实付 12.00 元", "table")
SOURCE = row(3, "价格来自模拟数据")
DENSE = [{**CAPTION, "score": 0.9}, {**SOURCE, "score": 0.7}]


class RankingTests(unittest.TestCase):
    def test_read_headers_for_ranking_only(self):
        original = "经营数据（万元）\n| 区域 | 营收 | 成本 |\n| :--- | --- | ---: |\n| 西区 | 20 | 8 |"
        table = row(4, original, "table")
        self.assertEqual(ranking_text(table), "经营数据（万元）。西区，营收为20，成本为8")
        with patch("backend.service.retrieval.reranking.relevance", return_value=1.0) as model:
            hit = rerank("西区成本是多少", [table], 1)[0]
        model.assert_called_once_with("西区成本是多少", ranking_text(table))
        self.assertEqual(hit["text"], original)
        for invalid in [original.replace("| 8 |", "|"), original.replace("20", ""), "<table>原文</table>"]:
            self.assertEqual(ranking_text(row(1, invalid, "table")), invalid)
        self.assertEqual(ranking_text(row(1, original, "text")), original)

    def test_terms_and_empty_results(self):
        self.assertEqual(terms("拿铁店 ABC-1 １２.００"), ["拿铁", "铁店", "abc-1", "12.00"])
        self.assertEqual(keyword_search("甲店", [], 3), [])
        self.assertEqual(keyword_search("甲店", [CAPTION], 3), [])
        self.assertEqual(keyword_search("...", [PRICE], 3), [])
        self.assertEqual(keyword_search("甲店", [PRICE, SOURCE], 3)[0]["matched_terms"], ["甲店"])

    def test_fusion_uses_rank_and_keeps_both_routes(self):
        sparse = [{**SOURCE, "score": 0.01, "matched_terms": ["价格"]},
                  {**PRICE, "score": 0.005, "matched_terms": ["实付"]}]
        rows = fuse(DENSE, sparse)
        self.assertEqual([r["chunk_id"] for r in rows], [r["chunk_id"] for r in (SOURCE, CAPTION, PRICE)])
        self.assertAlmostEqual(rows[0]["score"], 1 / 62 + 1 / 61)
        self.assertEqual(rows[0]["vector_score"], 0.7)
        self.assertEqual(rows[0]["keyword_score"], 0.01)
        self.assertEqual(len(fuse(DENSE, [])), 2)
        self.assertNotIn("fusion_score", DENSE[0])

    def test_rerank_preserves_text_and_ties(self):
        with patch("backend.service.retrieval.reranking.relevance", return_value=-1):
            ranked = rerank("来源", [SOURCE, PRICE], 2)
        self.assertEqual([r["text"] for r in ranked], [SOURCE["text"], PRICE["text"]])
        self.assertNotIn("score", SOURCE)


class HybridTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        transport = httpx2.ASGITransport(app=app)
        self.client = httpx2.AsyncClient(transport=transport, base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.body = {"question": "甲店实付多少", "document_id": DOC, "top_k": 1}
        self.encode = self.enterContext(patch("backend.service.workflows.research_workflow.encode_text", return_value=[1.0]))
        self.vector = self.enterContext(patch("backend.service.workflows.research_workflow.search_vectors", return_value=DENSE))
        self.read = self.enterContext(patch(
            "backend.service.workflows.research_workflow.read_search_corpus", return_value=[CAPTION, SOURCE, PRICE]))
        self.score = self.enterContext(patch(
            "backend.service.retrieval.reranking.relevance", side_effect=lambda q, text: 3.0 if "12.00" in text else -2.0))
        self.generate = self.enterContext(patch("backend.service.workflows.research_workflow.generate_answer"))

    async def test_default_finds_keyword_only_hit_before_final_cutoff(self):
        response = await self.client.post("/research/retrieve", json=self.body)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["strategy"], "rerank")
        self.assertEqual(len(data["matches"]), 1)
        hit = data["matches"][0]
        self.assertEqual(hit["chunk_id"], PRICE["chunk_id"])
        self.assertEqual(hit["keyword_rank"], 1)
        self.assertNotIn("vector_rank", hit)
        self.assertEqual(hit["rerank_score"], 3.0)
        self.vector.assert_called_once_with([1.0], DOC, 10)
        self.read.assert_called_once_with(DOC)
        self.assertEqual(self.score.call_count, 3)

    async def test_preview_and_answer_follow_final_order(self):
        result = (await self.client.post("/research/answer", json=self.body)).json()
        self.assertTrue(result["preview"])
        self.generate.assert_not_called()
        self.assertEqual(result["sources"][0]["chunk_id"], PRICE["chunk_id"])
        sent = json.loads(result["messages"][1]["content"])
        self.assertEqual(sent["sources"], [{"id": 1, "text": PRICE["text"]}])
        self.generate.return_value = {"usage": {}, "content": json.dumps({"complete": True, "claims": [
            {"text": "甲店实付 12 元。", "evidence": [{"id": 1, "quote": "实付 12.00 元"}]}
        ]})}
        reply = await self.client.post("/research/answer", json={**self.body, "confirm_cost": True})
        self.assertEqual(reply.json()["citations"][0]["chunk_id"], PRICE["chunk_id"])
        self.generate.assert_called_once()

    async def test_switches_and_empty_sources(self):
        for strategy in ("keyword", "vector", "hybrid"):
            response = await self.client.post("/research/retrieve", json={**self.body, "strategy": strategy})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["strategy"], strategy)
        self.assertEqual(self.encode.call_count, 2)
        self.assertEqual(self.read.call_count, 2)
        self.score.assert_not_called()
        self.vector.return_value = []
        self.read.return_value = []
        reply = await self.client.post("/research/answer", json={**self.body, "confirm_cost": True})
        self.assertEqual(reply.json()["status"], "insufficient")
        self.generate.assert_not_called()
        self.score.assert_not_called()

    async def test_bad_strategy_and_model_failure(self):
        reply = await self.client.post("/research/retrieve", json={**self.body, "strategy": "bad"})
        self.assertEqual(reply.status_code, 422)
        self.encode.assert_not_called()
        self.score.side_effect = RuntimeError("private")
        reply = await self.client.post("/research/answer", json={**self.body, "confirm_cost": True})
        self.assertEqual(reply.status_code, 500)
        self.assertNotIn("private", reply.text)
        self.generate.assert_not_called()
