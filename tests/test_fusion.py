"""只在本机运行。模拟检索服务和模型，通过真实接口走完整的融合工作流。"""

import json
import unittest
from unittest.mock import patch

import httpx2
from fastapi import HTTPException

from backend.service.retrieval.fusion import choose_sources, combine_sources, save_preview, take_preview
from server import app

DOC = "b" * 32
BLOCK = {"chunk_id": DOC + "-0002", "document_id": DOC, "page": 2, "source": "内部.pdf",
         "type": "table", "text": "| 甲店 | 12.00 |", "score": 0.88, "block_numbers": [3]}
PAGE = {"title": "活动报道", "url": "https://example.org/news", "content": "可用范围缩小。", "score": 0.5}
GROUP = {"question": "公开搜索词", "results": [PAGE]}
CLAIMS = [
    {"text": "甲店为十二元。", "evidence": [{"id": 1, "quote": "12.00"}]},
    {"text": "报道指出范围缩小。", "evidence": [{"id": 2, "quote": "可用范围缩小。"}]},
]


class FusionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.enterContext(patch("backend.service.retrieval.fusion._previews", {}))
        self.enterContext(patch("backend.service.workflows.research_workflow.encode_text", return_value=[1.0]))
        self.local = self.enterContext(patch("backend.service.workflows.research_workflow.search_vectors", return_value=[BLOCK]))
        self.enterContext(patch("backend.service.workflows.research_workflow.read_search_corpus", return_value=[BLOCK]))
        self.web = self.enterContext(patch("backend.service.workflows.research_workflow.search_questions", return_value=[GROUP]))
        self.rank = self.enterContext(patch("backend.service.retrieval.reranking.relevance", return_value=1.0))
        self.model = self.enterContext(patch("backend.service.workflows.research_workflow.generate_answer"))

    async def preview(self, **kwargs):
        return await self.client.post("/research/fusion", json={
            "question": "甲店与活动可以比较吗？", "web_query": GROUP["question"], "document_id": DOC, **kwargs,
        })

    async def answer(self, key, **kwargs):
        return await self.client.post("/research/fusion/answer", json={"preview_id": key, **kwargs})

    def simulate(self, claims):
        self.model.return_value = {"content": json.dumps({"complete": True, "claims": claims}), "usage": {}}

    async def test_default_and_invalid_requests_do_not_send(self):
        data = (await self.preview()).json()
        self.assertEqual(data["source_kinds"], ["local"])
        self.assertNotIn("preview_id", data)
        for bad in ({"web_query": " "}, {"confirm_search": "true"}, {"top_k": 1}, {"confirm_cost": True}):
            self.assertEqual((await self.preview(**bad)).status_code, 422)
        self.web.assert_not_called()
        self.model.assert_not_called()

    async def test_paid_steps_are_independent_and_one_shot(self):
        data = (await self.preview(confirm_search=True)).json()
        self.model.assert_not_called()
        self.assertEqual(data["counts"], {"local": 1, "web": 1, "unique": 2, "merged": 0})
        self.assertEqual(self.rank.call_count, 2)
        key = data["preview_id"]
        for bad in ({}, {"confirm_cost": 1}, {"confirm_cost": True, "sources": []}):
            self.assertEqual((await self.answer(key, **bad)).status_code, 422)
        self.model.assert_not_called()
        self.simulate(CLAIMS)
        result = (await self.answer(key, confirm_cost=True)).json()
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["cited_kinds"], ["local", "web"])
        first, second = result["citations"]
        self.assertEqual(first["origins"][0]["page"], 2)
        self.assertEqual(first["origins"][0]["source"], "内部.pdf")
        self.assertEqual(second["origins"][0]["url"], PAGE["url"])
        self.assertIn("[2]", result["answer"])
        payload = self.model.call_args.args[0]["payload"]
        self.assertEqual(payload, data["messages"][1]["content"])
        for secret in (DOC, "内部.pdf", PAGE["url"], GROUP["question"], key):
            self.assertNotIn(secret, payload)
        self.assertEqual((await self.answer(key, confirm_cost=True)).status_code, 410)
        self.web.assert_awaited_once_with([GROUP["question"]], 1)
        self.local.assert_called_once_with([1.0], DOC, 10)
        self.model.assert_called_once()

    async def test_missing_or_duplicate_evidence_disables_generation(self):
        self.web.return_value = [{"question": "公开", "results": [{**PAGE, "content": BLOCK["text"]}]}]
        data = (await self.preview(confirm_search=True)).json()
        self.assertEqual(data["counts"]["merged"], 1)
        self.assertEqual(len(data["sources"][0]["origins"]), 2)
        self.assertNotIn("preview_id", data)
        self.web.side_effect = HTTPException(504, "超时")
        partial = (await self.preview(confirm_search=True)).json()
        self.assertEqual(partial["web_warning"], "超时")
        self.assertNotIn("preview_id", partial)
        self.local.return_value = []
        self.local.side_effect = HTTPException(503, "不可用")
        self.assertEqual((await self.preview(confirm_search=True)).json()["status"], "insufficient")
        self.web.side_effect = None
        web_only = (await self.preview(confirm_search=True)).json()
        self.assertEqual(web_only["source_kinds"], ["web"])
        self.assertNotIn("preview_id", web_only)
        self.model.assert_not_called()

    async def test_single_kind_cannot_claim_complete(self):
        key = (await self.preview(confirm_search=True)).json()["preview_id"]
        self.simulate(CLAIMS[:1])
        result = (await self.answer(key, confirm_cost=True)).json()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["cited_kinds"], ["local"])

    async def test_numbered_questions_require_coverage_beyond_two_kinds(self):
        question = "甲店价格？活动变化?能直接比较吗？"
        claims = [{**row, "part": i} for i, row in enumerate(CLAIMS, 1)]
        comparison = {"text": "价格和活动范围不能直接比较。", "part": 3,
                      "evidence": [c["evidence"][0] for c in CLAIMS]}
        for rows, missing in ((CLAIMS, [1, 2, 3]), (claims, [3]), ([*claims, comparison], [])):
            data = (await self.preview(question=question, confirm_search=True)).json()
            self.assertEqual(len(json.loads(data["messages"][1]["content"])["parts"]), 3)
            self.simulate(rows)
            result = (await self.answer(data["preview_id"], confirm_cost=True)).json()
            self.assertEqual(result["unverified_parts"], missing)
            self.assertEqual(result["status"], "partial" if missing else "answered")

    async def test_part_out_of_range(self):
        data = (await self.preview(question="价格？活动？", confirm_search=True)).json()
        self.simulate([{**CLAIMS[0], "part": 3}])
        self.assertEqual((await self.answer(data["preview_id"], confirm_cost=True)).status_code, 502)

    async def test_wrong_quote_is_rejected_with_no_retry(self):
        key = (await self.preview(confirm_search=True)).json()["preview_id"]
        self.simulate([{"text": "编造结论", "evidence": [{"id": 2, "quote": "12.00"}]}])
        self.assertEqual((await self.answer(key, confirm_cost=True)).status_code, 502)
        self.assertEqual((await self.answer(key, confirm_cost=True)).status_code, 410)
        self.model.assert_called_once()

    def test_combine_tracking_links_spaces_and_different_prices(self):
        group = {"question": "公开", "results": [
            {**PAGE, "url": PAGE["url"] + "?utm_source=x#intro", "score": 0.1},
            {**PAGE, "content": "| 甲店  | 12.00 |"},
            {**PAGE, "url": PAGE["url"] + "?id=2", "content": "| 甲店 | 13.00 |"},
        ]}
        first, second = combine_sources([BLOCK], [group])
        self.assertEqual(first["text"], BLOCK["text"])
        self.assertEqual(first["origins"][1]["url"], PAGE["url"])
        self.assertIn("13.00", second["text"])

    def test_rank_reserves_one_of_each_kind(self):
        other = {**BLOCK, "text": "另一块"}
        self.rank.side_effect = [5, 4, -1]
        selected = choose_sources("问题", combine_sources([BLOCK, other], [GROUP]), 2)
        self.assertEqual([(s["kind"], s["score"]) for s in selected], [("local", 5), ("web", -1)])

    def test_expired_preview(self):
        with patch("backend.service.retrieval.fusion.time.monotonic", side_effect=[0, 901]):
            key = save_preview({})
            with self.assertRaises(HTTPException) as err:
                take_preview(key)
        self.assertEqual(err.exception.status_code, 410)
