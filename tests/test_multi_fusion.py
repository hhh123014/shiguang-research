"""第十七步：只在本机运行的多问题逐题融合测试，外部搜索和模型全部模拟。"""

import asyncio
import copy
import json
import unittest
from unittest.mock import patch

import httpx2
from fastapi import HTTPException

from backend.service.retrieval import fusion
from server import app

DOC = "d" * 32
OTHER_DOC = "e" * 32
BLOCK_A = {"chunk_id": DOC + "-0001", "document_id": DOC, "page": 1, "source": "内部.pdf",
           "type": "table", "text": "| 甲店 | 12.00 |", "score": 0.8, "block_numbers": [1]}
BLOCK_B = {"chunk_id": DOC + "-0002", "document_id": DOC, "page": 2, "source": "内部.pdf",
           "type": "table", "text": "| 乙店 | 14.00 |", "score": 0.7, "block_numbers": [2]}
BLOCK_C = {"chunk_id": DOC + "-0003", "document_id": DOC, "page": 3, "source": "内部.pdf",
           "type": "text", "text": "门店的实付价只在活动期内适用。", "score": 0.6, "block_numbers": [3]}
BLOCK_D = {"chunk_id": DOC + "-0004", "document_id": DOC, "page": 4, "source": "内部.pdf",
           "type": "text", "text": "另一条用于排名的本地文本。", "score": 0.5, "block_numbers": [4]}
QUESTIONS = [
    {"question_id": 1, "question": "甲店拿铁实付多少？", "web_query": "咖啡 价格"},
    {"question_id": 2, "question": "乙店拿铁实付多少？", "web_query": "咖啡 活动"},
    {"question_id": 3, "question": "两家价格能直接比较吗？", "web_query": " 咖啡  价格 "},
]


def page(url, content):
    return {"title": "价格报道", "url": url, "content": content, "score": 0.5}


class MultiFusionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.enterContext(patch("backend.service.retrieval.fusion._previews", {}))
        self.vectors = {item["question"]: [float(i + 1)] for i, item in enumerate(QUESTIONS)}
        self.encode = self.enterContext(patch("backend.service.retrieval.multi_fusion.encode_text", side_effect=self.vector_for))
        self.search_vectors = self.enterContext(patch("backend.service.retrieval.multi_fusion.search_vectors", side_effect=self.local_for))
        self.corpus = self.enterContext(patch("backend.service.retrieval.multi_fusion.read_search_corpus", return_value=[]))
        self.search = self.enterContext(patch("backend.service.retrieval.multi_fusion.search_questions", side_effect=self.fake_search))
        self.rank = self.enterContext(patch("backend.service.retrieval.reranking.relevance", return_value=1.0))
        self.model = self.enterContext(patch("backend.service.retrieval.multi_fusion.generate_answer", side_effect=self.valid_model))
        self.web_map = {
            "咖啡 价格": [page("https://example.org/price", "甲店活动价 10.00 元。")],
            "咖啡 活动": [page("https://example.org/activity", "乙店活动价 14.00 元。")],
        }

    def body(self, **changes):
        data = {"topic": "咖啡价格对比", "questions": copy.deepcopy(QUESTIONS), "document_id": DOC,
                "top_k": 5, "confirm_search": False}
        data.update(changes)
        return data

    async def preview(self, **changes):
        return await self.client.post("/research/multi-fusion", json=self.body(**changes))

    async def answer(self, key, **changes):
        return await self.client.post("/research/multi-fusion/answer", json={"preview_id": key, **changes})

    def vector_for(self, text, label):
        return self.vectors[text]

    def local_for(self, vector, document_id, limit):
        return {1.0: [BLOCK_A], 2.0: [BLOCK_B], 3.0: [BLOCK_C]}.get(vector[0], [])

    async def fake_search(self, queries, concurrency):
        return [{"question": query, "results": self.web_map.get(query, [])} for query in queries]

    def valid_model(self, values):
        payload = json.loads(values["payload"])
        evidence = [{"id": source["id"], "quote": source["text"]} for source in payload["sources"]]
        content = {"complete": True, "claims": [{"text": "有依据的结论。", "evidence": evidence}]}
        return {"content": json.dumps(content, ensure_ascii=False), "usage": {"total_tokens": 10}}

    async def test_default_preview_is_local_and_dedups_search_plan(self):
        response = await self.preview()
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["status"], "preview")
        self.assertTrue(data["preview"])
        self.assertFalse(data["model_called"])
        self.assertEqual(data["question_count"], 3)
        self.assertEqual(data["ready_count"], 3)
        self.assertEqual(data["search_plan"], [
            {"web_query": "咖啡 价格", "question_ids": [1, 3]},
            {"web_query": "咖啡 活动", "question_ids": [2]},
        ])
        self.assertEqual(data["planned_search_count"], 2)
        self.assertFalse(data["search_attempted"])
        self.assertEqual(data["search_count"], 0)
        self.assertEqual([item["question_id"] for item in data["questions"]], [1, 2, 3])
        self.assertEqual(data["questions"][2]["web_query"], "咖啡  价格")
        self.search.assert_not_awaited()
        self.model.assert_not_called()
        self.assertEqual(self.encode.call_count, 3)
        self.assertEqual(self.search_vectors.call_count, 3)
        self.assertTrue(data.get("preview_id"))
        for item in data["questions"]:
            self.assertEqual(item["source_kinds"], ["local"])
            self.assertEqual(item["missing"], ["web"])
            self.assertIn("未确认联网", item["warnings"][0])
            self.assertEqual([s["id"] for s in item["sources"]], [1])

    async def test_invalid_request_never_reaches_local_or_remote_work(self):
        bad = [self.body(questions=QUESTIONS[:2]), self.body(top_k=1), self.body(confirm_search="true"),
               self.body(document_id="bad"), self.body(confirm_cost=True), self.body(topic=" ")]
        bad.append(self.body(questions=[{**QUESTIONS[0], "question_id": 2}, *copy.deepcopy(QUESTIONS[1:])]))
        bad.append(self.body(questions=[{**QUESTIONS[1], "question": QUESTIONS[0]["question"]}, *copy.deepcopy(QUESTIONS[:1]), copy.deepcopy(QUESTIONS[2])]))
        missing = copy.deepcopy(QUESTIONS); del missing[0]["web_query"]; bad.append(self.body(questions=missing))
        for body in bad:
            self.assertEqual((await self.client.post("/research/multi-fusion", json=body)).status_code, 422)
        self.encode.assert_not_called()
        self.search.assert_not_awaited()
        self.model.assert_not_called()

    async def test_confirmed_search_dedups_each_query_once_and_shares_results(self):
        data = (await self.preview(confirm_search=True)).json()
        self.assertEqual(data["search_attempted"], True)
        self.assertEqual(data["search_count"], 2)
        self.assertEqual(self.search.await_count, 2)
        sent = [call.args[0][0] for call in self.search.await_args_list]
        self.assertEqual(sent, ["咖啡 价格", "咖啡 活动"])
        self.assertTrue(all(call.args[0] == [call.args[0][0]] and call.args[1] == 1 for call in self.search.await_args_list))
        by_id = {item["question_id"]: item for item in data["questions"]}
        self.assertEqual(by_id[1]["source_kinds"], ["local", "web"])
        self.assertEqual(by_id[3]["source_kinds"], ["local", "web"])
        self.assertIn("https://example.org/price", str(by_id[3]["sources"]))
        self.assertEqual(by_id[2]["source_kinds"], ["local", "web"])
        self.model.assert_not_called()

    async def test_web_timeout_is_isolated_by_query_and_keeps_local(self):
        async def flaky(queries, concurrency):
            if queries == ["咖啡 价格"]:
                raise HTTPException(504, "Tavily 搜索超时，未自动重试，请先核对用量。")
            return [{"question": queries[0], "results": self.web_map.get(queries[0], [])}]
        self.search.side_effect = flaky
        data = (await self.preview(confirm_search=True)).json()
        by_id = {item["question_id"]: item for item in data["questions"]}
        for qid in (1, 3):
            self.assertEqual(by_id[qid]["status"], "preview")
            self.assertEqual(by_id[qid]["source_kinds"], ["local"])
            self.assertTrue(any("公开搜索失败" in w and "超时" in w for w in by_id[qid]["warnings"]))
            self.assertIn("web", by_id[qid]["missing"])
        self.assertEqual(by_id[2]["source_kinds"], ["local", "web"])
        self.assertEqual(self.search.await_count, 2)
        self.assertTrue(data.get("preview_id"))

    async def test_missing_evidence_for_one_question_keeps_its_id_and_others_work(self):
        def local_for(vector, document_id, limit):
            return [] if vector == [2.0] else {1.0: [BLOCK_A], 3.0: [BLOCK_C]}.get(vector[0], [])
        self.search_vectors.side_effect = local_for
        data = (await self.preview()).json()
        by_id = {item["question_id"]: item for item in data["questions"]}
        self.assertEqual(data["ready_count"], 2)
        self.assertEqual(data["insufficient_count"], 1)
        self.assertEqual(by_id[2]["question_id"], 2)
        self.assertEqual(by_id[2]["status"], "insufficient")
        self.assertEqual(by_id[2]["source_count"], 0)
        self.assertEqual(by_id[2]["source_kinds"], [])
        self.assertEqual(by_id[2]["missing"], ["local", "web"])
        self.assertTrue(by_id[2]["warnings"])
        self.assertEqual([item["question_id"] for item in data["questions"]], [1, 2, 3])
        result = (await self.answer(data["preview_id"], confirm_cost=True)).json()
        out = {item["question_id"]: item for item in result["questions"]}
        self.assertEqual(out[2]["status"], "insufficient")
        self.assertFalse(out[2]["model_called"])
        self.assertEqual(self.model.call_count, 2)
        self.assertEqual(result["status"], "partial")

    async def test_local_failure_is_isolated_and_reported(self):
        def enc(text, label):
            if text == QUESTIONS[1]["question"]:
                raise RuntimeError("本地模型加载失败，请运行 python -m backend.models.prepare_bge。")
            return self.vectors[text]
        self.encode.side_effect = enc
        data = (await self.preview()).json()
        by_id = {item["question_id"]: item for item in data["questions"]}
        self.assertIn("本地检索失败", by_id[2]["warnings"][0])
        self.assertEqual(by_id[2]["missing"][0], "local")
        self.assertEqual(data["ready_count"], 2)
        self.assertEqual(by_id[1]["status"], "preview")

    async def test_price_conflict_keeps_both_evidence_and_prompt_rule(self):
        data = (await self.preview(confirm_search=True)).json()
        q1 = data["questions"][0]
        texts = [source["text"] for source in q1["sources"]]
        self.assertIn("| 甲店 | 12.00 |", texts)
        self.assertIn("甲店活动价 10.00 元。", texts)
        self.assertEqual(len(set(texts)), 2)
        user = json.loads(q1["messages"][1]["content"])
        self.assertEqual(len(user["sources"]), 2)
        self.assertIn("若证据冲突请指出差异", q1["messages"][0]["content"])

    async def test_same_chunk_reused_by_two_questions_has_question_local_ids(self):
        def local_for(vector, document_id, limit):
            if vector == [1.0]: return [BLOCK_A]
            if vector == [3.0]: return [BLOCK_D, BLOCK_A]
            return []
        self.search_vectors.side_effect = local_for
        self.rank.side_effect = lambda question, passage: 2.0 if passage == BLOCK_D["text"] else 0.1
        data = (await self.preview()).json()
        by_id = {item["question_id"]: item for item in data["questions"]}
        q1, q3 = by_id[1], by_id[3]
        def chunk_id(source):
            return source["origins"][0].get("chunk_id")
        shared1 = next(s for s in q1["sources"] if chunk_id(s) == BLOCK_A["chunk_id"])
        shared3 = next(s for s in q3["sources"] if chunk_id(s) == BLOCK_A["chunk_id"])
        self.assertEqual(q1["sources"][0]["id"], 1)
        self.assertEqual(shared1["id"], 1)
        self.assertEqual(shared3["id"], 2)
        self.assertEqual(chunk_id(shared1), chunk_id(shared3))
        self.assertNotEqual(shared1["id"], shared3["id"])
        answer = (await self.answer(data["preview_id"], confirm_cost=True)).json()
        out = {item["question_id"]: item for item in answer["questions"]}
        cited1 = next(c for c in out[1]["citations"] if chunk_id(c) == BLOCK_A["chunk_id"])
        cited3 = next(c for c in out[3]["citations"] if chunk_id(c) == BLOCK_A["chunk_id"])
        self.assertEqual((cited1["question_id"], cited1["id"]), (1, 1))
        self.assertEqual((cited3["question_id"], cited3["id"]), (3, 2))
        self.assertTrue(all(c["question_id"] == 1 for c in out[1]["citations"]))
        self.assertTrue(all(c["question_id"] == 3 for c in out[3]["citations"]))

    async def test_confirm_cost_false_does_not_consume_then_true_is_one_shot(self):
        data = (await self.preview()).json()
        key = data["preview_id"]
        self.assertEqual((await self.answer(key, confirm_cost=False)).status_code, 422)
        self.assertEqual(self.model.call_count, 0)
        result = (await self.answer(key, confirm_cost=True)).json()
        self.assertEqual(result["status"], "answered")
        self.assertTrue(result["model_called"])
        self.assertEqual(result["model_calls"], 3)
        self.assertEqual(self.model.call_count, 3)
        self.assertEqual(result["usage"]["total_tokens"], 30)
        self.assertEqual([item["status"] for item in result["questions"]], ["answered"] * 3)
        self.assertEqual((await self.answer(key, confirm_cost=True)).status_code, 410)
        self.assertEqual(self.model.call_count, 3)

    async def test_preview_ids_cannot_cross_the_two_fusion_endpoints(self):
        data = (await self.preview()).json()
        key = data["preview_id"]
        wrong = await self.client.post("/research/fusion/answer", json={"preview_id": key, "confirm_cost": True})
        self.assertEqual(wrong.status_code, 410)
        self.assertIn(key, fusion._previews)
        self.assertEqual((await self.answer(key, confirm_cost=True)).status_code, 200)
        old = fusion.save_preview({"kind": "fusion", "result": {"preview": True}})
        self.assertEqual((await self.answer(old, confirm_cost=True)).status_code, 410)
        self.assertIn(old, fusion._previews)

    async def test_concurrent_confirm_only_one_wins(self):
        key = (await self.preview()).json()["preview_id"]
        replies = await asyncio.gather(*[self.answer(key, confirm_cost=True) for _ in range(2)])
        self.assertEqual(sorted(reply.status_code for reply in replies), [200, 410])
        self.assertEqual(self.model.call_count, 3)

    async def test_no_evidence_at_all_has_no_consumable_preview(self):
        self.search_vectors.side_effect = lambda vector, document_id, limit: []
        data = (await self.preview()).json()
        self.assertEqual(data["status"], "insufficient")
        self.assertEqual(data["ready_count"], 0)
        self.assertNotIn("preview_id", data)
        self.assertIn("answer", data["questions"][0])
        self.assertEqual((await self.answer("0" * 32, confirm_cost=True)).status_code, 410)
        self.model.assert_not_called()

    async def test_model_and_citation_failures_are_isolated_per_question(self):
        key = (await self.preview()).json()["preview_id"]
        calls = []
        def model(values):
            payload = json.loads(values["payload"])
            calls.append(payload["question"])
            if payload["question"] == QUESTIONS[1]["question"]:
                raise HTTPException(504, "等待 DeepSeek 超时，未自动重试。")
            if payload["question"] == QUESTIONS[2]["question"]:
                return {"content": json.dumps({"complete": True, "claims": [
                    {"text": "编造", "evidence": [{"id": 1, "quote": "不存在的原文"}]}]}, ensure_ascii=False), "usage": {"total_tokens": 5}}
            return self.valid_model(values)
        self.model.side_effect = model
        result = (await self.answer(key, confirm_cost=True)).json()
        out = {item["question_id"]: item for item in result["questions"]}
        self.assertEqual(out[1]["status"], "answered")
        self.assertEqual(out[2]["status"], "failed")
        self.assertIn("模型调用失败", out[2]["warnings"][-1])
        self.assertEqual(out[3]["status"], "failed")
        self.assertIn("引用核对失败", out[3]["warnings"][-1])
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["model_calls"], 3)
        self.assertEqual(len(calls), 3)
        self.assertEqual(result["usage"]["total_tokens"], 15)
        self.assertEqual(out[3]["usage"]["total_tokens"], 5)

    async def test_out_of_order_input_keeps_original_question_ids_everywhere(self):
        out_of_order = [
            {**QUESTIONS[2], "web_query": "咖啡 价格"},
            copy.deepcopy(QUESTIONS[0]),
            {**QUESTIONS[1], "web_query": "咖啡 活动"},
        ]
        def local_for(vector, document_id, limit):
            return {1.0: [], 2.0: [BLOCK_B], 3.0: [BLOCK_C]}.get(vector[0], [])
        self.search_vectors.side_effect = local_for
        self.web_map["咖啡 价格"] = []
        data = (await self.preview(questions=out_of_order, confirm_search=True)).json()
        self.assertEqual([item["question_id"] for item in data["questions"]], [3, 1, 2])
        self.assertEqual(data["search_plan"], [
            {"web_query": "咖啡 价格", "question_ids": [3, 1]},
            {"web_query": "咖啡 活动", "question_ids": [2]},
        ])
        by_id = {item["question_id"]: item for item in data["questions"]}
        self.assertEqual(by_id[1]["status"], "insufficient")
        self.assertEqual(by_id[3]["question"], QUESTIONS[2]["question"])
        self.assertEqual(by_id[3]["status"], "preview")
        answer = (await self.answer(data["preview_id"], confirm_cost=True)).json()
        self.assertEqual([item["question_id"] for item in answer["questions"]], [3, 1, 2])
        self.assertEqual(answer["model_calls"], 2)
        self.assertTrue(all(c["question_id"] == 1 for c in by_id[1].get("citations", [])))
        self.assertEqual(answer["questions"][1]["status"], "insufficient")
        self.assertTrue(all(c["question_id"] == 3 for c in answer["questions"][0]["citations"]))
        self.assertTrue(all(c["question_id"] == 2 for c in answer["questions"][2]["citations"]))

    def test_query_key_normalizes_width_case_and_whitespace(self):
        from backend.service.retrieval.multi_fusion import query_key
        self.assertEqual(query_key("  Ｃｏｆｆｅｅ   PRICE "), query_key("coffee price"))
