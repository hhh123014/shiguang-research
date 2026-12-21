"""第十八步：研报大纲、章节生成和汇总的离线测试。搜索与模型响应全部用本地数据模拟。"""

import asyncio
import copy
import json
import unittest
from unittest.mock import patch

import httpx2
from fastapi import HTTPException

from backend.service.reports import reporting
from backend.service.retrieval import fusion
from backend.service.retrieval.fusion import save_preview
from backend.service.reports.reporting import build_reference_registry, build_report_outline
from server import app

DOC = "f" * 32
SHARED = "甲店拿铁实付 12.00 元。"


def local_origin(doc, chunk, page=1):
    return {"kind": "local", "source": "内部.pdf", "document_id": doc, "chunk_id": chunk, "page": page}


def source(i, text, origins, kind="local"):
    return {"id": i, "kind": kind, "text": text, "origins": origins}


def make_snapshot():
    return {"topic": "咖啡价格对比", "questions": [
        {"question_id": 1, "question": "甲店的拿铁实付多少？", "status": "preview", "missing": [], "warnings": [],
         "sources": [source(1, SHARED, [local_origin(DOC, DOC + "-0001")]),
                     source(2, "甲店标价 18.00 元。", [local_origin(DOC, DOC + "-0002")])]},
        {"question_id": 2, "question": "乙店的拿铁实付多少？", "status": "preview", "missing": [], "warnings": [],
         "sources": [source(1, SHARED, [local_origin(DOC, DOC + "-0001")]),
                     source(2, "乙店实付 14.00 元。", [local_origin(DOC, DOC + "-0003")])]},
        {"question_id": 3, "question": "两家能直接比较吗？", "status": "preview", "missing": [], "warnings": [],
         "sources": [source(1, SHARED, [local_origin(DOC, DOC + "-0001")])]},
    ]}


class ReportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.enterContext(patch("backend.service.retrieval.fusion._previews", {}))
        self.model = self.enterContext(patch("backend.service.reports.reporting.generate_answer", side_effect=self.valid_model))

    def valid_model(self, values):
        payload = json.loads(values["payload"])
        evidence = [{"id": item["id"], "quote": item["text"]} for item in payload["sources"][:3]]
        return {"content": json.dumps({"complete": True, "claims": [
            {"text": "本节有依据的结论。", "evidence": evidence}]}, ensure_ascii=False),
                "usage": {"total_tokens": 10}}

    def save_report(self, snapshot=None, outline=None):
        if outline is None:
            outline = build_report_outline(snapshot or make_snapshot())
        return save_preview({"kind": "report_outline", **outline})

    async def generate(self, report_id, confirm_cost=True):
        return await self.client.post("/research/report/generate", json={
            "report_id": report_id, "confirm_cost": confirm_cost})

    def test_reference_registry_does_not_merge_same_text_from_unrelated_documents(self):
        snapshot = [
            {"question_id": 1, "sources": [source(1, "同一段文字。", [local_origin("a" * 32, "a" * 32 + "-0001")])]},
            {"question_id": 2, "sources": [source(1, "同一段文字。", [local_origin("b" * 32, "b" * 32 + "-0001")])]},
            {"question_id": 3, "sources": [source(2, "同一段文字。", [local_origin("a" * 32, "a" * 32 + "-0001")])]},
        ]
        references, allowed = build_reference_registry(snapshot)
        self.assertEqual(len(references), 2)
        self.assertEqual(allowed[1], allowed[3])
        self.assertNotEqual(allowed[1][0], allowed[2][0])

    def test_reference_registry_unions_overlapping_origin_sets(self):
        a, b, c = local_origin(DOC, DOC + "-L1"), local_origin(DOC, DOC + "-L2"), local_origin(DOC, DOC + "-L3")
        snapshot = [{"question_id": 1, "sources": [source(1, "同源内容。", [a, b])]},
                    {"question_id": 2, "sources": [source(8, "同源内容。", [b, c])]}]
        references, allowed = build_reference_registry(snapshot)
        self.assertEqual(len(references), 1)
        self.assertEqual(len(references[0]["origins"]), 3)
        self.assertEqual(allowed, {1: [1], 2: [1]})

    def test_outline_has_required_sections_scope_limitations_and_directory(self):
        outline = build_report_outline(make_snapshot())
        for key in ("title", "abstract", "scope", "sections", "limitations", "references"):
            self.assertIn(key, outline)
        self.assertEqual(outline["title"], "咖啡价格对比 研究报告")
        self.assertIsNone(outline["abstract"])
        self.assertEqual(outline["scope"]["question_count"], 3)
        self.assertEqual([s["section_id"] for s in outline["sections"]], ["S1", "S2", "S3"])
        self.assertEqual([s["order"] for s in outline["sections"]], [1, 2, 3])
        self.assertEqual([s["question_ids"] for s in outline["sections"]], [[1], [2], [3]])
        self.assertEqual(outline["sections"][0]["allowed_reference_ids"], [1, 2])
        self.assertEqual(outline["sections"][1]["allowed_reference_ids"], [1, 3])
        self.assertEqual(outline["sections"][2]["allowed_reference_ids"], [1])
        self.assertEqual(outline["reference_count"], 3)
        self.assertTrue(all(r["used_in_sections"] == [] for r in outline["references"]))
        self.assertTrue(outline["limitations"])

    async def test_outline_endpoint_consumes_multi_preview_once_without_model(self):
        mid = save_preview({"kind": "multi_fusion", **make_snapshot()})
        response = await self.client.post("/research/report/outline", json={"preview_id": mid})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["status"], "outline")
        self.assertTrue(data["preview"]); self.assertFalse(data["model_called"])
        self.assertTrue(data["report_id"])
        self.assertEqual(data["sections"][0]["title"], "甲店的拿铁实付多少")
        self.model.assert_not_called()
        again = await self.client.post("/research/report/outline", json={"preview_id": mid})
        self.assertEqual(again.status_code, 410)
        self.assertEqual((await self.generate(data["report_id"], confirm_cost=False)).status_code, 422)

    async def test_wrong_kind_does_not_consume_and_confirm_false_keeps_report(self):
        rid = self.save_report()
        wrong = await self.client.post("/research/report/outline", json={"preview_id": rid})
        self.assertEqual(wrong.status_code, 410)
        self.assertIn(rid, fusion._previews)
        self.assertEqual((await self.generate(rid, confirm_cost=False)).status_code, 422)
        ok = await self.generate(rid, confirm_cost=True)
        self.assertEqual(ok.status_code, 200, ok.text)
        self.assertEqual((await self.generate(rid, confirm_cost=True)).status_code, 410)
        self.assertEqual(self.model.call_count, 3)

    async def test_full_report_answer_summary_and_cross_section_reference(self):
        rid = self.save_report()
        response = await self.generate(rid)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["status"], "answered")
        self.assertEqual(data["status_counts"]["answered"], 3)
        self.assertEqual(data["model_calls"], 3)
        self.assertEqual(data["usage"]["total_tokens"], 30)
        self.assertIn("本节有依据的结论", data["abstract"])
        for heading in ("## 摘要", "## 研究范围", "## 分节论证", "## 局限", "## 资料目录"):
            self.assertIn(heading, data["markdown"])
        shared = data["references"][0]
        self.assertEqual(shared["reference_id"], 1)
        self.assertEqual(shared["used_in_sections"], ["S1", "S2", "S3"])
        for section in data["sections"]:
            self.assertEqual(section["status"], "answered")
            self.assertTrue(all("reference_id" in citation for citation in section["citations"]))
        self.assertEqual(data["used_reference_count"], 3)
        cited = sorted({c["reference_id"] for s in data["sections"] for c in s["citations"]})
        self.assertEqual(cited, [1, 2, 3])

    async def test_noncontiguous_allowed_ids_and_global_id_rejection(self):
        sources = [source(i, f"第{i}条原文。", [local_origin(DOC, f"{DOC}-{i:04d}")]) for i in range(1, 8)]
        outline = build_report_outline({"topic": "编号测试", "questions": [
            {"question_id": 1, "question": "问题？", "status": "preview", "missing": [], "warnings": [], "sources": sources}]})
        outline["sections"][0]["allowed_reference_ids"] = [2, 7]
        seen = []
        def answer_with(evidence):
            def fn(values):
                payload = json.loads(values["payload"]); seen.append([x["id"] for x in payload["sources"]])
                return {"content": json.dumps({"complete": True, "claims": [{"text": "有依据。", "evidence": evidence}]}, ensure_ascii=False), "usage": {"total_tokens": 1}}
            return fn
        self.model.side_effect = answer_with([{"id": 7, "quote": "第7条原文。"}])
        data = (await self.generate(self.save_report(outline=outline))).json()
        self.assertEqual(seen[-1], [2, 7])
        self.assertEqual(data["sections"][0]["status"], "answered")
        self.assertEqual(data["sections"][0]["citations"][0]["reference_id"], 7)
        self.model.side_effect = answer_with([{"id": 1, "quote": "第1条原文。"}])
        bad = (await self.generate(self.save_report(outline=outline))).json()
        self.assertEqual(bad["sections"][0]["status"], "failed")
        self.assertIn("引用核对失败", bad["sections"][0]["warnings"][-1])
        self.model.side_effect = answer_with([{"id": 7, "quote": "第2条原文。"}])
        bad2 = (await self.generate(self.save_report(outline=outline))).json()
        self.assertEqual(bad2["sections"][0]["status"], "failed")

    async def test_missing_and_fully_empty_evidence(self):
        snapshot = make_snapshot(); snapshot["questions"][2] = {**snapshot["questions"][2], "status": "insufficient", "missing": ["local"], "warnings": ["没有资料"], "sources": []}
        data = (await self.generate(self.save_report(snapshot=snapshot))).json()
        self.assertEqual(data["sections"][2]["status"], "insufficient")
        self.assertEqual(data["sections"][2]["citations"], [])
        self.assertEqual(data["model_calls"], 2)
        self.assertEqual(data["status"], "partial")
        self.assertTrue(any("S3" in x for x in data["limitations"]))
        empty = copy.deepcopy(snapshot)
        for q in empty["questions"]: empty["questions"][q["question_id"] - 1]["sources"] = []; empty["questions"][q["question_id"] - 1]["status"] = "insufficient"
        outline = build_report_outline(empty)
        result = (await self.generate(self.save_report(outline=outline))).json()
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(result["model_calls"], 0)
        self.assertEqual(result["abstract"], "现有资料不足以回答这个问题。")
        self.assertEqual(result["references"], [])

    async def test_failure_isolated_and_usage_kept(self):
        def flaky(values):
            q = json.loads(values["payload"])["question"]
            if q.startswith("乙店"): raise HTTPException(504, "等待 DeepSeek 超时，未自动重试。")
            if q.startswith("两家"): return {"content": json.dumps({"complete": True, "claims": [{"text": "编造", "evidence": [{"id": 1, "quote": "不存在的原文"}]}]}), "usage": {"total_tokens": 5}}
            return self.valid_model(values)
        self.model.side_effect = flaky
        data = (await self.generate(self.save_report())).json()
        self.assertEqual([s["status"] for s in data["sections"]], ["answered", "failed", "failed"])
        self.assertEqual(data["status"], "partial")
        self.assertEqual(data["model_calls"], 3)
        self.assertEqual(data["usage"]["total_tokens"], 15)
        self.assertIn("模型调用失败", data["sections"][1]["warnings"][-1])
        self.assertIn("引用核对失败", data["sections"][2]["warnings"][-1])
        self.assertIn("本节有依据的结论", data["abstract"])
        self.assertNotIn("编造", data["abstract"])
        self.assertNotIn("编造", data["markdown"])
        self.assertEqual(data["references"][0]["used_in_sections"], ["S1"])

    async def test_conflict_keeps_both_sources_and_both_statements(self):
        snapshot = make_snapshot(); q = snapshot["questions"][0]
        q["sources"] = [source(1, "甲店实付 12.00 元。", [local_origin(DOC, DOC + "-0001")]),
                        source(2, "甲店实付 10.00 元。", [{"kind": "web", "title": "网页", "url": "https://example.org/a"}])]
        self.model.side_effect = lambda values: {"content": json.dumps({"complete": True, "claims": [{"text": "两种来源数值不同，需人工核对。", "evidence": [{"id": 1, "quote": "甲店实付 12.00 元。"}, {"id": 2, "quote": "甲店实付 10.00 元。"}]}]}, ensure_ascii=False), "usage": {}}
        data = (await self.generate(self.save_report(snapshot=snapshot))).json()
        self.assertEqual(len(data["sections"][0]["citations"]), 2)
        self.assertIn("两种来源数值不同", data["abstract"])
        self.assertEqual(len(data["references"]), 3)

    async def test_concurrent_confirm_only_one_wins(self):
        rid = self.save_report()
        replies = await asyncio.gather(*[self.generate(rid) for _ in range(2)])
        self.assertEqual(sorted(r.status_code for r in replies), [200, 410])
        self.assertEqual(self.model.call_count, 3)
