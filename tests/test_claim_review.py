"""第十九步：结论与证据核对的离线测试，全部为规则检查，不调用模型。"""

import json
import unittest
from unittest.mock import patch

import httpx2

from backend.service.reports.claim_review import review_report
from backend.service.retrieval.fusion import save_preview
from server import app


def cite(ref, quote):
    return {"reference_id": ref, "text": quote, "quotes": [quote]}


def report(*sections):
    return {"sections": list(sections), "references": []}


def section(sid, answer, citations, status="answered"):
    return {"section_id": sid, "status": status, "answer": answer, "citations": citations}


class ClaimReviewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.enterContext(patch("backend.service.retrieval.fusion._previews", {}))

    def categories(self, data, index=0):
        return {check["category"] for check in data["items"][index]["checks"]}

    def test_clean_claim_no_rule_hit_but_not_called_verified(self):
        data = review_report(report(section("S1", "甲店实付 12.00 元。 [1]", [cite(1, "甲店实付 12.00 元。")])))
        self.assertEqual(data["status"], "pending_human_review")
        self.assertEqual(data["flagged_claim_count"], 0)
        self.assertEqual(data["checked_claim_count"], 1)
        self.assertIn("不是事实判定", data["note"])
        self.assertIn("不能", data["note"])

    def test_date_not_in_quote_and_relative_date_are_flagged(self):
        a = section("S1", "2024 年活动价 10 元。 [1]", [cite(1, "活动价 10 元。")])
        b = section("S2", "今年活动价 10 元。 [1]", [cite(1, "活动价 10 元。")])
        data = review_report(report(a, b))
        self.assertIn("日期", self.categories(data, 0))
        self.assertIn("日期", self.categories(data, 1))
        self.assertEqual(data["counts"]["日期"], 2)

    def test_unit_mismatch_and_unit_omitted_are_flagged(self):
        a = section("S1", "甲店实付 12 美元。 [1]", [cite(1, "甲店实付 12 元。")])
        b = section("S2", "甲店实付 12。 [1]", [cite(1, "甲店实付 12 元。")])
        data = review_report(report(a, b))
        self.assertIn("单位", self.categories(data, 0))
        self.assertIn("单位", self.categories(data, 1))

    def test_negation_and_scope_are_flagged(self):
        a = section("S1", "甲店可以直接比较。 [1]", [cite(1, "甲店不能直接比较。")])
        b = section("S2", "该优惠适用于所有门店。 [1]", [cite(1, "该优惠仅限同城门店。")])
        data = review_report(report(a, b))
        self.assertIn("否定词", self.categories(data, 0))
        self.assertIn("适用范围", self.categories(data, 1))
        self.assertIn("overgeneralization", {x["code"] for x in data["items"][1]["checks"]})

    def test_cross_section_conflict_marks_both_sentences(self):
        a = section("S1", "甲店拿铁实付价为 12 元。 [1]", [cite(1, "甲店拿铁实付价为 12 元。")])
        b = section("S2", "甲店拿铁实付价为 10 元。 [1]", [cite(1, "甲店拿铁实付价为 10 元。")])
        data = review_report(report(a, b))
        self.assertEqual(data["flagged_claim_count"], 2)
        self.assertIn("相互冲突", self.categories(data, 0))
        self.assertIn("相互冲突", self.categories(data, 1))
        self.assertIn("不能自动裁决", data["items"][0]["checks"][-1]["message"])

    def test_different_years_are_not_a_number_conflict(self):
        a = section("S1", "2023 年收入 10 亿。 [1]", [cite(1, "2023 年收入 10 亿。")])
        b = section("S2", "2024 年收入 12 亿。 [1]", [cite(1, "2024 年收入 12 亿。")])
        data = review_report(report(a, b))
        self.assertFalse(any("相互冲突" in {c["category"] for c in item["checks"]} for item in data["items"]))

    def test_failed_or_uncited_lines_are_not_reviewed(self):
        bad = section("S1", "今年一定会涨 99 美元。 [1]", [cite(1, "正常原文")], status="failed")
        note = section("S2", "其余问题缺少足够资料，暂时无法判断。", [])
        data = review_report(report(bad, note))
        self.assertEqual(data["status"], "pending_human_review")
        self.assertEqual(data["checked_claim_count"], 0)
        self.assertEqual(data["items"], [])

    async def test_review_endpoint_is_one_shot_and_returns_same_review(self):
        review = review_report(report(section("S1", "2024 年活动价 10 元。 [1]", [cite(1, "活动价 10 元。")])))
        rid = save_preview({"kind": "claim_review", "topic": "咖啡价格对比", "review": review})
        response = await self.client.post("/research/report/review", json={"review_id": rid})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "pending_human_review")
        self.assertEqual(response.json()["topic"], "咖啡价格对比")
        self.assertEqual((await self.client.post("/research/report/review", json={"review_id": rid})).status_code, 410)

    async def test_report_generation_attaches_review_and_review_id(self):
        # 最小报告快照：只需一节，避免重复搭建整套报告数据。
        from backend.service.reports.reporting import build_report_outline
        snap = report(section("S1", "今年活动价 10 元。 [1]", [cite(1, "活动价 10 元。")]), section("S2", "甲店实付 12 元。 [1]", [cite(1, "甲店实付 12 元。")]), section("S3", "乙店实付 14 元。 [1]", [cite(1, "乙店实付 14 元。")]))
        outline = build_report_outline({"topic": "咖啡价格对比", "questions": [
            {"question_id": 1, "question": "甲店价格？", "status": "preview", "sources": [{"id": 1, "kind": "local", "text": "甲店实付 12 元。", "origins": [{"kind": "local", "document_id": "a" * 32, "chunk_id": "a" * 32 + "-0001"}]}]},
            {"question_id": 2, "question": "乙店价格？", "status": "preview", "sources": [{"id": 1, "kind": "local", "text": "乙店实付 14 元。", "origins": [{"kind": "local", "document_id": "a" * 32, "chunk_id": "a" * 32 + "-0002"}]}]},
            {"question_id": 3, "question": "能比较吗？", "status": "preview", "sources": [{"id": 1, "kind": "local", "text": "两店同规格。", "origins": [{"kind": "local", "document_id": "a" * 32, "chunk_id": "a" * 32 + "-0003"}]}]},
        ]})
        rid = save_preview({"kind": "report_outline", **outline})
        from backend.service.reports.reporting import generate_report
        with patch("backend.service.reports.reporting.generate_answer", side_effect=lambda values: {"content": json.dumps({"complete": True, "claims": [{"text": "今年活动价 10 元。", "evidence": [{"id": 1, "quote": json.loads(values["payload"])["sources"][0]["text"]}]}]}, ensure_ascii=False), "usage": {}}):
            result = generate_report(rid, True)
        self.assertIn("claim_review", result)
        self.assertIn("review_id", result)
        self.assertEqual(result["claim_review"]["status"], "pending_human_review")
