"""第二十三步补充：图表生成的离线测试。所有数值来自引用原句，不调用模型。"""

import os
import tempfile
import unittest
from unittest.mock import patch

import httpx2

from backend.service.reports import charts
from backend.service.reports import report_output
from backend.service.reports import reporting
from backend.repository import task_store
from server import app
from backend.repository.task_store import TaskStore

QUOTE = "经典拿铁方面，库迪零售价11.9元略低于瑞幸12.9元"


def sample_report():
    return {"title": "咖啡价格报告", "abstract": "摘要 [3]",
            "scope": {"topic": "咖啡", "question_count": 1, "questions": [{"question_id": 1, "question": "价格？"}]},
            "sections": [{"section_id": "S1", "order": 1, "title": "价格", "status": "partial", "answer": "经典拿铁… [3]",
                          "allowed_reference_ids": [3], "warnings": [],
                          "citations": [{"reference_id": 3, "quotes": [QUOTE]}]}],
            "limitations": ["只供学习"], "references": [{"reference_id": 3, "text": QUOTE, "used_in_sections": ["S1"], "kind": "web", "label": "网页"}],
            "markdown": "原报告文字"}


def spec(**kw):
    x = {"title": "经典拿铁价格对比", "unit": "元", "section_id": "S1", "labels": ["库迪", "瑞幸"], "values": [11.9, 12.9], "reference_ids": [3]}
    x.update(kw); return x


class ChartTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "tasks.sqlite3"); self.store = TaskStore(self.path)
        self.enterContext(patch("backend.repository.task_store.STORE", self.store)); self.enterContext(patch("backend.service.retrieval.fusion._previews", {}))
        self.client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.tid = self.store.create_task("咖啡价格报告")["task_id"]; self.store.update_result(self.tid, sample_report())

    def test_valid_chart_contains_labels_values_and_source_quote(self):
        c = charts.build_chart(sample_report(), spec())
        self.assertIn("11.9元", c["svg"]); self.assertIn("12.9元", c["svg"]); self.assertIn("库迪", c["svg"]); self.assertIn("瑞幸", c["svg"])
        self.assertEqual(c["source_quotes"][0], QUOTE); self.assertIn("不新增事实", c["note"])

    def test_fabricated_value_is_rejected(self):
        with self.assertRaises(charts.ChartError): charts.build_chart(sample_report(), spec(values=[11.9, 99.9]))

    def test_wrong_label_or_length_rejected(self):
        with self.assertRaises(charts.ChartError): charts.build_chart(sample_report(), spec(labels=["甲店", "瑞幸"]))
        with self.assertRaises(charts.ChartError): charts.build_chart(sample_report(), spec(values=[11.9]))

    def test_chart_svg_escapes_title(self):
        c = charts.build_chart(sample_report(), spec(title="<script>alert(1)</script>"))
        self.assertNotIn("<script>alert(1)</script>", c["svg"]); self.assertIn("&lt;script&gt;", c["svg"])

    def test_add_chart_and_render_markdown_contains_chart_section(self):
        c = charts.add_chart(sample_report(), spec()); self.assertEqual(c["chart_id"], "C1")
        r = sample_report(); charts.add_chart(r, spec())
        md = reporting._render_markdown(r); self.assertIn("## 图表", md); self.assertIn("charts/C1.svg", md); self.assertIn("来源：[3]", md)
        with self.assertRaises(charts.ChartError): charts.add_chart(r, spec(chart_id="C1"))

    def test_html_export_contains_svg_and_report_view_has_charts(self):
        r = sample_report(); charts.add_chart(r, spec()); r["markdown"] = reporting._render_markdown(r)
        h = report_output.export_report(r, "html")["content"]; self.assertIn("<svg", h); self.assertIn("经典拿铁价格对比", h)
        view = report_output.report_view({"task_id": "t", "state": {"result": r}}, []); self.assertEqual(len(view["charts"]), 1)

    async def test_chart_endpoint_adds_chart_and_validates(self):
        r = await self.client.post(f"/research/tasks/{self.tid}/charts", json=spec()); self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["chart"]["chart_id"], "C1")
        got = self.store.get_task(self.tid)["state"]["result"]; self.assertEqual(len(got["charts"]), 1); self.assertIn("## 图表", got["markdown"])
        bad = await self.client.post(f"/research/tasks/{self.tid}/charts", json=spec(title="造数据", values=[11.9, 99.9])); self.assertEqual(bad.status_code, 422)
        self.assertEqual(len(self.store.get_task(self.tid)["state"]["result"]["charts"]), 1)
