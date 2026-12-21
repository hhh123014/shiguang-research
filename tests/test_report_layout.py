"""网页研报在有图、无图和旧任务数据下的展示约定。"""

import copy
import re
import unittest

from backend.service.reports.report_output import export_report


def render(data):
    return export_report(data, "html")["content"]


class ReportLayoutTests(unittest.TestCase):
    def test_long_report_navigation_and_original_content(self):
        data = {
            "title": "门店对比 研究报告", "abstract": "结果 [4]\n样本有限。", "status": "partial",
            "scope": {"questions": [{"question_id": 6, "question": "门店如何变化？"}]},
            "sections": [{"section_id": "S1", "question_ids": [6], "title": "门店数量",
                          "answer": "结果 [4]\n样本有限。", "missing_aspects": ["城市分布"]}],
            "references": [{"reference_id": 4, "text": "原始文字", "used_in_sections": ["S1"],
                            "origins": [{"kind": "local", "source": "资料.pdf", "page": 7}]}],
        }
        before = copy.deepcopy(data)
        page = render(data)
        self.assertEqual(data, before)
        for token in ["门店如何变化？", "原始文字", "城市分布", "第 7 页", "部分回答", 'href="#ref-4"', 'href="#sec-1"']:
            self.assertIn(token, page)
        self.assertTrue(set(re.findall('href="#([^"]+)"', page)) <= set(re.findall('id="([^"]+)"', page)))
        self.assertNotIn("question_id", page)
        self.assertNotIn("<figure>", page)

    def test_only_matching_citations_are_linked_and_sources_are_escaped(self):
        page = render({"title": "<b>测试</b>", "abstract": "甲 [1] 乙 [2]", "references": [
            {"reference_id": 1, "text": "<img src=x>", "origins": [
                {"title": "危险链接", "url": "javascript:alert(1)", "kind": "web"},
                {"title": "正常链接", "url": "https://example.org/?a=1&b=2", "kind": "web"}]}]})
        self.assertIn('href="https://example.org/?a=1&amp;b=2"', page)
        self.assertIn("&lt;img src=x&gt;", page)
        self.assertIn("&lt;b&gt;测试&lt;/b&gt;", page)
        self.assertNotIn("javascript:", page)
        self.assertNotIn('href="#ref-2"', page)
        self.assertIn("乙 [2]", page)

    def test_chart_values_stay_with_section_and_zero_is_not_exaggerated(self):
        spec = {"labels": ["甲", "乙"], "values": [0, 0], "unit": "元", "svg": "<script>unsafe()</script>"}
        page = render({"sections": [{"section_id": "S1"}, {"section_id": "S2"}], "charts": [
            dict(spec, title="甲图"), dict(spec, title="乙图", section_id="S2"),
            dict(spec, title="丙图", section_id="missing")]})
        self.assertEqual(page.count("<figure>"), 3)
        self.assertIn("width:0.0000%", page)
        self.assertNotIn("<script>", page)
        self.assertLess(page.index("甲图"), page.index('id="sec-1"'))
        self.assertGreater(page.index("乙图"), page.index('id="sec-2"'))
        self.assertIn("丙图", page)

    def test_missing_fields_do_not_invent_findings(self):
        page = render({"title": "样本", "abstract": None, "sections": [], "scope": {"questions": [
            {"question": "未收集到证据的问题"}]}})
        self.assertIn("暂无摘要", page)
        self.assertIn("未收集到证据的问题", page)
        self.assertNotIn('href="#sec-', page)
        self.assertIn("@media print", page)
