"""第32步：回答不完整诊断 gaps 字段与旧格式兼容测试。"""
import json
import unittest
from backend.service.reports.answering import checked_answer


class PartialDiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.sources=[{"id":1,"text":"甲店实付 12 元。","kind":"local"}]

    def test_complete_false_gaps_returns_missing_aspects(self):
        raw=json.dumps({"complete":False,"claims":[{"text":"甲店实付 12 元。","evidence":[{"id":1,"quote":"甲店实付 12 元。"}]}],"gaps":["缺少乙店数据"]},ensure_ascii=False)
        r=checked_answer(raw,self.sources)
        self.assertEqual(r["status"],"partial"); self.assertEqual(r["missing_aspects"],["缺少乙店数据"]); self.assertIn("缺少的方面：缺少乙店数据",r["answer"])

    def test_old_json_without_gaps_is_backward_compatible(self):
        raw=json.dumps({"complete":False,"claims":[{"text":"甲店实付 12 元。","evidence":[{"id":1,"quote":"甲店实付 12 元。"}]}]},ensure_ascii=False)
        r=checked_answer(raw,self.sources); self.assertEqual(r["missing_aspects"],[]); self.assertEqual(r["status"],"partial")

    def test_complete_true_clears_gaps(self):
        raw=json.dumps({"complete":True,"claims":[{"text":"甲店实付 12 元。","evidence":[{"id":1,"quote":"甲店实付 12 元。"}]}],"gaps":["不应出现"]},ensure_ascii=False)
        r=checked_answer(raw,self.sources); self.assertEqual(r["status"],"answered"); self.assertEqual(r["missing_aspects"],[])
