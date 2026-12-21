"""用短样本检查清洗、跨页边界、重叠和原始资料回查，不调用外部服务。"""

import unittest
from copy import deepcopy

from backend.service.knowledge.text_chunking import clean_blocks, split_blocks


def block(text, page=1, kind="text", **extra):
    return {"type": kind, "page": page, "content": text, **extra}


def document(*blocks) -> dict:
    return {"document_id": "demo", "source": "财务简报.pdf",
            "page_count": max(b["page"] for b in blocks), "blocks": list(blocks)}


def chunks(doc, size=64, overlap=10):
    return split_blocks(clean_blocks(doc), doc, size, overlap)


class ChunkTests(unittest.TestCase):
    def test_noise_removed_numbers_and_footnote_preserved(self):
        doc = document(
            block("页眉", kind="header"), block(" \t "),
            block("\ufeff利润\t -1,234.50 元\r\n\r\n\r\n增长\u200b率\u00a0  3.7% "),
            block("**1 / 1**"), block("来源：财务报表", kind="page_footnote"),
            block("2025"), block("页脚", kind="footer"),
        )
        original = deepcopy(doc)
        self.assertEqual([b["content"] for b in clean_blocks(doc)],
                         ["利润 -1,234.50 元\n\n增长率 3.7%", "来源：财务报表", "2025"])
        self.assertEqual(doc, original)

    def test_overlap_on_continuous_text(self):
        body = "".join(chr(0x4e00 + i) for i in range(145))
        doc = document(block(body))
        rows = chunks(doc)
        self.assertEqual([r["length"] for r in rows], [64, 64, 37])
        self.assertEqual(rows[0]["text"][-10:], rows[1]["text"][:10])
        self.assertEqual(rows[0]["text"] + "".join(r["text"][10:] for r in rows[1:]), body)
        self.assertEqual("".join(r["text"] for r in chunks(doc, overlap=0)), body)

    def test_no_cross_page_or_heading_mix(self):
        doc = document(block("价格", kind="doc_title"), block("标价 18 元。"), block("券后 12 元。"),
                       block("成本", kind="title"), block("原料成本 5 元。"), block("补充材料", page=2))
        rows = chunks(doc)
        self.assertEqual([r["page"] for r in rows], [1, 1, 2])
        self.assertEqual([r["block_numbers"] for r in rows], [[1, 2, 3], [4, 5], [6]])
        self.assertEqual([r["section"] for r in rows], ["价格", "成本", "成本"])
        self.assertEqual(len({r["chunk_id"] for r in rows}), 3)
        for r in rows:
            self.assertEqual(r["source"], "财务简报.pdf")
            self.assertEqual(r["document_id"], "demo")

    def test_body_stays_on_original_blocks(self):
        doc = document(block("甲" * 40), block("乙" * 40), block("丙" * 40))
        self.assertEqual([r["block_numbers"] for r in chunks(doc)], [[1], [2], [3]])

    def test_long_table_repeats_header_and_never_splits_row(self):
        header = "|项目|金额|\n|---|---|"
        lines = [f"|门店{i}|{i}.50|" for i in range(12)]
        body = "\n".join([header, *lines])
        doc = document(block(body, kind="table", captions=["表 1 费用（万元）"],
                             footnotes=["来源：门店日报"], image_url="/table.webp"))
        rows = chunks(doc)
        self.assertGreater(len(rows), 1)
        self.assertEqual([line for r in rows for line in r["text"].splitlines()[3:]], lines)
        for r in rows:
            self.assertTrue(r["text"].startswith("表 1 费用（万元）\n" + header))
            self.assertEqual(r["image_url"], "/table.webp")
            self.assertEqual(r["footnotes"], ["来源：门店日报"])
            self.assertLessEqual(r["length"], 64)
        self.assertEqual(len(chunks(doc, size=400)), 1)

    def test_oversize_table_preserved_and_marked(self):
        for body in ["<table>" + "数据" * 70 + "</table>", "|项目|\n|---|\n|" + "金额" * 80 + "|"]:
            result = chunks(document(block(body, kind="table")))
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["text"], body)
            self.assertTrue(result[0]["oversized"])

    def test_no_image_text_invented(self):
        doc = document(block("", kind="image", image_url="/picture.webp"))
        self.assertEqual(chunks(doc), [])
        doc["blocks"][0]["captions"] = ["图 1 营业收入"]
        row = chunks(doc)[0]
        self.assertEqual(row["type"], "image")
        self.assertEqual(row["text"], "图 1 营业收入")
        self.assertEqual(row["image_url"], "/picture.webp")

    def test_empty_page(self):
        self.assertEqual(chunks(document(block("第1页"), block(" "), block("页眉", kind="header"))), [])

    def test_overlap_prefers_full_sentence_to_exact_length(self):
        text = (
            "这次比较两家门店的同款拿铁。两家都使用相同杯型。"
            "甲店标价为 18 元。乙店标价为 16 元。甲店可用 6 元优惠券。"
            "乙店可用 2 元优惠券。甲店实付 12 元。乙店实付 14 元。"
            "所以甲店标价较高，实付反而较低。"
        )
        left, right = chunks(document(block(text)), overlap=16)
        bridge = "甲店可用 6 元优惠券。"
        self.assertTrue(left["text"].endswith(bridge))
        self.assertTrue(right["text"].startswith(bridge))
        self.assertEqual(left["length"] + right["length"] - len(bridge), len(text))
