"""跨年度检索实验。独立进程运行，临时库仅含两份公开财报的人工整理卡片。"""

import json
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from backend.repository import document_store
from backend.repository import vector_store
from milvus_lite.server_manager import server_manager_instance
from backend.service.workflows.research_workflow import workflow
from backend.service.knowledge.text_embedding import embed_chunks

DATA = json.loads((ROOT / "backend/repository/evaluation/annual_evidence.json").read_text(encoding="utf-8"))
STRATEGIES = ("vector", "keyword", "hybrid", "rerank")


def documents():
    for item in DATA["documents"]:
        year = item["year"]
        doc_id = f"{year:032d}"
        # 页码指单页整理卡，年度原文的链接单列，不伪造原始报告的页码。
        blocks = [{
            "chunk_id": f"{doc_id}-{i:04d}", "document_id": doc_id, "type": "text",
            "source": f"瑞幸咖啡{year}年报数据整理卡", "page": 1, "block_numbers": [i],
            "section": item["url"], "text": fact,
            "evidence_key": f"{year % 100}-{i}",
        } for i, fact in enumerate(item["facts"], 1)]
        yield doc_id, blocks


@contextmanager
def annual_index():
    """禁止复用已打开的个人知识库，退出时关闭实验库并恢复原路径。"""
    if vector_store.connect.cache_info().currsize:
        raise RuntimeError("请从独立进程启动实验，避免混用已打开的知识库。")
    with tempfile.TemporaryDirectory(prefix="shiguang-annual-") as folder:
        path = Path(folder)
        with patch.object(document_store, "OUTPUT", path), patch.object(vector_store, "DATABASE", path / "annual.db"):
            try:
                for doc_id, blocks in documents():
                    embed_chunks(doc_id, blocks)
                    if vector_store.index_document(doc_id) != len(blocks):
                        raise RuntimeError("实验资料入库不完整")
                yield
            finally:
                if vector_store.connect.cache_info().currsize:
                    vector_store.connect().close()
                    vector_store.connect.cache_clear()
                server_manager_instance.release_server(str(vector_store.DATABASE))


def score(required, ranked, k):
    # 比较题必须同时命中两份需要的证据，单独命中一年不能算齐全。
    if not required:
        raise ValueError("每道题至少一个标准出处")
    return set(required).issubset(ranked[:k])


def summarize(rows):
    def counts(group):
        return {"n": len(group), **{
            f"all_at_{k}": sum(score(row["requires"], row["ranked"], k) for row in group)
            for k in (1, 3, 5)
        }}
    return {
        "all": counts(rows),
        "single": counts([row for row in rows if len(row["requires"]) == 1]),
        "multiple": counts([row for row in rows if len(row["requires"]) > 1]),
        "avg_ms": round(sum(row["ms"] for row in rows) / len(rows), 1),
    }


def retrieve(case, strategy):
    start = time.perf_counter()
    result = workflow.invoke({"topic": case["question"], "retrieve": True, "strategy": strategy, "top_k": 5})
    elapsed = (time.perf_counter() - start) * 1000
    return {**case, "strategy": strategy, "ranked": [
        r["evidence_key"] for r in result["result"]["matches"]
    ], "ms": round(elapsed, 2)}


def experiment():
    rows = []
    with annual_index():
        for strategy in STRATEGIES:
            retrieve(DATA["cases"][0], strategy)  # 预热不计入延迟
        for index, case in enumerate(DATA["cases"]):
            for offset in range(len(STRATEGIES)):
                strategy = STRATEGIES[(index + offset) % len(STRATEGIES)]
                rows.append(retrieve(case, strategy))
    summary = {s: summarize([r for r in rows if r["strategy"] == s]) for s in STRATEGIES}
    output = {"documents": [doc["url"] for doc in DATA["documents"]], "summary": summary, "rows": rows}
    path = ROOT / "reports/step37-annual-retrieval.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    experiment()
