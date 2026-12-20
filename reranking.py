"""本机交叉编码器逐对阅读问题和候选原文，仅对混合检索的候选打分。"""

import math
import re
import threading
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from fastapi import HTTPException
from tokenizers import Tokenizer

from prepare_reranker import RERANK_DIR

LOCK = threading.Lock()


@lru_cache(maxsize=1)
def load_reranker():
    try:
        tokenizer = Tokenizer.from_file(str(RERANK_DIR / "tokenizer.json"))
        tokenizer.enable_truncation(max_length=512, strategy="longest_first")
        tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.enable_cpu_mem_arena = False
        session = ort.InferenceSession(
            str(RERANK_DIR / "model_int8.onnx"), options, providers=["CPUExecutionProvider"],
        )
        return tokenizer, session
    except Exception as exc:
        raise HTTPException(503, "无法加载本机重排序模型，请先运行 prepare_reranker.py 或选择 hybrid。") from exc


def ranking_text(row: dict) -> str:
    """把简单表格的行名和列名连起来读。只改变模型输入，保留引用原文。"""
    text = row["text"]
    if row["type"] != "table" or "\\|" in text:
        return text
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    start = next((i for i, line in enumerate(lines) if line.startswith("|")), len(lines))
    table = lines[start:]
    if len(table) < 3 or not all(line.startswith("|") and line.endswith("|") for line in table):
        return text
    cells = [[cell.strip() for cell in line[1:-1].split("|")] for line in table]
    headers, separator, *records = cells
    if len(headers) < 2 or not all(headers) or any(len(r) != len(headers) for r in cells):
        return text
    if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in separator):
        return text

    sentences = lines[:start]
    for record in records:
        if not all(record):
            return text
        # 第一列通常是行名。若它本身就是数字，也保留它的列名。
        subject = record[0]
        if re.match(r"[-+]?\d", subject):
            subject = f"{headers[0]}为{subject}"
        facts = [f"{name}为{value}" for name, value in zip(headers[1:], record[1:], strict=True)]
        sentences.append("，".join([subject, *facts]))
    return "。".join(sentences)


def relevance(question: str, passage: str) -> float:
    tokenizer, session = load_reranker()
    pair = tokenizer.encode(question, passage)
    inputs = {
        "input_ids": np.array([pair.ids], dtype=np.int64),
        "attention_mask": np.array([pair.attention_mask], dtype=np.int64),
    }
    value = float(np.asarray(session.run(["logits"], inputs)[0]).item())
    if not math.isfinite(value):
        raise ValueError("重排序模型返回非有限数字")
    return value


def rerank(question: str, candidates: list[dict], limit: int) -> list[dict]:
    # 原始相关性分数可为负，只比较同一问题下的高低。分数相同保留融合顺序。
    ranked = []
    with LOCK:
        for row in candidates:
            try:
                score = relevance(question, ranking_text(row))
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(500, "本机重排序失败，请检查模型和内存。") from exc
            ranked.append({**row, "score": score, "rerank_score": score})
    return sorted(ranked, key=lambda hit: -hit["score"])[:limit]
