"""第十五步。按原文找关键词，再用各路的名次合并候选。"""

import math
import re
import unicodedata
from collections import Counter

# 中文按相邻两字滑动切分。英文产品名、数字和小数保留整体。
TOKEN = re.compile(r"[\u3400-\u9fff]+|[a-z][a-z0-9_-]*|\d+(?:\.\d+)?")
K1, B = 1.2, 0.75
RANK_OFFSET = 60


def terms(text: str) -> list[str]:
    tokens = []
    for word in TOKEN.findall(unicodedata.normalize("NFKC", text).casefold()):
        if "\u3400" <= word[0] <= "\u9fff" and len(word) > 1:
            tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
        else:
            tokens.append(word)
    return tokens


def keyword_search(question: str, rows: list[dict], limit: int) -> list[dict]:
    """小型本机知识库的 BM25。统计范围是符合文档过滤条件的全部块。"""
    query = sorted(set(terms(question)))
    if not rows or not query:
        return []
    counts = [Counter(terms(row["text"])) for row in rows]
    average = sum(count.total() for count in counts) / len(rows)
    if not average:
        return []
    # 每个词在多少个不同文本块里出现。出现得越少，区分力通常越强。
    frequency = Counter(term for count in counts for term in count)
    weight = {
        term: math.log1p((len(rows) - frequency[term] + 0.5) / (frequency[term] + 0.5))
        for term in query
    }
    results = []
    for row, count in zip(rows, counts, strict=True):
        matched = [term for term in query if count[term]]
        if not matched:
            continue
        length_penalty = K1 * (1 - B + B * count.total() / average)
        score = sum(
            weight[term] * count[term] * (K1 + 1) / (count[term] + length_penalty)
            for term in matched
        )
        results.append({**row, "score": score, "matched_terms": matched})
    return sorted(results, key=lambda row: (-row["score"], row["chunk_id"]))[:limit]


def fuse(vector_hits: list[dict], keyword_hits: list[dict]) -> list[dict]:
    """倒数排名融合。同一文本块在两路各贡献一次分数，单路命中也保留。"""
    merged = {}
    for route, hits in (("vector", vector_hits), ("keyword", keyword_hits)):
        for rank, hit in enumerate(hits, 1):
            row = merged.setdefault(hit["chunk_id"], {**hit, "fusion_score": 0.0})
            if route + "_rank" in row:
                continue
            row[route + "_rank"] = rank
            row[route + "_score"] = hit["score"]
            if route == "keyword":
                row["matched_terms"] = hit["matched_terms"]
            row["fusion_score"] += 1 / (RANK_OFFSET + rank)
            row["score"] = row["fusion_score"]
    result = sorted(merged.values(), key=lambda hit_row: (-hit_row["fusion_score"], hit_row["chunk_id"]))
    for rank, row in enumerate(result, 1):
        row["fusion_rank"] = rank
    return result
