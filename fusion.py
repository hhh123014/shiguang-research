"""第十六步。把本地块和网页片段统一为可核对出处的资料，按内容去重并一起排序。"""

import secrets
import threading
import time
import unicodedata

from fastapi import HTTPException

from answering import MAX_CHARS
from reranking import rerank
from source_dedup import merge_sources

PREVIEW_SECONDS = 900
MAX_PREVIEWS = 32
_previews = {}
_lock = threading.Lock()


def combine_sources(local: list[dict], groups: list[dict]) -> list[dict]:
    """网址先去掉跟踪参数再比较。正文只折叠空白，保留数字、标点和否定词。"""
    unique = {}

    def append(kind: str, block_type: str, text: str, origin: dict):
        text = text.strip()
        key = " ".join(unicodedata.normalize("NFC", text).split())
        if not key:
            return
        # 正文保留第一份原样。相同内容的其他位置用于回查，不重复参与评分。
        row = unique.setdefault(key, {"kind": kind, "type": block_type, "text": text, "origins": []})
        if origin not in row["origins"]:
            row["origins"].append(origin)

    for block in local:
        location = {key: block[key] for key in (
            "source", "document_id", "chunk_id", "page", "section", "block_numbers", "image_url", "footnotes"
        ) if key in block}
        append("local", block["type"], block["text"], {"kind": "local", **location})
    for page in merge_sources(groups):
        append("web", "web", page["content"], {
            "kind": "web", "title": page["title"], "url": page["url"],
        })
    return list(unique.values())


def choose_sources(question: str, candidates: list[dict], limit: int) -> list[dict]:
    """每类先留一条候选，再按共同分数填充。实际引用仍取决于证据。"""
    ranked = rerank(question, candidates, len(candidates))
    selected = []
    for kind in ("local", "web"):
        first = next((i for i, row in enumerate(ranked) if row["kind"] == kind), None)
        if first is not None:
            selected.append(first)
    for index in range(len(ranked)):
        if len(selected) >= limit:
            break
        if index not in selected:
            selected.append(index)
    rows = [ranked[i] for i in sorted(selected)]
    if sum(len(row["text"]) for row in rows) > MAX_CHARS:
        raise HTTPException(422, f"融合资料超过 {MAX_CHARS} 字，请减少条数或缩短文档块。")
    return [{**row, "id": i} for i, row in enumerate(rows, 1)]


def _expire(now: float):
    for key, (expires, _) in list(_previews.items()):
        if now >= expires:
            del _previews[key]


def save_preview(snapshot: dict) -> str:
    """仅保存在当前进程中，生成时不重新检索，避免再次发送搜索请求。"""
    key = secrets.token_hex(16)
    with _lock:
        now = time.monotonic()
        _expire(now)
        if len(_previews) >= MAX_PREVIEWS:
            del _previews[next(iter(_previews))]
        _previews[key] = (now + PREVIEW_SECONDS, snapshot)
    return key


def take_preview(key: str, expected_kind: str | None = None) -> dict:
    """确认类型后才原子取走；错误入口不消耗快照，同一编号只能成功一次。"""
    with _lock:
        _expire(time.monotonic())
        item = _previews.get(key)
        if item is None:
            raise HTTPException(410, "预览不存在、已过期或已使用。未调用模型，请检查预览编号。")
        snapshot = item[1]
        if expected_kind is not None and snapshot.get("kind", "fusion") != expected_kind:
            raise HTTPException(410, "预览编号不属于此入口，未取走原预览，请使用正确入口。")
        del _previews[key]
    return snapshot
