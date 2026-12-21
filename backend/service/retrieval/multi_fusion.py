"""第十七步。多问题逐题融合：每个问题独立取证据，同一公开词只搜一次。"""

import unicodedata

from fastapi import HTTPException

from backend.service.reports.answering import INSUFFICIENT, checked_answer, generate_answer, preview_messages, prompt_values
from backend.clients.deepseek_client import MODEL
from backend.service.retrieval.fusion import PREVIEW_SECONDS, choose_sources, combine_sources, save_preview, take_preview
from backend.service.retrieval.keyword_search import fuse, keyword_search
from backend.clients.tavily_client import search_questions
from backend.service.knowledge.text_embedding import LOCK as MODEL_LOCK, encode_text
from backend.repository.vector_store import read_search_corpus, search_vectors

MAX_QUESTIONS = 3


def query_key(query: str) -> str:
    """只用于识别同一个公开搜索词，不改写要发送的原文。"""
    return " ".join(unicodedata.normalize("NFKC", query).casefold().split())


def build_search_plan(items: list[dict]) -> list[dict]:
    """按首次出现的顺序去重公开词，并保留它关联的全部原题号。"""
    plan = {}
    for item in items:
        query = item["web_query"].strip()
        key = query_key(query)
        row = plan.setdefault(key, {"web_query": query, "question_ids": []})
        if item["question_id"] not in row["question_ids"]:
            row["question_ids"].append(item["question_id"])
    return list(plan.values())


def _local_candidates(question: str, document_id: str | None, top_k: int) -> list[dict]:
    """复用第十五步的候选，只按这道题的问题文本检索和融合。"""
    if not MODEL_LOCK.acquire(blocking=False):
        raise HTTPException(429, "本机正在计算向量，请稍后再试。")
    try:
        vector = encode_text(question, "检索问题")
    finally:
        MODEL_LOCK.release()
    limit = max(10, top_k * 2)
    dense = search_vectors(vector, document_id, limit)
    corpus = read_search_corpus(document_id)
    keywords = keyword_search(question, corpus, limit)
    return fuse(dense, keywords)[:limit]


def _detail(exc: Exception) -> str:
    return str(exc.detail) if isinstance(exc, HTTPException) else str(exc)


def _warning(warnings: list[str], message: str) -> None:
    if message not in warnings:
        warnings.append(message)


async def build_multi_fusion_preview(
    topic: str, questions: list[dict], *, top_k: int = 5,
    confirm_search: bool = False, document_id: str | None = None,
) -> dict:
    """先整理搜索计划，再逐题生成本机预览。默认不发送任何外部请求。"""
    search_plan = build_search_plan(questions)
    steps = [f"整理：{len(questions)} 个原题号，公开搜索词去重后 {len(search_plan)} 个"]
    search_rows: dict[str, list[dict]] = {}
    search_errors: dict[str, str] = {}
    if confirm_search:
        for item in search_plan:
            key = query_key(item["web_query"])
            try:
                groups = await search_questions([item["web_query"]], 1)
                search_rows[key] = groups[0].get("results", []) if groups else []
            except Exception as exc:
                search_errors[key] = _detail(exc)
        steps.append(
            f"联网搜索：确认后实际请求 {len(search_plan)} 次，成功 {len(search_rows) - len(search_errors)} 个公开词"
        )
    else:
        steps.append("未确认联网：只展示去重后的公开词和预计请求次数，未发送请求")

    results: list[dict] = []
    snapshots: list[dict] = []
    for item in questions:
        question_id = item["question_id"]
        question = item["question"]
        web_query = item["web_query"].strip()
        doc_id = item.get("document_id") or document_id
        key = query_key(web_query)
        warnings: list[str] = []
        local_hits: list[dict] = []
        local_failed = False
        try:
            local_hits = _local_candidates(question, doc_id, top_k)
        except Exception as exc:
            local_failed = True
            _warning(warnings, f"本地检索失败：{_detail(exc)}")
        if not local_hits and not local_failed:
            _warning(warnings, "本地检索没有找到匹配文本块。")

        rows = search_rows.get(key, []) if confirm_search else []
        if not confirm_search:
            _warning(warnings, "未确认联网：只预览公开搜索词，未发送请求。")
        elif key in search_errors:
            _warning(warnings, f"公开搜索失败：{search_errors[key]}")
        elif not rows:
            _warning(warnings, "公开搜索没有返回可用网页片段。")

        groups = [{"question": web_query, "results": rows}] if rows else []
        candidates = combine_sources(local_hits, groups)
        counts = {"local": len(local_hits), "web": len(rows), "unique": len(candidates),
                  "merged": len(local_hits) + len(rows) - len(candidates)}
        sources: list[dict] = []
        selection_failed = False
        try:
            sources = choose_sources(question, candidates, top_k)
        except Exception as exc:
            selection_failed = True
            _warning(warnings, f"资料选择失败：{_detail(exc)}")
        kinds = sorted({source["kind"] for source in sources})
        missing = [kind for kind in ("local", "web") if kind not in kinds]
        status = "preview" if sources else ("failed" if selection_failed else "insufficient")
        if not sources:
            _warning(warnings, "没有可用于回答的资料。")
        elif missing and confirm_search:
            _warning(warnings, "缺少可用" + "、".join("本地" if k == "local" else "网页" for k in missing) + "资料。")

        row = {
            "question_id": question_id, "question": question, "web_query": web_query,
            "document_id": doc_id, "status": status, "source_count": len(sources),
            "source_kinds": kinds, "missing": missing, "warnings": warnings, "counts": counts,
            "sources": sources,
        }
        values = None
        if sources:
            values = prompt_values(question, sources, fusion=True)
            row["messages"] = preview_messages(values)
        else:
            row.update({"answer": INSUFFICIENT, "citations": [], "model_called": False})
        snapshots.append({
            "question_id": question_id, "question": question, "web_query": web_query,
            "document_id": doc_id, "status": status, "warnings": list(warnings),
            "missing": missing, "source_kinds": kinds, "counts": counts,
            "sources": sources, "answer_values": values,
        })
        results.append(row)

    ready = sum(item["status"] == "preview" for item in snapshots)
    reply = {
        "topic": topic, "question_count": len(questions), "questions": results,
        "search_plan": search_plan, "planned_search_count": len(search_plan),
        "search_attempted": confirm_search, "search_count": len(search_plan) if confirm_search else 0,
        "status": "preview" if ready else "insufficient", "preview": True,
        "model": MODEL, "model_called": False, "ready_count": ready,
        "insufficient_count": sum(row["status"] == "insufficient" for row in results),
        "failed_count": sum(row["status"] == "failed" for row in results),
        "steps": [*steps, f"逐题预览：{ready} 题有资料，{len(results) - ready} 题没有可用资料，未调用 DeepSeek"],
    }
    if ready:
        snapshot = {
            "kind": "multi_fusion", "topic": topic, "search_plan": search_plan,
            "search_attempted": confirm_search, "search_count": len(search_plan) if confirm_search else 0,
            "questions": snapshots,
        }
        reply["preview_id"] = save_preview(snapshot)
        reply["expires_in_seconds"] = PREVIEW_SECONDS
    return reply


def _add_usage(total: dict, usage) -> None:
    if not isinstance(usage, dict):
        return
    for name, value in usage.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            total[name] = total.get(name, 0) + value


def answer_multi_fusion(preview_id: str, confirm_cost: bool) -> dict:
    """确认后逐题生成并校验。单题失败只影响该题，预览编号只消费一次。"""
    if not confirm_cost:
        raise HTTPException(422, "需要明确确认本次将预览中的问题和资料发送给 DeepSeek。")
    saved = take_preview(preview_id, expected_kind="multi_fusion")
    results: list[dict] = []
    usage_total: dict = {}
    attempts = 0
    for item in saved["questions"]:
        base = {key: item[key] for key in (
            "question_id", "question", "web_query", "document_id", "warnings", "missing",
            "source_kinds", "counts",
        )}
        if item["status"] != "preview":
            results.append({**base, "status": item["status"], "answer": INSUFFICIENT,
                            "citations": [], "model_called": False})
            continue
        attempts += 1
        try:
            reply = generate_answer(item["answer_values"])
        except Exception as exc:
            results.append({**base, "status": "failed", "answer": "本题没有生成可用回答。",
                            "citations": [], "model_called": False,
                            "warnings": [*base["warnings"], f"模型调用失败：{_detail(exc)}"]})
            continue
        _add_usage(usage_total, reply.get("usage", {}))
        try:
            verified = checked_answer(reply["content"], item["sources"], fusion_question=item["question"])
        except Exception as exc:
            results.append({**base, "status": "failed", "answer": "本题回答未通过引用核对，未展示模型原文。",
                            "citations": [], "model_called": True, "usage": reply.get("usage", {}),
                            "warnings": [*base["warnings"], f"引用核对失败：{_detail(exc)}"]})
            continue
        citations = [{**citation, "question_id": item["question_id"]} for citation in verified["citations"]]
        row = {**base, **verified, "citations": citations, "model_called": True,
               "usage": reply.get("usage", {})}
        results.append(row)

    status_counts = {"answered": 0, "partial": 0, "insufficient": 0, "failed": 0}
    for row in results:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
    if status_counts["answered"] == len(results):
        overall = "answered"
    elif status_counts["answered"] or status_counts["partial"]:
        overall = "partial"
    elif status_counts["failed"]:
        overall = "failed"
    else:
        overall = "insufficient"
    return {
        "topic": saved["topic"], "status": overall, "preview": False,
        "question_count": len(results), "questions": results, "model": MODEL,
        "model_called": attempts > 0, "model_calls": attempts, "usage": usage_total,
        "status_counts": status_counts, "search_attempted": saved["search_attempted"],
        "search_count": saved["search_count"],
        "steps": [f"逐题生成：{attempts} 题尝试调用 DeepSeek，实际调用 {attempts} 次；未自动重试"],
    }
