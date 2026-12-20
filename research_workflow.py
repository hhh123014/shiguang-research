"""按模板补题、自动拆题或搜索已有问题，模型与联网搜索分别确认。"""

from operator import add
from typing import Annotated, Literal, TypedDict

from fastapi import HTTPException
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

from answering import INSUFFICIENT, checked_answer, generate_answer, preview_messages, prompt_values, select_sources
from deepseek_client import MODEL, build_messages, generate_plan
from document_parser import parse_pdf, read_chunks, save_manifest
from fusion import PREVIEW_SECONDS, choose_sources, combine_sources, save_preview, take_preview
from keyword_search import fuse, keyword_search
from question_plan import QuestionPlan
from reranking import rerank
from source_dedup import merge_sources
from tavily_client import MAX_RESULTS, search_questions
from text_chunking import DEFAULT_OVERLAP, DEFAULT_SIZE, clean_blocks, split_blocks
from text_embedding import LOCK as MODEL_LOCK, embed_chunks, encode_text
from vector_store import index_document, read_search_corpus, search_vectors

TARGET = 3
WorkflowMode = Literal["template", "auto", "search"]
RetrievalStrategy = Literal["vector", "keyword", "hybrid", "rerank"]


class ResearchState(BaseModel):
    topic: str
    pdf_data: bytes | None = Field(default=None, repr=False)
    existing_document_id: str | None = None
    embed: bool = False
    index_vectors: bool = False
    retrieve: bool = False
    strategy: RetrievalStrategy = "rerank"
    answer_from_sources: bool = False
    fusion: bool = False
    web_query: str = ""
    preview_id: str | None = Field(default=None, repr=False)
    local_hits: list[dict] = Field(default_factory=list, repr=False)
    web_groups: list[dict] = Field(default_factory=list, repr=False)
    web_warning: str = ""
    local_warning: str = ""
    answer_values: dict = Field(default_factory=dict, repr=False)
    answer_sources: list[dict] = Field(default_factory=list, repr=False)
    draft: str = Field(default="", repr=False)
    filter_document_id: str | None = None
    top_k: int = Field(default=3, ge=1, le=20)
    query_vector: list[float] = Field(default_factory=list, repr=False)
    source_name: str = "document.pdf"
    chunk_size: int = DEFAULT_SIZE
    chunk_overlap: int = DEFAULT_OVERLAP
    cleaned_blocks: list[dict] = Field(default_factory=list)
    mode: WorkflowMode = "template"
    questions: list[str] = Field(default_factory=list)
    confirm_cost: bool = Field(default=False, strict=True)
    confirm_search: bool = Field(default=False, strict=True)
    search_concurrency: int = Field(default=2, ge=1, le=3, strict=True)
    rounds: int = 0
    # 普通字段用新值替换旧值，steps 把每个节点的记录追加到列表。
    steps: Annotated[list[str], add] = Field(default_factory=list)
    result: dict = Field(default_factory=dict)


def first_step(state: ResearchState):
    if state.preview_id is not None:
        return "resume_fusion"
    if state.fusion:
        return "start_fusion"
    if state.retrieve or state.answer_from_sources:
        return "retrieve_keywords" if state.strategy == "keyword" else "encode_question"
    if state.existing_document_id is not None:
        return "store_document" if state.index_vectors else "load_chunks"
    return "parse_document" if state.pdf_data is not None else "organize"


def parse_document(state: ResearchState):
    """文档独立进入原有工作流，避免将上传正文发送给外部服务。"""
    document = parse_pdf(state.pdf_data or b"")
    document["source"] = state.source_name
    steps = [
        f"MinerU 本地解析：共 {document['page_count']} 页，"
        f"{document['table_count']} 张表格，{document['image_count']} 幅插图"
    ]
    if document["pages_without_text"]:
        steps.append("部分页面未发现正文，扫描件可能需要光学字符识别。")
    return {"pdf_data": None, "result": {"document": document}, "steps": steps}


def clean_document(state: ResearchState):
    document = state.result["document"]
    cleaned = clean_blocks(document)
    return {
        "cleaned_blocks": cleaned,
        "steps": [f"文档清洗：{len(document['blocks'])} 个原始内容块，保留 {len(cleaned)} 个"],
    }


def chunk_document(state: ResearchState):
    document = state.result["document"]
    chunks = split_blocks(state.cleaned_blocks, document, state.chunk_size, state.chunk_overlap)
    summary = {
        "source": document["source"], "document_id": document["document_id"],
        "chunk_size": state.chunk_size, "chunk_overlap": state.chunk_overlap,
        "chunk_count": len(chunks), "chunks": chunks,
    }
    url = save_manifest(document["document_id"], summary, "chunks.json")
    return {
        "cleaned_blocks": [],
        "result": {**state.result, **summary, "chunks_url": url},
        "steps": [f"文档分块：得到 {len(chunks)} 块，按页保留来源和原始内容块编号"],
    }


def load_chunks(state: ResearchState):
    data = read_chunks(state.existing_document_id or "")
    return {"result": data, "steps": [f"读取已有分块：{data['chunk_count']} 块，跳过文档解析"]}


def embed_document(state: ResearchState):
    data = state.result
    try:
        summary = embed_chunks(data["document_id"], data["chunks"])
    except HTTPException as exc:
        # 新上传的文档已完成分块，保留编号，方便修复后单独重试。
        if state.existing_document_id is None:
            raise HTTPException(exc.status_code, {
                "message": exc.detail, "document_id": data["document_id"], "chunks_url": data["chunks_url"],
            }) from exc
        raise
    # 复用清单时只返回摘要。上传时保留前一步的完整响应。
    previous = {"document_id": data["document_id"]} if state.existing_document_id else data
    return {
        "result": {**previous, **summary},
        "steps": [f"本地向量化：BGE-M3 生成 {summary['vector_count']} 条 {summary['dimension']} 维向量"],
    }


def store_document(state: ResearchState):
    doc_id = state.existing_document_id or state.result["document_id"]
    try:
        count = index_document(doc_id)
    except HTTPException as exc:
        if state.existing_document_id is None:
            raise HTTPException(exc.status_code, {
                "message": exc.detail, "document_id": doc_id, "vectors_url": state.result["vectors_url"],
            }) from exc
        raise
    return {
        "result": {**state.result, "document_id": doc_id, "indexed_count": count},
        "steps": [f"Milvus 本地入库：写入或更新 {count} 个文本块"],
    }


class EncodedQuestion(TypedDict):
    query_vector: list[float]
    steps: list[str]


def encode_question(state: ResearchState) -> EncodedQuestion:
    if not MODEL_LOCK.acquire(blocking=False):
        raise HTTPException(429, "本机正在计算向量，请稍后再试。")
    try:
        vector = encode_text(state.topic, "检索问题")
    finally:
        MODEL_LOCK.release()
    return {"query_vector": vector, "steps": [f"问题向量化：BGE-M3 生成 {len(vector)} 维向量"]}


def candidate_limit(state: ResearchState) -> int:
    # 分开控制初选数量和最终条数，避免第四名在重排前就被淘汰。
    return max(10, state.top_k * 2) if state.strategy in ("hybrid", "rerank") else state.top_k


def retrieval_result(state: ResearchState, matches: list[dict]) -> dict:
    return {"question": state.topic, "document_id": state.filter_document_id, "strategy": state.strategy,
            "top_k": state.top_k, "matches": matches}


def retrieve_documents(state: ResearchState):
    matches = search_vectors(state.query_vector, state.filter_document_id, candidate_limit(state))
    return {
        "query_vector": [],
        "result": retrieval_result(state, matches),
        "steps": [f"Milvus 余弦检索：按相似度从高到低返回 {len(matches)} 个文本块"],
    }


def keyword_candidates(state: ResearchState, vector_hits: list[dict]):
    corpus = read_search_corpus(state.filter_document_id)
    hits = keyword_search(state.topic, corpus, candidate_limit(state))
    steps = [f"关键词检索：在 {len(corpus)} 块中匹配到 {len(hits)} 个候选"]
    if state.strategy != "keyword":
        combined = fuse(vector_hits, hits)
        limit = candidate_limit(state) if state.strategy == "rerank" else state.top_k
        hits = combined[:limit]
        steps.append(f"倒数排名融合：按块编号合并为 {len(combined)} 块，保留 {len(hits)} 块")
    return hits, steps


def retrieve_keywords(state: ResearchState):
    hits, steps = keyword_candidates(state, state.result.get("matches", []))
    return {"result": retrieval_result(state, hits), "steps": steps}


def rerank_documents(state: ResearchState):
    candidates = state.result["matches"]
    hits = rerank(state.topic, candidates, state.top_k)
    return {
        "result": retrieval_result(state, hits),
        "steps": [f"本地重排序：从 {len(candidates)} 个候选中选出 {len(hits)} 块"],
    }


def after_retrieval(state: ResearchState):
    return "prepare_answer" if state.answer_from_sources else END


def prepare_answer(state: ResearchState):
    sources = select_sources(state.result["matches"])
    result = {
        "question": state.topic, "document_id": state.filter_document_id, "top_k": state.top_k,
        "strategy": state.strategy,
        "model": MODEL, "model_called": False, "preview": not state.confirm_cost,
        "source_count": len(sources), "citations": [],
    }
    if not sources:
        return {
            "result": {**result, "status": "insufficient", "answer": INSUFFICIENT},
            "steps": ["没有可用原文，跳过 DeepSeek"],
        }
    values = prompt_values(state.topic, sources)
    steps = [f"组装提示词：为 {len(sources)} 块原文编号，保留本机出处"]
    if not state.confirm_cost:
        result.update(status="preview", messages=preview_messages(values), sources=sources)
        steps.append("免费预览：未发送问题和资料")
    return {"result": result, "answer_sources": sources, "answer_values": values, "steps": steps}


def after_prepare(state: ResearchState):
    return "write_answer" if state.confirm_cost and state.answer_sources else END


def write_answer(state: ResearchState):
    reply = generate_answer(state.answer_values)
    return {
        "draft": reply["content"], "answer_values": {},
        "result": {**state.result, "model_called": True, "usage": reply["usage"]},
        "steps": ["DeepSeek 已根据编号资料生成一次回答"],
    }


def verify_answer(state: ResearchState):
    question = state.result["question"] if state.preview_id is not None else ""
    verified = checked_answer(state.draft, state.answer_sources, fusion_question=question)
    if state.preview_id is not None:
        kinds = sorted({c["kind"] for c in verified["citations"]})
        verified["cited_kinds"] = kinds
        if verified["status"] == "answered" and len(kinds) < 2:
            verified["status"] = "partial"
            verified["answer"] += "\n可核对的引用只覆盖一种来源，无法完成双来源核对。"
    return {
        "result": {**state.result, **verified}, "draft": "", "answer_sources": [],
        "steps": [f"核对引用：{len(verified['citations'])} 个来源，编号和摘录均来自本次资料"],
    }


def start_fusion(state: ResearchState):
    if state.confirm_cost or not state.web_query.strip() or state.top_k < 2:
        raise HTTPException(422, "请提供公开搜索词、至少两条资料，并在预览后单独确认模型费用。")
    return {"steps": ["开始分别检索本地文档与公开网页"]}


def local_candidates(state: ResearchState):
    # 复用第十五步的候选生成，等两路汇合后只做一次统一重排序。
    try:
        encoded = encode_question(state)
        dense = search_vectors(encoded["query_vector"], state.filter_document_id, candidate_limit(state))
        hits, steps = keyword_candidates(state, dense)
    except HTTPException as exc:
        if not state.confirm_search:
            raise
        return {"local_warning": str(exc.detail), "steps": ["本机检索失败，保留网页预览"]}
    return {"local_hits": hits, "steps": [*encoded["steps"], f"Milvus 检索到 {len(dense)} 块", *steps]}


async def web_candidates(state: ResearchState):
    if not state.confirm_search:
        return {"steps": ["未确认联网，只在本机预览公开搜索词"]}
    try:
        groups = await search_questions([state.web_query], 1)
    except HTTPException as exc:
        return {"web_warning": str(exc.detail), "steps": ["联网检索失败，保留本机资料，未自动重试"]}
    return {"web_groups": groups, "steps": [f"Tavily 基础搜索一次，获得 {len(groups[0]['results'])} 条网页片段"]}


def merge_evidence(state: ResearchState):
    candidates = combine_sources(state.local_hits, state.web_groups)
    web_count = sum(len(g["results"]) for g in state.web_groups)
    stats = {"local": len(state.local_hits), "web": web_count, "unique": len(candidates),
             "merged": len(state.local_hits) + web_count - len(candidates)}
    return {
        "result": {"matches": candidates, "counts": stats}, "web_groups": [], "local_hits": [],
        "steps": [f"合并网址和相同正文，保留 {len(candidates)} 段不同资料及来源"],
    }


def preview_fusion(state: ResearchState):
    sources = choose_sources(state.topic, state.result["matches"], state.top_k)
    kinds = sorted({s["kind"] for s in sources})
    summary = {
        "question": state.topic, "document_id": state.filter_document_id, "web_query": state.web_query,
        "search_attempted": state.confirm_search, "counts": state.result["counts"],
        "source_count": len(sources), "source_kinds": kinds, "model": MODEL, "top_k": state.top_k,
        "preview": True, "model_called": False, "citations": [],
    }
    if state.local_warning:
        summary["local_warning"] = state.local_warning
    if state.web_warning:
        summary["web_warning"] = state.web_warning
    if not sources:
        return {"result": {**summary, "status": "insufficient", "answer": INSUFFICIENT},
                "steps": ["无可用证据，停止生成"]}
    values = prompt_values(state.topic, sources, fusion=True)
    result = {**summary, "status": "preview", "sources": sources, "messages": preview_messages(values)}
    if len(kinds) == 2:
        snapshot = {"answer_values": values, "answer_sources": sources, "result": summary}
        result["preview_id"] = save_preview(snapshot)
        result["expires_in_seconds"] = PREVIEW_SECONDS
    elif state.confirm_search:
        result["warning"] = "缺少两类独立资料，只展示预览，未开放融合问答。"
    return {"result": result, "steps": [f"统一重排并选出 {len(sources)} 段资料，暂未调用 DeepSeek"]}


def resume_fusion(state: ResearchState):
    if not state.confirm_cost:
        raise HTTPException(422, "需要明确确认本次将预览中的问题和资料发送给 DeepSeek。")
    saved = take_preview(state.preview_id or "", expected_kind="fusion")
    saved["result"]["preview"] = False
    return {**saved, "steps": ["复用已确认的预览，不重新搜索或重排"]}


def organize(state: ResearchState):
    cleaned = [q.strip() for q in state.questions if q.strip()]
    questions = list(dict.fromkeys(cleaned))
    # 在调用任一外部服务前拒绝含糊的授权组合。
    if state.mode == "search":
        if state.confirm_cost:
            raise HTTPException(422, "直接搜索不调用 DeepSeek，请关闭 confirm_cost。")
        if not 1 <= len(questions) <= TARGET:
            raise HTTPException(422, "直接搜索需要 1 至 3 个非空且不同的研究问题。")
    elif state.confirm_search and (state.mode != "auto" or not state.confirm_cost):
        raise HTTPException(422, "搜索已有问题请用 search 模式，自动拆题后搜索需确认两项服务。")
    return {
        "questions": questions,
        "rounds": 0,
        "steps": [f"整理：保留 {len(questions)} 个不重复的问题"],
    }


def after_organize(state: ResearchState):
    if state.mode == "search":
        return "search"
    if state.mode == "auto":
        return "decompose" if state.confirm_cost else "preview"
    return "check"


def check(state: ResearchState):
    count = len(state.questions)
    return {"steps": [f"检查：已有 {count} 个问题，目标至少 {TARGET} 个"]}


def next_step(state: ResearchState):
    if len(state.questions) < TARGET:
        return "supplement"
    if state.confirm_cost:
        return "generate"
    return "preview"


def supplement(state: ResearchState):
    """每轮补一个没出现过的问题。只用本地规则，不调用模型。"""
    topic = state.topic
    candidates = [
        f"研究「{topic}」时，比较对象、地区和时间范围如何确定？",
        f"衡量「{topic}」需要哪些指标，如何统一比较口径？",
        f"哪些一手资料可以交叉核实「{topic}」的关键数据？",
    ]
    questions = state.questions
    for candidate in candidates:
        if candidate not in questions:
            number = state.rounds + 1
            return {
                "questions": [*questions, candidate],
                "rounds": number,
                "steps": [f"补充第 {number} 轮：{candidate}"],
            }
    raise RuntimeError("没有可用的新问题，请检查候选问题和目标数量。")


def research_brief(state: ResearchState) -> str:
    if not state.questions:
        return state.topic
    questions = "\n".join(f"- {q}" for q in state.questions)
    return f"研究主题：{state.topic}\n候选问题：\n{questions}"


def preview(state: ResearchState):
    messages = build_messages(research_brief(state), structured=state.mode == "auto")
    return {
        "result": {"preview": True, "model": MODEL, "messages": messages},
        "steps": ["免费预览：已组装提示词，未调用模型"],
    }


def generate(state: ResearchState):
    plan = generate_plan(research_brief(state))
    return {
        "result": {"preview": False, **plan},
        "steps": ["生成计划：已调用一次 DeepSeek"],
    }


def decompose(state: ResearchState):
    """第七步：一次拆题，校验通过后才更新问题和建议资料。"""
    reply = generate_plan(research_brief(state), structured=True)
    try:
        plan = QuestionPlan.model_validate_json(reply["plan"])
    except ValidationError:
        raise HTTPException(
            502, "拆题结果校验失败，应有三个不同的问题及各自的建议资料。未自动重试，请先核对用量。"
        ) from None

    return {
        "questions": [item.question for item in plan.items],
        "result": {
            "preview": False,
            "model": reply["model"],
            "usage": reply["usage"],
            "items": plan.model_dump()["items"],
            "numbered_items": [
                {"question_id": index, **item.model_dump()} for index, item in enumerate(plan.items, 1)
            ],
        },
        "steps": ["自动拆题：已调用一次 DeepSeek，三个问题及建议资料均通过格式校验"],
    }


def after_decompose(state: ResearchState):
    return "search" if state.confirm_search else END


async def search(state: ResearchState):
    """直接搜索和自动拆题共用此节点，预览时不读密钥、不发请求。"""
    count = len(state.questions)
    if not state.confirm_search:
        return {
            "result": {"preview": True, "search_count": 0, "search_results": []},
            "steps": [
                f"搜索预览：共 {count} 个问题，同时最多搜 {min(count, state.search_concurrency)} 个，"
                f"每题最多 {MAX_RESULTS} 条，未联网"
            ],
        }

    groups = await search_questions(state.questions, state.search_concurrency)
    total = sum(len(group["results"]) for group in groups)
    return {
        "result": {
            **state.result,
            "preview": False,
            "search_count": count,
            "search_results": groups,
        },
        "steps": [f"联网搜索：完成 {count} 次 Tavily 基础搜索，保留 {total} 条网页线索"],
    }


def deduplicate(state: ResearchState):
    """原始分组供回查，去重后的资料供后续报告使用。"""
    groups = state.result["search_results"]
    sources = merge_sources(groups)
    raw_count = sum(len(group["results"]) for group in groups)
    return {
        "result": {
            **state.result,
            "sources": sources,
            "raw_count": raw_count,
            "source_count": len(sources),
            "duplicate_count": raw_count - len(sources),
        },
        "steps": [f"资料去重：{raw_count} 条网页线索，合并后保留 {len(sources)} 个来源"],
    }


def build_workflow():
    graph = StateGraph(ResearchState)
    graph.add_node("parse_document", parse_document)
    graph.add_node("clean_document", clean_document)
    graph.add_node("chunk_document", chunk_document)
    graph.add_node("load_chunks", load_chunks)
    graph.add_node("embed_document", embed_document)
    graph.add_node("store_document", store_document)
    graph.add_node("encode_question", encode_question)
    graph.add_node("retrieve_documents", retrieve_documents)
    graph.add_node("retrieve_keywords", retrieve_keywords)
    graph.add_node("rerank_documents", rerank_documents)
    graph.add_node("prepare_answer", prepare_answer)
    graph.add_node("write_answer", write_answer)
    graph.add_node("verify_answer", verify_answer)
    graph.add_node("start_fusion", start_fusion)
    graph.add_node("local_candidates", local_candidates)
    graph.add_node("web_candidates", web_candidates)
    graph.add_node("merge_evidence", merge_evidence)
    graph.add_node("preview_fusion", preview_fusion)
    graph.add_node("resume_fusion", resume_fusion)
    graph.add_node("organize", organize)
    graph.add_node("check", check)
    graph.add_node("supplement", supplement)
    graph.add_node("preview", preview)
    graph.add_node("generate", generate)
    graph.add_node("decompose", decompose)
    graph.add_node("search", search)
    graph.add_node("deduplicate", deduplicate)

    graph.add_conditional_edges(
        START, first_step,
        ["parse_document", "load_chunks", "store_document", "encode_question", "retrieve_keywords", "organize",
         "start_fusion", "resume_fusion"]
    )
    graph.add_edge("start_fusion", "local_candidates")
    graph.add_edge("start_fusion", "web_candidates")
    graph.add_edge(["local_candidates", "web_candidates"], "merge_evidence")
    graph.add_edge("merge_evidence", "preview_fusion")
    graph.add_edge("preview_fusion", END)
    graph.add_edge("resume_fusion", "write_answer")
    graph.add_edge("parse_document", "clean_document")
    graph.add_edge("clean_document", "chunk_document")
    graph.add_conditional_edges(
        "chunk_document", lambda state: "embed_document" if state.embed or state.index_vectors else END,
        ["embed_document", END],
    )
    graph.add_edge("load_chunks", "embed_document")
    graph.add_conditional_edges(
        "embed_document", lambda state: "store_document" if state.index_vectors else END, ["store_document", END]
    )
    graph.add_edge("store_document", END)
    graph.add_edge("encode_question", "retrieve_documents")
    graph.add_conditional_edges(
        "retrieve_documents",
        lambda state: "retrieve_keywords" if state.strategy != "vector" else after_retrieval(state),
        ["retrieve_keywords", "prepare_answer", END],
    )
    graph.add_conditional_edges(
        "retrieve_keywords",
        lambda state: "rerank_documents" if state.strategy == "rerank" else after_retrieval(state),
        ["rerank_documents", "prepare_answer", END],
    )
    graph.add_conditional_edges("rerank_documents", after_retrieval, ["prepare_answer", END])
    graph.add_conditional_edges("prepare_answer", after_prepare, ["write_answer", END])
    graph.add_edge("write_answer", "verify_answer")
    graph.add_edge("verify_answer", END)
    graph.add_conditional_edges("organize", after_organize, ["check", "preview", "decompose", "search"])
    graph.add_conditional_edges("check", next_step, ["supplement", "preview", "generate"])
    graph.add_edge("supplement", "check")
    graph.add_edge("preview", END)
    graph.add_edge("generate", END)
    graph.add_conditional_edges("decompose", after_decompose, ["search", END])
    graph.add_conditional_edges(
        "search", lambda state: "deduplicate" if state.confirm_search else END, ["deduplicate", END]
    )
    graph.add_edge("deduplicate", END)
    return graph.compile()


workflow = build_workflow()
