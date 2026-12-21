"""把不同检索方式的业务参数转换为研究工作流所需的输入。"""

from backend.service.research_service import run_step


async def retrieve(question, strategy, top_k, document_id):
    return await run_step({
        "topic": question, "retrieve": True, "strategy": strategy,
        "top_k": top_k, "filter_document_id": document_id,
    })


async def answer(question, strategy, top_k, document_id, confirm_cost):
    return await run_step({
        "topic": question, "answer_from_sources": True, "strategy": strategy,
        "filter_document_id": document_id, "top_k": top_k, "confirm_cost": confirm_cost,
    })


async def fusion(question, web_query, document_id, top_k, confirm_search):
    return await run_step({
        "topic": question, "fusion": True, "strategy": "rerank", "top_k": top_k,
        "filter_document_id": document_id, "web_query": web_query, "confirm_search": confirm_search,
    })


async def confirm(preview_id, confirm_cost):
    return await run_step({"topic": "确认融合回答", "preview_id": preview_id, "confirm_cost": confirm_cost})
