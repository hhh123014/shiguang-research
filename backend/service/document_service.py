"""文档入库和附件读取。"""

from backend.repository import document_store
from backend.service.research_service import run_step


async def ingest(data: bytes, name: str, topic: str, chunk_size: int, overlap: int,
                 embed: bool, index_vectors: bool):
    return await run_step({
        "topic": topic.strip() or "文档研究", "pdf_data": data, "embed": embed,
        "index_vectors": index_vectors, "source_name": name[:255] or "document.pdf",
        "chunk_size": chunk_size, "chunk_overlap": overlap,
    }, include_topic=True)


async def embed(doc_id: str):
    return await run_step({"topic": "已有文档向量化", "existing_document_id": doc_id})


async def index(doc_id: str):
    return await run_step({
        "topic": "已有向量入库", "existing_document_id": doc_id, "index_vectors": True,
    })


def get_asset(doc_id: str, asset: str):
    return document_store.document_asset(doc_id, asset)
