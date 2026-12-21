from fastapi import APIRouter, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from backend.service import document_service
from backend.service.knowledge.document_parser import MAX_BYTES
from backend.service.knowledge.text_chunking import DEFAULT_SIZE

router = APIRouter()


@router.post("/research/documents", summary="本地解析、清洗和分块，可选向量化（文字版 PDF，最多 10 MB、20 页）")
async def upload_document(
    file: UploadFile,
    topic: str = Form("文档研究"),
    chunk_size: int = Form(DEFAULT_SIZE, ge=64, le=2000, description="正文块大小，按字符计"),
    chunk_overlap: int | None = Form(None, ge=0, description="重叠目标，默认块大小的十分之一，最多一半"),
    embed: bool = Form(False, description="分块后继续使用本地 BGE-M3 生成向量"),
    index_vectors: bool = Form(False, description="自动向量化并写入本机 Milvus，包含生成向量这一步"),
):
    overlap = chunk_size // 10 if chunk_overlap is None else chunk_overlap
    try:
        if overlap > chunk_size // 2:
            raise HTTPException(422, "重叠长度不能超过块大小的一半。")
        data = await file.read(MAX_BYTES + 1)
    finally:
        await file.close()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "练习版每份文档最大 10 MB。")
    # 文件名只用作引用标签，绝不拿它拼接本地存储路径。
    name = (file.filename or "").replace("\\", "/").split("/")[-1].strip()
    return await document_service.ingest(data, name, topic, chunk_size, overlap, embed, index_vectors)


@router.post("/research/documents/{doc_id}/embed", summary="复用已有分块，在本机生成 BGE-M3 向量")
async def embed_existing_document(doc_id: str):
    return await document_service.embed(doc_id)


@router.post("/research/documents/{doc_id}/index", summary="将第十二步的向量清单写入本机 Milvus")
async def index_existing_document(doc_id: str):
    return await document_service.index(doc_id)


@router.get("/research/documents/{doc_id}/{asset}", summary="获取解析包、分块清单、向量清单或单张图片")
def download_document_asset(doc_id: str, asset: str):
    content, filename, media_type = document_service.get_asset(doc_id, asset)
    if filename:
        return FileResponse(content, filename=filename, media_type=media_type)
    return Response(content, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"})
