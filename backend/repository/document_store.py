"""本地解析包、文本块、向量清单与图片。"""

import json
import re
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from fastapi import HTTPException

from backend.paths import OUTPUT_DIR

OUTPUT = OUTPUT_DIR / "parsed"
IMAGE = re.compile(r"[a-zA-Z0-9_-]+\.(webp|png|jpg|jpeg)")


def save_archive(archive: Path, doc_id: str):
    archive.rename(OUTPUT / f"{doc_id}.zip")


def read_chunks(doc_id: str) -> dict:
    """只从本地读取第十一步的分块，禁止调用方传文件路径。"""
    if not re.fullmatch(r"[0-9a-f]{32}", doc_id):
        raise HTTPException(404, "无效的文档编号。")
    try:
        path = OUTPUT / f"{doc_id}.chunks.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks = data["chunks"]
        if (data["document_id"] != doc_id or not isinstance(chunks, list)
                or data["chunk_count"] != len(chunks)):
            raise ValueError
        for index, chunk in enumerate(chunks, 1):
            if (chunk["document_id"] != doc_id or chunk["chunk_id"] != f"{doc_id}-{index:04d}"
                    or not isinstance(chunk["text"], str)):
                raise ValueError
        return data
    except FileNotFoundError:
        raise HTTPException(404, "没有找到分块清单，请先完成第十一步。") from None
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(422, "分块清单损坏或编号不一致，请重新分块。") from None


def save_manifest(doc_id: str, data: dict, asset: str) -> str:
    """先完整写入临时文件，再替换目标，防止中途失败留下半份清单。"""
    if asset not in {"chunks.json", "vectors.json"}:
        raise ValueError("无效的清单类型")
    if not re.fullmatch(r"[0-9a-f]{32}", doc_id):
        raise ValueError("无效的文档编号")
    try:
        with tempfile.TemporaryDirectory(dir=OUTPUT) as temp:
            target = Path(temp) / asset
            with target.open("w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, allow_nan=False,
                          indent=2 if asset == "chunks.json" else None)
            target.replace(OUTPUT / f"{doc_id}.{asset}")
    except OSError:
        raise HTTPException(500, "无法保存清单，请检查本机磁盘空间和目录权限。") from None
    return f"/research/documents/{doc_id}/{asset}"


def document_asset(doc_id: str, asset: str):
    """只提供本项目生成的结果包、分块清单和图片，不接受外部文件路径。"""
    missing = HTTPException(404, "没有找到这份解析资料。")
    if not re.fullmatch(r"[0-9a-f]{32}", doc_id):
        raise missing
    if asset in {"chunks.json", "vectors.json"}:
        path = OUTPUT / f"{doc_id}.{asset}"
        if not path.is_file():
            raise missing
        return path, asset, "application/json"
    archive = OUTPUT / f"{doc_id}.zip"
    if not archive.is_file():
        raise missing
    if asset == "result.zip":
        return archive, "mineru-result.zip", "application/zip"
    match = IMAGE.fullmatch(asset)
    if not match:
        raise missing
    try:
        with ZipFile(archive) as bundle:
            data = bundle.read(f"images/{asset}")
    except (KeyError, OSError, BadZipFile):
        raise missing from None
    extension = match.group(1).replace("jpg", "jpeg")
    return data, None, f"image/{extension}"
