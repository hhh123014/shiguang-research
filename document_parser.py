"""第十步：在独立环境运行本地 MinerU，返回可按页回查的资料。"""

import json
import os
import re
import subprocess
import tempfile
import threading
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from fastapi import HTTPException
from fastapi.responses import FileResponse, Response
from pypdf import PdfReader
from pypdf.errors import PyPdfError

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv-mineru" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
OUTPUT = ROOT / "output" / "parsed"
MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 20
LOCK = threading.Lock()
IMAGE = re.compile(r"[a-zA-Z0-9_-]+\.(webp|png|jpg|jpeg)")


def check_pdf(data: bytes) -> int:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "练习版每份文档最大 10 MB。")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(422, "请选择有效的 PDF 文件。")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise HTTPException(422, "暂不支持加密文档。")
        count = len(reader.pages)
    except (PyPdfError, ValueError, TypeError, KeyError, IndexError, OSError, RecursionError):
        raise HTTPException(422, "无法读取 PDF，请检查文件是否完整。") from None
    if not 1 <= count <= MAX_PAGES:
        raise HTTPException(422, f"练习版支持 1 至 {MAX_PAGES} 页，请先按页拆分。")
    return count


def run_mineru(source: Path, archive: Path):
    """使用固定文件名和本机解析器，不把上传的文件名拼进命令。"""
    if not PYTHON.is_file():
        raise HTTPException(503, "缺少 MinerU 环境，请按第十步笔记安装。")
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("MINERU_", "DEEPSEEK_", "TAVILY_", "OPENAI_"))}
    env.update(
        PYTHONUTF8="1", MINERU_TELEMETRY_DISABLED="1", MINERU_HOME=str(ROOT / ".mineru"), HF_HUB_OFFLINE="1",
        MINERU_FLASH_LAYOUT_CONFIDENCE_THRESHOLD="0", MINERU_MODEL_ONNX_DEVICE="cpu",
    )
    command = [
        str(PYTHON), "-I", "-m", "mineru.kit.main", "parse", str(source),
        "-o", str(archive), "--format", "zip", "--tier", "flash", "--ocr-mode", "txt",
    ]
    try:
        subprocess.run(
            command, cwd=source.parent, env=env, check=True, timeout=120,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "MinerU 解析超过 120 秒，请减少页数后重试。") from None
    except (OSError, subprocess.CalledProcessError):
        raise HTTPException(502, "本地 MinerU 执行失败，请检查文档和独立环境。") from None


def read_document(archive: Path, doc_id: str, page_count: int) -> dict:
    prefix = f"/research/documents/{doc_id}"
    blocks = []
    needs_ocr = []
    try:
        with ZipFile(archive) as bundle:
            if bundle.getinfo("structured_content.json").file_size > 16 * 1024 * 1024:
                raise ValueError("large output")
            pages = json.loads(bundle.read("structured_content.json"))["pages"]
            if len(pages) != page_count:
                raise ValueError("incomplete pages")
            for page in pages:
                number = page["page_idx"] + 1
                has_text = False
                for raw in page["blocks"]:
                    kind = raw["type"]
                    text = raw.get("content") or ""
                    if text.strip() and kind not in {"header", "footer", "page_number", "image"}:
                        has_text = True
                    block = {"page": number, "type": kind, "content": text,
                             "captions": [c["content"] for c in raw.get("captions", [])]}
                    if kind in {"table", "image"}:
                        block["footnotes"] = [
                            note["content"] for note in (raw.get("footnotes") or [])
                            if isinstance(note, dict) and isinstance(note.get("content"), str)
                        ]
                    path = raw.get("image_source")
                    if path and path.startswith("images/") and IMAGE.fullmatch(path[7:]):
                        bundle.getinfo(path)
                        block["image_url"] = f"{prefix}/{path[7:]}"
                    blocks.append(block)
                if not has_text:
                    needs_ocr.append(number)
    except (OSError, BadZipFile, ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(502, "MinerU 返回的文档不完整或格式异常。") from None

    return {
        "engine": "MinerU Flash", "document_id": doc_id, "page_count": page_count, "blocks": blocks,
        "table_count": sum(b["type"] == "table" for b in blocks),
        "image_count": sum(b["type"] == "image" for b in blocks),
        "pages_without_text": needs_ocr,
        "archive_url": f"{prefix}/result.zip",
    }


def parse_pdf(data: bytes) -> dict:
    if not LOCK.acquire(blocking=False):
        raise HTTPException(429, "本机正在解析另一份文档，请稍后再试。")
    try:
        count = check_pdf(data)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        doc_id = uuid4().hex
        with tempfile.TemporaryDirectory(dir=OUTPUT) as temp:
            source, archive = Path(temp) / "input.pdf", Path(temp) / "result.zip"
            source.write_bytes(data)
            run_mineru(source, archive)
            document = read_document(archive, doc_id, count)
            archive.rename(OUTPUT / f"{doc_id}.zip")
        return document
    finally:
        LOCK.release()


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
        return FileResponse(path, filename=asset, media_type="application/json")
    archive = OUTPUT / f"{doc_id}.zip"
    if not archive.is_file():
        raise missing
    if asset == "result.zip":
        return FileResponse(archive, filename="mineru-result.zip", media_type="application/zip")
    match = IMAGE.fullmatch(asset)
    if not match:
        raise missing
    try:
        with ZipFile(archive) as bundle:
            data = bundle.read(f"images/{asset}")
    except (KeyError, OSError, BadZipFile):
        raise missing from None
    extension = match.group(1).replace("jpg", "jpeg")
    return Response(data, media_type=f"image/{extension}", headers={"X-Content-Type-Options": "nosniff"})
