"""第十步：在独立环境运行本地 MinerU，返回可按页回查的资料。"""

import json
import os
import subprocess
import tempfile
import threading
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from fastapi import HTTPException
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from backend.paths import PROJECT_ROOT as ROOT
from backend.repository import document_store

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 20
LOCK = threading.Lock()


def mineru_python(root: Path) -> Path:
    """优先使用 uv 子项目，兼容原有的独立解析环境。"""
    executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    current = root / "tools" / "mineru" / ".venv" / executable
    legacy = root / ".venv-mineru" / executable
    return current if current.is_file() or not legacy.is_file() else legacy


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
    python = mineru_python(ROOT)
    if not python.is_file():
        raise HTTPException(503, "缺少 MinerU 环境，请在项目根目录运行 uv sync --project tools/mineru --locked。")
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("MINERU_", "DEEPSEEK_", "TAVILY_", "OPENAI_"))}
    env.update(
        PYTHONUTF8="1", MINERU_TELEMETRY_DISABLED="1", MINERU_HOME=str(ROOT / ".mineru"), HF_HUB_OFFLINE="1",
        MINERU_FLASH_LAYOUT_CONFIDENCE_THRESHOLD="0", MINERU_MODEL_ONNX_DEVICE="cpu",
    )
    command = [
        str(python), "-I", "-m", "mineru.kit.main", "parse", str(source),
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
                    if path and path.startswith("images/") and document_store.IMAGE.fullmatch(path[7:]):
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
        document_store.OUTPUT.mkdir(parents=True, exist_ok=True)
        doc_id = uuid4().hex
        with tempfile.TemporaryDirectory(dir=document_store.OUTPUT) as temp:
            source, archive = Path(temp) / "input.pdf", Path(temp) / "result.zip"
            source.write_bytes(data)
            run_mineru(source, archive)
            document = read_document(archive, doc_id, count)
            document_store.save_archive(archive, doc_id)
        return document
    finally:
        LOCK.release()
