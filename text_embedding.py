"""第十二步。按原顺序把第十一步的文本块转换成本地向量。"""

import threading
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from fastapi import HTTPException
from tokenizers import Tokenizer

from document_parser import save_manifest
from prepare_bge import MODEL_DIR, REVISION

DIMENSION = 1024
MAX_TOKENS = 1024  # 本机的内存保护值，包含开头和结尾标记
MODEL = "Xenova/bge-m3"
LOCK = threading.Lock()


def normalize(values) -> np.ndarray:
    """除以长度，只保留方向。零向量没有方向。"""
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("向量必须是一列有限数字")
    length = np.linalg.norm(vector)
    if length == 0 or not np.isfinite(length):
        raise ValueError("向量长度必须是有限的正数")
    return vector / length


def cosine_similarity(left, right) -> float:
    a, b = normalize(left), normalize(right)
    if a.shape != b.shape:
        raise ValueError("两个向量的维度必须相同")
    return float(np.clip(np.dot(a, b), -1, 1))


@lru_cache(maxsize=1)
def load_model():
    """第一次向量化才加载，后续请求复用。服务不会自动下载模型。"""
    try:
        tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.enable_cpu_mem_arena = False
        session = ort.InferenceSession(
            str(MODEL_DIR / "model_int8.onnx"), options, providers=["CPUExecutionProvider"],
        )
        return tokenizer, session
    except Exception as exc:
        raise HTTPException(503, "本地模型加载失败，请先运行 prepare_bge.py 校验文件。") from exc


def encode_text(text: str, label: str) -> list[float]:
    if not text.strip():
        raise HTTPException(422, f"{label} 没有可向量化的文字。")
    tokenizer, session = load_model()
    encoded = tokenizer.encode(text)
    if len(encoded.ids) > MAX_TOKENS:
        raise HTTPException(422, f"{label} 超过本机 {MAX_TOKENS} 个词元的限制，请拆短后重试。")
    inputs = {
        "input_ids": np.array([encoded.ids], dtype=np.int64),
        "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
    }
    try:
        hidden = session.run(["last_hidden_state"], inputs)[0]
        # 第一篇文本的第一个位置代表整段。取出它的全部 1024 个数字。
        if not isinstance(hidden, np.ndarray) or hidden.shape != (1, len(encoded.ids), DIMENSION):
            raise ValueError("模型输出形状错误")
        return normalize(hidden[0, 0]).tolist()
    except Exception as exc:
        raise HTTPException(500, f"{label} 向量计算失败，请检查模型和可用内存。") from exc


def embed_chunks(doc_id: str, chunks: list[dict]) -> dict:
    if not chunks:
        raise HTTPException(422, "没有文本块，请先确认文档可提取文字。")
    if not LOCK.acquire(blocking=False):
        raise HTTPException(429, "正在向量化另一份文档，请稍后再试。")
    try:
        # 逐块处理，避免长表格迫使整批短文本填充到相同长度。
        rows = []
        for chunk in chunks:
            vector = encode_text(chunk["text"], chunk["chunk_id"])
            rows.append({**chunk, "vector": vector})
        summary = {
            "model": MODEL, "revision": REVISION, "weights": "model_int8.onnx",
            "pooling": "cls", "normalized": True, "dimension": DIMENSION,
            "vector_count": len(rows),
        }
        url = save_manifest(doc_id, {"document_id": doc_id, **summary, "chunks": rows}, "vectors.json")
        return {**summary, "vectors_url": url, "vector_preview": rows[0]["vector"][:5]}
    finally:
        LOCK.release()
