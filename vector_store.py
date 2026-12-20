"""第十三步。把第十二步的向量和原文写入本机 Milvus Lite，按余弦相似度检索。"""

import json
import math
import re
import threading
from contextlib import contextmanager
from functools import lru_cache

from fastapi import HTTPException
from pymilvus import DataType, MilvusClient

import document_parser
from text_embedding import DIMENSION, MODEL, REVISION

DATABASE = document_parser.ROOT / "output" / "milvus" / "research.db"
COLLECTION = f"bge_m3_int8_cls_{REVISION[:12]}"
LOCK = threading.Lock()


def check_document_id(doc_id: str):
    # 同一个编号会用于本地文件名和筛选表达式，只允许本项目生成的格式。
    if not re.fullmatch(r"[0-9a-f]{32}", doc_id):
        raise HTTPException(422, "请使用 32 位小写十六进制文档编号。")


def read_vectors(doc_id: str) -> list[dict]:
    """先检查完整清单，再开始写库，防止不同模型的向量混用。"""
    check_document_id(doc_id)
    path = document_parser.OUTPUT / f"{doc_id}.vectors.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["model"], data["revision"], data["weights"], data["pooling"], data["dimension"]) != (
            MODEL, REVISION, "model_int8.onnx", "cls", DIMENSION
        ) or data["normalized"] is not True:
            raise HTTPException(422, "向量模型或处理方式不匹配，请重新执行第十二步。")
        chunks = data["chunks"]
        if (data["document_id"] != doc_id or not isinstance(chunks, list)
                or not chunks or data["vector_count"] != len(chunks)):
            raise ValueError
        rows = []
        for number, chunk in enumerate(chunks, 1):
            vector = chunk.pop("vector")
            if (chunk["document_id"] != doc_id or chunk["chunk_id"] != f"{doc_id}-{number:04d}"
                    or not chunk["text"].strip() or not chunk["source"].strip()
                    or type(chunk["page"]) is not int or chunk["page"] < 1
                    or not isinstance(vector, list) or len(vector) != DIMENSION
                    or not all(type(x) in (float, int) for x in vector)
                    or not math.isclose(math.hypot(*vector), 1.0, abs_tol=1e-5)):
                raise ValueError
            # 一并保存原文、页码、原始块号、图片地址等，检索不用再打开清单。
            payload = json.dumps(chunk, ensure_ascii=False, allow_nan=False)
            if len(payload.encode("utf-8")) > 65535:
                raise HTTPException(422, f"第 {number} 块的原文及来源信息过长，请拆短后重试。")
            rows.append({"chunk_id": chunk["chunk_id"], "document_id": doc_id,
                         "vector": vector, "payload": payload})
        return rows
    except FileNotFoundError:
        raise HTTPException(404, "没有找到向量清单，请先完成第十二步。") from None
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        raise HTTPException(422, "向量清单的内容、编号或向量长度异常，请重新生成。") from None
    except OSError:
        raise HTTPException(500, "无法读取本机向量清单。") from None


@lru_cache(maxsize=1)
def connect():
    """一个服务进程复用同一个本机数据库。"""
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    client = MilvusClient(uri=str(DATABASE), timeout=15)
    if not client.has_collection(COLLECTION):
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("chunk_id", DataType.VARCHAR, max_length=64, is_primary=True)
        schema.add_field("document_id", DataType.VARCHAR, max_length=32)
        schema.add_field("payload", DataType.VARCHAR, max_length=65535)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIMENSION)
        indexes = client.prepare_index_params()
        indexes.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
        client.create_collection(collection_name=COLLECTION, schema=schema, index_params=indexes)
    else:
        client.load_collection(COLLECTION)
    return client


@contextmanager
def database():
    # 串行执行本机读写，避免首次创建集合发生竞争。
    with LOCK:
        try:
            yield connect()
        except Exception as exc:
            raise HTTPException(503, "Milvus 操作失败，请检查本机数据库目录、磁盘空间和进程占用。") from exc


def index_document(doc_id: str) -> int:
    rows = read_vectors(doc_id)
    with database() as client:
        for start in range(0, len(rows), 128):
            batch = rows[start:start + 128]
            result = client.upsert(COLLECTION, data=batch)
            if result["upsert_count"] != len(batch):
                raise RuntimeError("未完整写入本批向量")
        client.flush(COLLECTION)
    return len(rows)


def document_filter(doc_id: str | None) -> str:
    if doc_id is None:
        return ""
    check_document_id(doc_id)
    return f'document_id == "{doc_id}"'


def read_search_corpus(doc_id: str | None) -> list[dict]:
    """从同一集合分批读出原文，关键词检索不依赖向量检索的候选列表。"""
    expression = document_filter(doc_id)
    rows = []
    with database() as client:
        pages = client.query_iterator(
            collection_name=COLLECTION, filter=expression, output_fields=["payload"], batch_size=256,
        )
        try:
            while page := pages.next():
                rows.extend(json.loads(entry["payload"]) for entry in page)
        finally:
            pages.close()
    return rows


def search_vectors(vector: list[float], doc_id: str | None, top_k: int) -> list[dict]:
    expression = document_filter(doc_id)
    with database() as client:
        groups = client.search(
            COLLECTION, data=[vector], anns_field="vector", filter=expression, limit=top_k,
            search_params={"metric_type": "COSINE"}, output_fields=["payload"],
        )
        # 一次只传一个问题，所以取第一组结果。余弦分数越大，方向越接近。
        return [
            {**json.loads(hit["entity"]["payload"]), "score": float(hit["distance"])}
            for hit in groups[0]
        ]
