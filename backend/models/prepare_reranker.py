"""仅下载并校验重排序模型。检索服务本身不联网下载。"""

from backend.models.prepare_bge import MODEL_DIR, download_model

RERANK_DIR = MODEL_DIR.parent / "bge-reranker-base"
REVISION = "280bcc27a84e0b898c251e06fddb25171bd9b101"
FILES = {
    "tokenizer.json": "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c",
    "onnx/model_int8.onnx": "2059d8ef0b6e935b4845e11b38c9af9e9e2e7b91f69fc99efe03254e0a7da8d3",
}


if __name__ == "__main__":
    download_model("Xenova/bge-reranker-base", REVISION, RERANK_DIR, FILES)
