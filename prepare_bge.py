"""只下载公开模型和分词规则，不读取项目文档。"""

import hashlib
import tempfile
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import Request, urlopen

MODEL_DIR = Path(__file__).resolve().parent / ".models" / "bge-m3"
REVISION = "4de13258303883538bd53b696b452bf8099f0858"
FILES = {
    "tokenizer.json": "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
    "onnx/model_int8.onnx": "a206e10e995aa2a833924bcd725ba5dd6c3425cd34bac3cf2b5677cd2a1c51d6",
}


def matches(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def prepare():
    download_model("Xenova/bge-m3", REVISION, MODEL_DIR, FILES)


def download_file(url: str, temp: Path):
    """公开权重传输中断时从已接收位置续传。最终仍由调用方校验整个文件。"""
    for attempt in range(3):
        size = temp.stat().st_size if temp.exists() else 0
        request = Request(url, headers={"Range": f"bytes={size}-"} if size else {})
        try:
            with urlopen(request, timeout=60) as response:
                partial = response.status == 206
                if partial and not response.headers.get("Content-Range", "").startswith(f"bytes {size}-"):
                    raise ValueError("服务器返回的文件范围不符")
                expected = int(response.headers.get("Content-Length", 0))
                received = 0
                with temp.open("ab" if partial else "wb") as file:
                    while block := response.read(1024 * 1024):
                        file.write(block)
                        received += len(block)
                if expected and received != expected:
                    raise OSError("下载提前中断")
                return
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise
            print("下载中断，尝试续传", temp.name, flush=True)


def download_model(repo: str, revision: str, directory: Path, files: dict[str, str]):
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        target = directory / Path(name).name
        if matches(target, expected):
            print("校验通过，复用", target.name)
            continue
        print("正在下载", target.name, flush=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        with tempfile.TemporaryDirectory(dir=directory) as folder:
            temp = Path(folder) / target.name
            download_file(url, temp)
            if not matches(temp, expected):
                raise ValueError(f"{target.name} 校验失败，请检查网络后重新下载。")
            temp.replace(target)
            print("已校验并保存", target.name)


if __name__ == "__main__":
    prepare()
