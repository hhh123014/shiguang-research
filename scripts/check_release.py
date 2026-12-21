"""GitHub 发布前的本地自检：不访问网络，不读取 .env。"""

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PARTS = (".venv/", ".venv-mineru/", ".models/", ".mineru/", "output/parsed/", "output/milvus/",
                   "tmp/", ".idea/", ".codex/", "__pycache__/")
FORBIDDEN_NAMES = {".env", "backend/README.md", "requests.http", "RELEASE_CHECKLIST.md"}
LOCAL_ONLY = ("docs/", "reports/", "examples/", "output/")
SECRET = re.compile(r"(?:sk-[A-Za-z0-9]{20,}|tvly-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})")
REQUIRED = {"README.md", "server.py", "backend/paths.py", "backend/controller/report_controller.py",
            "backend/service/task_service.py", "backend/repository/task_store.py",
            "backend/service/workflows/research_workflow.py", "backend/service/retrieval/multi_fusion.py",
            "backend/repository/evaluation/evaluation_set.json", "requirements.txt",
            ".python-version", "pyproject.toml", "uv.lock", "tools/mineru/pyproject.toml", "tools/mineru/uv.lock",
            "requirements-mineru.txt", ".env.example", ".gitignore", "frontend/dist/index.html",
            "backend/repository/evaluation/annual_evidence.json", "backend/repository/evaluation/quality-experiment.json",
            "tests/fixtures/strategy_comparison.json", "tests/fixtures/annual_retrieval.json",
            "tests/test_multi_fusion.py"}

def run(*args: str) -> list[str]:
    result = subprocess.run(["git", "-c", "core.quotepath=false", *args], cwd=ROOT,
                            capture_output=True, text=True, encoding="utf-8")
    return [line for line in result.stdout.splitlines() if line]

def main() -> int:
    errors: list[str] = []
    # 文件迁移后，旧路径可能仍在暂存区。按当前工作区检查，必需文件仍逐项核对。
    deleted = set(run("ls-files", "--deleted"))
    candidates = [p for p in run("ls-files", "--cached", "--others", "--exclude-standard") if p not in deleted]
    if not candidates:
        errors.append("找不到候选文件（需要从 Git 工作区运行）。")
    missing = sorted(REQUIRED - set(candidates))
    if missing:
        errors.append("候选文件缺少必需文件：" + "、".join(missing))
    for name in candidates:
        path = ROOT / name
        low = name.replace("\\", "/")
        if low.startswith(LOCAL_ONLY) or low in FORBIDDEN_NAMES or any(part in low for part in FORBIDDEN_PARTS):
            errors.append("不应上传：" + name)
        if not path.exists():
            errors.append("候选文件不存在：" + name)
            continue
        if path.stat().st_size > 5 * 1024 * 1024:
            errors.append(f"候选文件超过 5 MB：{name}")
        if path.suffix.lower() in {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".lock", ".http"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if SECRET.search(text):
                errors.append("疑似真实密钥（只报文件名）：" + name)
    docs = [ROOT / name for name in candidates if name.endswith(".md")]
    link = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for path in docs:
        for target in link.findall(path.read_text(encoding="utf-8", errors="ignore")):
            target = target.strip().split("#", 1)[0].strip("<>")
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            if not (path.parent / target).exists():
                errors.append(f"断链：{path.relative_to(ROOT)} -> {target}")
    print(f"候选文件：{len(candidates)} 个；Markdown：{len(docs)} 个")
    if errors:
        for error in errors:
            print("FAIL " + error)
        return 1
    print("PASS 文件结构、敏感文件、体积与相对链接检查通过")
    return 0

if __name__ == "__main__":
    sys.exit(main())
