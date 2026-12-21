"""拾光研报入口。组装应用、静态资源、请求日志和各功能的路由。"""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend import observability
from backend.controller import (
    research_controller,
    document_controller,
    retrieval_controller,
    task_controller,
    revision_controller,
    report_controller,
    review_controller,
    evaluation_controller,
    system_controller,
)
from backend.paths import PROJECT_ROOT

app = FastAPI(
    title="拾光研报",
    description="研究规划与联网搜索分别确认。文档解析、BGE-M3 向量化与 Milvus 检索在本机运行。",
)
app.mount("/assets", StaticFiles(directory=str(PROJECT_ROOT / "frontend" / "dist" / "assets")), name="frontend-assets")

observability.install_observability(app)

app.include_router(research_controller.router)
app.include_router(document_controller.router)
app.include_router(retrieval_controller.router)
app.include_router(task_controller.router)
app.include_router(revision_controller.router)
app.include_router(report_controller.router)
app.include_router(review_controller.router)
app.include_router(evaluation_controller.router)
app.include_router(system_controller.router)
