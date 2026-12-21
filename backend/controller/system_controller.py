from fastapi import APIRouter
from fastapi.responses import FileResponse

from backend.paths import PROJECT_ROOT
from backend.service import usage_service

router = APIRouter()


@router.get("/", include_in_schema=False)
@router.get("/ui", include_in_schema=False)
def frontend_page():
    return FileResponse(PROJECT_ROOT / "frontend" / "dist" / "index.html", media_type="text/html; charset=utf-8")


@router.get("/research/usage", summary="查看调用费用统计：DeepSeek 词元用量、估算人民币与 Tavily 次数")
def usage_summary():
    return usage_service.summary()


@router.get("/health", summary="容器健康检查：进程活着就返回 ok")
def health_check():
    return {"status": "ok", "service": "shiguang-report"}
