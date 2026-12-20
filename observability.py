"""第二十八步：请求日志（JSONL）与全局异常兜底。日志只记元数据，不记请求体或密钥。"""

import contextvars
import json
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

LOG_PATH = Path(__file__).with_name("output") / "logs" / "app.jsonl"
request_id_var = contextvars.ContextVar("request_id", default="")
_lock = threading.Lock()


def log_event(event: str, **fields):
    record = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _lock, LOG_PATH.open("a", encoding="utf-8") as f: f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError: pass
    return record


class RequestLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(rid); request.state.request_id = rid; start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            request.state.exception_logged = True
            log_event("unhandled_exception", level="ERROR", request_id=rid, method=request.method, path=request.url.path, traceback=traceback.format_exc())
            raise
        finally: request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        log_event("request_completed", level="INFO", request_id=rid, method=request.method, path=request.url.path, status_code=response.status_code, duration_ms=round((time.perf_counter() - start) * 1000, 2))
        return response


def install_observability(app):
    app.add_middleware(RequestLogMiddleware)
    @app.exception_handler(Exception)
    async def unhandled_exception(request, exc):
        rid = getattr(request.state, "request_id", request_id_var.get()) or uuid.uuid4().hex
        if not getattr(request.state, "exception_logged", False):
            log_event("unhandled_exception", level="ERROR", request_id=rid, method=request.method, path=request.url.path, traceback="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
        return JSONResponse(status_code=500, content={"detail": "服务器内部错误，请查看服务端日志。", "request_id": rid}, headers={"X-Request-ID": rid})
