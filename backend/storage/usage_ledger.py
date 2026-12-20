"""第二十八步：调用费用账本（SQLite）。记录 DeepSeek 词元用量并按时段单价估算，Tavily 只记次数。"""

import os
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend.paths import OUTPUT_DIR

DEFAULT_PATH = Path(os.environ.get("SHIGUANG_USAGE_DB") or (OUTPUT_DIR / "usage_ledger.sqlite3"))
PRICES = {"off_peak": (0.02, 1.0, 4.0), "peak": (0.04, 2.0, 8.0)}  # 元/百万词元：命中输入、未命中输入、输出
_lock = threading.Lock()
_default = None


def is_peak(at: datetime | None = None) -> bool:
    at = at or datetime.now(timezone(timedelta(hours=8)))
    if at.tzinfo is None: at = at.replace(tzinfo=timezone(timedelta(hours=8)))
    at = at.astimezone(timezone(timedelta(hours=8)))
    return at.weekday() < 5 and ((9 <= at.hour < 12) or (14 <= at.hour < 18))


def estimate_cost(usage: dict, *, at: datetime | None = None) -> float:
    hit = int(usage.get("prompt_cache_hit_tokens") or (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    prompt = int(usage.get("prompt_tokens") or 0); completion = int(usage.get("completion_tokens") or 0)
    miss = int(usage.get("prompt_cache_miss_tokens") if usage.get("prompt_cache_miss_tokens") is not None else max(prompt - hit, 0))
    ph, pm, po = PRICES["peak" if is_peak(at) else "off_peak"]
    return round((hit * ph + miss * pm + completion * po) / 1_000_000, 6)


class UsageLedger:
    def __init__(self, path=None):
        self.path = str(path or DEFAULT_PATH); self._init()
    def _conn(self): return sqlite3.connect(self.path)
    def _init(self):
        with closing(self._conn()) as c:
            c.execute("CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, request_id TEXT, prompt_tokens INTEGER NOT NULL DEFAULT 0, completion_tokens INTEGER NOT NULL DEFAULT 0, total_tokens INTEGER NOT NULL DEFAULT 0, cache_hit_tokens INTEGER NOT NULL DEFAULT 0, cache_miss_tokens INTEGER NOT NULL DEFAULT 0, estimated_cost_cny REAL)"); c.commit()
    def record_deepseek(self, model: str, usage: dict, request_id: str | None = None, at: datetime | None = None) -> dict:
        usage = usage or {}; prompt = int(usage.get("prompt_tokens") or 0); completion = int(usage.get("completion_tokens") or 0); total = int(usage.get("total_tokens") or prompt + completion)
        hit = int(usage.get("prompt_cache_hit_tokens") or (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        miss = int(usage.get("prompt_cache_miss_tokens") if usage.get("prompt_cache_miss_tokens") is not None else max(prompt - hit, 0))
        cost = estimate_cost(usage, at=at); ts = (at or datetime.now(timezone.utc)).isoformat()
        with _lock, closing(self._conn()) as c:
            c.execute("INSERT INTO calls(ts,provider,model,request_id,prompt_tokens,completion_tokens,total_tokens,cache_hit_tokens,cache_miss_tokens,estimated_cost_cny) VALUES(?,?,?,?,?,?,?,?,?,?)", (ts,"deepseek",model,request_id,prompt,completion,total,hit,miss,cost)); c.commit()
        return {"provider":"deepseek","model":model,"prompt_tokens":prompt,"completion_tokens":completion,"total_tokens":total,"estimated_cost_cny":cost}
    def record_tavily(self, request_id: str | None = None) -> dict:
        with _lock, closing(self._conn()) as c:
            c.execute("INSERT INTO calls(ts,provider,model,request_id) VALUES(?,?,?,?)", (datetime.now(timezone.utc).isoformat(),"tavily","tavily-search",request_id)); c.commit()
        return {"provider":"tavily","calls":1}
    def summary(self) -> dict:
        with closing(self._conn()) as c:
            d = c.execute("SELECT count(*),coalesce(sum(prompt_tokens),0),coalesce(sum(completion_tokens),0),coalesce(sum(total_tokens),0),coalesce(sum(cache_hit_tokens),0),coalesce(sum(cache_miss_tokens),0),coalesce(sum(estimated_cost_cny),0) FROM calls WHERE provider='deepseek'").fetchone()
            tv = c.execute("SELECT count(*) FROM calls WHERE provider='tavily'").fetchone()[0]
        return {"deepseek_calls":d[0],"tavily_calls":tv,"prompt_tokens":d[1],"completion_tokens":d[2],"total_tokens":d[3],"cache_hit_tokens":d[4],"cache_miss_tokens":d[5],"estimated_cost_cny":round(d[6],6),"tavily_cost_cny":None,"pricing":"按 2026-12-20 的 deepseek-flash 文本价估算：空闲(0.02,1,4)/高峰(0.04,2,8) 元每百万词元；实际以账单为准。Tavily 按次计费不推算金额。"}
    def recent(self, limit: int = 20) -> list[dict]:
        with closing(self._conn()) as c:
            rows = c.execute("SELECT id,ts,provider,model,request_id,prompt_tokens,completion_tokens,total_tokens,estimated_cost_cny FROM calls ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(zip(["id","ts","provider","model","request_id","prompt_tokens","completion_tokens","total_tokens","estimated_cost_cny"], r)) for r in rows]


def get_default_ledger() -> UsageLedger:
    global _default
    if _default is None: _default = UsageLedger()
    return _default


def reset_default() -> None:
    global _default; _default = None


def record_deepseek(model: str, usage: dict, request_id: str | None = None):
    try:
        if request_id is None:
            from backend.storage.observability import request_id_var
            request_id = request_id_var.get() or None
        return get_default_ledger().record_deepseek(model, usage, request_id)
    except Exception: return None


def record_tavily(request_id: str | None = None):
    try:
        if request_id is None:
            from backend.storage.observability import request_id_var
            request_id = request_id_var.get() or None
        return get_default_ledger().record_tavily(request_id)
    except Exception: return None
