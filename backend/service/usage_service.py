"""汇总模型和搜索服务的调用记录。"""

from backend.repository import usage_ledger


def summary():
    ledger = usage_ledger.get_default_ledger()
    return {"summary": ledger.summary(), "recent": ledger.recent()}
