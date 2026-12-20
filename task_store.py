"""第二十步：研究任务的断点台账。持久化在大纲阶段保存的完整快照，不依赖内存预览编号。"""

import contextlib
import copy
import json
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_DB = Path(os.environ.get("SHIGUANG_TASK_DB") or (Path(__file__).with_name("output") / "research_tasks.sqlite3"))


class TaskNotFound(KeyError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TaskStore:
    """一张 SQLite 小账本。每次用新连接，所以新建实例能读回服务重启前的记录。"""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else DEFAULT_DB
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _init(self):
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS research_tasks (
                task_id TEXT PRIMARY KEY, topic TEXT NOT NULL, status TEXT NOT NULL,
                stage TEXT NOT NULL, data TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS task_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, event TEXT NOT NULL,
                detail TEXT NOT NULL, created_at TEXT NOT NULL)""")
            conn.commit()

    def _row(self, conn, task_id):
        row = conn.execute("SELECT task_id,topic,status,stage,data,created_at,updated_at FROM research_tasks WHERE task_id=?", (task_id,)).fetchone()
        if row is None:
            raise TaskNotFound(task_id)
        state = json.loads(row[4])
        return {"task_id": row[0], "topic": row[1], "status": row[2], "stage": row[3],
                "state": state, "created_at": row[5], "updated_at": row[6]}

    def _event(self, conn, task_id, event, detail=None):
        conn.execute("INSERT INTO task_events(task_id,event,detail,created_at) VALUES(?,?,?,?)",
                     (task_id, event, json.dumps(detail or {}, ensure_ascii=False), now()))

    def create_task(self, topic: str) -> dict:
        topic = str(topic).strip()
        if not topic:
            raise ValueError("topic cannot be empty")
        task_id = secrets.token_hex(16)
        stamp = now()
        state = {"outline": None, "pending": None, "completed_steps": [], "result": None, "usage": {}, "usage_check": None}
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("INSERT INTO research_tasks VALUES(?,?,?,?,?,?,?)",
                         (task_id, topic[:200], "active", "created", json.dumps(state, ensure_ascii=False), stamp, stamp))
            self._event(conn, task_id, "created", {"topic": topic[:200]})
            conn.commit()
        return self.get_task(task_id)

    def get_task(self, task_id: str) -> dict:
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            return self._row(conn, task_id)

    def list_tasks(self, limit: int = 50) -> list[dict]:
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            rows = conn.execute("SELECT task_id,topic,status,stage,updated_at FROM research_tasks ORDER BY updated_at DESC, task_id LIMIT ?", (limit,)).fetchall()
        return [{"task_id": r[0], "topic": r[1], "status": r[2], "stage": r[3], "updated_at": r[4]} for r in rows]

    def save_outline(self, task_id: str, outline: dict) -> dict:
        """保存完整报告大纲快照；重启后可据此重建 report_id，不依赖内存字典。"""
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            task = self._row(conn, task_id)
            if task["status"] == "completed":
                conn.rollback(); return task
            state = task["state"]; state["outline"] = copy.deepcopy(outline); state["stage_at_save"] = task["stage"]
            conn.execute("UPDATE research_tasks SET stage=?, updated_at=?, data=? WHERE task_id=?",
                         ("outline_ready", now(), json.dumps(state, ensure_ascii=False), task_id))
            self._event(conn, task_id, "outline_saved", {"sections": len(outline.get("sections", []))})
            conn.commit(); return self.get_task(task_id)

    def begin_report_generate(self, task_id: str) -> dict:
        """调用外部模型前的原子抢占；重复/未核对/进行中的步骤一律不再次调用。"""
        with contextlib.closing(sqlite3.connect(self.path, timeout=30)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            task = self._row(conn, task_id); state = task["state"]
            if task["status"] == "completed" or "report_generate" in state["completed_steps"]:
                conn.rollback(); return {"allowed": False, "code": "already_completed", "result": state.get("result"), "message": "该付费步骤已完成，直接返回保存的结果，不再次调用模型。"}
            if task["status"] == "awaiting_usage_check" or state.get("pending"):
                conn.rollback(); return {"allowed": False, "code": "usage_check_required", "message": "上次外部调用结果不明，请先核对用量，不得自动重试。"}
            if task["status"] != "active" or not state.get("outline"):
                conn.rollback(); return {"allowed": False, "code": "not_ready", "message": "任务还没有保存的大纲快照，不能生成。"}
            state["pending"] = {"step": "report_generate", "started_at": now(), "attempts": int(state.get("attempts", 0)) + 1}
            state["attempts"] = int(state.get("attempts", 0)) + 1
            conn.execute("UPDATE research_tasks SET updated_at=?, data=? WHERE task_id=?", (now(), json.dumps(state, ensure_ascii=False), task_id))
            self._event(conn, task_id, "report_generate_started", {"attempt": state["attempts"]})
            conn.commit(); return {"allowed": True, "task_id": task_id, "attempt": state["attempts"]}

    def complete_report_generate(self, task_id: str, result: dict) -> dict:
        """外部调用成功返回后，同一事务保存结果和完成标记。"""
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("BEGIN IMMEDIATE"); task = self._row(conn, task_id); state = task["state"]
            if not state.get("pending") or state["pending"].get("step") != "report_generate":
                conn.rollback(); raise ValueError("没有等待完成的 report_generate 步骤")
            state["pending"] = None; state["result"] = copy.deepcopy(result); state["usage"] = result.get("usage", {})
            if "report_generate" not in state["completed_steps"]: state["completed_steps"].append("report_generate")
            conn.execute("UPDATE research_tasks SET status=?, stage=?, updated_at=?, data=? WHERE task_id=?",
                         ("completed", "report_generated", now(), json.dumps(state, ensure_ascii=False), task_id))
            self._event(conn, task_id, "report_generate_completed", {"status": result.get("status")})
            conn.commit(); return self.get_task(task_id)

    def update_result(self, task_id: str, result: dict) -> dict:
        """把人工确认过的修订写回保存结果，同时留事件。"""
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("BEGIN IMMEDIATE"); task = self._row(conn, task_id); state = task["state"]
            state["result"] = copy.deepcopy(result)
            conn.execute("UPDATE research_tasks SET updated_at=?, data=? WHERE task_id=?", (now(), json.dumps(state, ensure_ascii=False), task_id))
            self._event(conn, task_id, "result_revised")
            conn.commit(); return self.get_task(task_id)

    def mark_report_unknown(self, task_id: str, message: str = "") -> dict:
        """超时/断线或进程中断：不能当成失败重试，先核对用量。"""
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("BEGIN IMMEDIATE"); task = self._row(conn, task_id); state = task["state"]
            if state.get("pending"): state["pending"] = {"step": "report_generate", "state": "unknown", "message": message}
            conn.execute("UPDATE research_tasks SET status=?, updated_at=?, data=? WHERE task_id=?",
                         ("awaiting_usage_check", now(), json.dumps(state, ensure_ascii=False), task_id))
            self._event(conn, task_id, "report_generate_unknown", {"message": message})
            conn.commit(); return self.get_task(task_id)

    def settle_usage_check(self, task_id: str, outcome: str, note: str = "") -> dict:
        """人工核对用量后的三种结论：确实未执行可再确认；已执行转人工；仍不明继续停。"""
        if outcome not in ("not_executed", "executed", "unknown"): raise ValueError("outcome must be not_executed/executed/unknown")
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("BEGIN IMMEDIATE"); task = self._row(conn, task_id); state = task["state"]
            state["usage_check"] = {"outcome": outcome, "note": note[:500], "at": now()}
            if outcome == "not_executed": new_status = "active"; state["pending"] = None
            elif outcome == "executed": new_status = "manual_result_required"; state["pending"] = None
            else: new_status = "awaiting_usage_check"
            conn.execute("UPDATE research_tasks SET status=?, updated_at=?, data=? WHERE task_id=?", (new_status, now(), json.dumps(state, ensure_ascii=False), task_id))
            self._event(conn, task_id, "usage_check_settled", {"outcome": outcome, "note": note[:500]})
            conn.commit(); return self.get_task(task_id)

    def resume_task(self, task_id: str) -> dict:
        """只读给出下一步，不调用任何外部服务。未知结果绝不自动恢复。"""
        task = self.get_task(task_id); state = task["state"]
        if task["status"] == "completed":
            return {"task_id": task_id, "status": task["status"], "action": "completed", "result": state.get("result"), "message": "已完成，从保存结果读取，不重新调用模型。"}
        if task["status"] == "awaiting_usage_check" or state.get("pending"):
            return {"task_id": task_id, "status": "awaiting_usage_check", "action": "check_usage_first", "message": "上次外部调用结果不明，请先核对用量，不要自动重试。"}
        if task["status"] == "manual_result_required":
            return {"task_id": task_id, "status": task["status"], "action": "manual_review", "message": "用量显示已执行但没有保存结果，需人工处理，不能自动重发。"}
        if state.get("outline"):
            return {"task_id": task_id, "status": task["status"], "action": "continue", "next_step": "report_generate", "message": "大纲快照已保存，需重新确认后才可调用模型。"}
        return {"task_id": task_id, "status": task["status"], "action": "continue", "next_step": "save_outline", "message": "任务已创建，还需要保存大纲快照。"}


    def set_approval_pending(self, task_id: str, thread_id: str) -> dict:
        """记下 LangGraph 人工审批 thread，任务停在 awaiting_approval，不调用模型。"""
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("BEGIN IMMEDIATE"); task = self._row(conn, task_id); state = task["state"]
            state["approval"] = {"thread_id": thread_id, "status": "pending"}
            conn.execute("UPDATE research_tasks SET status=?, stage=?, updated_at=?, data=? WHERE task_id=?",
                         ("awaiting_approval", "awaiting_approval", now(), json.dumps(state, ensure_ascii=False), task_id))
            self._event(conn, task_id, "approval_requested", {"thread_id": thread_id}); conn.commit()
        return self.get_task(task_id)

    def record_approval_decision(self, task_id: str, decision: str) -> dict:
        """approved 把任务恢复 active 可继续；rejected 终结为 rejected。"""
        if decision not in ("approved", "rejected"): raise ValueError("decision must be approved/rejected")
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("BEGIN IMMEDIATE"); task = self._row(conn, task_id); state = task["state"]
            a = state.setdefault("approval", {}); a["status"] = decision
            if decision == "approved": status, stage = "active", "outline_ready"
            else: status, stage = "rejected", "approval_rejected"
            conn.execute("UPDATE research_tasks SET status=?, stage=?, updated_at=?, data=? WHERE task_id=?",
                         (status, stage, now(), json.dumps(state, ensure_ascii=False), task_id))
            self._event(conn, task_id, "approval_decided", {"decision": decision}); conn.commit()
        return self.get_task(task_id)

STORE = TaskStore()


def get_store() -> TaskStore:
    return STORE
