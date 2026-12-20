"""第二十一歩：人工交互式修订。暂停、改稿、确认/退回、留痕，并重新检查受影响章节的引用。"""

import contextlib
import json
import re
import sqlite3

from backend.storage.task_store import DEFAULT_DB, TaskStore, now

CITE = re.compile(r"^(.*?)((?:\s*\[\d+\])+)\s*$")


class RevisionError(ValueError):
    pass


def recheck_section(text: str, section: dict, references: list[dict]) -> dict:
    """只重查引用编号是否在允许集合、是否有可回查原文；不是语义事实判断。"""
    errors = []
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        errors.append("修改后的正文为空。")
    allowed = set(section.get("allowed_reference_ids", []))
    refs = {item.get("reference_id"): item for item in references}
    for number, line in enumerate(lines, 1):
        match = CITE.match(line)
        if not match:
            errors.append(f"第 {number} 句末尾没有引用编号。")
            continue
        for value in re.findall(r"\[(\d+)\]", match.group(2)):
            rid = int(value)
            if rid not in allowed:
                errors.append(f"第 {number} 句引用[{rid}]不在本节允许的引用编号内。")
            elif not (refs.get(rid) or {}).get("text", "").strip():
                errors.append(f"第 {number} 句引用[{rid}]找不到可回查的原文。")
    return {"ok": not errors, "checked_claim_count": len(lines), "errors": errors}


class RevisionBook:
    """修订记录存在本地 SQLite，原值、建议值、原因、决定和复核结果都保留。"""

    def __init__(self, path=None, store=None):
        self.path = str(path) if path is not None else str(DEFAULT_DB)
        self.store = store or TaskStore(self.path)
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS revisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL,
                target_type TEXT NOT NULL, target_id TEXT NOT NULL, before_text TEXT NOT NULL,
                proposed_text TEXT NOT NULL, reason TEXT NOT NULL, status TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '', recheck TEXT, created_at TEXT NOT NULL, decided_at TEXT)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS pauses (
                task_id TEXT PRIMARY KEY, position TEXT NOT NULL, paused_at TEXT NOT NULL)""")
            conn.commit()

    def _row(self, row):
        item = dict(row); item["recheck"] = json.loads(item["recheck"]) if item.get("recheck") else None; return item

    def _get(self, conn, revision_id):
        row = conn.execute("SELECT * FROM revisions WHERE id=?", (revision_id,)).fetchone()
        if row is None: raise RevisionError("修订编号不存在。")
        return self._row(row)

    def pause(self, task_id: str, position: str) -> dict:
        self.store.get_task(task_id)
        if position != "outline" and not position.startswith("section:"):
            raise RevisionError("暂停位置只能是 outline 或 section:S编号。")
        if position.startswith("section:"):
            sid = position.split(":", 1)[1]; task = self.store.get_task(task_id); result = (task["state"].get("result") or task["state"].get("outline") or {})
            if not any(s.get("section_id") == sid for s in result.get("sections", [])): raise RevisionError("找不到这一节。")
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("INSERT INTO pauses VALUES(?,?,?) ON CONFLICT(task_id) DO UPDATE SET position=excluded.position, paused_at=excluded.paused_at", (task_id, position, now())); conn.commit()
        return self.get_pause(task_id)

    def get_pause(self, task_id: str):
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row; row = conn.execute("SELECT * FROM pauses WHERE task_id=?", (task_id,)).fetchone()
            return dict(row) if row else None

    def unpause(self, task_id: str):
        with contextlib.closing(sqlite3.connect(self.path)) as conn: conn.execute("DELETE FROM pauses WHERE task_id=?", (task_id,)); conn.commit()
        return self.get_pause(task_id)

    def propose(self, task_id: str, target_type: str, target_id: str, proposed_text: str, reason: str) -> dict:
        pause = self.get_pause(task_id)
        if not pause: raise RevisionError("请先在该任务的大纲或章节处暂停，再提交修改。")
        if target_type not in ("outline", "section"): raise RevisionError("target_type 只能是 outline 或 section。")
        if target_type == "outline" and pause["position"] != "outline": raise RevisionError("当前没有暂停在大纲处。")
        if target_type == "section" and pause["position"] != "section:" + target_id: raise RevisionError("当前没有暂停在这一节。")
        if not str(reason).strip(): raise RevisionError("请写明修改原因。")
        task = self.store.get_task(task_id); result = task["state"].get("result") or task["state"].get("outline")
        if not result: raise RevisionError("任务还没有可修改的大纲或研报。")
        if target_type == "outline":
            if target_id != "title": raise RevisionError("目前大纲只能改 title。")
            before = result.get("title", "")
        else:
            row = next((s for s in result.get("sections", []) if s.get("section_id") == target_id), None)
            if row is None: raise RevisionError("找不到这一节。")
            before = row.get("answer", row.get("purpose", ""))
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            cur = conn.execute("INSERT INTO revisions(task_id,target_type,target_id,before_text,proposed_text,reason,status,created_at) VALUES(?,?,?,?,?,?,?,?)", (task_id, target_type, target_id, before, proposed_text, reason.strip(), "pending", now())); conn.commit(); rid = cur.lastrowid
        return self.get(rid)

    def get(self, revision_id: int) -> dict:
        with contextlib.closing(sqlite3.connect(self.path)) as conn: conn.row_factory = sqlite3.Row; return self._get(conn, revision_id)

    def history(self, task_id: str | None = None) -> list[dict]:
        sql = "SELECT * FROM revisions" + (" WHERE task_id=?" if task_id else "") + " ORDER BY id"
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row; return [self._row(r) for r in conn.execute(sql, ((task_id,) if task_id else ())).fetchall()]

    def decide(self, revision_id: int, decision: str, note: str = "") -> dict:
        if decision not in ("accept", "reject"): raise RevisionError("decision 只能是 accept 或 reject。")
        rec = self.get(revision_id)
        if rec["status"] != "pending": raise RevisionError("这条修订已经决定过，不能重复确认。")
        if decision == "reject":
            with contextlib.closing(sqlite3.connect(self.path)) as conn: conn.execute("UPDATE revisions SET status=?,note=?,decided_at=? WHERE id=?", ("rejected", note, now(), revision_id)); conn.commit()
            return self.get(revision_id)
        task = self.store.get_task(rec["task_id"]); state = task["state"]; result = state.get("result")
        if not result: raise RevisionError("只有已生成结果的报告才能确认正文修改。")
        new_result = json.loads(json.dumps(result, ensure_ascii=False))
        affected = []; recheck = None
        if rec["target_type"] == "outline":
            new_result["title"] = rec["proposed_text"]
        else:
            row = next(s for s in new_result["sections"] if s["section_id"] == rec["target_id"])
            recheck = recheck_section(rec["proposed_text"], row, new_result.get("references", []))
            affected = [rec["target_id"]]
            if not recheck["ok"]:
                with contextlib.closing(sqlite3.connect(self.path)) as conn: conn.execute("UPDATE revisions SET status=?,note=?,decided_at=?,recheck=? WHERE id=?", ("recheck_failed", note, now(), json.dumps(recheck, ensure_ascii=False), revision_id)); conn.commit()
                return self.get(revision_id)
            row["answer"] = rec["proposed_text"]
        self.store.update_result(rec["task_id"], new_result)
        with contextlib.closing(sqlite3.connect(self.path)) as conn: conn.execute("UPDATE revisions SET status=?,note=?,decided_at=?,recheck=? WHERE id=?", ("accepted", note, now(), json.dumps(recheck, ensure_ascii=False) if recheck is not None else None, revision_id)); conn.commit()
        self.unpause(rec["task_id"])
        rec = self.get(revision_id); rec["affected_sections"] = affected; rec["recheck"] = recheck; return rec


BOOK = None


def get_book() -> RevisionBook:
    global BOOK
    if BOOK is None: BOOK = RevisionBook()
    return BOOK
