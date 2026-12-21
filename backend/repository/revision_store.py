"""保存暂停位置和人工修订历史。"""

import contextlib
import json
import sqlite3

from backend.repository.task_store import now


class RevisionError(ValueError):
    pass


class RevisionStore:
    def __init__(self, path):
        self.path = str(path)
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


    def save_pause(self, task_id, position):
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


    def insert(self, task_id, target_type, target_id, before, proposed_text, reason):
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            cur = conn.execute("INSERT INTO revisions(task_id,target_type,target_id,before_text,proposed_text,reason,status,created_at) VALUES(?,?,?,?,?,?,?,?)", (task_id, target_type, target_id, before, proposed_text, reason.strip(), "pending", now())); conn.commit(); rid = cur.lastrowid
        return self.get(rid)

    def get(self, revision_id: int) -> dict:
        with contextlib.closing(sqlite3.connect(self.path)) as conn: conn.row_factory = sqlite3.Row; return self._get(conn, revision_id)

    def history(self, task_id: str | None = None) -> list[dict]:
        sql = "SELECT * FROM revisions" + (" WHERE task_id=?" if task_id else "") + " ORDER BY id"
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row; return [self._row(r) for r in conn.execute(sql, ((task_id,) if task_id else ())).fetchall()]


    def finish(self, revision_id, status, note, recheck=None):
        payload = json.dumps(recheck, ensure_ascii=False) if recheck is not None else None
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute(
                "UPDATE revisions SET status=?,note=?,decided_at=?,recheck=? WHERE id=?",
                (status, note, now(), payload, revision_id),
            )
            conn.commit()
        return self.get(revision_id)
