"""第二十五步：把 LangGraph 的 InMemorySaver 状态存进本机 SQLite 的薄适配器。"""

import contextlib
import pickle
import sqlite3
from collections import defaultdict

from langgraph.checkpoint.memory import InMemorySaver


class SQLiteCheckpointSaver(InMemorySaver):
    """继承 LangGraph 原生 InMemorySaver 全部接口；每次 put/put_writes 后把状态保存到 SQLite blob。"""

    def __init__(self, path):
        super().__init__()
        self.path = str(path)
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS langgraph_checkpoints (slot TEXT PRIMARY KEY, payload BLOB NOT NULL)")
            conn.commit()
        self._load()

    def _load(self):
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            row = conn.execute("SELECT payload FROM langgraph_checkpoints WHERE slot='main'").fetchone()
        if row is not None:
            d = pickle.loads(row[0])
            self.storage = defaultdict(lambda: defaultdict(dict)); self.storage.update(d.get("storage", {}))
            self.writes = defaultdict(dict); self.writes.update(d.get("writes", {}))
            self.blobs.update(d.get("blobs", {})); self.transcripts.update(d.get("transcripts", {})); self.transcript_entries.update(d.get("transcript_entries", {}))

    def _save(self):
        snap = {k: dict(getattr(self, k)) for k in ("storage", "writes", "blobs", "transcripts", "transcript_entries")}
        with contextlib.closing(sqlite3.connect(self.path)) as conn:
            conn.execute("INSERT OR REPLACE INTO langgraph_checkpoints(slot,payload) VALUES('main',?)", (pickle.dumps(snap, protocol=pickle.HIGHEST_PROTOCOL),))
            conn.commit()

    def put(self, *args, **kwargs):
        out = super().put(*args, **kwargs); self._save(); return out

    def put_writes(self, *args, **kwargs):
        out = super().put_writes(*args, **kwargs); self._save(); return out

    def threads(self):
        with contextlib.closing(sqlite3.connect(self.path)) as conn: return [r[0] for r in conn.execute("SELECT slot FROM langgraph_checkpoints").fetchall() if r[0] != 'main']
