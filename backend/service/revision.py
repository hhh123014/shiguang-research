"""人工修订规则与引用复核。"""

import json
import re

from backend.repository.revision_store import RevisionError, RevisionStore
from backend.repository.task_store import DEFAULT_DB, TaskStore
from backend.service import task_service


CITE = re.compile(r"^(.*?)((?:\s*\[\d+\])+)\s*$")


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
        self.records = RevisionStore(self.path)

    def get(self, revision_id):
        return self.records.get(revision_id)

    def history(self, task_id=None):
        return self.records.history(task_id)

    def get_pause(self, task_id):
        return self.records.get_pause(task_id)

    def unpause(self, task_id):
        return self.records.unpause(task_id)

    def pause(self, task_id: str, position: str) -> dict:
        self.store.get_task(task_id)
        if position != "outline" and not position.startswith("section:"):
            raise RevisionError("暂停位置只能是 outline 或 section:S编号。")
        if position.startswith("section:"):
            sid = position.split(":", 1)[1]; task = self.store.get_task(task_id); result = (task["state"].get("result") or task["state"].get("outline") or {})
            if not any(s.get("section_id") == sid for s in result.get("sections", [])): raise RevisionError("找不到这一节。")
        return self.records.save_pause(task_id, position)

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
        return self.records.insert(task_id, target_type, target_id, before, proposed_text, reason)

    def decide(self, revision_id: int, decision: str, note: str = "") -> dict:
        if decision not in ("accept", "reject"): raise RevisionError("decision 只能是 accept 或 reject。")
        rec = self.get(revision_id)
        if rec["status"] != "pending": raise RevisionError("这条修订已经决定过，不能重复确认。")
        if decision == "reject":
            return self.records.finish(revision_id, "rejected", note)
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
                return self.records.finish(revision_id, "recheck_failed", note, recheck)
            row["answer"] = rec["proposed_text"]
        self.store.update_result(rec["task_id"], new_result)
        rec = self.records.finish(revision_id, "accepted", note, recheck)
        self.unpause(rec["task_id"])
        rec["affected_sections"] = affected
        return rec


BOOK = None


def get_book() -> RevisionBook:
    global BOOK
    if BOOK is None: BOOK = RevisionBook()
    return BOOK


def pause(task_id, position):
    task_service.get(task_id)
    return get_book().pause(task_id, position)


def unpause(task_id):
    task_service.get(task_id)
    return {"paused": get_book().unpause(task_id)}


def propose(task_id, target_type, target_id, proposed_text, reason):
    task_service.get(task_id)
    return get_book().propose(task_id, target_type, target_id, proposed_text, reason)
