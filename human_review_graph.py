"""第二十五步：用 LangGraph 原生 interrupt()/Command 做人工确认暂停，配 SQLiteCheckpointSaver 可重启继续。"""

import os
import secrets
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from langgraph_checkpoint import SQLiteCheckpointSaver

CHECKPOINT_DB = Path(os.environ.get("SHIGUANG_LANGGRAPH_CHECKPOINTS") or (Path(__file__).with_name("output") / "langgraph_checkpoints.sqlite3"))


class ReviewState(TypedDict, total=False):
    task_id: str
    topic: str
    draft: str
    status: str
    decision: str
    feedback: str
    round: int


def prepare(state: ReviewState):
    return {"status": "awaiting_human", "round": state.get("round", 0)}


def human_gate(state: ReviewState):
    answer = interrupt({"kind": "approve_report_draft", "topic": state.get("topic", ""), "draft": state.get("draft", ""), "round": state.get("round", 0)})
    if isinstance(answer, dict) and answer.get("decision") == "edit":
        return {"draft": answer.get("draft", state.get("draft", "")), "feedback": answer.get("feedback", ""), "status": "awaiting_human", "round": state.get("round", 0) + 1}
    if isinstance(answer, dict) and answer.get("decision") in ("approve", "reject"):
        return {"decision": answer["decision"], "feedback": answer.get("feedback", ""), "status": "approved" if answer["decision"] == "approve" else "rejected"}
    raise ValueError("resume 必须是 {decision: approve|reject|edit, ...}")


def after_gate(state: ReviewState):
    return "human_gate" if state.get("status") == "awaiting_human" else "finalize"


def finalize(state: ReviewState):
    return {"status": "completed" if state.get("decision") == "approve" else "rejected"}


def build_review_graph(saver):
    g = StateGraph(ReviewState)
    g.add_node("prepare", prepare); g.add_node("human_gate", human_gate); g.add_node("finalize", finalize)
    g.add_edge(START, "prepare"); g.add_edge("prepare", "human_gate")
    g.add_conditional_edges("human_gate", after_gate, {"human_gate": "human_gate", "finalize": "finalize"})
    g.add_edge("finalize", END)
    return g.compile(checkpointer=saver)


_graph = None
_saver = None


def get_graph():
    global _graph, _saver
    if _graph is None:
        _saver = SQLiteCheckpointSaver(CHECKPOINT_DB)
        _graph = build_review_graph(_saver)
    return _graph


def _save_checkpoint():
    if _saver is not None: _saver._save()


def _view(thread_id: str):
    graph = get_graph(); cfg = {"configurable": {"thread_id": thread_id}}; state = graph.get_state(cfg)
    if not state.values: raise KeyError(thread_id)
    return {"thread_id": thread_id, "status": state.values.get("status"), "values": dict(state.values),
            "next": list(state.next), "is_interrupted": bool(state.interrupts),
            "interrupt": state.interrupts[0].value if state.interrupts else None}


def start_review(topic: str, draft: str | None = None, task_id: str | None = None) -> dict:
    thread_id = secrets.token_hex(16); cfg = {"configurable": {"thread_id": thread_id}}
    get_graph().invoke({"topic": topic, "task_id": task_id or "", "draft": draft or f"{topic} 的研报草稿", "status": "new", "decision": "", "feedback": "", "round": 0}, cfg)
    _save_checkpoint()
    return _view(thread_id)


def get_review(thread_id: str) -> dict:
    return _view(thread_id)


def resume_review(thread_id: str, answer: dict) -> dict:
    graph = get_graph(); cfg = {"configurable": {"thread_id": thread_id}}
    graph.invoke(Command(resume=answer), cfg)
    _save_checkpoint()
    return _view(thread_id)
