"""研究规划和工作流调用。"""

from backend.clients.deepseek_client import MODEL, build_messages, generate_plan
from backend.service.workflows.research_workflow import workflow


def plan(topic: str, confirm_cost: bool):
    if not confirm_cost:
        return {"preview": True, "model": MODEL, "messages": build_messages(topic)}

    result = generate_plan(topic)
    return {"preview": False, "topic": topic, **result}


async def run(inputs: dict):
    # 最长正常路径为 9 步，另设总步数保护，防止以后改图时意外循环。
    state = await workflow.ainvoke(inputs, config={"recursion_limit": 12})
    return {
        "mode": state["mode"],
        "topic": state["topic"],
        "questions": state["questions"],
        "rounds": state["rounds"],
        "steps": state["steps"],
        **state["result"],
    }


async def run_step(inputs: dict, *, include_topic: bool = False):
    state = await workflow.ainvoke(inputs)
    topic = {"topic": state["topic"]} if include_topic else {}
    return {**topic, "steps": state["steps"], **state["result"]}
