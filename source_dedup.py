"""对校验通过的网页线索去重，保留原网址和关联问题。"""

from urllib.parse import urlsplit


def page_key(url: str) -> tuple:
    """只生成用于比较的标识，不改写返回给用户的网址。"""
    parts = urlsplit(url)
    parameters = []
    for parameter in parts.query.split("&"):
        name = parameter.partition("=")[0].lower()
        if not parameter or name.startswith("utm_") or name in {"gclid", "fbclid"}:
            continue
        parameters.append(parameter)

    # 参数名排序，重复参数的先后顺序保留。保留用片段切换页面的前端路由。
    parameters.sort(key=lambda pair: pair.partition("=")[0])
    route = parts.fragment if parts.fragment.startswith(("/", "!")) else ""
    return parts.scheme, parts.netloc.lower(), parts.path or "/", tuple(parameters), route


def merge_sources(groups: list[dict]) -> list[dict]:
    """按首次出现顺序汇总。分数更高时替换展示条目，所有原始片段留在问题分组里。"""
    pages = {}
    for group in groups:
        question = group["question"]
        for row in group["results"]:
            key = page_key(row["url"])
            if key not in pages:
                pages[key] = {**row, "questions": []}
            page = pages[key]
            if question not in page["questions"]:
                page["questions"].append(question)
            if row["score"] is not None and (page["score"] is None or row["score"] > page["score"]):
                page.update(row)
    return list(pages.values())
