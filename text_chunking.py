"""第十一步：只清洗副本，按页分块，把表格和图题留给独立的处理规则。"""

import re
from itertools import groupby

from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_SIZE = 400
DEFAULT_OVERLAP = 40
HEADINGS = {"doc_title", "title", "section_title"}


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00\u200b\ufeff]", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_blocks(document: dict) -> list[dict]:
    cleaned = []
    section = ""
    for number, block in enumerate(document["blocks"], start=1):
        kind = block["type"]
        if kind in {"header", "footer", "page_number"}:
            continue

        raw = block.get("content", "")
        # 表格内的空格、换行和分隔符可能有结构含义。
        text = raw.strip() if kind == "table" else clean_text(raw)
        page = block["page"]
        page_label = re.sub(r"[\s*]", "", text)
        if kind == "text" and page_label in {
            f"{page}/{document['page_count']}", f"第{page}页", f"第{page}页共{document['page_count']}页"
        }:
            continue

        captions = [clean_text(c) for c in block.get("captions", []) if c.strip()]
        if not text and not captions:
            continue
        if kind in HEADINGS:
            section = text
        cleaned.append({**block, "content": text, "captions": captions,
                        "block_number": number, "section": section})
    return cleaned


def table_parts(block: dict, size: int) -> list[str]:
    """短表整体保留。长表只在完整数据行之间切分，每一段都带表题和列名。"""
    body = block["content"]
    caption = "\n".join(block["captions"])
    full = "\n".join(filter(None, (caption, body)))
    lines = body.splitlines()
    if len(full) <= size or len(lines) < 3:
        return [full]
    cells = lines[1].strip().strip("|").split("|")
    if not (all(line.strip().startswith("|") and line.strip().endswith("|") for line in lines)
            and all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in cells)):
        return [full]  # 不猜测复杂表格的行列，保留整表并在结果中标注超长。

    header = "\n".join(filter(None, (caption, *lines[:2])))
    parts = []
    current = header
    for row in lines[2:]:
        if current != header and len(current) + len(row) + 1 > size:
            parts.append(current)
            current = header
        current += "\n" + row
    parts.append(current)
    return parts


def text_parts(group: list[dict], splitter: RecursiveCharacterTextSplitter):
    """记录正文片段覆盖的原始内容块编号，从 1 开始，可回查 document.blocks。"""
    paragraphs = []
    spans = []
    offset = 0
    for block in group:
        text = block["content"]
        paragraphs.append(text)
        spans.append((offset, offset + len(text), block["block_number"]))
        offset += len(text) + 2  # 相邻段落之间补两个换行
    body = "\n\n".join(paragraphs)
    for part in splitter.create_documents([body]):
        start = part.metadata["start_index"]
        end = start + len(part.page_content)
        numbers = [n for left, right, n in spans if left < end and right > start]
        yield part.page_content, numbers


def split_blocks(blocks: list[dict], document: dict, size: int, overlap: int) -> list[dict]:
    if not 64 <= size <= 2000 or not 0 <= overlap <= size // 2:
        raise ValueError("块大小应为 64 到 2000 字符，重叠长度不能超过块大小的一半")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, add_start_index=True, keep_separator="end",
        separators=["\n\n", "\n", "。", "！", "？", "；", ". ", "，", " ", ""],
    )

    def group_key(block):
        # 只有同页、同标题下的相邻正文可以一起切。表格和插图独立成组。
        if block["type"] in HEADINGS or block["type"] == "text":
            return block["page"], block["section"], "text"
        return block["page"], block["section"], block["block_number"]

    chunks = []
    for key, adjacent in groupby(blocks, key=group_key):
        group = list(adjacent)
        first = group[0]
        kind = "text" if key[2] == "text" else first["type"]
        if kind == "table":
            parts = [(s, [first["block_number"]]) for s in table_parts(first, size)]
        elif kind == "image":
            description = "\n".join(filter(None, [*first["captions"], first["content"]]))
            parts = [(description, [first["block_number"]])]
        else:
            parts = text_parts(group, splitter)

        for text, numbers in parts:
            chunks.append({
                "chunk_id": f"{document['document_id']}-{len(chunks) + 1:04d}",
                "document_id": document["document_id"],
                "source": document["source"],
                "page": first["page"],
                "section": first["section"],
                "block_numbers": numbers,
                "type": kind,
                "text": text,
                "length": len(text),
                "oversized": len(text) > size,
                "image_url": first.get("image_url"),
                "footnotes": first.get("footnotes", []),
            })
    return chunks
