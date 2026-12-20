"""第八步：每个问题只发一次基础搜索，保留可回查的网页线索。"""

import asyncio
import os
from pathlib import Path

import httpx
from dotenv import dotenv_values
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError
from tavily import AsyncTavilyClient, errors

import usage_ledger

ENV_FILE = Path(__file__).with_name(".env")
MAX_RESULTS = 3


class Source(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, strict=True)

    title: str = Field(min_length=1)
    url: HttpUrl
    content: str = Field(min_length=1)
    score: float | None = Field(default=None, ge=0, le=1)


def read_search_key() -> str:
    key = os.getenv("TAVILY_API_KEY") or dotenv_values(ENV_FILE).get("TAVILY_API_KEY")
    return (key or "").strip()


async def search_one(client: AsyncTavilyClient, question: str) -> list[dict]:
    try:
        reply = await client.search(
            query=question,
            search_depth="basic",
            auto_parameters=False,
            max_results=MAX_RESULTS,
            include_answer=False,
            include_raw_content=False,
            timeout=15,
        )
    except (errors.TimeoutError, httpx.TimeoutException):
        raise HTTPException(504, "Tavily 搜索超时，未自动重试，请先核对用量。") from None
    except errors.TavilyKeylessLimitError:
        raise HTTPException(502, "Tavily 免密钥搜索已达限制，请稍后再试或配置密钥。") from None
    except errors.UsageLimitExceededError:
        raise HTTPException(502, "Tavily 已达请求频率或额度限制，请核对用量。") from None
    except (errors.InvalidAPIKeyError, errors.ForbiddenError):
        raise HTTPException(502, "Tavily 拒绝请求，请检查密钥、权限和额度。") from None
    except errors.BadRequestError:
        raise HTTPException(502, "Tavily 未接受搜索问题，请检查问题内容和长度。") from None
    except (httpx.HTTPError, ValueError, AttributeError, TypeError):
        raise HTTPException(502, "Tavily 搜索失败，未自动重试，请先核对用量。") from None

    rows = reply.get("results") if isinstance(reply, dict) else None
    if not isinstance(rows, list):
        raise HTTPException(502, "Tavily 返回的搜索结果格式异常。")

    sources = []
    for row in rows[:MAX_RESULTS]:
        try:
            source = Source.model_validate(row)
        except ValidationError:
            continue
        sources.append(source.model_dump(mode="json"))
    if rows and not sources:
        raise HTTPException(502, "Tavily 返回的条目缺少可用的标题、网页地址或片段。")
    return sources


async def search_questions(questions: list[str], concurrency: int = 2) -> list[dict]:
    """每批共用一个异步客户端，按提问顺序返回，失败后不再发出排队的请求。"""
    if not 1 <= concurrency <= 3:
        raise ValueError("每批并发数需在 1 到 3 之间")
    key = read_search_key()
    if key and (not key.isascii() or not key.isprintable() or " " in key):
        raise HTTPException(503, "Tavily 密钥格式有误，请检查本机配置。")

    slots = asyncio.Semaphore(concurrency)
    stopped = asyncio.Event()

    async with AsyncTavilyClient(api_key=key) as client:
        async def run_one(query: str):
            async with slots:
                if stopped.is_set():
                    return []
                try:
                    return await search_one(client, query)
                except HTTPException:
                    stopped.set()
                    raise

        # 等已发出的请求结束再关闭连接。gather 按提交顺序收集结果。
        results = await asyncio.gather(*(run_one(q) for q in questions), return_exceptions=True)

    groups = []
    for question, rows in zip(questions, results):
        if isinstance(rows, BaseException):
            raise rows
        groups.append({"question": question, "results": rows})
    return groups
