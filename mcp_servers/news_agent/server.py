#!/usr/bin/env python3
"""独立 MCP Server 原型：AI 新闻摘要（RSS 抓取 → LLM 摘要）。

从 service/ai/showcase/news_agent.py 拆出，去掉了对 FastAPI / 项目内部
config.ai、service.ai._dashscope_common 的依赖，直接用 OpenAI SDK 以兼容模式连
DashScope。RSS 源列表、时间窗口过滤、摘要 prompt 均保持不变。

环境变量：
  DASHSCOPE_API_KEY  必需，DashScope（百炼）API Key
  DASHSCOPE_MODEL     可选，摘要用的模型，默认使用 DEFAULT_CHAT_MODEL 或 qwen-plus

启动：
  python server.py                     # stdio，供 Claude Desktop / mcp dev 等本地客户端使用
  python server.py --http --port 8000  # streamable-http，供远程 MCP 客户端使用
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone

from mcp.server.fastmcp import FastMCP
from openai import OpenAI

mcp = FastMCP("news-agent")

_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_MODEL = os.environ.get("DASHSCOPE_MODEL", os.environ.get("DEFAULT_CHAT_MODEL", "qwen-plus"))

_client: OpenAI | None = None

RSS_SOURCES = [
    {"name": "Hacker News", "url": "https://hnrss.org/frontpage"},
    {"name": "MIT Tech Review", "url": "https://www.technologyreview.com/feed/"},
    {"name": "The Verge", "url": "https://www.theverge.com/rss/index.xml"},
    {"name": "VentureBeat AI", "url": "https://venturebeat.com/category/ai/feed/"},
    {"name": "36kr AI", "url": "https://36kr.com/feed"},
]

_24H = timedelta(hours=24)


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("缺少 DASHSCOPE_API_KEY 环境变量")
        _client = OpenAI(api_key=api_key, base_url=_DASHSCOPE_BASE_URL, timeout=60.0)
    return _client


def _fetch_feed(source: dict) -> list[dict]:
    import feedparser

    feed = feedparser.parse(source["url"])
    now = datetime.now(timezone.utc)
    articles = []
    for entry in feed.entries[:10]:
        published = None
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
        elif hasattr(entry, "updated_parsed") and entry.updated_parsed:
            published = datetime(*entry.updated_parsed[:6], tzinfo=timezone.utc)
        # 宽松过滤：没有时间戳也收录
        if published and (now - published) > _24H * 3:
            continue
        articles.append(
            {
                "title": getattr(entry, "title", ""),
                "url": getattr(entry, "link", ""),
                "source": source["name"],
                "published_at": published.isoformat() if published else "",
                "summary": "",
            }
        )
    return articles


def _summarize_article(title: str, url: str) -> str:
    prompt = f"请用50字以内的中文概括以下文章的主要内容。只输出摘要，不要解释。\n文章标题：{title}\n文章链接：{url}"
    try:
        resp = _get_client().chat.completions.create(
            model=_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=100,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        return title


async def _fetch_all_articles(limit: int) -> list[dict]:
    feeds = await asyncio.gather(
        *[asyncio.to_thread(_fetch_feed, s) for s in RSS_SOURCES],
        return_exceptions=True,
    )
    all_articles: list[dict] = []
    for result in feeds:
        if isinstance(result, list):
            all_articles.extend(result)
    return all_articles[:limit]


@mcp.tool()
async def fetch_articles() -> list[dict]:
    """并发抓取所有 RSS 源（Hacker News / MIT Tech Review / The Verge / VentureBeat AI / 36kr AI）
    最近 3 天内的文章，每篇文章用 LLM 生成 50 字以内中文摘要，最多返回 30 篇。"""
    all_articles = await _fetch_all_articles(30)
    summaries = await asyncio.gather(
        *[asyncio.to_thread(_summarize_article, a["title"], a["url"]) for a in all_articles],
        return_exceptions=True,
    )
    for i, s in enumerate(summaries):
        if isinstance(s, str):
            all_articles[i]["summary"] = s
    return all_articles


@mcp.tool()
async def news_summary() -> dict:
    """抓取各 RSS 源最新标题，生成一段 200 字以内的"今日科技/AI 要闻总结"。"""
    all_articles = await _fetch_all_articles(20)
    if not all_articles:
        return {
            "summary": "暂无最新新闻",
            "article_count": 0,
            "generated_at": datetime.now().isoformat(),
        }

    titles = "\n".join(f"- {a['title']} ({a['source']})" for a in all_articles)
    prompt = (
        "以下是今日科技/AI 领域的最新新闻标题，请用200字以内的中文生成今日要闻总结，突出最重要的趋势和事件。\n\n"
        f"{titles}\n\n今日要闻总结："
    )
    resp = _get_client().chat.completions.create(
        model=_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
        max_tokens=300,
    )
    summary = (resp.choices[0].message.content or "").strip()

    return {
        "summary": summary,
        "article_count": len(all_articles),
        "generated_at": datetime.now().isoformat(),
    }


if __name__ == "__main__":
    if "--http" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000
        mcp.settings.port = port
        mcp.run(transport="streamable-http")
    else:
        mcp.run()
