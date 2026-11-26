#!/usr/bin/env python3
"""独立 MCP Server 原型：网页智能提取。

从 service/ai/showcase/web_scraper.py 拆出，去掉了对 FastAPI /
项目内部 config.ai、service.ai._dashscope_common 的依赖，直接用 OpenAI SDK
以兼容模式连 DashScope，可独立部署给外部 MCP 客户端使用。抓取 + 结构化提取的
逻辑保持不变。

环境变量：
  DASHSCOPE_API_KEY  必需，DashScope（百炼）API Key
  DASHSCOPE_MODEL     可选，结构化提取用的模型，默认使用 DEFAULT_CHAT_MODEL 或 qwen-plus

启动：
  python server.py                     # stdio，供 Claude Desktop / mcp dev 等本地客户端使用
  python server.py --http --port 8000  # streamable-http，供远程 MCP 客户端使用
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

from mcp.server.fastmcp import FastMCP
from openai import OpenAI

mcp = FastMCP("web-scraper")

_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_MODEL = os.environ.get("DASHSCOPE_MODEL", os.environ.get("DEFAULT_CHAT_MODEL", "qwen-plus"))

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("缺少 DASHSCOPE_API_KEY 环境变量")
        _client = OpenAI(api_key=api_key, base_url=_DASHSCOPE_BASE_URL, timeout=60.0)
    return _client


def _scrape_url(url: str) -> dict:
    from newspaper import Article

    article = Article(url, language="zh")
    article.download()
    article.parse()

    return {
        "title": article.title or "",
        "text": article.text or "",
        "authors": article.authors or [],
        "publish_date": str(article.publish_date) if article.publish_date else "",
        "top_image": article.top_image or "",
    }


@mcp.tool()
async def scrape_and_extract(url: str, schema: dict[str, str] | None = None) -> dict:
    """抓取网页正文，并用 LLM 按 schema 提取结构化信息。

    schema 留空时默认提取 title/summary/keywords/main_topic；也可以传入
    {"字段名": "字段说明"} 自定义要提取的字段。
    """
    url = (url or "").strip()
    if not url:
        raise ValueError("url 不能为空")

    try:
        page = await asyncio.to_thread(_scrape_url, url)
    except Exception as e:
        raise RuntimeError(f"网页抓取失败: {e}") from e

    text = page["text"][:4000] if page["text"] else ""
    word_count = len(page["text"].split()) if page["text"] else 0

    if not schema:
        prompt = (
            "请从以下网页内容中提取结构化信息，以 JSON 格式返回，包含以下字段：\n"
            "title（标题）、summary（摘要100字）、keywords（关键词列表）、main_topic（主要主题）\n\n"
            f"网页内容：\n{text}\n\n只返回 JSON，不要其他内容："
        )
    else:
        schema_desc = "\n".join(f"- {k}: {v}" for k, v in schema.items())
        prompt = (
            f"请从以下网页内容中提取以下字段的信息，以 JSON 格式返回：\n{schema_desc}\n\n"
            f"网页内容：\n{text}\n\n只返回 JSON，不要其他内容："
        )

    resp = _get_client().chat.completions.create(
        model=_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=512,
    )
    raw = resp.choices[0].message.content or ""
    start = raw.find("{")
    end = raw.rfind("}") + 1
    extracted = json.loads(raw[start:end]) if start >= 0 and end > start else {"raw": raw}

    return {
        "url": url,
        "title": page["title"],
        "word_count": word_count,
        "extracted": extracted,
    }


if __name__ == "__main__":
    if "--http" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000
        mcp.settings.port = port
        mcp.run(transport="streamable-http")
    else:
        mcp.run()
