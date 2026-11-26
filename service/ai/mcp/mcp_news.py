# service/ai/mcp/mcp_news.py
"""MCP 新闻摘要助手：接入本项目自建的本地 MCP Server（mcp_servers/news_agent/server.py），
该子进程由 app/factory.py 的 lifespan 在应用启动时拉起（默认端口 8014）。

配置（环境变量）：
- MCP_NEWS_URL: 本地 MCP Server 地址，默认 http://127.0.0.1:8014/mcp
"""
from __future__ import annotations

import os

from service.ai.mcp._local_mcp_common import LocalMcpClient, build_api_views

MCP_NEWS_URL = os.getenv("MCP_NEWS_URL", "http://127.0.0.1:8014/mcp").strip()

_client = LocalMcpClient(
    server_key="news",
    name="新闻摘要助手",
    description="接入本地新闻摘要 MCP Server，抓取科技/AI 领域 RSS 源并生成今日要闻总结。",
    system_message=(
        "你是新闻摘要助手，已接入新闻摘要 MCP 服务。"
        "该服务提供两个工具：fetch_articles（抓取各 RSS 源最新文章并逐篇生成摘要）、"
        "news_summary（生成一段今日科技/AI 要闻总结）。根据用户需求选择合适的工具。"
    ),
    mcp_url=MCP_NEWS_URL,
)

mcp_news_info_api, mcp_news_chat_api, mcp_news_chat_stream_api = build_api_views(_client)
