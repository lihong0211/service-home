# service/ai/mcp/mcp_scraper.py
"""MCP 网页提取助手：接入本项目自建的本地 MCP Server（mcp_servers/web_scraper/server.py），
该子进程由 app/factory.py 的 lifespan 在应用启动时拉起（默认端口 8011）。

配置（环境变量）：
- MCP_SCRAPER_URL: 本地 MCP Server 地址，默认 http://127.0.0.1:8011/mcp
"""
from __future__ import annotations

import os

from service.ai.mcp._local_mcp_common import LocalMcpClient, build_api_views

MCP_SCRAPER_URL = os.getenv("MCP_SCRAPER_URL", "http://127.0.0.1:8011/mcp").strip()

_client = LocalMcpClient(
    server_key="scraper",
    name="网页提取助手",
    description="接入本地网页智能提取 MCP Server，抓取网页正文并按需要的字段结构化提取信息。",
    system_message=(
        "你是网页智能提取助手，已接入网页抓取 MCP 服务。"
        "当用户给出一个 URL 时，调用工具抓取网页正文并提取结构化信息；"
        "如果用户说明了想要的字段，就按用户要求的 schema 提取，否则用默认字段（标题/摘要/关键词/主题）。"
        "用清晰的中文呈现提取结果。"
    ),
    mcp_url=MCP_SCRAPER_URL,
)

mcp_scraper_info_api, mcp_scraper_chat_api, mcp_scraper_chat_stream_api = build_api_views(_client)
