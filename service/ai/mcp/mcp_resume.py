# service/ai/mcp/mcp_resume.py
"""MCP 简历匹配助手：接入本项目自建的本地 MCP Server（mcp_servers/resume_matcher/server.py），
该子进程由 app/factory.py 的 lifespan 在应用启动时拉起（默认端口 8013）。

配置（环境变量）：
- MCP_RESUME_URL: 本地 MCP Server 地址，默认 http://127.0.0.1:8013/mcp

注意：resume_match 工具需要 base64 编码的简历 PDF，聊天框场景下用户很少直接贴 base64，
这个集成主要用于演示接入效果；完整的"上传简历 PDF → 匹配分析"交互建议用
service/ai/showcase/resume_matcher.py 的 HTTP 接口（文件上传体验更好）。
"""
from __future__ import annotations

import os

from service.ai.mcp._local_mcp_common import LocalMcpClient, build_api_views

MCP_RESUME_URL = os.getenv("MCP_RESUME_URL", "http://127.0.0.1:8013/mcp").strip()

_client = LocalMcpClient(
    server_key="resume",
    name="简历匹配助手",
    description="接入本地简历匹配 MCP Server，分析简历 PDF 与职位描述的匹配程度。",
    system_message=(
        "你是简历匹配助手，已接入简历匹配 MCP 服务。"
        "该服务提供 resume_match 工具，需要 base64 编码的简历 PDF 和职位描述文本，"
        "返回匹配分、优势、差距和改进建议。如果用户没有提供简历内容，说明需要先提供简历 PDF 才能分析。"
    ),
    mcp_url=MCP_RESUME_URL,
)

mcp_resume_info_api, mcp_resume_chat_api, mcp_resume_chat_stream_api = build_api_views(_client)
