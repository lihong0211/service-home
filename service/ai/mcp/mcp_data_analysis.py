# service/ai/mcp/mcp_data_analysis.py
"""MCP 数据分析助手：接入本项目自建的本地 MCP Server（mcp_servers/data_analysis/server.py），
该子进程由 app/factory.py 的 lifespan 在应用启动时拉起（默认端口 8012）。

配置（环境变量）：
- MCP_DATA_ANALYSIS_URL: 本地 MCP Server 地址，默认 http://127.0.0.1:8012/mcp

注意：该 MCP Server 的 load_data 工具需要把文件内容以 base64 传入，普通聊天场景很少会
直接贴一段 base64，所以这个集成主要用于演示"模型自主调用已加载数据集做二次分析"的场景
（配合已知 session_id），完整的"上传文件 → 分析"流程建议直接用 service/ai/showcase/data_analysis.py
的 HTTP 接口（前端已有文件上传交互）。
"""
from __future__ import annotations

import os

from service.ai.mcp._local_mcp_common import LocalMcpClient, build_api_views

MCP_DATA_ANALYSIS_URL = os.getenv("MCP_DATA_ANALYSIS_URL", "http://127.0.0.1:8012/mcp").strip()

_client = LocalMcpClient(
    server_key="data_analysis",
    name="数据分析助手",
    description="接入本地数据分析 MCP Server，支持加载 CSV/Excel 数据并用自然语言转 SQL 查询。",
    system_message=(
        "你是数据分析助手，已接入数据分析 MCP 服务。"
        "该服务提供两个工具：load_data（加载 base64 编码的 CSV/Excel 文件，返回 session_id）、"
        "query_data（用 session_id + 自然语言问题生成并执行 SQL）。"
        "如果用户没有提供数据或 session_id，说明需要先提供数据文件才能分析。"
    ),
    mcp_url=MCP_DATA_ANALYSIS_URL,
)

mcp_data_analysis_info_api, mcp_data_analysis_chat_api, mcp_data_analysis_chat_stream_api = build_api_views(_client)
