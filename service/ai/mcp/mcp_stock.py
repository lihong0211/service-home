# service/ai/mcp/mcp_stock.py
"""MCP 股票分析助手：接入本项目自建的本地 MCP Server（mcp_servers/stock_analysis/server.py），
该子进程由 app/factory.py 的 lifespan 在应用启动时拉起（默认端口 8010）。

配置（环境变量）：
- MCP_STOCK_URL: 本地 MCP Server 地址，默认 http://127.0.0.1:8010/mcp
"""
from __future__ import annotations

import os

from service.ai.mcp._local_mcp_common import LocalMcpClient, build_api_views

MCP_STOCK_URL = os.getenv("MCP_STOCK_URL", "http://127.0.0.1:8010/mcp").strip()

_client = LocalMcpClient(
    server_key="stock",
    name="股票分析助手",
    description="接入本地股票分析 MCP Server，支持 A 股搜索、历史行情查询、ARIMA 预测、布林带异常检测、Prophet 周期分解。",
    system_message=(
        "你是股票分析助手，已接入 A 股股票分析 MCP 服务。"
        "根据用户提问选择合适的工具（搜索股票代码、查询历史行情、ARIMA 预测、布林带检测、Prophet 周期分解），"
        "并用简洁易懂的中文总结分析结论。涉及具体数值时说明数据区间，并提醒用户这不构成投资建议。"
    ),
    mcp_url=MCP_STOCK_URL,
)

mcp_stock_info_api, mcp_stock_chat_api, mcp_stock_chat_stream_api = build_api_views(_client)
