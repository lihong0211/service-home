# service/ai/mcp/mcp_proxy.py
"""公网 MCP 反向代理：把本地 mcp_servers/*/server.py 的 streamable-http 端点原样转发到
公网路径（https://home.doctor-dog.com/mcp/{service}），外部 MCP 客户端只需要在自己的
mcpServers 配置里填一个 url，不需要克隆代码、不需要本地装 Python 依赖、不需要拿到
TUSHARE_TOKEN/DASHSCOPE_API_KEY——这些 key 只在服务端持有。

mcp_servers/*/server.py 在 app/factory.py 的 lifespan 里已经以 streamable-http 方式
监听在 127.0.0.1:8010~8014，这里只做字节级转发（方法/请求头/请求体/响应头/响应体），
不解析 MCP 协议本身：streamable-http 的响应可能是一次性 JSON，也可能是 SSE 流
（text/event-stream，服务端边生成边推送），必须原样透传、不能整体读完再转发，否则
外部客户端会一直等不到增量事件、甚至判定连接已死。
"""
from __future__ import annotations

import httpx
from fastapi import Request
from fastapi.responses import StreamingResponse

# 公网路径 -> 本地 mcp_servers/*/server.py 的 streamable-http 端口
_SERVICE_PORTS = {
    "stock-analysis": 8010,
    "web-scraper": 8011,
    "data-analysis": 8012,
    "resume-matcher": 8013,
    "news-agent": 8014,
}

# hop-by-hop 头不能转发（RFC 7230 §6.1）：content-length/host 由 httpx 按新请求体重新计算，
# 其余几个是连接级别的语义，跨代理转发没有意义，留着反而可能和 ASGI 服务器自己加的头冲突。
_HOP_BY_HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "content-length", "host",
}

# 单例长连接 client：streamable-http 的 SSE 响应可能持续较久，不设读超时（None），
# 只给连接阶段留 10s，避免内部 MCP Server 没起来时请求无限挂起。
_client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))


def _filtered_headers(raw_headers) -> dict:
    return {k: v for k, v in raw_headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS}


async def mcp_public_proxy_api(request: Request, service: str):
    """GET/POST/DELETE /mcp/{service} —— 透明代理到内部 streamable-http MCP Server。"""
    port = _SERVICE_PORTS.get(service)
    if port is None:
        return ({"code": 404, "msg": f"未知的 MCP 服务: {service}，可选: {', '.join(_SERVICE_PORTS)}"}, 404)

    target_url = f"http://127.0.0.1:{port}/mcp"
    body = await request.body()
    proxied_req = _client.build_request(
        request.method,
        target_url,
        headers=_filtered_headers(request.headers),
        content=body,
    )

    try:
        upstream = await _client.send(proxied_req, stream=True)
    except httpx.ConnectError:
        return ({"code": 502, "msg": f"MCP 服务 {service} 当前不可用，请稍后重试"}, 502)

    async def iter_upstream_body():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()

    return StreamingResponse(
        iter_upstream_body(),
        status_code=upstream.status_code,
        headers=_filtered_headers(upstream.headers),
        media_type=upstream.headers.get("content-type"),
    )
