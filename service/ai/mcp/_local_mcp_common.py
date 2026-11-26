# service/ai/mcp/_local_mcp_common.py
"""共享逻辑：接入"本进程内自建"的 streamable-http MCP Server（mcp_servers/*/server.py）
的 qwen_agent 客户端封装。

mcp_gaode.py / mcp_ppt.py / mcp_weather.py 各自接入的是外部（DashScope 市场 / 第三方）
MCP 服务，Assistant 初始化 + chat/chat-stream 样板代码高度相似但各自独立成文件。
这里新增的 5 个本地 MCP 集成（stock/scraper/data_analysis/resume/news）指向的都是本项目
自己在 app/factory.py 启动的子进程 MCP Server，除了 URL、system_message、展示文案外
没有任何差异，所以抽成一个共享类，每个 mcp_*.py 文件只需要实例化 + 包一层 FastAPI 视图。
"""
from __future__ import annotations

import json
from typing import Any, Callable, Iterator, List, Optional, Tuple

import anyio.to_thread
from fastapi import Request
from fastapi.responses import StreamingResponse
from qwen_agent.agents import Assistant

from utils.http_body import read_json_optional

_SENTINEL = object()


async def _iter_sync_stream(stream: Iterator[str]):
    """把同步生成器逐个 next() 挪到线程池执行，避免阻塞事件循环（同 mixture_agents.py 的 _iter_sync_stream）。

    LocalMcpClient 的 Assistant.run() 是同步 SDK（qwen_agent），首次调用还会做一次 MCP
    handshake（真实网络 IO）。这几个本地 MCP 集成同时挂在同一个 uvicorn worker 上，
    如果直接在协程里同步调用，一个慢请求（甚至是外部 MCP 服务偶发超时）会把整个 worker
    的事件循环卡死，连 /ping 都没法响应——这不是假设，是联调时真实复现过的问题。
    """
    it = iter(stream)
    while True:
        chunk = await anyio.to_thread.run_sync(next, it, _SENTINEL)
        if chunk is _SENTINEL:
            return
        yield chunk

ROLE = "role"
CONTENT = "content"
NAME = "name"
ASSISTANT = "assistant"
USER = "user"


def _message_to_dict(msg: Any) -> dict:
    if isinstance(msg, dict):
        role = msg.get(ROLE, "")
        content = msg.get(CONTENT, "")
        name = msg.get(NAME)
        fn_call = msg.get("function_call")
    else:
        role = getattr(msg, ROLE, "")
        content = getattr(msg, CONTENT, "")
        name = getattr(msg, NAME, None)
        fn_call = getattr(msg, "function_call", None)
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict):
                text_parts.append(item.get("text", ""))
            elif hasattr(item, "text"):
                text_parts.append(item.text or "")
            else:
                text_parts.append(str(item))
        content = " ".join(text_parts)
    if content is None:
        content = ""
    out = {ROLE: role, CONTENT: content}
    if name:
        out[NAME] = name
    if fn_call:
        if hasattr(fn_call, "name"):
            out["function_call"] = {"name": fn_call.name, "arguments": getattr(fn_call, "arguments", "{}")}
        else:
            out["function_call"] = fn_call if isinstance(fn_call, dict) else {"name": "", "arguments": "{}"}
    return out


class LocalMcpClient:
    """包装一个指向本地 streamable-http MCP Server 的 qwen_agent Assistant。"""

    def __init__(self, *, server_key: str, name: str, description: str, system_message: str, mcp_url: str):
        self._server_key = server_key
        self._name = name
        self._description = description
        self._system_message = system_message
        self._mcp_url = mcp_url
        self._bot: Optional[Any] = None

    def _build_mcp_config(self) -> dict:
        return {
            "mcpServers": {
                self._server_key: {
                    "type": "streamable-http",
                    "url": self._mcp_url,
                    "sse_read_timeout": 120,
                }
            }
        }

    def _get_bot(self) -> Any:
        if self._bot is None:
            llm_cfg = {"model": "qwen-max", "timeout": 60, "retry_count": 5}
            self._bot = Assistant(
                llm=llm_cfg,
                name=self._name,
                description=self._description,
                system_message=self._system_message,
                function_list=[self._build_mcp_config()],
            )
        return self._bot

    def get_info(self) -> dict:
        try:
            bot = self._get_bot()
            plugins = list(bot.function_map.keys()) if getattr(bot, "function_map", None) else []
            return {
                "name": self._name,
                "description": self._description,
                "plugins": plugins,
                "mcp_server": self._server_key,
            }
        except Exception as e:
            return {
                "name": self._name,
                "description": self._description,
                "plugins": [],
                "mcp_server": None,
                "config_required": True,
                "config_hint": str(e),
            }

    def run_chat_stream(self, messages: List[dict]) -> Iterator[str]:
        def send(obj: dict) -> str:
            return json.dumps(obj, ensure_ascii=False) + "\n"

        try:
            bot = self._get_bot()
        except Exception as e:
            yield send({"event": "error", "data": {"message": str(e)}})
            return

        run_messages = [dict(m) for m in messages]
        try:
            for response in bot.run(run_messages):
                if not response:
                    continue
                current_messages = [_message_to_dict(m) for m in response]
                yield send({"event": "step", "data": current_messages})
        except Exception as e:
            yield send({"event": "error", "data": {"message": str(e)}})

    def run_chat(self, messages: List[dict]) -> dict:
        try:
            bot = self._get_bot()
        except Exception as e:
            return {"error": str(e), "reply_messages": [], "steps": [], "history": [], "final_answer": ""}

        run_messages = [dict(m) for m in messages]
        steps = []
        final_answer = ""
        history: List[dict] = []
        try:
            for response in bot.run(run_messages):
                if not response:
                    continue
                current = [_message_to_dict(m) for m in response]
                steps.append({"type": "step", "data": current})
                history = current
            for msg in reversed(history or []):
                if msg.get(ROLE) == ASSISTANT and msg.get(CONTENT):
                    final_answer = (msg.get(CONTENT) or "").strip()
                    break
        except Exception as e:
            return {"error": str(e), "reply_messages": [], "steps": steps, "history": history, "final_answer": final_answer}

        reply_messages = [m for m in history if m.get(ROLE) in (ASSISTANT, USER)]
        return {"reply_messages": reply_messages, "steps": steps, "history": history, "final_answer": final_answer}


def build_api_views(client: LocalMcpClient) -> Tuple[Callable, Callable, Callable]:
    """为一个 LocalMcpClient 生成 info/chat/chat-stream 三个 FastAPI 视图函数，
    行为与 mcp_weather.py 等既有集成的对应接口完全一致（同样的 {code, msg, data} 包装）。
    """

    async def info_api(request: Request):
        try:
            data = await anyio.to_thread.run_sync(client.get_info)
            return {"code": 0, "msg": "ok", "data": data}
        except Exception as e:
            return ({"code": 500, "msg": str(e), "data": None}, 500)

    async def chat_api(request: Request):
        body = (await read_json_optional(request)) or {}
        messages = body.get("messages", [])
        if not messages:
            return ({"code": 400, "msg": "请提供 messages", "data": None}, 400)
        try:
            out = await anyio.to_thread.run_sync(client.run_chat, messages)
            if out.get("error"):
                return ({"code": 500, "msg": out["error"], "data": out}, 500)
            return {"code": 0, "msg": "ok", "data": out}
        except Exception as e:
            return ({"code": 500, "msg": str(e), "data": None}, 500)

    async def chat_stream_api(request: Request):
        body = (await read_json_optional(request)) or {}
        messages = body.get("messages", [])
        if not messages:
            return ({"code": 400, "msg": "请提供 messages", "data": None}, 400)
        try:
            return StreamingResponse(
                _iter_sync_stream(client.run_chat_stream(messages)),
                media_type="application/x-ndjson",
                headers={"X-Accel-Buffering": "no"},
            )
        except Exception as e:
            return ({"code": 500, "msg": str(e), "data": None}, 500)

    return info_api, chat_api, chat_stream_api
