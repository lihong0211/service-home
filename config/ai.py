"""AI 配置统一从项目 .env 读取；启动环境中的同名变量优先。"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"请在 .env 或启动环境中配置 {name}")
    return value


DASHSCOPE_BASE_URL = _required("DASHSCOPE_BASE_URL")
DEFAULT_CHAT_MODEL = _required("DEFAULT_CHAT_MODEL")
DEFAULT_EMBEDDING_MODEL = _required("DEFAULT_EMBEDDING_MODEL")
DEFAULT_RERANK_MODEL = _required("DEFAULT_RERANK_MODEL")


def dashscope_api_key() -> str:
    return os.getenv("DASHSCOPE_API_KEY", "")
