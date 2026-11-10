"""电影知识图谱（docs/kg-movie）公共部分：Neo4j 驱动、Coze 调用鉴权。"""
import os
import secrets

from fastapi import Request
from neo4j import AsyncGraphDatabase

_driver = None


def get_driver():
    """懒加载 Neo4j 异步驱动，进程内复用。"""
    global _driver
    if _driver is None:
        _driver = AsyncGraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "")),
        )
    return _driver


def check_api_key(request: Request):
    """校验 X-API-Key；通过返回 None，否则返回 (body, 401)。"""
    expected = os.getenv("KG_API_KEY", "")
    got = request.headers.get("x-api-key", "")
    if not expected or not secrets.compare_digest(got, expected):
        return {"code": 401, "msg": "invalid api key"}, 401
    return None
