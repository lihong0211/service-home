"""POST /ai/kg/search：电影知识图谱检索入口（Coze 工作流 B 调用，docs/kg-movie 阶段 4）。

请求体：{"question": "诺兰导演的电影里评分最高的是哪部？", "mode": "cypher"}
mode：cypher（4.1）、local（4.2）、global / all（4.3），默认 all。

只负责"检索"，返回给 Coze 的是查到的材料，最终回答由 Coze 里的大模型生成。
"""
import json

from fastapi import Request

from service.ai.kg._common import check_api_key, get_driver
from service.ai.kg.all_search import all_search, merge_results
from service.ai.kg.global_search import global_search
from service.ai.kg.local_search import local_search
from service.ai.kg.text2cypher import text2cypher

# mode → 检索函数，签名都是 (driver, question) -> dict
MODES = {"cypher": text2cypher, "local": local_search, "global": global_search, "all": all_search}


async def kg_search_api(request: Request):
    denied = check_api_key(request)
    if denied:
        return denied
    body = await request.json()
    question = str(body.get("question", "")).strip()
    mode = str(body.get("mode", "all")).strip().lower()
    if not question:
        return {"code": 400, "msg": "question is required"}, 400
    if mode not in MODES:
        return {"code": 400, "msg": f"mode must be one of {sorted(MODES)}"}, 400

    result = await MODES[mode](get_driver(), question)
    return {"code": 0, "msg": "success", "data": {"mode": mode, "question": question, **result}}


def _result_data(raw):
    """Coze 传来的单路结果可能是：整个响应的 JSON 字符串 / 整个响应 dict / 其中的 data。统一取出 data。"""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if isinstance(raw, dict) and isinstance(raw.get("data"), dict):
        return raw["data"]
    return raw if isinstance(raw, dict) else None


async def kg_merge_api(request: Request):
    """POST /ai/kg/merge：把 Coze 分别调到的三路结果合并、去重、rerank（和 mode=all 同一套逻辑）。

    请求体：{"question": "...", "cypher": <mode=cypher 的响应>, "local": <...>, "global": <...>}
    """
    denied = check_api_key(request)
    if denied:
        return denied
    body = await request.json()
    question = str(body.get("question", "")).strip()
    if not question:
        return {"code": 400, "msg": "question is required"}, 400
    result = await merge_results(
        question, _result_data(body.get("cypher")), _result_data(body.get("local")), _result_data(body.get("global"))
    )
    return {"code": 0, "msg": "success", "data": {"mode": "merge", "question": question, **result}}
