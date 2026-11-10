"""mode=all：三路检索一起跑，合并、去重、rerank（docs/kg-movie 步骤 4.3）。

课程里三路结果是分开输出的；这里把它们合成一份材料交给 Coze：
  - 事实类（Cypher 查询结果、Local 的事实句子、Global 的要点）放在一起 rerank，取前 TOP_ITEMS 条
  - 社区摘要（Local 带出来的）单独 rerank，取前 TOP_COMMUNITIES 段：一段摘要比一句事实长得多，混在一起分数不可比
每条结果都带 source，标明来自哪一路，方便排查和在文章里对比。

Coze 工作流 B 为了在流程里展示三路结果，是分三个 HTTP 节点调 mode=cypher/local/global，
再把三路结果交给 /ai/kg/merge，走的是同一个 merge_results。
"""
import asyncio

from service.ai.kg.global_search import global_search
from service.ai.kg.local_search import _rerank, local_search
from service.ai.kg.text2cypher import text2cypher

TOP_ITEMS = 30
TOP_COMMUNITIES = 3


def _row_text(row: dict) -> str:
    """Cypher 查询的一行结果 → 一句话，如 "m.name：星际穿越；m.rating：9.4"。"""
    return "；".join(f"{k}：{v}" for k, v in row.items())


async def merge_results(question: str, cypher, local, glob) -> dict:
    """把三路结果合并成一份：合并 → 按文本去重 → rerank。

    all_search 在后端内部调用它；Coze 分三路调用时，通过 /ai/kg/merge 调用它（三路结果在 Coze 里可见）。
    某一路是 Exception 或 None 时当作这一路失败，不影响其他两路。
    """
    errors, items = {}, []
    for name, r in (("cypher", cypher), ("local", local), ("global", glob)):
        if not isinstance(r, dict):
            errors[name] = repr(r)[:200]
        elif r.get("error"):
            errors[name] = r["error"]
    if isinstance(cypher, dict):
        items += [{"source": "cypher", "text": _row_text(row)} for row in cypher.get("rows", [])]
    if isinstance(local, dict):
        items += [{"source": "local", "text": f["text"]} for f in local.get("facts", [])]
    if isinstance(glob, dict):
        items += [{"source": "global", "text": p["text"]} for p in glob.get("points", [])]
    communities = local.get("communities", []) if isinstance(local, dict) else []

    # 去重：同样的文本只留第一条
    unique_items = {}
    for item in items:
        unique_items.setdefault(item["text"], item)
    items = list(unique_items.values())
    # rerank 用 Local 已经做过实体对齐的问题（又名换成正式名），没有就用原问题
    query = local.get("rerank_query", question) if isinstance(local, dict) else question
    items_ranked, comms_ranked = await asyncio.gather(
        asyncio.to_thread(_rerank, query, items, TOP_ITEMS),
        asyncio.to_thread(_rerank, query, [{**c, "text": f"{c['title']}\n{c['summary']}"} for c in communities],
                          TOP_COMMUNITIES),
    )
    return {
        "cypher": cypher.get("cypher") if isinstance(cypher, dict) else None,
        "seeds": local.get("seeds", []) if isinstance(local, dict) else [],
        "items": items_ranked,
        "communities": [{k: c[k] for k in ("key", "level", "title", "summary", "score")} for c in comms_ranked],
        "sources": {s: sum(1 for it in items_ranked if it["source"] == s) for s in ("cypher", "local", "global")},
        "errors": errors,
        "error": None if items_ranked or comms_ranked else "三路都没有检索到内容",
    }


async def all_search(driver, question: str) -> dict:
    # 三路并发跑，一路出错不影响其他两路
    cypher, local, glob = await asyncio.gather(
        text2cypher(driver, question), local_search(driver, question), global_search(driver, question),
        return_exceptions=True,
    )
    return await merge_results(question, cypher, local, glob)
