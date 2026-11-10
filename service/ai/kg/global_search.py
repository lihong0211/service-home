"""Global Search：读一整层的社区摘要回答"全局"问题（docs/kg-movie 步骤 4.3）。

适合"统计年鉴"类的问题：这批电影里美国电影和中国电影各有什么风格。
这类问题没有具体的起点实体（Local 找不到种子），也写不成精确条件（Cypher 写不出"风格"）。

做法参照微软 GraphRAG 的 Global Search（map-reduce）：
  map：   顶层每个社区的摘要单独交给大模型："这段摘要里，和问题相关的要点是什么，各打几分"
  reduce：把所有社区的要点合在一起，去掉 0 分的，按分数排序取前 N 条
注意：GraphRAG 原版的 reduce 会直接生成最终回答；本项目后端只负责检索，最终回答交给 Coze。
"""
import asyncio
import json

from service.ai._dashscope_common import call_dashscope_text

MODEL = "qwen-plus"
LEVEL = None  # 读哪一层的摘要：None = 最顶层（社区最少、每段最概括）
CONCURRENCY = 8  # map 阶段同时调几个大模型
TOP_POINTS = 30  # reduce 后保留多少条要点
PER_COMMUNITY = 3  # 每个社区最多贡献几条：防止某一类社区（比如美国电影很多）把名额占满，挤掉另一类

MAP_SYSTEM = """你会收到一段电影社区的分析报告和一个用户问题。
请从报告里找出能帮助回答问题的要点，每条要点一句话，并给出 0~100 的相关分：
- 100：直接回答了问题；50：提供了有用的背景；0：和问题无关
- 问题常常涉及多个方面（比如"美国电影和中国电影"），报告**只要能回答其中一个方面就要提取**，
  不要因为报告只讲了一个方面就判为无关
- 只根据报告内容，不要用外部知识；要点里保留具体的电影名、国家、类型、年代
- **不要推断报告里没明确写出的具体事实**：报告只写了"横跨1990年代"，就不能说某部电影"1994年上映"；
  问题问的是具体年份、评分、人名，而报告里没有对应的明确信息时，输出空数组
- **要点的主语要忠于报告**：报告讲的是《阿甘正传》，就写"《阿甘正传》……"，
  不要套用问题的说法改写成"汤姆·汉克斯参演的电影……"——那会把一部电影的特点夸大成全部电影的特点
- 报告确实和问题的任何方面都无关时，才输出空数组

示例：问题是"日本电影和韩国电影各有什么特点"，报告只讲了几部日本动画。
正确做法：提取日本动画的特点（如 {"text": "日本电影以宫崎骏动画为代表，风格治愈奇幻", "score": 90}）。
错误做法：因为报告没讲韩国电影就输出空数组。

只输出 JSON，不要解释：{"points": [{"text": "...", "score": 80}]}"""


async def _map_one(community: dict, question: str, sem: asyncio.Semaphore) -> list[dict]:
    """map：一个社区摘要 → 若干条带分数的要点。失败（含内容审核拦截）就当这个社区没有要点。"""
    prompt = f"## 报告：{community['title']}\n{community['summary']}\n\n## 问题\n{question}"
    try:
        async with sem:
            text = await asyncio.to_thread(call_dashscope_text, prompt, MODEL, MAP_SYSTEM)
        text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        points = json.loads(text).get("points", [])
    except Exception as e:  # noqa: BLE001 - 单个社区失败不影响整体
        print(f"global map 失败 {community['key']}: {e!r}"[:200])
        return []
    return [
        {"text": str(p["text"]).strip(), "score": int(p.get("score", 0)), "community": community["title"]}
        for p in points if str(p.get("text", "")).strip()
    ]


async def global_search(driver, question: str) -> dict:
    # 顶层社区的摘要；上层只有 1 个子社区时摘要和子社区一样，DISTINCT 去重
    rec, _, _ = await driver.execute_query(
        """
        MATCH (c:Community) WITH max(c.level) AS top
        MATCH (c:Community) WHERE c.level = coalesce($level, top) AND c.summary IS NOT NULL
        RETURN c.key AS key, c.title AS title, c.summary AS summary
        """,
        level=LEVEL,
    )
    communities = list({r["summary"]: r.data() for r in rec}.values())
    sem = asyncio.Semaphore(CONCURRENCY)
    # map：所有社区并发处理
    results = await asyncio.gather(*[_map_one(c, question, sem) for c in communities])
    # reduce：每个社区先取自己分数最高的几条，再合并、去掉 0 分、按分数排序
    points = sorted(
        (p for ps in results for p in sorted(ps, key=lambda p: -p["score"])[:PER_COMMUNITY] if p["score"] > 0),
        key=lambda p: -p["score"],
    )
    return {
        "communities_read": len(communities),
        "communities_hit": len({p["community"] for p in points}),
        "points": points[:TOP_POINTS],
        "error": None if points else "顶层社区摘要里没有和问题相关的内容",
    }
