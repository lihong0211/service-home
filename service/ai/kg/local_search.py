"""Local Search：从问题里提到的实体出发，查它周围的事实 + 所在社区的摘要（docs/kg-movie 步骤 4.2）。

适合"查朋友圈"类的问题：《盗梦空间》的导演还拍过什么、汤姆·汉克斯的电影有什么共同点。

流程：
  1. 找种子实体：大模型从问题里抽出实体名 → 精确匹配（名字/英文名/原名/又名）→ 包含匹配 → 向量兜底
  2. 扩展：种子周围的电影（1 跳），种子是电影时再经过主创找到同主创的其他电影（2 跳）
  3. 事实：把这些电影的属性整理成"《盗梦空间》导演：克里斯托弗·诺兰"这样的句子
  4. 社区：种子所在的第 0 层社区，以及往上所有层的摘要
  5. rerank：事实和社区摘要分别按与问题的相关度重排，各取前几条
"""
import asyncio
import json

from service.ai._dashscope_common import call_dashscope_text
from service.ai.kg.vector import search as vector_search
from service.ai.rag.rag_enhance import rerank_documents

MODEL = "qwen-plus"
MAX_MOVIES = 30  # 扩展出来的电影最多取多少部（按评分高低），防止从"剧情"这种大节点出发时爆炸
TOP_FACTS = 30  # rerank 后保留多少条事实
TOP_COMMUNITIES = 3  # rerank 后保留多少段社区摘要
VECTOR_MIN_SCORE = 0.8  # 向量兜底的相似度门槛：实测真命中都在 0.83 以上，"月黑高飞"这种误命中在 0.70 左右

# 关系 → 事实句子里的中文说法
REL_TEXT = {
    "DIRECTED_BY": "导演", "WRITTEN_BY": "编剧", "STARRING": "主演", "HAS_GENRE": "类型",
    "PRODUCED_IN": "制片国家/地区", "IN_LANGUAGE": "语言", "RELEASED_IN": "上映年份", "HAS_TAG": "豆瓣标签",
    "HAS_THEME": "主题", "SET_IN": "故事发生地", "NOMINATED_FOR": "提名", "WON_AWARD": "获奖",
}
# 2 跳只经过这些"主创"关系：经过类型、国家这类大节点会把半个图都带进来
CREW_RELS = ["DIRECTED_BY", "WRITTEN_BY", "STARRING"]

EXTRACT_SYSTEM = """从用户关于电影的问题里，抽出可能是知识图谱中实体的名称：电影名、人名、类型、国家地区、主题、地点、奖项。
保持用户原文的写法，不要翻译、不要补全（用户说"诺兰"就输出"诺兰"）。
只输出 JSON 数组，如 ["盗梦空间", "诺兰"]；没有就输出 []。"""


async def _extract_names(question: str) -> list[str]:
    text = await asyncio.to_thread(call_dashscope_text, question, MODEL, EXTRACT_SYSTEM)
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        names = json.loads(text)
    except json.JSONDecodeError:
        return []
    return [str(n).strip().strip("《》") for n in names if str(n).strip()]


async def find_seeds(driver, question: str) -> list[dict]:
    """返回种子实体列表 [{id, name, type, how}]，how 说明是怎么匹配上的，方便排查。"""
    names = await _extract_names(question)
    seeds: dict[str, dict] = {}
    for q in names:
        # ① 精确匹配：名字 / 英文名（不分大小写）/ 原名 / 又名
        rec, _, _ = await driver.execute_query(
            """
            MATCH (n:Entity)
            WHERE n.name = $q OR toLower(n.name_en) = toLower($q) OR n.original_title = $q
               OR $q IN coalesce(n.aliases, [])
            RETURN n.ext_id AS id, n.name AS name, [l IN labels(n) WHERE l <> 'Entity'][0] AS type
            LIMIT 5
            """,
            q=q,
        )
        how = "精确匹配"
        if not rec and len(q) >= 2:
            # ② 包含匹配：只对人名和片名做（"诺兰" → "克里斯托弗·诺兰"、"乔纳森·诺兰"）
            rec, _, _ = await driver.execute_query(
                """
                MATCH (n:Entity) WHERE (n:Person OR n:Movie)
                  AND (n.name CONTAINS $q OR toLower(n.name_en) CONTAINS toLower($q))
                RETURN n.ext_id AS id, n.name AS name, [l IN labels(n) WHERE l <> 'Entity'][0] AS type
                LIMIT 5
                """,
                q=q,
            )
            how = "包含匹配"
        if not rec:
            # ③ 向量兜底：取最像的 1 个，低于门槛就不要（宁缺毋滥，错的种子会把后面全带偏）
            hits = [h for h in await vector_search(driver, q, "entity_embedding", 1) if h["score"] >= VECTOR_MIN_SCORE]
            rec = [{"id": h["id"], "name": h["text"].split("：", 1)[-1], "type": h["text"].split("：", 1)[0]} for h in hits]
            how = "向量匹配"
        for r in rec:
            seeds.setdefault(r["id"], {**dict(r), "how": how, "mention": q})
    return list(seeds.values())


async def _expand_movies(driver, seed_ids: list[str]) -> list[str]:
    """种子 → 相关电影。1 跳：和种子直接相连的电影；2 跳：种子是电影时，经过主创找到同主创的其他电影。"""
    rec, _, _ = await driver.execute_query(
        """
        MATCH (s:Entity) WHERE s.ext_id IN $ids
        CALL (s) {
          WITH s WHERE s:Movie RETURN s AS m
          UNION
          MATCH (s)--(m:Movie) RETURN m
          UNION
          MATCH (s:Movie)-[r1]->(:Person)<-[r2]-(m:Movie) WHERE type(r1) IN $crew AND type(r2) IN $crew RETURN m
        }
        WITH DISTINCT m
        RETURN m.ext_id AS id ORDER BY m.rating DESC LIMIT $limit
        """,
        ids=seed_ids, crew=CREW_RELS, limit=MAX_MOVIES,
    )
    return [r["id"] for r in rec]


async def _movie_facts(driver, movie_ids: list[str]) -> list[str]:
    """每部电影整理成几句话：一句基本信息 + 每种关系一句（主演按 order 排序）。"""
    rec, _, _ = await driver.execute_query(
        """
        MATCH (m:Movie) WHERE m.ext_id IN $ids
        OPTIONAL MATCH (m)-[r]->(x:Entity)
        WITH m, type(r) AS rel, x ORDER BY coalesce(r.order, 99)
        WITH m, rel, collect(x.name) AS names
        RETURN m.name AS movie, m.year AS year, m.rating AS rating, collect([rel, names]) AS rels
        """,
        ids=movie_ids,
    )
    facts = []
    for r in rec:
        facts.append(f"《{r['movie']}》{r['year']} 年上映，豆瓣评分 {r['rating']}")
        for rel, names in r["rels"]:
            if rel in REL_TEXT and names:
                facts.append(f"《{r['movie']}》{REL_TEXT[rel]}：{'、'.join(names)}")
    return facts


async def _communities(driver, seed_ids: list[str]) -> list[dict]:
    """种子所在的第 0 层社区 + 往上所有层；摘要相同的（上层只有 1 个子社区时是复制来的）只留一份。"""
    rec, _, _ = await driver.execute_query(
        """
        MATCH (s:Entity)-[:IN_COMMUNITY]->(:Community)-[:CHILD_OF*0..]->(c:Community)
        WHERE s.ext_id IN $ids AND c.summary IS NOT NULL
        RETURN DISTINCT c.key AS key, c.level AS level, c.title AS title, c.summary AS summary
        ORDER BY level
        """,
        ids=seed_ids,
    )
    seen, out = set(), []
    for r in rec:
        if r["summary"] not in seen:
            seen.add(r["summary"])
            out.append(r.data())
    return out


def _rerank(question: str, docs: list[dict], top_n: int) -> list[dict]:
    """调 DashScope rerank 重排，返回带 score 的前 top_n 条。失败时 rerank_documents 会回退原始顺序。"""
    if not docs:
        return []
    after = rerank_documents(question, docs, top_n=top_n)["after"]
    return [{**{k: v for k, v in d.items() if k not in ("rank", "relevance_score")},
             "score": round(d.get("relevance_score") or 0, 4)} for d in after][:top_n]


async def local_search(driver, question: str) -> dict:
    seeds = await find_seeds(driver, question)
    if not seeds:
        return {"seeds": [], "facts": [], "communities": [], "error": "问题里没有找到图谱中的实体"}
    seed_ids = [s["id"] for s in seeds]
    movie_ids = await _expand_movies(driver, seed_ids)
    facts = await _movie_facts(driver, movie_ids)
    communities = await _communities(driver, seed_ids)
    # rerank 不认识别名：问"月黑高飞"时，写着"《肖申克的救赎》"的事实反而排不上去。
    # 精确匹配到的种子，把问题里的说法换成图里的正式名字，再拿去 rerank
    rerank_query = question
    for s in seeds:
        if s["how"] == "精确匹配" and s["mention"] != s["name"]:
            rerank_query = rerank_query.replace(s["mention"], s["name"])
    # rerank 是同步的 HTTP 调用，放线程里；事实和摘要长短差别大，分开排，分数才可比
    facts_ranked, comms_ranked = await asyncio.gather(
        asyncio.to_thread(_rerank, rerank_query, [{"text": f} for f in facts], TOP_FACTS),
        asyncio.to_thread(_rerank, rerank_query, [{**c, "text": f"{c['title']}\n{c['summary']}"} for c in communities],
                          TOP_COMMUNITIES),
    )
    return {
        "seeds": seeds,
        "rerank_query": rerank_query,
        "movies": len(movie_ids),
        "facts": facts_ranked,
        "communities": [{k: c[k] for k in ("key", "level", "title", "summary", "score")} for c in comms_ranked],
        "error": None,
    }
