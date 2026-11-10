"""Text2Cypher：大模型把自然语言问题翻译成 Cypher，在只读事务里执行（docs/kg-movie 步骤 4.1）。

适合"查户口"类的精确问题：1994 年有哪些电影、诺兰评分最高的电影、某导演还拍过什么。

三道安全防线（Neo4j 社区版没有只读角色，不能靠"只读账号"）：
  1. 关键字拦截：生成的语句里出现 CREATE / MERGE / DELETE / SET 等写操作，直接拒绝，不发给数据库
  2. 只读事务：用 READ 模式执行，就算漏网，数据库也会报 "Writing in read access mode not allowed"
     （实测连 apoc.cypher.runWrite 也会被拦）
  3. 超时 + 行数上限：防止写出全图笛卡尔积这类慢查询拖垮数据库
"""
import asyncio
import re

import neo4j

from service.ai._dashscope_common import call_dashscope_text

MODEL = "qwen-plus"
TIMEOUT_SECONDS = 5  # 单条查询最长执行时间
MAX_ROWS = 50  # 最多返回多少行给下游大模型，太多了上下文放不下

# 图结构说明 + 写法约定，大模型照着写 Cypher。值的格式（如国家写"中国大陆"）是最容易写错的地方，要讲清楚
SCHEMA = """你是 Neo4j Cypher 专家。根据下面的图结构，把用户问题翻译成一条只读 Cypher 查询。

## 节点（所有业务节点都有 :Entity 标签和 name 属性）
- (:Movie) name 中文片名, original_title 原名, aliases 又名列表, year 整数, rating 浮点(豆瓣评分),
  num_raters 评分人数, duration_min 时长(分钟), summary 简介
- (:Person) name 中文名（如"克里斯托弗·诺兰"）, name_en 英文名（如"Christopher Nolan"）
- (:Genre) 类型，如 剧情、喜剧、科幻、动画
- (:Country) 国家地区，豆瓣写法：美国、英国、日本、中国大陆、中国香港、中国台湾 等
- (:Language) 语言，如 英语、汉语普通话、粤语
- (:Year) name 是字符串，如 "1994"
- (:Tag) 豆瓣用户标签，如 经典、励志、人性
- (:Theme) 大模型抽取的主题，如 救赎、自由、友情
- (:Location) 故事发生地，如 纽约、肖申克监狱
- (:Award) 奖项，如 奥斯卡金像奖

## 关系（方向都是从 Movie 出发）
(:Movie)-[:DIRECTED_BY]->(:Person)
(:Movie)-[:WRITTEN_BY]->(:Person)
(:Movie)-[:STARRING {order: 1~8 主演排序}]->(:Person)
(:Movie)-[:HAS_GENRE]->(:Genre)
(:Movie)-[:PRODUCED_IN]->(:Country)
(:Movie)-[:IN_LANGUAGE]->(:Language)
(:Movie)-[:RELEASED_IN]->(:Year)
(:Movie)-[:HAS_TAG]->(:Tag)
(:Movie)-[:HAS_THEME]->(:Theme)
(:Movie)-[:SET_IN]->(:Location)
(:Movie)-[:NOMINATED_FOR]->(:Award)
(:Movie)-[:WON_AWARD]->(:Award)

## 写法约定
1. 人名用户常只说一部分（"诺兰""汉克斯"），用 p.name CONTAINS '诺兰' OR p.name_en CONTAINS 'Nolan'，不要用等号
2. 片名可能是又名：m.name = $x OR $x IN coalesce(m.aliases, []) OR m.original_title = $x
3. "中国电影"要包含 中国大陆、中国香港、中国台湾：c.name STARTS WITH '中国'
4. 年份优先用 m.year（整数），不要用 Year 节点
5. 返回具体字段（m.name, m.year, m.rating …），不要返回整个节点；名字类结果用 DISTINCT 去重
6. 必须带 LIMIT，不超过 50。问"最高/最低/最多"时不要 LIMIT 1，返回前 5 条并带上排序字段，方便判断有没有并列
7. 只能读：禁止 CREATE / MERGE / DELETE / SET / REMOVE / DROP / LOAD CSV / CALL 存储过程

## 示例
问：1994 年上映了哪些电影？
MATCH (m:Movie) WHERE m.year = 1994 RETURN m.name, m.rating ORDER BY m.rating DESC LIMIT 50

问：汤姆·汉克斯演过哪些电影？
MATCH (m:Movie)-[:STARRING]->(p:Person) WHERE p.name CONTAINS '汉克斯' OR p.name_en CONTAINS 'Hanks'
RETURN DISTINCT m.name, m.year LIMIT 50

只输出一条 Cypher，不要解释，不要 ``` 包裹。如果问题和电影图谱无关，或者要求修改数据，输出 NONE。"""

# 写操作 / 危险关键字。\b 是单词边界，避免误伤 "settings" "created" 这种字段名
_WRITE = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|FOREACH|CALL|GRANT|REVOKE|ALTER|TERMINATE)\b",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    """去掉大模型偶尔包的 ```cypher ... ``` 和首尾空白、末尾分号。"""
    text = text.strip().removeprefix("```cypher").removeprefix("```").removesuffix("```").strip()
    return text.rstrip(";").strip()


def check_readonly(cypher: str) -> str | None:
    """第 1 道防线：有写操作关键字返回拒绝原因，没问题返回 None。"""
    m = _WRITE.search(cypher)
    return f"包含禁止的关键字 {m.group(1).upper()}" if m else None


@neo4j.unit_of_work(timeout=TIMEOUT_SECONDS)  # 第 3 道防线：超时自动终止
async def _run(tx, cypher: str) -> list[dict]:
    result = await tx.run(cypher)
    rows = []
    async for record in result:  # 一行行取，到上限就停，不把大结果全拉回来
        rows.append(record.data())
        if len(rows) >= MAX_ROWS:
            break
    return rows


async def _generate(question: str, feedback: str = "") -> str:
    prompt = f"问：{question}"
    if feedback:
        prompt += f"\n\n上一次生成的语句执行失败，请修正后重新输出：\n{feedback}"
    return _clean(await asyncio.to_thread(call_dashscope_text, prompt, MODEL, SCHEMA))


async def text2cypher(driver, question: str) -> dict:
    """生成 Cypher → 安全检查 → 只读执行。执行报错时把错误信息喂回大模型，自我修正一次。

    返回 {"cypher", "rows", "error"}：成功时 error 为 None；被拒绝或失败时 rows 为空。
    """
    cypher, feedback = "", ""
    for _ in range(2):  # 最多生成 2 次：第 1 次 + 带错误信息的修正 1 次
        cypher = await _generate(question, feedback)
        if cypher.upper() == "NONE":
            return {"cypher": None, "rows": [], "error": "无法翻译成 Cypher（问题与电影图谱无关、过于开放，或要求修改数据）"}
        reason = check_readonly(cypher)
        if reason:
            # 写操作不给修正机会：这不是"写错了"，而是不该做
            return {"cypher": cypher, "rows": [], "error": f"已拒绝执行：{reason}"}
        try:
            # 第 2 道防线：READ 模式会话，数据库层面禁止任何写入
            async with driver.session(default_access_mode=neo4j.READ_ACCESS) as session:
                rows = await session.execute_read(_run, cypher)
            return {"cypher": cypher, "rows": rows, "error": None}
        except neo4j.exceptions.Neo4jError as e:
            feedback = f"{cypher}\n错误：{e.message}"
    return {"cypher": cypher, "rows": [], "error": f"执行失败：{feedback.splitlines()[-1]}"}
