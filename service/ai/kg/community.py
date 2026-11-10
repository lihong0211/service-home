"""电影知识图谱社区分层（docs/kg-movie 阶段 2，离线脚本，只跑一次）。

不是网页接口，在终端手动运行，后面跟的单词决定执行哪一步：
    python -m service.ai.kg.community leiden   # 2.1 Leiden 分层，社区 ID 写回实体的 communities 属性
    python -m service.ai.kg.community tree     # 2.2 建社区节点和父子边，校验严格树
    python -m service.ai.kg.community summary  # 2.3 大模型自底向上写社区摘要（已有摘要的跳过）

逐行解读（含玩具例子）见 docs/kg-movie/backend.md 附录。
"""
import asyncio  # Python 自带的异步库，用来运行 async 函数
import json
import sys  # 读取命令行参数（leiden / tree / summary）

from dotenv import load_dotenv

# 把 .env 里的 NEO4J_URI / 用户名 / 密码读进环境变量。
# 必须在下面 import get_driver 之前执行，否则连接器读不到密码。
load_dotenv()

# 和 /ai/kg/ingest 接口用的是同一个 Neo4j 连接器。
# noqa: E402 = 告诉代码检查工具"import 没放在文件最上面是故意的"
from service.ai.kg._common import get_driver  # noqa: E402
# 仓库里现成的 DashScope 调用封装（带超时 + 重试），同步函数
from service.ai._dashscope_common import call_dashscope_text  # noqa: E402

GRAPH = "kg_movie"  # GDS 内存图的名字，随便起，只在本脚本里用
SEED = 42  # 随机种子：Leiden 挪节点的顺序是随机的，固定种子才能每次结果一样
SUMMARY_MODEL = "qwen-plus"  # 写摘要用的模型：turbo 太弱，max 太贵，plus 够用
SUMMARY_CONCURRENCY = 5  # 同时调几个大模型请求，太大会被限流


async def leiden(driver):
    """步骤 2.1：全部实体、全部关系按无向投影，Leiden 单线程 + 固定种子，保证结果可复现。

    跑完后每个实体多一个属性 communities，例如 盗梦空间.communities = [1401, 73, 16]，
    下标就是层：第 0 层（最细）社区 1401，第 1 层社区 73，第 2 层（最粗）社区 16。
    同一层内 ID 唯一，不同层之间可能撞号，所以后面建社区节点要用 "层-ID" 做唯一键。
    """
    # ① 先删掉可能残留的旧内存图（上次跑到一半崩了就会残留）。
    #    第二个参数 false = 不存在也别报错；YIELD graphName 只取一列，避开已废弃字段的警告。
    #    f"...{GRAPH}..." 是 Python 的 f-string，{GRAPH} 会被替换成 kg_movie。
    await driver.execute_query(f"CALL gds.graph.drop('{GRAPH}', false) YIELD graphName")

    # ② 投影：把数据库里的图拷一份到内存，GDS 只能在内存图上跑算法。
    #    'Entity'  = 只要带 Entity 标签的节点（电影、人、标签…），不包括 Community 节点
    #    type '*'  = 所有关系类型；UNDIRECTED = 当成无向边（对分组来说方向没有意义）
    #    ALL 只是给这组关系起的名字。
    #    f-string 里 {{ }} 会输出成一个 { }（单个 { 表示"这里要替换变量"）。
    #    execute_query 返回 (结果行, 摘要, 列名) 三样，只要第一样，另外两样用 _ 丢掉。
    rec, _, _ = await driver.execute_query(
        f"""
        CALL gds.graph.project('{GRAPH}', 'Entity', {{ALL: {{type: '*', orientation: 'UNDIRECTED'}}}})
        YIELD nodeCount, relationshipCount
        """
    )
    # 例：{'nodeCount': 1604, 'relationshipCount': 5874}，关系数是实际的 2 倍，因为无向边正反各存一次
    print("投影:", rec[0].data())

    # ③ 跑 Leiden，.write = 算完直接写回数据库，作为节点属性。
    #    writeProperty                  = 写到哪个属性
    #    includeIntermediateCommunities = 保留每一层的结果（数组），不只要最后一层（单个数字）
    #    randomSeed + concurrency: 1    = 固定种子 + 单线程，多线程也会引入随机性
    #    YIELD：跑了几层、最终社区数、最终模块度、每层模块度
    rec, _, _ = await driver.execute_query(
        f"""
        CALL gds.leiden.write('{GRAPH}', {{
          writeProperty: 'communities', includeIntermediateCommunities: true,
          randomSeed: {SEED}, concurrency: 1
        }})
        YIELD ranLevels, communityCount, modularity, modularities
        """
    )
    print("Leiden:", rec[0].data())

    # ④ 结果已经写回数据库，内存图没用了，删掉释放内存
    await driver.execute_query(f"CALL gds.graph.drop('{GRAPH}', false) YIELD graphName")


async def tree(driver):
    """步骤 2.2：把 communities 数组变成真正的社区节点，并连成一棵严格树。

        (:Entity)-[:IN_COMMUNITY]->(:Community 第 0 层)-[:CHILD_OF]->(第 1 层)-[:CHILD_OF]->(第 2 层)

    社区的身份用"本层 ID + 往上所有层 ID"这条路径来定，而不是只看本层 ID：
        盗梦空间.communities = [1401, 73, 16] → 第 0 层 "0-1401/73/16"、第 1 层 "1-73/16"、第 2 层 "2-16"
    原因有两个：
      1. 不同层的 ID 会撞号（第 1 层和第 2 层都有社区 4），所以 key 前面带层号；
      2. GDS Leiden 的中间层不严格嵌套：同一个第 1 层社区 29，一半成员的顶层是 0，另一半是 13。
         按路径定身份，它就拆成 "1-29/0" 和 "1-29/13" 两个社区，各自只有一个父社区。
    这样每个实体在每一层的归属都和 Leiden 的结果完全一致，也天然是严格树。
    （曾经用"多数票定父社区"，结果顶层社区 13 整个被并进了 0，见 docs/kg-movie/worklog.md 2.2。）
    """
    # 唯一约束：所有 Community 节点的 key 不能重复，顺带建索引，按 key 查很快。
    # IF NOT EXISTS = 已经有了就跳过
    await driver.execute_query("CREATE CONSTRAINT community_key IF NOT EXISTS FOR (c:Community) REQUIRE c.key IS UNIQUE")

    # 删掉所有旧社区，DETACH = 连同它们身上的边一起删（只写 DELETE 的话，节点有边会报错）。
    # 这样脚本可以重复跑，每次从零重建。
    await driver.execute_query("MATCH (c:Community) DETACH DELETE c")

    # 建所有层的社区节点，并把实体挂到第 0 层。Cypher 一步一步往下传数据：
    #   UNWIND range(0, 2)   把每个实体展开成 3 行，lv = 0、1、2（每层一行）
    #   communities[lv..]    从第 lv 层截到最后，就是这一层的"路径"：lv=1 时 [1401,73,16] → [73,16]
    #   reduce(...)          把路径拼成字符串 "73/16"（类似 Python 的 "/".join）
    #   key                  前面再加层号 → "1-73/16"
    #   MERGE                有就用，没有就建：同一路径的实体共用一个社区节点
    #   ON CREATE SET        只在新建时设置属性；path 存下来，下一步找父社区要用
    #   WITH ... WHERE       只保留第 0 层那一行，实体 → 第 0 层社区 连 IN_COMMUNITY（上层归属沿 CHILD_OF 推出来）
    await driver.execute_query(
        """
        MATCH (n:Entity)
        UNWIND range(0, size(n.communities) - 1) AS lv
        WITH n, lv, n.communities[lv..] AS path
        WITH n, lv, path,
             toString(lv) + '-' + reduce(s = toString(path[0]), x IN path[1..] | s + '/' + toString(x)) AS key
        MERGE (c:Community {key: key})
        ON CREATE SET c.level = lv, c.cid = path[0], c.path = path
        WITH n, c WHERE c.level = 0
        MERGE (n)-[:IN_COMMUNITY]->(c)
        """
    )

    # 连父子边：父社区的路径 = 自己的路径去掉第一个 ID，层号 + 1。
    #   "0-1401/73/16" 的父社区是 "1-73/16"，"1-73/16" 的父社区是 "2-16"
    #   size(c.path) > 1 = 不是顶层（顶层路径只剩 1 个 ID，没有父社区）
    # 每个社区只算出一个父 key，所以一定是严格树。
    await driver.execute_query(
        """
        MATCH (c:Community) WHERE size(c.path) > 1
        WITH c, toString(c.level + 1) + '-' +
                reduce(s = toString(c.path[1]), x IN c.path[2..] | s + '/' + toString(x)) AS parent_key
        MATCH (p:Community {key: parent_key})
        MERGE (c)-[:CHILD_OF]->(p)
        """
    )

    # 一共几层 = communities 数组最长的长度（本项目是 3），下面自检要用
    rec, _, _ = await driver.execute_query("MATCH (n:Entity) RETURN max(size(n.communities)) AS levels")
    levels = rec[0]["levels"]

    # 每个社区的规模（含所有下层成员）和电影数，后面写摘要时按需取成员。
    #   CALL (c) { ... }  = 对每个社区 c 单独执行一次括号里的查询（子查询）
    #   [:CHILD_OF*0..]   = 沿父子边走 0 步或任意多步：
    #                       走 0 步时 c 就是实体所在的第 0 层社区；走 1、2 步时 c 是它的上层社区
    #                       所以能把 c 下面所有层的实体都找出来
    #   count(CASE WHEN n:Movie THEN 1 END) = 只数电影（不是电影时 CASE 返回空，count 不数空值）
    # 例："1-73/16" 的 size=54（诺兰 4 部电影所在社区的全部实体），movies=4
    await driver.execute_query(
        """
        MATCH (c:Community)
        CALL (c) {
          MATCH (n:Entity)-[:IN_COMMUNITY]->()-[:CHILD_OF*0..]->(c)
          RETURN count(n) AS size, count(CASE WHEN n:Movie THEN 1 END) AS movies
        }
        SET c.size = size, c.movies = movies
        """
    )

    # 自检：检查名 → Cypher。"每层社区数"和"被拆开的社区"仅供观察，其余都应为 0
    checks = {
        # 按 level 分组计数，本项目应为 90 / 24 / 18
        "每层社区数": "MATCH (c:Community) RETURN c.level AS level, count(*) AS n ORDER BY level",
        # 每个社区数一下有几个父社区，超过 1 个的有几个 → 应为 0（严格树）
        "多父社区数": "MATCH (c:Community)-[:CHILD_OF]->(p) WITH c, count(p) AS k WHERE k > 1 RETURN count(c) AS n",
        # 不是顶层却没有父社区 → 应为 0。levels - 1 是自己算出来的数字，不是外部输入，直接拼进字符串没有注入风险
        "非顶层却无父": f"MATCH (c:Community) WHERE c.level < {levels - 1} AND NOT (c)-[:CHILD_OF]->() RETURN count(c) AS n",
        # 没挂到任何社区的实体 → 应为 0
        "实体未挂社区": "MATCH (n:Entity) WHERE NOT (n)-[:IN_COMMUNITY]->() RETURN count(n) AS n",
        # 父社区的层不等于子社区层 + 1 → 应为 0
        "跨层父子": "MATCH (c:Community)-[:CHILD_OF]->(p) WHERE p.level <> c.level + 1 RETURN count(*) AS n",
        # 忠实度：沿 CHILD_OF 从第 0 层走到顶层，收集到的 ID 必须和 Leiden 写的 communities 完全一样 → 应为 0
        "归属与 Leiden 不一致": """
            MATCH (n:Entity)-[:IN_COMMUNITY]->(c0)
            MATCH p = (c0)-[:CHILD_OF*0..]->(top) WHERE NOT (top)-[:CHILD_OF]->()
            WITH n, [x IN nodes(p) | x.cid] AS ids WHERE ids <> n.communities
            RETURN count(n) AS n""",
        # 被 Leiden 中间层拆开的社区：同一层同一个 ID 出现在多条路径里（仅供观察，不是错误）
        "被拆开的社区": """
            MATCH (c:Community) WITH c.level AS level, c.cid AS cid, collect(c.key) AS keys WHERE size(keys) > 1
            RETURN level, cid, keys""",
    }
    for name, q in checks.items():
        rec, _, _ = await driver.execute_query(q)
        print(name, [r.data() for r in rec])


SUMMARY_SYSTEM = """你是电影知识图谱的分析师，负责给图里的一个"社区"（一组联系紧密的实体）写报告。
只根据给出的信息写，不要用外部知识补充，不要编造。

输出 JSON，不要任何解释：
{"title": "...", "summary": "..."}

- title：10~20 字，点出这个社区最核心的共同点，如"诺兰的烧脑科幻宇宙""周星驰的港式无厘头喜剧"
- summary：150~300 字，依次讲清楚：
  1. 包含哪些代表性电影、人物
  2. 它们靠什么联系在一起（同一导演/演员、类型、主题、国家地区、年代）
  3. 整体风格或特点
  电影名用《》括起来；提到国家地区、类型、年代时写具体的，方便以后按这些条件检索。"""


def _parse_report(text: str) -> dict:
    """大模型有时会在 JSON 外面包一层 ```json ... ```，先去掉再解析。"""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    report = json.loads(text)
    return {"title": str(report["title"]).strip(), "summary": str(report["summary"]).strip()}


async def _template_report(driver, key: str) -> dict:
    """不调大模型，直接用结构化数据拼一段摘要。只在大模型输出被平台内容审核拦截时兜底用。"""
    rec, _, _ = await driver.execute_query(
        """
        MATCH (n:Entity)-[:IN_COMMUNITY]->()-[:CHILD_OF*0..]->(:Community {key: $key})
        WITH [l IN labels(n) WHERE l <> 'Entity'][0] AS type, n
        RETURN type, collect(CASE WHEN type = 'Movie'
                                  THEN '《' + n.name + '》（' + toString(n.year) + '，评分 ' + toString(n.rating) + '）'
                                  ELSE n.name END)[..12] AS names
        """,
        key=key,
    )
    by_type = {r["type"]: r["names"] for r in rec}
    labels = {"Movie": "电影", "Person": "主创", "Genre": "类型", "Country": "国家地区", "Year": "年份",
              "Theme": "主题", "Location": "地点", "Tag": "标签", "Award": "奖项", "Language": "语言"}
    movies = by_type.get("Movie", [])
    title = (movies[0].split("（")[0] + (f"等 {len(movies)} 部电影" if len(movies) > 1 else "")) if movies else key
    summary = "；".join(f"{labels.get(t, t)}：{'、'.join(ns)}" for t, ns in by_type.items() if t in labels) + "。"
    return {"title": title, "summary": summary}


async def _write_report(driver, key: str, prompt: str, sem: asyncio.Semaphore):
    """调大模型写一个社区的报告并存回 Community 节点。"""
    model = SUMMARY_MODEL
    try:
        async with sem:  # 信号量：最多 SUMMARY_CONCURRENCY 个请求同时在跑
            # call_dashscope_text 是同步函数，放到线程里跑，才不会卡住其他并发请求
            text = await asyncio.to_thread(call_dashscope_text, prompt, SUMMARY_MODEL, SUMMARY_SYSTEM)
        report = _parse_report(text)
    except RuntimeError as e:
        # DashScope 的输出内容审核偶尔会误拦（实测《大闹天宫》所在社区换模型、去掉简介都过不了），
        # 这种情况重试没用，改用模板摘要兜底，并在 summary_model 里标记出来
        if "DataInspectionFailed" not in str(e):
            raise
        report, model = await _template_report(driver, key), "template(DataInspectionFailed)"
    await driver.execute_query(
        "MATCH (c:Community {key: $key}) SET c.title = $title, c.summary = $summary, c.summary_model = $model",
        key=key, model=model, **report,
    )
    print(f"  {key}  [{model}] {report['title']}")


async def _leaf_prompt(driver, key: str) -> str:
    """第 0 层：直接拿社区里的实体和它们之间的关系，拼成提示词。"""
    # 成员：电影带上年份、评分和简介前 120 字，其他实体只要类型和名字
    rec, _, _ = await driver.execute_query(
        """
        MATCH (n:Entity)-[:IN_COMMUNITY]->(:Community {key: $key})
        RETURN [l IN labels(n) WHERE l <> 'Entity'][0] AS type, n.name AS name,
               n.year AS year, n.rating AS rating, left(n.summary, 120) AS intro
        ORDER BY type, name
        """,
        key=key,
    )
    movies = [f"《{r['name']}》（{r['year']}，评分 {r['rating']}）：{r['intro']}" for r in rec if r["type"] == "Movie"]
    others = {}
    for r in rec:
        if r["type"] != "Movie":
            others.setdefault(r["type"], []).append(r["name"])
    # 关系：只取两端都在这个社区里的边，也就是社区"内部"的连线
    rec, _, _ = await driver.execute_query(
        """
        MATCH (a:Entity)-[:IN_COMMUNITY]->(c:Community {key: $key})<-[:IN_COMMUNITY]-(b:Entity)
        MATCH (a)-[r]->(b)
        RETURN a.name AS a, type(r) AS rel, b.name AS b
        """,
        key=key,
    )
    triples = [f"{r['a']} -{r['rel']}-> {r['b']}" for r in rec]
    lines = ["## 电影"] + (movies or ["（无）"])
    lines += ["", "## 其他实体"] + [f"{t}：{'、'.join(ns)}" for t, ns in others.items()]
    lines += ["", "## 关系"] + triples
    return "\n".join(lines)


async def _parent_prompt(driver, key: str) -> str:
    """第 1 层及以上：不再看原始实体，只看子社区的报告（自底向上逐层概括）。"""
    rec, _, _ = await driver.execute_query(
        """
        MATCH (child:Community)-[:CHILD_OF]->(:Community {key: $key})
        WHERE child.summary IS NOT NULL
        RETURN child.title AS title, child.summary AS summary, child.size AS size
        ORDER BY child.size DESC
        """,
        key=key,
    )
    return "下面是这个社区包含的子社区报告，请概括成上一层的报告：\n\n" + "\n\n".join(
        f"### {r['title']}（{r['size']} 个实体）\n{r['summary']}" for r in rec
    )


async def summary(driver):
    """步骤 2.3：自底向上给社区写报告（title + summary）。

    - 第 0 层：输入是社区内的实体 + 内部关系
    - 第 1、2 层：输入是子社区的报告；只有 1 个子社区时直接复用子社区报告（成员完全一样，没必要再调一次）
    - 只有 1 个实体的社区（如单独被拆出来的"经典"）跳过，信息太少写不出东西
    - 已经有摘要的跳过：中途失败了重跑，只补没写完的
    - 子社区没写完的，父社区先不写：重跑时子社区补上了，父社区才会接着写
    """
    sem = asyncio.Semaphore(SUMMARY_CONCURRENCY)
    rec, _, _ = await driver.execute_query("MATCH (c:Community) RETURN max(c.level) AS top")
    for lv in range(rec[0]["top"] + 1):  # 必须一层写完再写上一层，上一层要用下一层的结果
        rec, _, _ = await driver.execute_query(
            """
            MATCH (c:Community {level: $lv}) WHERE c.summary IS NULL AND c.size > 1
            // 有子社区还没写完（比如被内容审核拦了）就先不写父社区，否则父社区的报告会漏掉那一块
            AND NOT EXISTS { MATCH (ch:Community)-[:CHILD_OF]->(c) WHERE ch.size > 1 AND ch.summary IS NULL }
            OPTIONAL MATCH (child:Community)-[:CHILD_OF]->(c)
            RETURN c.key AS key, collect(child.key) AS children
            """,
            lv=lv,
        )
        print(f"第 {lv} 层：待写 {len(rec)} 个")
        tasks = []
        for r in rec:
            if lv > 0 and len(r["children"]) == 1:
                # 单个子社区：成员完全一样，直接复用子社区的报告
                await driver.execute_query(
                    """
                    MATCH (child:Community {key: $child})-[:CHILD_OF]->(c:Community {key: $key})
                    SET c.title = child.title, c.summary = child.summary, c.summary_model = child.summary_model
                    """,
                    key=r["key"], child=r["children"][0],
                )
                continue
            prompt = await (_leaf_prompt(driver, r["key"]) if lv == 0 else _parent_prompt(driver, r["key"]))
            tasks.append(_write_report(driver, r["key"], prompt, sem))
        # gather = 同时跑这一层的所有任务；return_exceptions=True 让一个失败不影响其他
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for e in results:
            if isinstance(e, Exception):
                print("  失败:", repr(e)[:200])

    checks = {
        # 应为 0（失败的话重跑 summary，只会补写缺的）
        "缺摘要（size>1）": "MATCH (c:Community) WHERE c.size > 1 AND c.summary IS NULL RETURN count(c) AS n",
        "跳过的单实体社区": "MATCH (c:Community) WHERE c.size <= 1 RETURN collect(c.key) AS keys",
        "模板兜底的社区": "MATCH (c:Community) WHERE c.summary_model STARTS WITH 'template' RETURN collect(c.key) AS keys",
        "摘要长度": "MATCH (c:Community) WHERE c.summary IS NOT NULL RETURN c.level AS level, min(size(c.summary)) AS min, max(size(c.summary)) AS max ORDER BY level",
    }
    for name, q in checks.items():
        rec, _, _ = await driver.execute_query(q)
        print(name, [r.data() for r in rec])


async def main(cmd: str):
    driver = get_driver()  # 拿到数据库连接
    try:
        # 用字典当"菜单"：cmd 是 "tree" 就取出 tree 函数，后面的 (driver) 再调用它。
        # 等价于 if cmd == "leiden": ... elif cmd == "tree": ...；命令写错会报 KeyError
        await {"leiden": leiden, "tree": tree, "summary": summary}[cmd](driver)
    finally:
        await driver.close()  # 不管成功还是报错，都关闭连接


# 只有直接运行这个文件时才执行，被别的文件 import 时不执行
if __name__ == "__main__":
    # sys.argv 是命令行参数列表：python -m service.ai.kg.community tree 时，sys.argv[1] 就是 "tree"
    # asyncio.run 启动异步运行环境，执行 main
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else ""))
