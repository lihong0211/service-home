"""电影知识图谱向量化（docs/kg-movie 阶段 3，离线脚本）。

    python -m service.ai.kg.vector build    # 3.1 给实体和社区摘要算向量、建 Neo4j 向量索引
    python -m service.ai.kg.vector search 诺兰 [entity|community]   # 手动试搜

embed() 和 search() 后面 /ai/kg/search（阶段 4）也会复用。
"""
import asyncio  # Python 自带的异步库，用来运行 async 函数
import sys  # 读取命令行参数

from dotenv import load_dotenv

# 把 .env 里的 Neo4j 和 DashScope 配置读进环境变量，必须在下面两个 import 之前
load_dotenv()

from service.ai.kg._common import get_driver  # noqa: E402
# 仓库现成的 DashScope 客户端（OpenAI 兼容模式），embeddings 接口和 OpenAI 一样用
from service.ai._dashscope_common import get_dashscope_client  # noqa: E402

EMBED_MODEL = "text-embedding-v4"  # 通义的文本向量模型，中英文都支持
DIMENSIONS = 1024  # 向量维度：v4 支持 64~2048，1024 是官方默认，效果和体积比较均衡
BATCH = 10  # text-embedding-v4 一次最多传 10 条，超过会报 "batch size is invalid"

# 两个向量索引：实体（Local Search 找种子实体用）、社区摘要（Global Search 找相关社区用）
INDEXES = {"entity_embedding": "Entity", "community_embedding": "Community"}

# 实体向量化时的类型前缀，让"美国"（国家）和"美国往事"（电影）这类名字更好区分
TYPE_NAMES = {"Movie": "电影", "Person": "人物", "Genre": "类型", "Country": "国家地区", "Language": "语言",
              "Year": "年份", "Tag": "标签", "Theme": "主题", "Location": "地点", "Award": "奖项"}


def embed(texts: list[str]) -> list[list[float]]:
    """把一批文本变成向量（同步函数）。按 10 条一批调 DashScope，返回顺序和输入一致。"""
    client = get_dashscope_client()
    vectors = []
    for i in range(0, len(texts), BATCH):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + BATCH], dimensions=DIMENSIONS)
        vectors += [d.embedding for d in resp.data]
    return vectors


async def _entity_texts(driver) -> list[dict]:
    """每个实体要拿去算向量的文本，例如：
        电影：肖申克的救赎（The Shawshank Redemption；又名 月黑高飞、刺激1995）
        人物：克里斯托弗·诺兰 Christopher Nolan
        主题：救赎
    电影带上原名和又名、人物带上英文名，这样用户问"Nolan""月黑高飞"也能匹配上。
    """
    rec, _, _ = await driver.execute_query(
        """
        MATCH (n:Entity)
        RETURN n.ext_id AS id, [l IN labels(n) WHERE l <> 'Entity'][0] AS type, n.name AS name,
               n.name_en AS name_en, n.original_title AS original, n.aliases AS aliases, n.embed_text AS old
        """
    )
    items = []
    for r in rec:
        text = f"{TYPE_NAMES.get(r['type'], r['type'])}：{r['name']}"
        if r["type"] == "Movie":
            extra = [r["original"]] if r["original"] and r["original"] != r["name"] else []
            if r["aliases"]:
                extra.append("又名 " + "、".join(r["aliases"]))
            if extra:
                text += f"（{'；'.join(extra)}）"
        elif r["name_en"]:
            text += f" {r['name_en']}"
        items.append({"id": r["id"], "text": text, "old": r["old"]})
    return items


async def _community_texts(driver) -> list[dict]:
    """社区的向量文本 = 标题 + 摘要。

    跳过：没有摘要的（单实体社区）；只有 1 个子社区的（摘要是从子社区复制的，向量一模一样，
    不跳过的话同一段摘要会在检索结果里出现两次）。
    """
    rec, _, _ = await driver.execute_query(
        """
        MATCH (c:Community) WHERE c.summary IS NOT NULL AND COUNT { (:Community)-[:CHILD_OF]->(c) } <> 1
        RETURN c.key AS id, c.title + '\\n' + c.summary AS text, c.embed_text AS old
        """
    )
    return [r.data() for r in rec]


async def _save(driver, label: str, id_prop: str, items: list[dict]):
    """只给文本变了（或从没算过）的节点重算向量，然后写回节点的 embedding 属性。"""
    todo = [it for it in items if it["text"] != it["old"]]
    print(f"{label}: 共 {len(items)} 个，需要计算 {len(todo)} 个")
    if not todo:
        return
    # embed 是同步函数（里面是阻塞的 HTTP 请求），放到线程里跑
    vectors = await asyncio.to_thread(embed, [it["text"] for it in todo])
    rows = [{"id": it["id"], "text": it["text"], "vec": v} for it, v in zip(todo, vectors)]
    # db.create.setNodeVectorProperty：Neo4j 官方推荐的写向量方式，比直接 SET 更省空间
    # label 和 id_prop 来自本文件里写死的值，不是外部输入，可以拼进字符串
    await driver.execute_query(
        f"""
        UNWIND $rows AS row
        MATCH (n:{label} {{{id_prop}: row.id}})
        CALL db.create.setNodeVectorProperty(n, 'embedding', row.vec)
        SET n.embed_text = row.text
        """,
        rows=rows,
    )


async def build(driver):
    """步骤 3.1：建两个向量索引，给实体和社区摘要算向量。可以重复跑，只补变化的部分。"""
    for name, label in INDEXES.items():
        # 向量索引：维度必须和向量一致；cosine（余弦相似度）是文本向量的标准选择
        await driver.execute_query(
            f"""
            CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (n:{label}) ON n.embedding
            OPTIONS {{indexConfig: {{`vector.dimensions`: {DIMENSIONS}, `vector.similarity_function`: 'cosine'}}}}
            """
        )
    await _save(driver, "Entity", "ext_id", await _entity_texts(driver))
    # 复制来的社区摘要不建向量；之前建过的也清掉
    await driver.execute_query(
        "MATCH (c:Community) WHERE COUNT { (:Community)-[:CHILD_OF]->(c) } = 1 REMOVE c.embedding, c.embed_text"
    )
    await _save(driver, "Community", "key", await _community_texts(driver))

    # 等索引把新写入的向量都收录完（ONLINE 且 100%），再做检查
    await driver.execute_query("CALL db.awaitIndexes(300)")
    rec, _, _ = await driver.execute_query(
        "SHOW VECTOR INDEXES YIELD name, state, populationPercent RETURN name, state, populationPercent"
    )
    print("索引:", [r.data() for r in rec])
    checks = {
        "实体缺向量": "MATCH (n:Entity) WHERE n.embedding IS NULL RETURN count(n) AS n",
        "社区缺向量（有摘要且非复制的）": """MATCH (c:Community) WHERE c.summary IS NOT NULL AND c.embedding IS NULL
            AND COUNT { (:Community)-[:CHILD_OF]->(c) } <> 1 RETURN count(c) AS n""",
    }
    for name, q in checks.items():
        rec, _, _ = await driver.execute_query(q)
        print(name, [r.data() for r in rec])


async def search(driver, query: str, index: str = "entity_embedding", k: int = 5) -> list[dict]:
    """向量检索：把问题变成向量，在索引里找最相近的 k 个节点。score 越接近 1 越相似。"""
    [vec] = await asyncio.to_thread(embed, [query])
    rec, _, _ = await driver.execute_query(
        """
        CALL db.index.vector.queryNodes($index, $k, $vec) YIELD node, score
        RETURN coalesce(node.key, node.ext_id) AS id, node.embed_text AS text, score
        """,
        index=index, k=k, vec=vec,
    )
    return [r.data() for r in rec]


async def main(args: list[str]):
    driver = get_driver()
    try:
        if args[0] == "build":
            await build(driver)
        elif args[0] == "search":
            index = f"{args[2] if len(args) > 2 else 'entity'}_embedding"
            for r in await search(driver, args[1], index):
                print(f"{r['score']:.3f}  {r['text'][:80]}")
    finally:
        await driver.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
