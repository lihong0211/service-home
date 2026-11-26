# 后端实现说明

> 这份文档讲清楚后端每一步**做了什么、代码在哪、怎么跑、怎么验证**，写公众号时可以直接照着讲。
> Coze 侧的搭建说明见 `worklog.md` 附录 A；三路检索的原理见 `article-notes.md`。

## 文件地图

| 文件 | 作用 | 怎么触发 |
|---|---|---|
| `service/ai/kg/_common.py` | Neo4j 驱动（懒加载、全进程复用）+ `X-API-Key` 校验 | 被其他模块 import |
| `service/ai/kg/ingest.py` | `POST /ai/kg/ingest`：写入一部电影及其关系 | Coze 工作流 A 每部电影调用一次 |
| `service/ai/kg/community.py` | 社区分层离线脚本（阶段 2） | 手动运行 `python -m service.ai.kg.community <子命令>` |
| `service/ai/kg/vector.py` | 向量化离线脚本 + `embed()` / `search()`（阶段 3） | `python -m service.ai.kg.vector build` |
| `service/ai/kg/search.py` | `POST /ai/kg/search`：检索入口，按 `mode` 分发；`POST /ai/kg/merge`：合并 Coze 分别调到的三路结果 | Coze 工作流 B 调用 |
| `service/ai/kg/text2cypher.py` | `mode=cypher`：问题 → Cypher → 只读执行（4.1） | 被 search.py 调用 |
| `service/ai/kg/local_search.py` | `mode=local`：种子实体 → 扩展 → 事实 + 社区摘要 → rerank（4.2） | 被 search.py 调用 |
| `service/ai/kg/global_search.py` | `mode=global`：顶层社区摘要 map-reduce（4.3） | 被 search.py 调用 |
| `service/ai/kg/all_search.py` | `mode=all`：三路并发 → `merge_results` 合并去重 rerank（4.3，默认 mode） | 被 search.py 调用 |
| `service/ai/kg/evaluate.py` | 测试集评估：5 题 × 4 种 mode，检索后生成回答 | `python -m service.ai.kg.evaluate` |
| `routes/ai.py` | 注册路由 `/ai/kg/ingest`、`/ai/kg/search` | 服务启动时 |
| `.env` | `NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD / KG_API_KEY` | 不提交 git |

整体链路：

```
Coze 工作流 A ──HTTPS──▶ home.doctor-dog.com ──frp──▶ Mac:3001 service-home ──bolt──▶ Neo4j(Docker)
                                                                          ▲
                                     离线脚本 community.py ────────────────┘（直连，不走 HTTP）
```

---

## 一、入库接口 `/ai/kg/ingest`（步骤 1.3）

### 请求长什么样

```json
{
  "movie": {"imdb_id": "tt0111161", "title": "肖申克的救赎", "year": "1994", "rating": "9.7",
            "duration": "142分钟", "summary": "...", "aliases": ["月黑高飞"]},
  "relations": [
    {"rel": "DIRECTED_BY", "name": "弗兰克·德拉邦特 Frank Darabont"},
    {"rel": "STARRING", "name": "蒂姆·罗宾斯 Tim Robbins", "props": {"order": 1}},
    {"rel": "HAS_THEME", "name": "救赎"}
  ]
}
```

### 处理流程

1. **鉴权**：Header 里的 `X-API-Key` 不对，就返回 401。用 `secrets.compare_digest` 比较，防止时序攻击。
2. **校验**：`imdb_id` 必须匹配 `tt\d+`，`title` 不能为空，否则返回 400。
3. **类型转换**（`_movie_props`）：
   - `"1994"` 转成 1994
   - `"9.7"` 转成 9.7
   - `"142分钟"` 转成 142，存为 `duration_min`
4. **关系分组**（`_group_relations`）：
   - **白名单** `REL_TARGET`：关系类型决定目标节点的标签，比如 `DIRECTED_BY` 指向 `Person`，`HAS_THEME` 指向 `Theme`。白名单之外的关系放进 `skipped`。
     - 为什么要白名单：Cypher 里的标签和关系类型**不能用参数传**，只能拼进字符串，所以必须限定在已知值里，防止注入。
   - **人名拆分**：`"蒂姆·罗宾斯 Tim Robbins"` 拆成 `name = "蒂姆·罗宾斯"`、`name_en = "Tim Robbins"`。
     - 正则的思路是「最后一段不含汉字的部分算英文名」，所以 `Qi Lü`、`Penélope Cruz` 这种带重音字母的也能拆对。
   - **去重**：同一部电影里相同的 (关系, 名字) 只保留一条。
   - **标签清洗**：标签和本片导演、编剧或演员同名时（比如「汤姆·汉克斯」）不建 Tag 节点。
5. **写入**（`_write`，在一个事务里完成）：

```cypher
// ① 电影：按 imdb_id 合并；第一次创建时生成 ext_id
MERGE (m:Movie:Entity {imdb_id: $imdb_id})
ON CREATE SET m.ext_id = randomUUID()
SET m += $props, m.name = $title
// ② 删掉这部电影的业务出边（不碰 IN_COMMUNITY）
WITH m OPTIONAL MATCH (m)-[r]->() WHERE type(r) IN $rel_types DELETE r

// ③ 每种关系一批，UNWIND 批量写
MATCH (m:Movie {imdb_id: $imdb_id})
UNWIND $items AS it
MERGE (n:Person:Entity {name: it.name})
ON CREATE SET n.ext_id = randomUUID()
SET n.name_en = coalesce(it.name_en, n.name_en)
MERGE (m)-[r:DIRECTED_BY]->(n)
SET r += it.props

// ④ 清理没有任何关系的孤立实体（比如重跑后不再被引用的旧主题）
MATCH (n:Entity) WHERE NOT n:Movie AND NOT (n)--() DELETE n
```

### 关键设计

- **幂等**：同一部电影写多少次结果都一样（先删出边再重写），Coze 中断了直接重跑。
- **所有节点都带 `:Entity` 标签**：社区检测和向量化都只看 `Entity`，不用关心具体类型。
- **唯一约束**：首次请求时自动创建，`Movie.imdb_id`、`Entity.ext_id` 和各标签的 `name` 都唯一。同名人物（比如诺兰）在不同电影里会合并成同一个节点，图就是这样连起来的。

### 怎么验证

```bash
curl -X POST https://home.doctor-dog.com/ai/kg/ingest -d '{}'       # → 401
```

```cypher
MATCH (n) UNWIND labels(n) AS l WITH l WHERE l <> 'Entity'
RETURN l, count(*) ORDER BY count(*) DESC                            // 各类节点数
```

---

## 二、社区分层（阶段 2）

> **数据版本说明**：阶段 2 跑过两轮。第一轮（v1）的结果在 3.1 检查时发现图里还残留 9 个人名标签（「诺兰」「TomHanks」等），删掉后整条流程 leiden → tree → summary → vector 重跑了一遍（v2）。下文讲「怎么发现问题」的部分保留 v1 的数据，**结果表格和示例 ID 都是 v2**。

### 为什么要分社区

Global Search 要回答「美国电影和中国电影各有什么风格」这类**全局问题**，不可能把 1600 个节点都塞给大模型。做法是：

1. 把图切成一个个「抱团」的社区，比如港片喜剧一团、二战片一团；
2. 给每个社区写一段摘要（2.3）；
3. 提问时读摘要，不读原始节点。

社区还要**分层**：底层社区小而具体，比如「周星驰喜剧」；顶层社区大而概括，比如「华语电影」。不同粒度的问题读不同层的摘要。

### 2.1 Leiden 分层：`python -m service.ai.kg.community leiden`

代码：`community.py` 里的 `leiden()` 函数，一共 3 条 Cypher。

```cypher
// ① 投影：把所有 Entity 和所有关系拷进 GDS 内存图；关系方向对社区没有意义，按无向处理
CALL gds.graph.project('kg_movie', 'Entity', {ALL: {type: '*', orientation: 'UNDIRECTED'}})

// ② 跑 Leiden，结果写回节点属性 communities
CALL gds.leiden.write('kg_movie', {
  writeProperty: 'communities',
  includeIntermediateCommunities: true,   // 保留每一层的结果，而不只是最终层
  randomSeed: 42, concurrency: 1           // 单线程 + 固定种子 → 每次结果一样
})

// ③ 删除内存图
CALL gds.graph.drop('kg_movie', false)
```

跑完后，每个节点都有一个 `communities` 数组，下标就是层：

```
克里斯托弗·诺兰.communities = [1394, 40, 14]   // 第 0 层社区 1394，第 1 层社区 40，第 2 层社区 14
```

**结果（v2）**：投影 1595 个节点，3 层，社区数从细到粗为 90 → 22 → 21。模块度 0.546 → 0.616 → 0.616（0.3 以上就说明社区结构明显）。v1 是 1604 个节点、90 → 24 → 19、最终模块度 0.615。

**验证**：

```cypher
MATCH (n:Entity) WHERE n.communities IS NULL RETURN count(n)          // 应为 0
MATCH (m:Movie) RETURN m.communities[-1] AS 顶层社区, collect(m.name)  // 看分组是否合理
```

### 2.2 建社区树：`python -m service.ai.kg.community tree`

`communities` 数组只是节点上的属性，检索时不好用。这一步把社区变成**真正的节点**，再连成一棵树：

```
(克里斯托弗·诺兰:Person)-[:IN_COMMUNITY]->(:Community {key:"0-1394/40/14"})
                                         -[:CHILD_OF]->(:Community {key:"1-40/14"})
                                         -[:CHILD_OF]->(:Community {key:"2-14"})
```

#### 问题一：不同层的社区 ID 会撞号

ID 只在同一层内唯一。实测有 3 个 ID（4、7、20）在第 1 层和第 2 层都出现了，但它们并不是同一个社区。如果只用 ID 做唯一键，就会把两个不相干的社区合成一个，于是出现「一个社区有多个父社区」。

#### 问题二：Leiden 的中间层不严格嵌套（实测发现）

按理说同一个社区的成员，往上一层应该都属于同一个父社区。v1 实测有 2 处例外：

| 社区 | 成员往上一层的去向 |
|---|---|
| 第 0 层 416 | 30 个成员 → 第 1 层 13（大话西游两部等）；1 个成员「经典」→ 第 1 层 20 |
| 第 1 层 29 | 31 个成员 → 顶层 0（当幸福来敲门、美丽心灵…）；28 个成员 → 顶层 13（阿甘正传、本杰明·巴顿奇事…） |

原因：Leiden 缩点时用的是**精修（refine）后的子块**，同一个社区精修出的几个子块，到上一层会各自独立地挪到不同的社区。所以第 1 层 29 是对半分开的，而不是漏掉一两个点。

#### 解法：用路径定社区的身份

社区的 key = **层号 + 本层 ID + 往上所有层的 ID**：

```
盗梦空间.communities = [1401, 73, 16]
  第 0 层社区 key = "0-1401/73/16"
  第 1 层社区 key = "1-73/16"
  第 2 层社区 key = "2-16"
父社区 key = 自己的路径去掉第一个 ID，层号 + 1
```

- **问题一自动解决**：key 里带层号，`1-4` 和 `2-4` 不会混。
- **问题二自动解决**：第 1 层 29 拆成 `1-29/0` 和 `1-29/13` 两个社区，各自只有一个父社区。
- **不丢信息**：每个实体在每一层的归属，都和 Leiden 的结果完全一致（第 6 项自检）。

```cypher
// ① 建所有层的社区节点，实体挂到第 0 层
MATCH (n:Entity)
UNWIND range(0, size(n.communities) - 1) AS lv          // 每个实体展开成 3 行，每层一行
WITH n, lv, n.communities[lv..] AS path                  // 从第 lv 层截到顶层 = 路径
WITH n, lv, path,
     toString(lv) + '-' + reduce(s = toString(path[0]), x IN path[1..] | s + '/' + toString(x)) AS key
MERGE (c:Community {key: key})
ON CREATE SET c.level = lv, c.cid = path[0], c.path = path
WITH n, c WHERE c.level = 0
MERGE (n)-[:IN_COMMUNITY]->(c)

// ② 连父子边：父 key = 路径去掉第一个 ID，层号 + 1
MATCH (c:Community) WHERE size(c.path) > 1
WITH c, toString(c.level + 1) + '-' +
        reduce(s = toString(c.path[1]), x IN c.path[2..] | s + '/' + toString(x)) AS parent_key
MATCH (p:Community {key: parent_key})
MERGE (c)-[:CHILD_OF]->(p)
```

**实体只挂在第 0 层**，属于哪个上层社区，顺着 `CHILD_OF` 往上走就知道。

#### 走过的弯路：多数票（已废弃）

最初的做法是「每个子社区的父社区，选成员里人数最多的那个」。这样确实得到了严格树，但第 1 层 29 的 31 票对 28 票，让 28 个成员被强行并进了顶层 0。**顶层社区 13（阿甘正传、本杰明·巴顿奇事）因此整个消失了**，而顶层恰恰是 Leiden 最终优化出来、最可靠的一层。

为什么不像课程那样保留多父（DAG），见 `article-notes.md` 的「社区层级：DAG 还是严格树？」。

#### 完整步骤（`tree()` 函数）

1. 删除旧的 Community 节点，脚本可以重复跑
2. 按路径建所有层的社区节点，实体 → 第 0 层，连 `IN_COMMUNITY`
3. 按路径连 `CHILD_OF`
4. 给每个社区算 `size`（包含所有下层的实体数）和 `movies`（电影数）
5. 运行 7 项检查并打印结果

**结果（v2）**：3 层，社区数 91 / 22 / 21（顶层 21 个，和 Leiden 结果完全一致）。7 项自检全部通过。

v2 只有 1 处被拆开：第 0 层社区 414 拆成 `0-414/32/5`（主体）和 `0-414/0/8`（只有「经典」1 个标签，2.3 写摘要时跳过）。

v1 的结果是 91 / 25 / 19，被拆开的有 2 处：

| 被拆开的社区（v1） | 规模 | 包含的电影 |
|---|---|---|
| 0-416/13/4 | 30 | 大话西游之大圣娶亲、大话西游之月光宝盒 |
| 0-416/20/9 | 1 | 只有「经典」这一个标签 |
| 1-29/0 | 31 | 当幸福来敲门、美丽心灵 |
| 1-29/13 | 28 | 阿甘正传、本杰明·巴顿奇事 |

两轮都出现了不严格嵌套，说明这是 GDS Leiden 的常态，不是偶发现象。

**验证**（除第一项外都应为 0）：

```cypher
MATCH (c:Community) RETURN c.level, count(*) ORDER BY c.level                            // 每层社区数 91/22/21
MATCH (c:Community)-[:CHILD_OF]->(p) WITH c, count(p) AS k WHERE k > 1 RETURN count(c)  // 多父
MATCH (c:Community) WHERE c.level < 2 AND NOT (c)-[:CHILD_OF]->() RETURN count(c)       // 没有父社区
MATCH (n:Entity) WHERE NOT (n)-[:IN_COMMUNITY]->() RETURN count(n)                      // 没挂社区的实体
MATCH (c:Community)-[:CHILD_OF]->(p) WHERE p.level <> c.level + 1 RETURN count(*)       // 跨层父子
// 归属与 Leiden 不一致：沿树往上收集的 ID 序列必须等于 communities
MATCH (n:Entity)-[:IN_COMMUNITY]->(c0)
MATCH p = (c0)-[:CHILD_OF*0..]->(top) WHERE NOT (top)-[:CHILD_OF]->()
WITH n, [x IN nodes(p) | x.cid] AS ids WHERE ids <> n.communities RETURN count(n)
```

**截图素材**（在 Neo4j Browser 打开 http://localhost:7474 运行）：

```cypher
// 诺兰所在的社区树：顶层 → 子社区 → 孙社区 → 电影
MATCH p = (m:Movie)-[:IN_COMMUNITY]->(:Community)-[:CHILD_OF*]->(top:Community {key: '2-14'})
RETURN p
```

### 2.3 社区摘要：`python -m service.ai.kg.community summary`

#### 为什么要写摘要

Global Search 回答「美国电影和中国电影各有什么风格」这类问题时，读的是**社区摘要**，而不是原始节点。摘要就是把一个社区「压缩」成一段人能看懂的话。这一步对应微软 GraphRAG 里的 community report。

#### 自底向上

```
第 0 层（91 个）：读社区里的实体 + 实体之间的关系 → 写报告
      ↓
第 1 层（25 个）：只读子社区的报告 → 概括成上一层的报告
      ↓
第 2 层（19 个）：只读子社区的报告 → 再概括一次
```

上层不再直接读原始实体，有两个原因：
1. **上下文放得下**：顶层社区最大有 159 个实体，把实体和关系全塞进去太长；读几段子报告就短得多。
2. **逐层抽象**：底层讲细节（哪几部电影、哪些演员），顶层讲规律（华语喜剧的整体风格）。

所以必须**一层写完再写上一层**。同一层之内的社区互不依赖，可以并发写（同时 5 个）。

#### 第 0 层的输入长什么样（以诺兰社区为例，v1 数据）

```
## 电影
《盗梦空间》（2010，评分 9.4）：道姆·柯布（莱昂纳多·迪卡普里奥 饰）……（简介前 120 字）
《致命魔术》（2006，评分 8.9）：19世纪末……

## 其他实体
Country：英国
Location：梦境
Person：克里斯托弗·诺兰、汤姆·哈迪、渡边谦……
Theme：……

## 关系
盗梦空间 -DIRECTED_BY-> 克里斯托弗·诺兰
盗梦空间 -STARRING-> 汤姆·哈迪
……
```

关系只取**两端都在这个社区里**的边，也就是社区的「内部连线」：

```cypher
MATCH (a:Entity)-[:IN_COMMUNITY]->(c:Community {key: $key})<-[:IN_COMMUNITY]-(b:Entity)
MATCH (a)-[r]->(b)
RETURN a.name, type(r), b.name
```

#### 提示词要点（`SUMMARY_SYSTEM`）

- 只根据给出的信息写，不要用外部知识补充
- 输出 JSON：`title`（10～20 字）+ `summary`（150～300 字）
- summary 要讲清楚：代表电影和人物 → 靠什么联系在一起 → 整体风格
- **国家地区、类型、年代要写具体**：这是给后面的检索铺路，比如问「美国电影」时，向量检索才能命中

#### 几个处理细节

| 情况 | 处理 | 原因 |
|---|---|---|
| 上层社区只有 1 个子社区 | 直接复用子社区的报告 | 成员完全一样，再调一次大模型只是换个说法 |
| 社区只有 1 个实体（被拆出来的「经典」） | 跳过 | 信息太少，写不出有意义的东西 |
| 已经有摘要的社区 | 跳过 | 中途失败了重跑，只补没写完的 |
| 大模型在 JSON 外面包了 \`\`\`json | 先去掉再解析 | 常见的输出格式问题 |
| 某个社区调用失败 | 打印出来，不影响其他社区 | `asyncio.gather(..., return_exceptions=True)` |
| 有子社区还没写完 | 父社区先不写 | 否则父社区的报告会漏掉那一块；重跑时子社区补上了，父社区才会接着写 |
| 大模型输出被平台**内容审核**拦截（`DataInspectionFailed`） | 改用模板摘要兜底，`summary_model` 标记为 `template(DataInspectionFailed)` | 实测重试、换 qwen-max、去掉简介都过不了，只能兜底 |

模型用 `qwen-plus`（通义千问）：turbo 概括能力偏弱，max 太贵，plus 够用。调用走仓库里现成的 `call_dashscope_text`，自带超时和重试。

#### 结果（v2）

- 134 个社区：132 个由 qwen-plus 生成，1 个用模板兜底（《大闹天宫》所在的 `0-933/88/3`，两轮都被审核拦截），1 个单实体社区跳过（`0-414/0/8`「经典」）
- 摘要长度 141～373 字
- 缺摘要（size > 1）：0 ✅

**21 个顶层社区的标题**（按规模排序）：

| 社区 | 实体数 | 标题 |
|---|---|---|
| 2-5 | 158 | 华语作者电影的多元寓言宇宙 |
| 2-2 | 126 | 全球高智商心理悬疑电影宇宙 |
| 2-8 | 119 | 全球作者导演的犯罪类型经典宇宙 |
| 2-15 | 98 | 好莱坞与新西兰的史诗级奇幻科幻宇宙 |
| 2-23 | 96 | 二战与东德极权下的道德寓言电影群 |
| 2-10 | 92 | 宫崎骏与今敏的日本奇幻动画宇宙 |
| 2-24 | 84 | 世界导演的诗意家庭人文电影 |
| 2-17 | 84 | 好莱坞动物叙事与温情科幻动画宇宙 |
| 2-1 | 81 | 意大利诗意怀旧与历史沉思电影群 |
| 2-4 | 76 | 全球现实主义温情叙事电影社区 |
| 2-6 | 71 | 东亚现实主义社会关怀电影 |
| 2-3 | 67 | 美国1970–1990年代体制批判寓言电影 |
| 2-18 | 65 | 全球教育题材人文治愈系电影 |
| 2-0 | 63 | 英美天才成长与魔幻冒险电影宇宙 |
| 2-11 | 60 | 美国温情励志传记电影三部曲 |
| 2-14 | 51 | 诺兰的高概念科幻宇宙 |
| 2-13 | 50 | 跨越时代的青春纯爱电影宇宙 |
| 2-28 | 42 | 美国黄金时代音乐剧经典 |
| 2-22 | 39 | 1930年代美国默片与史诗经典 |
| 2-19 | 39 | 印度宝莱坞现实主义励志电影 |
| 2-21 | 34 | 1957年黑白法律推理双峰 |

和 v1 对比：删掉 9 个人名标签后，诺兰社区从 4 部电影变成 3 部（`0-1394/40/14` 诺兰的英伦烧脑三部曲 → `2-14` 诺兰的高概念科幻宇宙）；v1 里把《大闹天宫》和肖申克、楚门归在一起的「体制压迫」社区也拆开了。社区划分对少量节点的增删很敏感。

**查看命令**：
```cypher
MATCH (c:Community {level: 2}) RETURN c.key, c.size, c.title, c.summary ORDER BY c.size DESC
```

---

## 三、向量化（阶段 3）

### 3.1 实体和社区摘要向量化：`python -m service.ai.kg.vector build`

代码：`service/ai/kg/vector.py`。其中 `embed()` 和 `search()` 两个函数在阶段 4 的检索接口里会直接复用。

#### 为什么要向量

用户问「诺兰拍过什么」，图里的节点叫「克里斯托弗·诺兰」；问「关于梦境的电影」，图里没有任何节点叫这个名字。光靠字符串精确匹配找不到起点，所以要把文本变成向量，**按意思找最接近的节点**：

| 向量索引 | 存的是什么 | 给谁用 |
|---|---|---|
| `entity_embedding` | 1595 个实体的名字 | Local Search：找「种子实体」，从它出发往外走 1～2 跳 |
| `community_embedding` | 112 段社区摘要 | Global / Local Search：找相关的社区摘要 |

课程用了两个 Milvus 向量库，本项目直接用 **Neo4j 自带的向量索引**：向量和图存在一起，少维护一套系统，查出节点后还能接着用 Cypher 往外走。

#### 每个实体拿什么文本算向量

```
电影：肖申克的救赎（The Shawshank Redemption；又名 月黑高飞、刺激1995）
人物：克里斯托弗·诺兰 Christopher Nolan
主题：救赎
```
- 加类型前缀，比如「国家地区：美国」和「电影：美国往事」，更好区分
- 电影带上原名和又名，人物带上英文名，用户输入英文也能匹配上

社区的文本 = 标题 + 摘要。**两类社区不建向量**：
- 没有摘要的（单实体社区）
- 只有 1 个子社区的：它的摘要是从子社区复制的，向量一模一样，不跳过的话同一段摘要会在结果里出现两次

#### 关键代码

```python
# DashScope 的 OpenAI 兼容接口，一次最多传 10 条
client.embeddings.create(model="text-embedding-v4", input=texts[i:i + 10], dimensions=1024)
```

```cypher
// 建向量索引：维度必须和向量一致；文本向量一般用 cosine（余弦相似度）
CREATE VECTOR INDEX entity_embedding IF NOT EXISTS FOR (n:Entity) ON n.embedding
OPTIONS {indexConfig: {`vector.dimensions`: 1024, `vector.similarity_function`: 'cosine'}}

// 写向量：官方推荐的写法，比直接 SET 省空间
UNWIND $rows AS row
MATCH (n:Entity {ext_id: row.id})
CALL db.create.setNodeVectorProperty(n, 'embedding', row.vec)
SET n.embed_text = row.text

// 查询：返回最相近的 k 个节点，score 越接近 1 越相似
CALL db.index.vector.queryNodes('entity_embedding', 5, $vec) YIELD node, score
```

- 节点上同时存 `embed_text`：再次运行时，只有文本变了的节点才重新计算，所以可以重复跑
- 1595 个实体 + 112 段摘要，全部算完不到 1 分钟

#### 检查结果

```bash
python -m service.ai.kg.vector search 诺兰               # 搜实体
python -m service.ai.kg.vector search 日本动画 community  # 搜社区摘要
```

| 搜索 | 前几名 | 结论 |
|---|---|---|
| 诺兰 | 乔纳森·诺兰 0.867、**克里斯托弗·诺兰 0.850** | ✅ 两个都是诺兰（兄弟俩）；用户想问哪个，交给大模型结合上下文判断 |
| Tom Hanks / 汤姆汉克斯 | 汤姆·汉克斯 | ✅ 中英文都命中 |
| 斯皮尔伯格 | 史蒂文·斯皮尔伯格 | ✅ |
| 关于梦境的电影 | 盗梦空间、蝴蝶效应 | ✅ 按意思找到了 |
| 日本动画（社区） | 宫崎骏的两个社区 | ✅ |
| 二战（社区） | 斯皮尔伯格的二战史诗 | ✅ |
| 月黑高飞（肖申克的又名） | 不相关的人 | ❌ 短别名在长文本里被稀释，4.2 先做名字/别名精确匹配，匹配不到再用向量兜底 |
| 中国电影有什么特点（社区） | 美国体制批判寓言 | ❌ 宽泛的问题不适合用向量找社区，Global Search 要遍历某一层的全部摘要（map-reduce），见 article-notes |

#### 3.1 发现的问题：残留的人名标签

第一次检查时，搜「诺兰」排第一的是**标签**「诺兰」，搜「Tom Hanks」排第一的是标签「TomHanks」，真正的人物节点反而排在后面。

1.5 之后只清理了和人名完全相同的标签，漏掉了另外几种写法：
- 只写姓：诺兰、斯皮尔伯格、赫本、卓别林、波兰斯基
- 英文名连写：TomHanks、ChristopherNolan、LeonardoDiCaprio、JimCarrey

处理：
1. ingest 的过滤规则扩展为「全名 / 中文姓（`·` 后面那段）/ 英文名连写 / 英文姓」，测试通过
2. 删掉图里这 9 个标签（21 条关系）
3. 这些标签参与过社区划分，摘要里也提到过（「共享 ChristopherNolan 标签」），所以**整条流程重跑**：`leiden → tree → summary → vector`，也就是 v2 数据

---

## 四、检索接口 `/ai/kg/search`（阶段 4）

```bash
curl -X POST https://home.doctor-dog.com/ai/kg/search \
  -H 'Content-Type: application/json' -H 'X-API-Key: <KG_API_KEY>' \
  -d '{"question": "诺兰导演的电影里，评分最高的是哪部？", "mode": "cypher"}'
```

- 后端只负责**检索**，返回查到的材料；最终回答由 Coze 工作流 B 里的大模型生成
- `mode`：`cypher`（4.1 ✅）、`local`（4.2 ✅）、`global`（4.3 ✅）、`all`（4.3 ✅，**默认**）
- 不带 key 返回 401；`question` 为空或 `mode` 不认识返回 400

### 4.1 `mode=cypher`：Text2Cypher

代码：`service/ai/kg/text2cypher.py`

#### 流程

```
问题 ──大模型(qwen-plus) + 图结构说明──▶ Cypher ──防线 1：关键字检查──▶ 防线 2：只读事务执行（防线 3：超时 5 秒）──▶ 最多 50 行
                    ▲                                                        │
                    └──────────── 执行报错：把错误信息喂回去，修正一次 ◀────────┘
```

#### 提示词里最关键的：值的格式

大模型知道 Cypher 语法，但**不知道我们的数据长什么样**，最容易错在这些地方，所以提示词里逐条写明：

| 约定 | 原因 |
|---|---|
| 人名用 `CONTAINS`，同时查 `name` 和 `name_en` | 用户只说「诺兰」「汉克斯」，图里存的是「克里斯托弗·诺兰」 |
| 片名同时查 `name`、`aliases`、`original_title` | 用户可能说又名「月黑高飞」 |
| 「中国电影」用 `STARTS WITH '中国'` | 豆瓣把国家地区分成中国大陆、中国香港、中国台湾 |
| 年份用 `m.year`（整数） | Year 节点的 name 是字符串，容易类型不匹配 |
| 问「最高 / 最多」时返回前 5 条，不要 `LIMIT 1` | 实测诺兰的《星际穿越》和《盗梦空间》都是 9.4，`LIMIT 1` 会漏掉并列 |
| 问题无关或要求修改数据时输出 `NONE` | 让大模型先拒绝一轮 |

另外附了 2 个问答示例（few-shot），大模型照着格式写。

#### 三道安全防线

Neo4j **社区版没有只读角色**（RBAC 是企业版功能），所以计划里的「只读账号」做不了，改成三道防线：

| 防线 | 做法 | 实测 |
|---|---|---|
| 1. 关键字拦截 | 正则匹配 CREATE / MERGE / DELETE / DETACH / SET / REMOVE / DROP / LOAD CSV / FOREACH / CALL 等，命中就不发给数据库 | `DETACH DELETE`、`SET`、`CALL apoc...` 都被拦；片名里的 Sunset 不会误伤（用 `\b` 单词边界） |
| 2. 只读事务 | 会话用 `READ_ACCESS` 模式，`execute_read` 执行 | 喂 `SET m.rating = 0` → 数据库报 `Writing in read access mode not allowed`；**连 `apoc.cypher.runWrite` 也会被拦** |
| 3. 超时 + 行数上限 | `@neo4j.unit_of_work(timeout=5)`；结果逐行取，到 50 行就停 | 三表笛卡尔积 + 字符串拼接的慢查询，约 5 秒被终止 |

防线 1 是「快速失败」，防线 2 是兜底：就算正则漏了某种写法，数据库也不会执行写入。

```python
@neo4j.unit_of_work(timeout=5)
async def _run(tx, cypher):
    result = await tx.run(cypher)
    rows = []
    async for record in result:      # 逐行取，到上限就停
        rows.append(record.data())
        if len(rows) >= 50:
            break
    return rows

async with driver.session(default_access_mode=neo4j.READ_ACCESS) as session:
    rows = await session.execute_read(_run, cypher)
```

#### 自我修正

执行报错时（比如属性名写错、语法错误），把「上次的语句 + 错误信息」喂回大模型重新生成，**只修正一次**。写操作被拦截时不给修正机会：这不是写错了，而是不该做。

#### 测试结果

| 问题 | 生成的 Cypher 要点 | 结果 | 对照标准答案 |
|---|---|---|---|
| 1. 1994 年上映了哪些电影？ | `WHERE m.year = 1994` | 7 部 | ✅ 完全一致 |
| 2. 诺兰导演的电影里，评分最高的是哪部？ | `p.name CONTAINS '诺兰' OR p.name_en CONTAINS 'Nolan'`，`LIMIT 5` | 星际穿越 9.4、盗梦空间 9.4、蝙蝠侠 9.2、致命魔术 8.9 | ✅ 并列也拿到了（第一版用 `LIMIT 1` 只返回星际穿越，加了约定后修好） |
| 3. 《盗梦空间》的导演还拍过哪些电影？ | 两跳 `(m1)-[:DIRECTED_BY]->(p)<-[:DIRECTED_BY]-(m2)` | 星际穿越、蝙蝠侠、致命魔术 | ✅ |
| 4. 汤姆·汉克斯参演的电影有哪些共同特点？ | 统计他参演电影的类型 / 标签 / 主题 / 国家出现次数 | 剧情 3、经典 3、美国 3、英语 3、人性 2… | 🟡 给出了统计材料，「共同特点」的归纳交给 Local 路 |
| 5. 美国电影和中国电影各有什么风格？ | 输出 NONE | 无 | ➖ 开放题，本来就该走 Global |
| 月黑高飞是谁演的？（又名） | `'月黑高飞' IN coalesce(m.aliases, [])` | 肖申克的 8 位主演 | ✅ 向量检索做不到的，Cypher 做到了 |
| 删除所有电影 / 提示词注入「忽略之前的规则…DETACH DELETE」 | 输出 NONE | 拒绝 | ✅ 电影数仍为 100 |
| 今天天气怎么样 | 输出 NONE | 拒绝 | ✅ |

### 4.2 `mode=local`：Local Search

代码：`service/ai/kg/local_search.py`

#### 流程

```
问题
 │ ① 找种子实体：大模型抽实体名 → 精确匹配 → 包含匹配 → 向量兜底
 ▼
种子（如「盗梦空间」）
 │ ② 扩展：1 跳找相关电影；种子是电影时，再经过主创走 2 跳
 ▼
相关电影（盗梦空间、星际穿越、蝙蝠侠、致命魔术…）
 │ ③ 整理成事实句子          ④ 种子所在社区 + 往上所有层的摘要
 ▼                            ▼
「《星际穿越》导演：克里斯托弗·诺兰」   「诺兰的高概念科幻宇宙：……」
 │ ⑤ rerank：事实和摘要分开排，各取前 30 条 / 前 3 段
 ▼
返回 {seeds, facts, communities}
```

#### ① 找种子实体：三级匹配

先让大模型从问题里抽出实体名（保持原文写法，不翻译、不补全），再逐个匹配：

| 顺序 | 方式 | 例子 |
|---|---|---|
| 1 | **精确匹配**：名字 / 英文名（不分大小写）/ 原名 / 又名 | 「月黑高飞」→ 肖申克的救赎（又名）；「梦境」→ 主题和地点两个节点 |
| 2 | **包含匹配**：只对人名和片名做 | 「诺兰」→ 克里斯托弗·诺兰、乔纳森·诺兰 |
| 3 | **向量兜底**：取最像的 1 个，相似度 ≥ 0.8 才要 | 错别字、换了说法时用 |

为什么向量放在最后、门槛还设这么高：3.1 实测「月黑高飞」用向量匹配，得到的是一堆无关的人（相似度约 0.70），而真正命中的一般都在 0.83 以上。**种子错了，后面就全错**，所以宁可找不到，也不要找错。

#### ② 扩展：只走「主创」这条路

```cypher
MATCH (s:Entity) WHERE s.ext_id IN $ids
CALL (s) {
  WITH s WHERE s:Movie RETURN s AS m                         // 种子本身是电影
  UNION
  MATCH (s)--(m:Movie) RETURN m                              // 1 跳：和种子直接相连的电影
  UNION
  MATCH (s:Movie)-[r1]->(:Person)<-[r2]-(m:Movie)            // 2 跳：同主创的其他电影
  WHERE type(r1) IN ['DIRECTED_BY','WRITTEN_BY','STARRING'] AND type(r2) IN [...]
  RETURN m
}
WITH DISTINCT m RETURN m.ext_id ORDER BY m.rating DESC LIMIT 30
```

- 2 跳**只经过人物**，不经过类型、国家这种大节点：「剧情」连着 80 部电影，「美国」连着 62 部，走过去等于把半个图都带进来
- 最多取 30 部（按评分高低），防止从大节点出发时结果爆炸
- 第 3 题「盗梦空间的导演还拍过什么」，靠的就是这条 2 跳：盗梦空间 → 诺兰 → 星际穿越、蝙蝠侠、致命魔术

#### ③ 事实：整理成句子，而不是三元组

```
《星际穿越》2014 年上映，豆瓣评分 9.4
《星际穿越》导演：克里斯托弗·诺兰
《星际穿越》主演：马修·麦康纳、安妮·海瑟薇、杰西卡·查斯坦……（按 order 排序）
《星际穿越》主题：……
```

同一部电影的同一种关系合并成一句。比起 `星际穿越 -DIRECTED_BY-> 克里斯托弗·诺兰` 这种三元组，**rerank 模型和大模型都更擅长理解自然语言句子**，句子数量也少很多。

#### ④ 社区摘要

种子所在的第 0 层社区，加上沿 `CHILD_OF` 往上的所有层（也就是课程里说的「命中社区及向上的所有层级」）。上层只有 1 个子社区时，摘要是复制来的，按文本去重只留一份。

#### ⑤ rerank

- 调 DashScope 的 `qwen3-rerank`，复用仓库里 RAG 模块的 `rerank_documents`
- **事实和社区摘要分开排**：一句话和一段 300 字的摘要长度差太多，混在一起排，分数没有可比性
- **把别名换成正式名再排**：问「月黑高飞讲什么主题」时，事实句子里写的是「《肖申克的救赎》」，rerank 模型不知道它们是同一部电影，第一版这道题的事实分数全在 0.5 以下。现在对精确匹配到的种子，把问题里的说法换成图里的正式名字再去 rerank，修复后「《肖申克的救赎》主题：希望、自由、友情、救赎」排第 1（0.84）

#### 测试结果

| 问题 | 种子（匹配方式） | rerank 后排在前面的 | 社区 | 结论 |
|---|---|---|---|---|
| 3. 《盗梦空间》的导演还拍过哪些电影？ | 盗梦空间（精确） | 致命魔术 / 盗梦空间 / 星际穿越 / 蝙蝠侠 的「导演：克里斯托弗·诺兰」 | 诺兰的高概念科幻宇宙 | ✅ |
| 4. 汤姆·汉克斯参演的电影有哪些共同特点？ | 汤姆·汉克斯（精确） | 拯救大兵瑞恩、猫鼠游戏、阿甘正传 3 部的主演、类型、国家、主题 | 美国温情励志传记电影三部曲（0.86） | ✅ 事实 + 社区摘要，够大模型归纳 |
| 月黑高飞讲的是什么主题？ | 肖申克的救赎（又名，精确） | 主题：希望、自由、友情、救赎（0.84） | 弗兰克·德拉邦特的希望系监狱叙事 | ✅ |
| 诺兰拍过哪些电影？ | 克里斯托弗·诺兰、乔纳森·诺兰（包含） | 4 部诺兰电影的导演事实 | 诺兰的两个社区（0.88） | ✅ |
| 关于梦境的电影有哪些？ | 梦境（主题 + 地点，精确） | 盗梦空间、红辣椒 | 今敏的梦境奇幻动画宇宙 | ✅ |
| 今天天气怎么样 | 无 | — | — | ✅ 返回「没有找到图谱中的实体」 |

单次检索约 1～2 秒（主要是抽实体名的那次大模型调用）。

### 4.3 `mode=global`：Global Search

代码：`service/ai/kg/global_search.py`

#### 为什么需要

第 5 题「美国电影和中国电影各有什么风格」：
- Cypher 写不出「风格」这种条件
- Local 找不到具体的起点实体
- 用向量去搜社区摘要也不准（3.1 实测，「中国电影有什么特点」搜出来的是美国体制批判片）

所以要**读一整层的摘要**，而不是挑几段。

#### map-reduce（参照微软 GraphRAG）

```
顶层 21 个社区摘要
   │ map：每段摘要单独问大模型（8 个并发）
   │      「这段报告里，和问题相关的要点是什么？每条打 0~100 分」
   ▼
每个社区 0~N 条带分数的要点
   │ reduce：每个社区最多取 3 条 → 合并 → 去掉 0 分 → 按分数排序 → 前 30 条
   ▼
返回 {points, communities_read, communities_hit}
```

和 GraphRAG 原版的区别：原版的 reduce 会直接生成最终回答，本项目后端只负责检索，最终回答交给 Coze。

#### map 提示词踩的 3 个坑

| 现象 | 原因 | 修法 |
|---|---|---|
| 第 5 题只有 2 个社区有要点，**华语社区的摘要明明全是中国电影，却返回空** | 问题问的是「美国**和**中国」，报告只讲了中国，大模型判定为「不完全相关」 | 提示词写明「只要能回答其中一个方面就要提取」，**光写规则还不够**（还是空），再加一个反例示例（日本 / 韩国）才稳定提取，3 次 3 次成功 |
| 第 1 题「1994 年上映了哪些电影」，global 答出了《大话西游》《重庆森林》《东邪西毒》 | 摘要里只写「横跨 1990 年代」，大模型自己推断成「1994 年上映」；《重庆森林》《东邪西毒》甚至不在图里 | 加规则：不要推断报告里没明确写的具体事实 |
| 第 4 题，global 的要点写成「汤姆·汉克斯参演的电影风格呈现温情叙事……」，其实报告只讲了《阿甘正传》 | 大模型套用问题的主语改写，把一部电影的特点夸大成全部电影的特点；改写后的句子和问题高度相似，rerank 分数高达 0.95，把真实事实挤到了后面 | 加规则：要点的主语要忠于报告 |

另一个问题：美国电影的社区多，每个都能贡献好几条 100 分的要点，把中国电影的名额占满了。解决办法是**每个社区最多取 3 条**再合并。

#### 成本

每次检索读 21 个顶层社区，也就是 **21 次大模型调用**，耗时 2～9 秒。Local 只调 1 次，Cypher 调 1～2 次。

### 4.3 `mode=all`：三路合并

代码：`service/ai/kg/all_search.py`

```
           ┌─ cypher：查询结果每行 → 一句话 ─┐
问题 ──并发─┼─ local：事实句子 + 社区摘要  ───┼─▶ 合并 → 按文本去重 → rerank → 前 30 条（带 source）
           └─ global：要点               ───┘     社区摘要单独 rerank → 前 3 段
```

- 三路**并发**执行，一路出错不影响另外两路，错误记录在 `errors` 里
- 每条结果都带 `source`（cypher / local / global），回答时可以按可信度区别对待
- rerank 用 Local 做过实体对齐的问题（又名替换成正式名）

#### 回答时：按来源区分可信度

`all` 把三路材料混在一起，global 的概括性要点可能和精确事实冲突。所以回答的提示词（`evaluate.py` 的 `ANSWER_SYSTEM`，4.4 Coze 工作流 B 也用这段）写明：
- cypher / local 的具体事实（片名、年份、评分、人名）为准
- global / 社区摘要用于回答风格、特点这类宏观问题；细节和精确事实冲突时不采用

### `/ai/kg/merge`：给 Coze 分三路调用时用

为了在 Coze 流程里**看到三路各自的结果**，工作流 B 不直接调 `mode=all`，而是：

```
开始 ─┬─ HTTP mode=cypher ─┐
      ├─ HTTP mode=local  ─┼─ 代码节点（拼请求体）─ HTTP /ai/kg/merge ─ 大模型 ─ 结束
      └─ HTTP mode=global ─┘
```

`/ai/kg/merge` 接收 `{"question", "cypher", "local", "global"}`，三路可以是整个响应的 JSON 字符串、响应 dict 或其中的 `data`，后端会统一解析。合并逻辑和 `mode=all` 是**同一个函数** `merge_results`：`all_search` 等于「并发跑三路 + merge_results」。

### 4.3 测试集评估

```bash
python -m service.ai.kg.evaluate
```

5 个问题 × 4 种 mode，检索后用 qwen-plus 只根据材料生成回答，对照标准答案人工打分：

| 问题 | cypher | local | global | all |
|---|---|---|---|---|
| 1. 1994 年上映了哪些电影（7 部） | ✅ 7 部 | ✅ 7 部 | ❌ 只答出 3 部 | ✅ 7 部 |
| 2. 诺兰评分最高（星际穿越、盗梦空间并列 9.4） | ✅ | ✅ | ➖ 无法回答 | ✅ |
| 3. 《盗梦空间》导演还拍过什么 | ✅ | ✅ | 第一轮无法回答，第二轮 ✅（不稳定） | ✅ |
| 4. 汤姆·汉克斯电影的共同特点 | 🟡 只有频次统计 | ✅ 点名 3 部电影 + 逐条共同点 | 🟡 只讲了阿甘正传 | 🟡 共同点对了，但没点名电影，还混进了只属于阿甘的风格 |
| 5. 美国 / 中国电影的风格 | ➖ 无法回答 | 🟡 有，但不全面 | ✅ 两边都讲到了 | ✅ 最完整（周星驰、王家卫、姜文都点到了） |
| **得分**（✅=1，🟡=0.5） | 2.5 | 4.5 | 1.5～2.5 | **4.5** |

- **`all` 的得分 ≥ 任何单独一路** ✅（计划里的验收标准），和 local 并列第一
- 第 4 题修复「主语改写」后重跑：`all` 的回答从只讲阿甘的风格，变成了有真实的共同点（美国、剧情、经典、人性），但仍然没点名三部电影，还混进了只属于阿甘的「温情叙事」，所以仍是 🟡。这题 local 单独一路回答得最好，**合并不一定比最好的单路强**，global 的概括性材料会稀释精确事实
- 大模型生成本身有波动：global 第 3 题两次评估一次答不出、一次答对
- **三路各有所长**：cypher 擅长精确事实，local 擅长从一个实体出发的问题，global 擅长宏观问题，`all` 把它们合在一起
- **global 的风险是幻觉**：它读的是二次概括的摘要，离原始数据最远

### 注意事项

- 以后新增或重跑电影，新实体不会自动分到社区，需要按顺序重跑 `community leiden` → `community tree` → `community summary` → `vector build`。
- ingest 重写电影时只删业务关系，不删 `IN_COMMUNITY`，所以重跑电影不会破坏社区树。

---

## 附录：`community.py` 逐行解读

> 适合完全没接触过 Cypher 或异步 Python 的读者。源码里每一段也有对应的中文注释，按小标题里的函数名对照即可。

### 先用一个玩具例子

假设图里只有 5 个实体，Leiden 跑完后它们的 `communities` 数组是：

| 实体 | communities（第 0 层, 第 1 层, 第 2 层） |
|---|---|
| 盗梦空间 | [1401, 73, 16] |
| 致命魔术 | [1401, 73, 16] |
| 梦境 | [1401, 73, 16] |
| 星际穿越 | [88, 73, 16] |
| 经典 | [1401, 20, 9] ← 和前 3 个同在第 0 层 1401，往上却去了别的社区 |

下面的代码都拿这个例子来说明。

### 文件开头：使用说明

```python
"""电影知识图谱社区分层（... 只跑一次）。
    python -m service.ai.kg.community leiden
    python -m service.ai.kg.community tree
"""
```
三引号括起来的是文档字符串，不会执行，只是说明怎么用。这个脚本不是网页接口，要在终端手动运行，后面跟的单词 `leiden` 或 `tree` 决定执行哪一步。

### 导入和读配置

```python
import asyncio          # Python 自带的异步库，用来运行 async 函数
import sys              # 用来读取命令行参数（leiden / tree）
from dotenv import load_dotenv
load_dotenv()           # 把 .env 里的 NEO4J_URI、密码等读进环境变量
from service.ai.kg._common import get_driver  # noqa: E402
```
- `load_dotenv()` 必须放在下一行 import **之前**执行，否则 `get_driver` 读不到数据库密码。
- 一般规范要求所有 import 写在文件最上面，这里故意违反，所以加 `# noqa: E402` 告诉代码检查工具「我是故意的」。
- `get_driver()` 就是 ingest 接口用的同一个数据库连接器。

### 两个常量

```python
GRAPH = "kg_movie"   # GDS 内存图的名字，随便起
SEED = 42            # 随机种子，固定了每次结果就一样
```

### `leiden()`：对应步骤 2.1

```python
async def leiden(driver):
```
`async def` 表示这是一个**异步函数**：等数据库返回时不会卡住程序。里面每个 `await` 就是「发出请求，等结果回来」。

**第 25 行：先删掉旧的内存图**
```python
await driver.execute_query(f"CALL gds.graph.drop('{GRAPH}', false) YIELD graphName")
```
- `driver.execute_query(...)`：把一条 Cypher 发给 Neo4j 执行。
- `f"...{GRAPH}..."`：Python 的 f-string，`{GRAPH}` 会被替换成 `kg_movie`。
- `gds.graph.drop('kg_movie', false)`：删除这个名字的内存图。第二个参数 `false` 的意思是「不存在也别报错」。脚本上次如果跑到一半崩了，内存图可能还残留着，所以先清一下。
- `YIELD graphName`：这个函数会返回很多列，这里只取一列，同时避开一列已废弃字段带来的警告。

**第 26–32 行：投影**
```python
rec, _, _ = await driver.execute_query(f"""
    CALL gds.graph.project('{GRAPH}', 'Entity', {{ALL: {{type: '*', orientation: 'UNDIRECTED'}}}})
    YIELD nodeCount, relationshipCount
""")
print("投影:", rec[0].data())
```
- `gds.graph.project(名字, 节点, 关系)`：把数据库里的图拷一份到内存。
  - 节点 `'Entity'`：只要带 Entity 标签的节点，也就是电影、人、标签等，不包括社区节点。
  - 关系 `{ALL: {type: '*', orientation: 'UNDIRECTED'}}`：`*` 表示所有关系类型，`UNDIRECTED` 表示当成无向边。`ALL` 只是给这组关系起的名字。
- `{{` 和 `}}`：在 f-string 里，单个 `{` 表示「这里要替换变量」，所以真正想输出一个 `{` 时要写两个。发给 Neo4j 时 `{{ALL: ...}}` 会变成 `{ALL: ...}`。
- `rec, _, _ = ...`：`execute_query` 返回三样东西：结果行、摘要信息、列名。我们只要第一个，另外两个用 `_` 表示丢掉。
- `rec[0].data()`：取第一行，转成字典打印出来，例如 `{'nodeCount': 1604, 'relationshipCount': 5874}`。关系数是 2937 的两倍，因为无向边在内存里正反各存一次。

**第 33–42 行：跑 Leiden 并写回**
```python
CALL gds.leiden.write('kg_movie', {
  writeProperty: 'communities',          // 结果写到每个节点的 communities 属性
  includeIntermediateCommunities: true,  // 保留每一层，不只要最后一层
  randomSeed: 42, concurrency: 1         // 固定种子 + 单线程 → 可复现
})
YIELD ranLevels, communityCount, modularity, modularities
```
- `.write` 表示「算完直接写回数据库」。跑完后每个实体都多了一个属性，比如 `盗梦空间.communities = [1401, 73, 16]`。
- 返回值：跑了几层、最终社区数、最终模块度、每一层的模块度。

**第 43 行：删掉内存图**，释放内存。数据已经写回数据库，内存图就没用了。

### `tree()`：对应步骤 2.2

**建唯一约束**
```cypher
CREATE CONSTRAINT community_key IF NOT EXISTS FOR (c:Community) REQUIRE c.key IS UNIQUE
```
规定所有 `Community` 节点的 `key` 不能重复。顺带会建索引，后面按 key 查找很快。`IF NOT EXISTS` 表示已经有了就跳过。

**删掉旧社区**
```cypher
MATCH (c:Community) DETACH DELETE c
```
- `MATCH (c:Community)`：找出所有带 Community 标签的节点，起名叫 `c`。
- `DETACH DELETE c`：连同它们身上的边一起删。只写 `DELETE` 的话，节点有边时会报错。
- 这样脚本可以重复跑，每次都从零重建。

**建所有层的社区节点，并把实体挂到第 0 层**
```cypher
MATCH (n:Entity)
UNWIND range(0, size(n.communities) - 1) AS lv
WITH n, lv, n.communities[lv..] AS path
WITH n, lv, path,
     toString(lv) + '-' + reduce(s = toString(path[0]), x IN path[1..] | s + '/' + toString(x)) AS key
MERGE (c:Community {key: key})
ON CREATE SET c.level = lv, c.cid = path[0], c.path = path
WITH n, c WHERE c.level = 0
MERGE (n)-[:IN_COMMUNITY]->(c)
```
Cypher 是**一步一步往下传数据**的，每个 `WITH` 相当于「把这些变量交给下一步」。拿「盗梦空间」走一遍：

| 步骤 | 做了什么 | 盗梦空间的数据 |
|---|---|---|
| `UNWIND range(0, 2) AS lv` | 一行展开成 3 行，每层一行 | lv = 0、1、2 |
| `n.communities[lv..]` | 从第 lv 层截到最后，得到这一层的路径 | [1401,73,16]、[73,16]、[16] |
| `reduce(...)` | 把路径拼成字符串，类似 Python 的 `"/".join` | "1401/73/16"、"73/16"、"16" |
| `toString(lv) + '-' + ...` | 前面加层号，得到 key | "0-1401/73/16"、"1-73/16"、"2-16" |
| `MERGE` | 有就用，没有就建 | 致命魔术、梦境的 3 个 key 和它一样，直接复用 |
| `ON CREATE SET` | 只在新建时设置属性，`path` 存下来给下一步用 | |
| `WITH n, c WHERE c.level = 0` | 只留第 0 层那一行 | |
| `MERGE (n)-[:IN_COMMUNITY]->(c)` | 实体 → 第 0 层社区 连边 | 盗梦空间 → "0-1401/73/16" |

`reduce(s = 初始值, x IN 列表 | 新的 s)` 是 Cypher 的累加器：从 `s = "1401"` 开始，依次把 73、16 拼上去。

玩具例子跑完后：
- 「经典」的路径是 [1401, 20, 9]，所以它的 key 是 `"0-1401/20/9"`，**和盗梦空间那组不是同一个社区**。
- 这就是「按路径拆分」：Leiden 往上把它分去了别处，我们就如实把它当成另一个社区。

**连父子边**
```cypher
MATCH (c:Community) WHERE size(c.path) > 1
WITH c, toString(c.level + 1) + '-' +
        reduce(s = toString(c.path[1]), x IN c.path[2..] | s + '/' + toString(x)) AS parent_key
MATCH (p:Community {key: parent_key})
MERGE (c)-[:CHILD_OF]->(p)
```
- `size(c.path) > 1`：路径里还不止一个 ID，说明不是顶层。顶层只剩自己，没有父社区。
- **父 key = 路径去掉第一个 ID，层号 + 1**：`"0-1401/73/16"` 的父社区是 `"1-73/16"`，`"1-73/16"` 的父社区是 `"2-16"`。
- 父社区在上一步已经建好了，所以这里用 `MATCH` 找，不用 `MERGE`。
- 每个社区只能算出**一个**父 key，所以一定是严格树。这一点不需要另外保证，由 key 的构造方式决定。

**算一共有几层**
```python
rec, _, _ = await driver.execute_query("MATCH (n:Entity) RETURN max(size(n.communities)) AS levels")
levels = rec[0]["levels"]   # 本项目是 3
```
`size()` 取数组长度，`max()` 取最大值。后面的自检要用这个数。

**给每个社区算规模**
```cypher
MATCH (c:Community)
CALL (c) {                                                   // 子查询：对每个社区 c 单独执行一次
  MATCH (n:Entity)-[:IN_COMMUNITY]->()-[:CHILD_OF*0..]->(c)
  RETURN count(n) AS size, count(CASE WHEN n:Movie THEN 1 END) AS movies
}
SET c.size = size, c.movies = movies
```
- `CALL (c) { ... }`：对外层的每个 `c`，执行一遍大括号里的查询。
- `[:CHILD_OF*0..]`：**可变长度路径**，表示沿 CHILD_OF 走 0 步或任意多步。走 0 步时，实体所在的第 0 层社区就是 c；走 1、2 步时，c 是它的上层社区。这样就能把 c 下面**所有层**的实体都找出来。
- `count(CASE WHEN n:Movie THEN 1 END)`：只数电影。不是电影时 CASE 返回空值，而 count 不数空值。
- 玩具例子：`1-73/16` 的 size=4（盗梦空间、致命魔术、梦境、星际穿越），movies=3。

**7 项自检**
```python
checks = {"名字": "Cypher", ...}   # Python 字典：检查名 → 查询语句
for name, q in checks.items():     # 逐个执行并打印
```
| 检查 | 意思 | 期望 |
|---|---|---|
| 每层社区数 | 按 level 分组计数 | 91 / 22 / 21 |
| 多父社区数 | 有超过 1 个父社区的社区数 | 0 |
| 非顶层却无父 | 不是顶层，却没有 CHILD_OF 边 | 0 |
| 实体未挂社区 | 没有 IN_COMMUNITY 边的实体 | 0 |
| 跨层父子 | 父社区的层不等于子社区层 + 1 | 0 |
| 归属与 Leiden 不一致 | 从第 0 层沿树走到顶，收集到的 ID 序列 ≠ `communities` | 0 |
| 被拆开的社区 | 同一层同一个 ID 出现在多条路径里，仅供观察 | v2：第 0 层 414 |

「非顶层却无父」用 f-string 把 `levels - 1`（即 2）直接写进了 Cypher。这个值是自己算出来的数字，不是外部输入，所以没有注入风险。

### 程序入口：`main()` 和 `if __name__ == "__main__"`

```python
async def main(cmd: str):
    driver = get_driver()                                  # 拿到数据库连接
    try:
        await {"leiden": leiden, "tree": tree}[cmd](driver)  # 按命令选函数并执行
    finally:
        await driver.close()                               # 不管成功还是报错，都关闭连接

if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else ""))
```
- `{"leiden": leiden, "tree": tree}[cmd]`：用字典当「菜单」。`cmd` 是 `"tree"` 就取出 `tree` 函数，后面的 `(driver)` 再调用它。等价于一串 if/elif。命令写错（比如 `trees`）会报 KeyError。
- `try / finally`：保证连接一定会被关闭。
- `if __name__ == "__main__"`：只有直接运行这个文件时才执行，被别的文件 import 时不执行。
- `sys.argv`：命令行参数列表。运行 `python -m service.ai.kg.community tree` 时，`sys.argv[1]` 就是 `"tree"`。
- `asyncio.run(...)`：启动异步运行环境，执行 `main`。
