# 电影知识图谱检索：Coze + Neo4j 实战

用豆瓣 Top250 前 100 部电影构建知识图谱，在 Coze 里实现三路检索：Text2Cypher、Local Search、Global Search。

- 本文件：项目方案 + 分步计划（相对稳定）
- [worklog.md](worklog.md)：每一步的执行记录（持续追加，后续整理成公众号文章）
- [backend.md](backend.md)（后端实现说明）、[article-notes.md](article-notes.md)：原理讲解（公众号素材，如三路检索的区别）
- [top100.json](top100.json)：电影清单（排名、豆瓣 ID、片名、IMDb ID）
- `images/`：截图，命名为 `步骤号-说明.png`，如 `0.1-gds-version.png`

---

## 1. 背景

参考课程：叶小钗 AI 课 · 知识图谱实操（303 林枫山分享）。

课程流程：Coze 抽取三元组写入 AuraDB 免费版 → 导出到本地社区版做 GDS 社区分层 → 经火山 TOS 导回 Aura → Milvus 建两个向量库 → Coze 三路检索。

课程绕了一圈迁移，是因为 **AuraDB 免费版不支持 GDS**，同时又要求能在线演示。本项目用一个自建 Neo4j 完成全部步骤，不做迁移。

### 相对课程的改动


| 课程做法                                 | 本项目做法                                                   | 原因                                                                                                             |
| ------------------------------------ | ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Aura ↔ 本地社区版来回迁移，经 TOS 中转            | Mac Docker 跑一个 Neo4j（GDS + APOC）                        | 不迁移，没有 ID 错乱风险                                                                                                 |
| Coze 直接调 Neo4j HTTP API，Cypher 写在节点里 | Coze 调 service-home `/ai/kg/*`，Cypher 放在后端              | 好调试，Neo4j 不暴露公网                                                                                                |
| 两个 Milvus 向量库                        | Neo4j 自带向量索引                                            | 少维护一套系统                                                                                                        |
| 10 条一批绕过 Coze 1000 次执行限制             | 每部电影只调 1 次后端接口                                          | 60 部电影离上限很远                                                                                                    |
| 三路结果分开输出                             | `mode=all` 合并 + 去重 + DashScope rerank                   | 补上多路召回合并                                                                                                       |
| 社区呈现"多父节点"，被当成 DAG                   | 社区 key 按路径定（层号 + 本层 ID + 往上所有层 ID），校验为严格树且归属与 Leiden 一致 | Leiden 每层都把节点分到唯一社区，多父不是数据本身的属性。实测原因：不同层 ID 撞号，以及 GDS Leiden 中间层不严格嵌套，路径 key 两个都解决，详见 [backend.md](backend.md) |
| 用豆包做 Base64 编码                       | 本地 `echo -n 'user:pass' | base64`                       | 不把凭证交给第三方                                                                                                      |


---



## 2. 架构

```
Coze 工作流 A（建图）  ─┐
                        ├─(内网穿透 + X-API-Key)─▶ service-home (Mac) ──bolt://localhost:7687──▶ Neo4j (Mac Docker)
Coze 工作流 B（问答）  ─┘                                   │
                                                            └─▶ DashScope（embedding / rerank / LLM）
```



### 分工


| 阶段            | 谁做                 |
| ------------- | ------------------ |
| 抓豆瓣数据 + 抽取三元组 | Coze 工作流 A         |
| 写入 Neo4j      | 后端 `/ai/kg/ingest` |
| 社区分层 + 社区摘要   | 后端脚本（只跑一次）         |
| 向量化           | 后端脚本               |
| 三路检索          | 后端 `/ai/kg/search` |
| 最终回答          | Coze 工作流 B 的大模型节点  |




### 图结构

```
(:Movie:Entity {imdb_id, douban_id, name, original_title, year, rating, num_raters, duration_min, summary, ext_id})
  -[:DIRECTED_BY]->       (:Person:Entity {name, name_en, ext_id})
  -[:WRITTEN_BY]->        (:Person)
  -[:STARRING {order}]->  (:Person)        主演只取前 8 位
  -[:HAS_GENRE]->         (:Genre)
  -[:PRODUCED_IN]->       (:Country)
  -[:IN_LANGUAGE]->       (:Language)
  -[:RELEASED_IN]->       (:Year)
  -[:HAS_TAG]->           (:Tag)           豆瓣用户标签
  -[:HAS_THEME]->         (:Theme)         ↓ 以下由大模型从简介抽取
  -[:SET_IN]->            (:Location)
  -[:NOMINATED_FOR]->     (:Award)
  -[:WON_AWARD]->         (:Award)
```

- 所有节点带 `Entity` 标签和随机外部 ID `ext_id`（唯一约束）；电影按 `imdb_id` 唯一，其余节点按 `name` 唯一
- 人名 `蒂姆·罗宾斯 Tim Robbins` 拆成 `name` + `name_en`

---



## 3. 分步计划

规则：一次只做一步，检查通过才进入下一步；不通过就停下排查。每步完成后在 [worklog.md](worklog.md) 记录。

### 阶段 0：环境准备（约 1 小时）


| #   | 做什么                                          | 在哪           | ✅ 检查                                           |
| --- | -------------------------------------------- | ------------ | ---------------------------------------------- |
| 0.1 | Docker 启动 Neo4j，装 GDS + APOC，数据挂载到 `~/neo4j` | Mac          | `RETURN gds.version(), apoc.version()` 返回两个版本号 |
| 0.2 | `.env` 加 Neo4j 连接信息和 `KG_API_KEY`            | service-home | `driver.verify_connectivity()` 不报错             |
| 0.3 | 准备 5 个测试问题（标准答案在 1.5 之后用 Cypher 补）           | 自己定          | 写入 worklog「测试集」                                |




### 阶段 1：建图（约半天）


| #   | 做什么                                             | 在哪           | ✅ 检查                                                     |
| --- | ----------------------------------------------- | ------------ | -------------------------------------------------------- |
| 1.1 | Coze：开始 → 豆瓣插件 → 结束，传 1 个 IMDb ID               | Coze         | 拿到完整电影 JSON                                              |
| 1.2 | 根据 JSON 设计实体类型、关系类型、三元组结构                       | 方案           | 确认方案                                                     |
| 1.3 | 后端 `/ai/kg/ingest`：校验 + MERGE 写入 + 外部 ID + 唯一约束 | service-home | curl 写入后能查到；同一份数据写两次节点数不变                                |
| 1.4 | Coze 工作流 A：循环 → 大模型抽取 → 调后端，先跑 3 部              | Coze         | 3 部入库，各标签计数合理                                            |
| 1.5 | 跑完全部电影                                          | Coze         | 100 部全部入库（课程 60 部约 1500 节点 / 7000 关系，本项目预计 2 倍左右），失败列表为空 |




### 阶段 2：社区分层 + 摘要（约 1 天）


| #   | 做什么                                                                | 在哪   | ✅ 检查                                    |
| --- | ------------------------------------------------------------------ | ---- | --------------------------------------- |
| 2.1 | 图投影 + Leiden **只跑一次**（`concurrency: 1`、固定 `randomSeed`），社区 ID 写回节点 | 后端脚本 | 每个实体都有各层社区 ID                           |
| 2.2 | 生成社区节点（key 按路径定），建父子边、实体-社区边                                       | 后端脚本 | 多父节点数 = 0（严格树），归属与 Leiden 不一致数 = 0      |
| 2.3 | 大模型自底向上生成社区摘要                                                      | 后端脚本 | `summary IS NULL` 为 0（单实体社区除外）；抽 3 条人工看 |




### 阶段 3：向量化（约 2 小时）


| #   | 做什么                                | 在哪   | ✅ 检查                                       |
| --- | ---------------------------------- | ---- | ------------------------------------------ |
| 3.1 | DashScope 向量化实体名、社区摘要，建 Neo4j 向量索引 | 后端脚本 | `SHOW VECTOR INDEXES` 为 ONLINE；搜"诺兰"第一条是诺兰 |




### 阶段 4：检索 + 问答（约 1～1.5 天）


| #   | 做什么                                                  | 在哪           | ✅ 检查                      |
| --- | ---------------------------------------------------- | ------------ | ------------------------- |
| 4.1 | `/ai/kg/search` `mode=cypher`：生成 Cypher，拦截写操作，只读账号执行 | service-home | 测试集简单题答对；DELETE 被拒绝       |
| 4.2 | `mode=local`：种子实体 → 1～2 跳 → 社区摘要 → rerank            | service-home | 测试集通过；结果含实体、三元组、社区摘要      |
| 4.3 | `mode=global` + `mode=all`（合并 + 去重 + rerank）         | service-home | `all` 答对数 ≥ 任一单路          |
| 4.4 | Coze 工作流 B：调 `/ai/kg/search` → 大模型回答，带 `X-API-Key`   | Coze         | 5 个测试问题回答正确；不带 Key 返回 401 |


---



## 4. 公众号素材清单

执行时顺手收集，写文章时直接用：

- [ ] Neo4j Browser 里整张图的截图（阶段 1 结束、阶段 2 结束各一张）
- [ ] 社区树的截图（某个顶层社区展开到底层）
- [ ] Coze 工作流 A、B 的全貌截图
- [ ] 三路检索同一问题的回答对比截图
- [ ] 每个踩坑点的报错截图 + 解决方法（记在 worklog 的「踩坑」里）