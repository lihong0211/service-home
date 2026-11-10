# 知识图谱页面

用户于 2026-11-10 确认按「交互式图谱浏览＋三路检索对比＋最终回答」直接开发。前端使用用户指定的 doctor-dog-web/apps/ai，替代旧任务说明中的 ai-dashboard。

## 范围与实现选择

沿用已有电影 Neo4j 图谱和三路检索实现。页面入口为 /ai/skills/knowledge-graph，菜单位于 RAG 附近，遵守 apps/ai/DESIGN.md 的暗色翠绿主题。

采用同一页面的图谱浏览和检索问答两个页签。相比只做问答，这一方案能查看实体、关系与检索依据；相比加入导入/重建管理，它直接覆盖用户确认的首版范围。使用现有 ECharts 6，不引入图组件依赖。

图谱浏览展示真实统计、可搜索的有界子图、实体类型筛选及点击节点后的属性和相邻关系。实体使用已有 ext_id，响应不包含 embedding 等大属性，单次节点上限 300。支持缩放、拖拽、键盘可操作的实体列表和移动布局。

检索问答并行调用原 cypher/local/global 接口，分别展示运行状态、耗时、材料和失败原因。成功材料经过原 merge 接口后交给新增 answer 接口。一路失败保留其余结果；全路失败不生成回答。最终回答优先依据 cypher/local 的精确事实，宏观材料标明来源。

所有 KG 接口继续要求 X-API-Key。用户追加要求本地免手输：Vite 从 doctor-dog-web/.env 的 KG_API_KEY 读取密钥，限 /ai/kg 代理向后端添加请求头；客户端只接收自动连接的布尔标志，不接收密钥。未配置本地代理或生产静态部署保留内存密钥输入方式，不写 storage，不编入构建产物。所有数据库调用只读，不提供新增、删除、重建功能。

## 接口约定

沿用统一 {code:0,msg:'success',data:...} 响应。

- GET /ai/kg/overview -> {entities,relations,movies,communities,entity_types:[{type,count}],community_levels:[{level,count}]}。
- GET /ai/kg/graph?query=&entity_type=&entity_id=&limit=120 -> {nodes:[{id,name,type,properties}],edges:[{id,source,target,type}],truncated:boolean}。limit 为 10..300 的整数；空筛选默认展示评分最高的电影及邻居；entity_id 指定节点邻域；搜索包含实体名、英文名与别名。
- POST /ai/kg/search {question,mode}：原接口不变。
- POST /ai/kg/merge {question,cypher,local,global}：原接口不变。
- POST /ai/kg/answer {question,context} -> {answer}。context 为 merge 的 data，必须为对象；无 items/communities 时直接返回资料不足，不调用模型。

错误返回 400（输入）、401（密钥）、503（图谱访问失败）、502（回答模型失败），页面展示后端具体错误。问句长度限制为 2000 字，回答材料截取到有界上下文。

## 验收

后端测试覆盖鉴权先于数据库、非法参数、节点预算与边端点一致、隐藏向量、空材料不调用模型。前端测试覆盖未连接状态、三路部分失败与全失败、节点详情和最终回答。完成类型检查和生产构建，并验证桌面及 390px 布局、真实图谱和一条精确问答。

保留两个仓库已有改动；仅提交本任务明确产生的内容。当前 checkout 包含未提交的现有 KG 实现，原地增量接入，避免创建不含这些文件的 worktree。
