# Knowledge Graph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for the backend and parallel frontend delegation.

**Goal:** 在现有 AI 工作台中浏览真实电影图谱、对比三路检索并生成有依据的回答。

**Architecture:** service-home 增加受 KG 密钥保护的统计、子图与回答接口；doctor-dog-web/apps/ai 复用现有请求层、主题与 ECharts，浏览器并行检索后合并并请求回答。

**Tech Stack:** FastAPI、Neo4j Python driver 6、React 18、Ant Design 6、ECharts 6、Vite 5。

**Spec:** docs/superpowers/specs/2026-11-10-knowledge-graph-design.md

## Global Constraints

- 不改 Coze 现有接口签名，不绕过 X-API-Key。
- 无新依赖；无密钥持久化；不写数据库。
- 用户已确认直接按此范围执行；前端和后端在本轮完成。
- 保留已有改动，命令等待设上限，受限前端目录通过审核后的明确文件操作落地。

## Review Focus

- 空或错误密钥不触发数据库与模型调用。
- 图谱节点上限有效且每条边的端点均存在，向量不泄露到响应。
- 搜索无结果和数据库不可用有可读状态。
- 单路失败可继续合并，全路失败不生成虚构回答。
- 重复查询、切换连接时旧请求不覆盖新状态；390px 无横向滚动。

### Task 1: Backend dashboard APIs

**Files:** service/ai/kg/dashboard.py、routes/ai.py、tests/test_kg_dashboard.py。

**Interfaces:** 生产与消费的精确字段见 Spec 接口约定。

- [ ] 写鉴权、参数校验、子图裁剪、空材料与回答模型失败的 unittest 测试，执行并确认缺少 dashboard 模块而失败。
- [ ] 实现 kg_overview_api、kg_graph_api、kg_answer_api，复用 check_api_key/get_driver/call_dashscope_text。
- [ ] 使用 _ai_route 注册三条路由，运行测试和路由导入检查。
- [ ] 真实只读验证统计、邻域查询和一题回答。

### Task 2: Frontend page

**Files:** apps/ai/src/service/knowledge-graph.ts、pages/skills/KnowledgeGraph.tsx 与局部 CSS/图组件、config/routes.tsx、layouts/MainLayout.tsx 及页面测试。

**Interfaces:** 只使用 Spec 中接口；request.ts 已解开 HTTP 外层，继续用 unwrapApiResponse 解业务层。

- [ ] 先写连接与三路部分失败/全失败的行为测试并确认新页面缺失而失败。
- [ ] 实现内存密钥连接、统计、ECharts 有界图、实体搜索/类型/详情。
- [ ] 实现三路并行状态与证据展示、merge/answer、错误和空结果，使用请求序号丢弃过期结果。
- [ ] 在 skillsRoutes 和 skillItems 添加入口，执行测试、tsc 和 build。

### Task 3: Integration and delivery

- [ ] 对新增文件做独立审查并修复有证据的问题。
- [ ] 启动或复用现有服务，浏览器检查真实入口、图谱、问答与 390px。
- [ ] 更新 task.json（新增本次任务，独立于旧未完成任务）与 progress.txt，如实记录结果。
- [ ] 仅提交本次文件及路由的本次增量；遵守数据库/依赖/构建阻塞规则后推送两个仓库。
