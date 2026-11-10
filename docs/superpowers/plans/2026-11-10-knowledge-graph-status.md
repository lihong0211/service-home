# 知识图谱页面恢复记录

状态：已落地正式目录，真实联调通过。service-home 在3001运行，doctor-dog-web/apps/ai 的 Vite 在5174运行；本地页面自动从服务器侧环境配置连接，无需手输密钥。以下历史阻碍记录仅供排查。

## 最终验收（2026-11-10）

- 用户切换完全访问后，root 将8个已审核前端文件按SHA256核对复制到真实项目；后续增加服务器代理自动鉴权。
- 后端：18项测试通过，实际应用导入及12条双前缀KG路由通过；真实统计100部电影、1595实体、2925关系、134社区。子图limit60返回60节点、52条边；诺兰搜索返回6节点、11条边。
- 前端：真实项目19项测试通过，tsc与生产构建通过，git diff --check通过。390px视口scrollWidth与innerWidth均390，无横向溢出。
- 浏览器完整问答“1994年电影”三路均完成，最终完整返回7部及评分；“诺兰最高评分”正确保留星际穿越、盗梦空间并列9.4。
- 自动连接：KG_API_KEY仅复制到被gitignore的doctor-dog-web/.env，浏览器无密码输入框。无header请求本地代理overview为200；直连后端无key仍401。dist和dev变换源码未出现实际密钥。
- MCP浏览器工具仍超时，已停用；使用本机gstack browse验证真实页面并截图。截图位于docs/kg-movie/images/2026-11-10-knowledge-graph-*.png。

## 最新更正与进度

- 之前将检查进程缺环境变量误判为项目缺密钥。docker-compose.yml 注释说明密钥原来在 ~/.zshrc，交互式 zsh 验证可读，已向用户说明并恢复实现。
- 用户随后要求 config/ai.py 配置迁移到 .env：保留用户已填的 API Key、Base URL，追加3个默认模型变量；config.ai 以绝对路径加载 .env，启动环境优先，原有调用者兼容。
- 后端3项审查问题及来源去重问题均已修复并有回归测试，15项KG测试通过；配置迁移3项测试通过，总计18项。
- 前端最终 Vitest 6文件18项通过，tsc和生产构建通过；原始失败已修复。文件清单与SHA256位于 /private/tmp/kg-ui-stage-20261110/frontend-manifest.json，统一补丁位于 frontend.patch。新增canvas选中回归验证不会重建布局。
- 按实际启动顺序先导入app.app再导入routes.ai，导入和12条KG路由注册通过；先前单独导入routes触发的循环不是正常启动故障，未修改无关模块。
- 对doctor-dog-web五个新文件的apply_patch审核等待20秒未返回，已停用该写入通道。需核对实际文件是否落地；不要把未返回视为成功。真实菜单和路由尚未应用。
- 下面原始阻塞与审查记录保留作为历史，以上最新状态优先。数据库、模型、浏览器真实集成仍未验证，task.json未更新。

## 当前文件和验证

- 后端 dashboard.py 已实现并注册 overview、graph、answer 三条路由，原 Coze 接口不变。
- tests/test_kg_dashboard.py 的 11 项 unittest 通过，均为离线测试。
- 前端代码在 /private/tmp/kg-ui-stage-20261110，真实 doctor-dog-web/apps/ai 尚未修改。原路由和菜单文件哈希在 stage/original-hashes.json。
- 前端 tsc exit 0，生产构建 exit 0（7.87秒）。最初4项行为测试通过；补充过期请求测试后完整 suite 有3项失败：其中一项是 Antd 两字按钮可访问名“重 置”与测试选择器“重置”不符，另外2项尚未定位。收到停止指令后未继续修改或测试。
- 两名 agent 均已停止；没有遗留构建进程。task.json 尚未更新。

## 阻碍

- load_dotenv('.env') 后 config.ai.dashscope_api_key() 返回空，KG_API_KEY 非空；所需变量名为 DASHSCOPE_API_KEY。未输出或复制密钥。
- AGENTS.md 规定 .env 缺少 API Key 时两个仓库均不提交并停止。
- 完整路由导入触发已有循环导入：routes -> service.ai.media.video_gen_task -> app.app -> create_app -> routes.api_router。没有修复无关模块。
- 当前沙箱禁止 socket.connect。只读联调权限审核约30秒未返回，已终止等待；未确认该只读命令是否实际运行。Playwright navigate 超过20秒未返回，已停用。
- 真实数据库、HTTP、模型联调和截图均未完成。

## 恢复后先修复的独立审查问题

1. graph 的 seed_limit=min(limit,12) 在 limit=10..12 时占满节点预算，邻居均被裁掉。先补测试，为邻居预留预算。
2. answer 裁剪材料前未按 source 优先级排序；较大的 global 要点可能挤掉后方 cypher/local。先补测试，再稳定排序精确事实优先。
3. wait_for(to_thread(...),25) 只取消等待，不终止底层共享 helper 的60秒请求及重试。需给本功能底层调用设置受控超时，避免请求超时后仍持续调用模型。

## 前端需应用的7个文件

src/service/knowledge-graph.ts、src/pages/skills/KnowledgeGraph.tsx、KnowledgeGraphCanvas.tsx、KnowledgeGraph.css、KnowledgeGraph.test.tsx、src/config/routes.tsx、src/layouts/MainLayout.tsx。文件名缩写的4个页面文件均位于 src/pages/skills/。

staging 的 vite.config.ts 仅调整临时缓存位置，不应复制回真实项目。

继续顺序：确认配置 -> 修复审查项和前端测试 -> 审核并应用前端文件 -> 构建与真实只读联调 -> 更新任务状态。验证完成前不要将 passes 改为 true。
