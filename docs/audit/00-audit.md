# Phase 0 体检报告（只读审计）

> 审计对象：本仓库 `EchoMind`（产品对外名 `FitQNA`，对应原 `OneMore / FitQNA` Python 后端）
> 审计日期：2026-12-03
> 审计基线 Commit：`6eb70c2`
> 约束声明：本阶段严格只读，未改动任何业务代码、测试代码、配置文件或评测集。所有行数与数据均来自仓库实测统计与已落盘报告文件。

---

## 0. 规模总览：量具比被测系统还重

按非虚拟环境源码逐行统计（排除 `.venv` / `.venv-win` / `__pycache__`）：

| 类别 | 包含目录 | 文件数 | 代码行数 | 占全库 Python 比例 |
|---|---|---:|---:|---:|
| 运行时业务代码 | `api` + `agents` + `core` + `memory` + `tooling` + `monitor` | 46 `.py` | **16,581** | 48.1% |
| 评测体系代码 | `evaluation/`（Python） | 16 `.py` | **9,834** | 28.5% |
| 评测前端模板 | `evaluation/templates/`（HTML/CSS/JS，4 套大屏） | 12 web | **4,286** | —（额外前端代码） |
| 测试与脚本 | `tests/`（29 个文件，含 4 个 V0 验证脚本） | 29 `.py` | **8,087** | 23.4% |
| **Python 合计** | **全仓库** | **91 `.py`** | **34,502** | **100.0%** |

核心失衡事实：
- `evaluation/` 仅 Python（9,834 行）即占全部运行时代码（16,581 行）的 **59.3%**；计入 4 套大屏模板（4,286 行）后达 **14,120 行**，相当于整个运行系统的 **85.2%**。
- `evaluation + tests` 合计 **17,921 行 Python**（51.9%），超过被测业务系统本身。
- 运行时仅 `memory/`（6,639 行）就占运行时代码的 **40.0%**，但端到端评测 `evaluation/evaluator.py` 完全没有经过 `memory/service.py`（Memory V2）。

---

## 1. 模块地图

### 1.1 目录级盘点

| 目录 | 实际文件与行数 | 真实职责（不是 README 宣称的） | 依赖方向（跨包 import） | 改动风险 |
|---|---:|---|---|---|
| `api/` | 3 `.py` / **1,566 行**<br>(`main.py` 1,483L, `routes/memory.py` 65L) | 单文件 HTTP 入口（25 个路由 + 11 个全局单例 + CLI 入口）；**同时维护 V0 `chat()` (132L) 与 V2 `_chat_v2()` (279L) 两套聊天主流程**；挂载 4 套大屏 HTML 与 MCP HTTP 端点 | `→ agents, core, evaluation, memory, monitor, tooling`（扇出 25 个内部模块） | **高** — 全局可变状态 + V0/V2 双路径耦合 + 评测/大屏强挂在业务进程内 |
| `agents/` | 2 `.py` / **2,024 行**<br>(`agent_orchestrator.py` 1,804L, `tools.py` 183L) | 4 类 Agent（General/Training/Nutrition/Escalation）、路由评分、主辅并行协作、检索门控、`ResponseComposer` 合成；所有业务角色仅靠不同 prompt/profile 区分，每类仅实例化 1 个对象 | `→ core, monitor, tooling`（与 `tooling` 双向循环依赖） | **高** — 1,804 行单文件承担路由、执行循环、门控、降级、计算校验、Trace 埋点 |
| `core/` | 9 `.py` / **1,926 行**<br>(`intent_recognizer.py` 867L, `embeddings.py` 402L, `skill_loader.py` 338L, `intent_embedding.py` 95L) | 三路意图识别 + 子问题切分 + Memory V2 候选抽取；**同时包含两套不同的 Embedding 客户端**；Skill 加载器；鉴权/脱敏/进程内锁与 Redis lease；V0 `conversation_state.py` (32L) | `→ monitor, tooling`（`intent_recognizer` 反向依赖 `tooling.fitness`，形成 `core ↔ tooling` 循环） | **高** — `IntentRecognizer` 同时承担意图、切分、计算识别、安全兜底、记忆候选抽取 5 项职责 |
| `tooling/` | 12 `.py` / **3,236 行**<br>(`tool_manager.py` 968L, `chunking.py` 677L, `knowledge_base.py` 427L, `mcp_client.py` 394L, `query_rewrite.py` 334L, `ingest_longdocs.py` 173L, `fitness/` 144L, `mcp_server.py` 56L) | 工具注册/缓存/熔断；RAG 检索全链路（ChromaDB + 4 种分片 + 4 路改写 + 4 级重排）；8 个纯标准库健身计算函数；标准 MCP 服务端与客户端（`config/mcp_servers.json` 为空） | `→ agents, core, evaluation, monitor`（**严重架构倒挂：`tool_manager.py` 运行时直接 import `evaluation.rerankers`**；`mcp_client.py` import `agents.tools`） | **高** — 运行时 RAG 强依赖 `evaluation` 包，无法独立拆离评测模块 |
| `memory/` | 18 `.py` / **6,639 行**<br>(`stores/postgres.py` 977L, `service.py` 705L, `stores/in_memory.py` 621L, `conversation_memory.py` 607L, `registry.py` 581L, 其余 13 文件) | **两代记忆系统并存**：V0 `MemoryManager`（607L，Redis+Chroma）与 V2 完整引擎（6,032L，PG+pgvector+Redis Cache-Aside+Outbox Worker+两段式 Write-Gate+主体帧+PendingTask）；内置第 3 个 BGE-M3 HTTP 客户端 `EpisodeEmbedder` | `→ core, tooling`（`memory/state.py` 依赖 `tooling.fitness` 的工具 Schema） | **中高** — 代码体量最大，但 V2 未经过端到端压测与真实 PG 闭环验收；V0/V2 共存拖累维护 |
| `monitor/` | 2 `.py` / **1,190 行**<br>(`tracing.py` 823L, `performance_monitor.py` 367L) | `tracing.py`：基于 `contextvars` 的嵌套 Span 树、文档池去重与 JSONL 落盘；`performance_monitor.py`：Z-score 异常检测、规则优化建议、Prometheus 指标与动态路由降权回调 | `→ []`（零内部包依赖，最干净的底座） | **低** — 独立无反向依赖，但 `PerformanceMonitor` 缺乏真实流量验证 |
| `evaluation/` | 16 `.py` / **9,834 行** + 12 web / **4,286 行**<br>(`rerankers.py` 1,813L, `evaluator.py` 1,442L, `rag_evaluator.py` 1,292L, `judge_v2.py` 1,163L, `step4_experiments.py` 946L, `cli.py` 810L, `judge_calibration.py` 570L, 4 个 dashboard) | 独立 RAG 评测、Step 4/4.5 消融引擎、Judge v1 + Judge v2 陪审团、人机校准工具、6 种 Reranker 实现（**其中 3 个被生产代码反向引用**）、Memory V0/V2 内存夹具对比（155L）、4 套独立 HTML/CSS/JS 大屏 | `→ agents, core, memory, monitor, tooling`（同时被 `api` 和 `tooling` 反向依赖） | **中** — 体量失控且与生产重排器纠缠，拆减时必须先将生产 Reranker 迁出 |
| `tests/` | 29 `.py` / **8,087 行**（pytest 收集 394 用例 + 4 个独立 `verify_*.py` 脚本） | 离线单测与 mock 回归为主；`test_memory_v2_postgres.py`（594L）在无本地 PG/Redis 时自动 `skip`；全部 3 个 `verify_*.py` 集成脚本只测 V0 `MemoryManager` | `→ 全部 7 个包` | **低-中** — 覆盖大量逻辑分支，但存在无超时网络依赖/环境依赖导致离线运行不稳定问题，且无数据集冻结校验 |
| `skills/` | 4 `.md` / 143 行 | 3 份静态角色规范文档（`general_knowledge` / `training_guidance` / `sports_nutrition`），每份约 25 行，**`keywords:` 全部留空** | 无代码依赖 | **低** — 实际效果等同于把 system prompt 拆成 3 个 markdown 文件 |
| `config/` + `migrations/` + `knowledge/` | 7 文件（`001_memory_v2.sql` 192L、`fitness_knowledge.json` 27 条卡片、`mcp_servers.json` 空数组、Nginx/Prometheus） | 基础设施配置、PG 11 张表 DDL、27 条短卡片种子库 | 被 `api` / `docker-compose.yml` 引用 | **低** — `docker-compose.yml` 同时拉起 PG+pgvector、Redis、ChromaDB、Prometheus、FastAPI、Nginx 共 6 个容器，包含两套向量库 |
| `data/` | 141 非缓存文件（含 6 份 suite、2 本共 1.37 MB 教材 `.md`、多份 JSON/HTML 报告、6 份 JSONL trace、83 MB `onnx.tar.gz`） | 本地评测数据集、历次跑批产物、Chroma 消融持久化目录、历史 trace 日志 | 被 `evaluation/` 与 `tooling/ingest_longdocs.py` 读取 | **中** — 评测集与历史产物混放、无 hash 冻结协议，且部分产物与当前代码配置不对应 |

### 1.2 依赖方向诊断

实测跨包 import 拓扑存在 **3 条循环/倒挂边**：
1. **生产依赖评测（倒挂）**：`tooling/tool_manager.py` → `evaluation/rerankers.py`（L641, L649, L657），且 `api/main.py` → 6 个 `evaluation/*` 模块。
2. **工具层与编排层互咬（循环）**：`agents/*` → `tooling.fitness`，同时 `tooling/mcp_client.py` → `agents.tools`。
3. **核心层与工具层互咬（循环）**：`tooling/*` → `core.embeddings` / `core.llm_utils`，同时 `core/intent_recognizer.py` → `tooling.fitness`。

---

## 2. 三条最贵的债

### 债一：为“显得厉害”而写的展示型堆料与空转基础设施（约 11,500+ 行低杠杆代码）

1. **4 套独立白皮书大屏 + 过重评测框架（`evaluation/` 9,834 行 Python + 4,286 行 HTML/CSS/JS）**
   - `dashboard` / `eval_dashboard` / `rag_dashboard` / `ablation_dashboard` 各自维护独立的 `.py` + `.html` + `.css` + `.js`，还把 4 套页面与数据端点直接塞进 `api/main.py`。
   - `evaluation/rerankers.py`（1,813 行）堆了 6 个重排器类，其中 `JevReranker`（328 行）仅在单测中被引用、线上零使用；`CascadeReranker`（177 行）与 `QueryAugmentedReranker`（161 行）只用于一次消融实验、线上零使用；`LayaReranker`（311 行）虽写进线上第 3 级降级链，但 `import laya`（L1134）根本不在 `requirements.txt` 中，默认部署环境下走到第 3 级必然直接抛 `ModuleNotFoundError`。
2. **零外部服务的 MCP 客户端栈（`tooling/mcp_client.py` 394L + 调试路由 + `mcp_server.py` 56L）**
   - `config/mcp_servers.json` 内容字面为 `{"servers": []}`。为了“支持 MCP”，保留了 450 行客户端/服务端适配与 3 个接口，但整个健身业务中没有任何一个外部 MCP 数据源在提供价值。
3. **名义“动态 Skills”、实为静态 Prompt 外置（`core/skill_loader.py` 338L + `/skills` 2 路由）**
   - `skills/` 下全部 3 个 `SKILL.md` 的 `keywords:` 均为空，每次请求按 `agents` 字段原样全量拼接到 system prompt。热重载和关键词匹配机制在当前业务下零实际收益。
4. **无流量支撑的在线动态路由反馈闭环（`monitor/performance_monitor.py` 367L + `AgentStats.routing_score`）**
   - `AnomalyDetector` 需累计 30 个样本才开始计算 Z-score；`AgentOrchestrator` 每个专业角色在池中只有 1 个实例（不存在“同类多实例择优”），却写了一整套加权延迟/成功率评分、监控降权、冷却探测与 Webhook 告警。

### 债二：严重重复实现与新旧双轨长期并存（约 2,500+ 行冗余代码）

1. **同一模型的 3 套独立 Embedding 客户端**
   - `core/intent_embedding.py`（95L）：异步 `httpx`，写死 SiliconFlow URL 与 `BAAI/bge-m3`，本地降级为 256 维字符 n-gram。
   - `core/embeddings.py`（402L）：同步 `httpx`，可配 `RAG_EMBEDDING_*`，含 LRU 缓存与冷却，本地降级为 Chroma 384 维 `all-MiniLM-L6-v2`。
   - `memory/retrieval.py:EpisodeEmbedder`（45L）：异步 `httpx`，再次写死 SiliconFlow URL 与 `BAAI/bge-m3`，无重试无冷却，失败直接返回 `None`。
2. **Memory V0 与 Memory V2 全量并存**
   - V0：`memory/conversation_memory.py`（607L）+ `core/conversation_state.py`（32L）+ `api/main.py:chat()`（132L）+ 3 个仅测 V0 的集成脚本（`verify_chat_atomic.py`、`verify_request_concurrency.py`、`verify_memory_concurrency.py`）。
   - V2：`memory/` 下 16 个文件（6,032L）+ `api/main.py:_chat_v2()`（279L）+ `migrations/001_memory_v2.sql`（192L）。
   - 架构上因此同时保留了 **PostgreSQL + pgvector** 与 **ChromaDB** 两套向量数据库、外加 Redis 共 3 个数据存储引擎。
3. **重排器与裁判的新旧双份实现**
   - `tooling/tool_manager.py` 自带 `_rerank_with_llm`，同时 `evaluation/rerankers.py` 又实现一份独立的 `LLMReranker`（251L）。
   - `evaluation/evaluator.py` 保留旧版单模型 `LLMJudge`（165L），同时 `evaluation/judge_v2.py` 实现 `MultiModelJudge`（1,163L）。

### 债三：证据链断裂、数字自相矛盾且不可一键复现（面试追问 3 句即穿帮）

1. **无 `Makefile`、无 CI、无测试集冻结协议，且发生过“改题冲满分”**
   - 仓库不存在 `Makefile` / `pyproject.toml` / `.github/`，全文搜索 `freeze` 为 0 处。
   - Git 历史实证：commit `7bcb275`（标题含 `62/62 满分`、`题库修正`）直接修改了端到端题库的 `reference_answer` 与 `evidence`，导致 `step3_baseline.json`（`suite_id=d2e42031...`）与 `step4_5_sota_e2e.json`（`suite_id=421835bc...`）根本不是同一份冻结题库。
2. **端到端 “62/62 满分” 对 RAG 优化和 Memory V2 均无区分度**
   - **对 RAG 饱和失灵**：在未上 BGE-M3、未做父子分块、LLM 重排失败率高达 12%（6/50）的 `step3_baseline.json` 上，端到端通过率就**已经是 62/62（100.0%）**。优化后仍是 62/62，说明 E2E 题库只测了 27 条短卡片的简单问答，根本测不出 RAG 质量变化，仅能证明延迟下降。
   - **对 Memory V2 完全盲测**：`evaluation/evaluator.py` 既不引用 `MemoryService`，也不走 `_chat_v2`。6,032 行 Memory V2 代码在“62/62 全量端到端回归”中**一行都没执行**。
3. **消融报告与线上实际部署配置脱节，且自带反证数字**
   - **线上策略未出现在消融表中**：`tooling/tool_manager.py`（L684-L760）线上跑的是 `Qwen3-Reranker-8B` **单次术语拼接**（`f"{base}（相关专业术语：{term}）"`）；而 `data/eval/ablation_reports/step4_5_sota_rerank.json` 中跑的是 `E_qwen_dual`（双次调用融合），且在仅 25 题的 `longdoc_hard` 上 P95 高达 **14,892 ms**、并出现 **1 次报错**（错误率 4%）。
   - **样本量极小导致结论脆弱**：`longdoc_hard` 仅 **22 道正样本 + 3 道负样本**（单题决定 4.55% Hit@1，单条负样本决定 33.3% 拦截率）；`short_lite` 仅 28 正 + 5 负。
   - **四路异构改写被自己的数据打脸**：在 `step4_5_sota_rerank.json` 中，`longdoc_hard` 上 `F_hetero_rewrite`（原句+术语化+HyDE+Step-Back）对比 `F_legacy_rewrite` 在 `Hit@1`（68.18%）、`Hit@3`（81.82%）、`Recall@All`（100.0%）、`NDCG@5`（0.7951）、`EvRecall@5`（0.9144）**全部指标完全持平（0 增益）**，代价是 P95 延迟从 **5,684 ms 暴涨到 7,613 ms（+1.93 s）**、输出 Token 从 **1,421 暴涨到 4,408（3.1×）**。而在 `short_lite`（27 条短卡片）上，仅切 `G_bge_m3_raw` 已达 `Hit@1=96.43% / Hit@3=100% / Recall@All=100%`，后续分片与改写对召回均为 **0 增益**。
4. **人机校准真实闸门未过（`passed_gate = False`）**
   - `data/eval/calibration/latest_calibration.json` 实测：`overall_agreement = 0.9926`，但 **`overall_kappa = 0.0`、`passed_gate = False`**——因为 30 题盲标包 `human_blind_pass_1.json` 中 270 个标签有 268 个是 `pass`（仅 2 个 `fail`，0 个安全失败），基率极度倾斜导致 Kappa 坍塌。文档侧改用 14 条人工构造的 `negative_anchors_result.json`（Kappa 0.8657）对冲，未正面标注主盲标包闸门失败。
5. **Memory V2 缺乏真实 PG/Redis 端到端实证与压测/故障注入数据**
   - `docs/memory-v2-design.md` L3 明确写着“待真实 PG + 57 组意图实测收口”。
   - `evaluation/memory_eval.py` 仅在 `InMemoryMemoryStore` 上回放 5 条固定 fixture，且 V0 对照项中有 2 个指标（`chitchat_vector_calls: 1`、`fast_path_extra_memory_llm_calls: 1`）是**硬编码常量**而非实测值（L80-L81）。
   - 全仓库没有任何并发压测报告、也没有杀 PG / 杀 Redis / 重排超时 / LLM 限流的落盘故障矩阵。

---

## 3. 能力证据等级清单

分级口径：
- **A（可复现实验）**：存在脚本 + 落盘数据，指标有区分度、无明显样本/口径硬伤，可重跑核对。
- **B（只有代码/单测）**：代码与 mock 单测存在，但无真实闭环实验、无压测/故障数据，或实验因样本饱和/配置脱节而无法支撑宣称结论。
- **C（只有 README/文档）**：文档宣称具备或已闭环，但代码缺失关键依赖、配置为空、或闸门未通过。

| 能力项 | 对应核心文件 | 证据等级 | 真实证据与缺口说明 |
|---|---|:-:|---|
| **RAG Embedding 升级（MiniLM → BGE-M3）** | `core/embeddings.py`, `evaluation/step4_experiments.py` | **A-** | `step4_5_sota_rerank.json` 有清晰单变量对照：`short_lite` Hit@1 32.1%→96.4%，`longdoc_hard` Hit@1 0.0%→40.9%。扣分项：无 `make` 一键复现与数据集 hash 冻结。 |
| **RAG 无冗余父子分块（Sibling Stitching）** | `tooling/chunking.py`, `tooling/knowledge_base.py` | **A-** | `longdoc_hard` 单变量实证最硬：Hit@1 `40.9%→45.5%(滑窗)→54.5%(标题)→68.2%(父子)`，P95 828 ms 无显著延迟增加；两本长文档存储实测省 77.7%。扣分项：样本仅 22 题、未冻结。 |
| **RAG 四路异构改写（术语/HyDE/Step-Back）** | `tooling/query_rewrite.py`, `tooling/tool_manager.py` | **B** | 有代码与消融数据，但**数据反而证伪了其价值**：`longdoc_hard` 上相对旧改写所有精度指标 0 增益，P95 +1.93s、输出 Token 3.1×；`short_lite` 上对 Recall@All 0 增益、P95 +4.9s。 |
| **RAG 线上精排（Qwen3-8B 单次术语拼接）与 4 级容灾** | `tooling/tool_manager.py`, `evaluation/rerankers.py` | **B / C** | 消融表测的是 `E_qwen_dual`（P95 14.9s，1 错），线上跑的是未单独消融的“单次术语拼接”；4 级降级中第 3 级 `LayaReranker` 依赖未列入 `requirements.txt` 的 `laya` 包（默认部署不可用），且无故障注入实测矩阵。 |
| **嵌套 Trace 链路追踪与并发隔离** | `monitor/tracing.py`, `tests/test_tracing.py` | **B** | 代码干净（零反向依赖），`test_tracing.py`（1,094L）覆盖并发上下文隔离与文档池去重；无高并发压测吞吐/内存开销数字。 |
| **多 Agent 路由与并行协作合成** | `agents/agent_orchestrator.py`, `core/intent_recognizer.py` | **B** | 有完整实现与大量 mock 单测；但 ADR-0001 自己已承认“不将拆分本身视为质量提升证据”，从未做过“单 Agent vs 多 Agent”消融对比，且 E2E 题库饱和在 100%。 |
| **8 个零幻觉本地健身/营养计算工具** | `tooling/fitness/*`, `agents/tools.py` | **B** | 纯标准库实现，36 项单测 + 5 条手工定点验证（`docs/健身计算工具接入计划.md` §9），无自动化端到端批量评测报告。 |
| **Memory V2（PG+pgvector / Write-Gate / `memory_epoch` / Outbox）** | `memory/*` (6,032L), `migrations/001_memory_v2.sql` | **B** | 架构设计与单测完整，但 `test_memory_v2_postgres.py` 依赖本机 PG/Redis 且默认 skip；`memory_eval.py` 仅跑 5 条内存 fixture 且含硬编码 V0 常数；未接入 E2E 评测；无并发压测与真实杀库故障注入报告。 |
| **端到端 Judge v2 陪审团与人机校准** | `evaluation/judge_v2.py`, `rubrics.py`, `judge_calibration.py` | **B / C** | 14 题合成负样本锚点过关（Kappa 0.866），但真实 30 题盲标包 `latest_calibration.json` 实测 `overall_kappa=0.0`、`passed_gate=False`；E2E 62/62 存在修改题库且基线已饱和问题。 |
| **外部 MCP 客户端接入** | `tooling/mcp_client.py`, `config/mcp_servers.json` | **C** | 配置文件为空数组 `{"servers": []}`，仅靠 `tests/mcp_fixture_server.py`（20L）自测，无任何真实业务集成。 |
| **动态 Skills 热加载与关键词路由** | `core/skill_loader.py`, `skills/*/SKILL.md` | **C** | 3 份 Skill 文件全部 `keywords:` 为空，本质是静态 prompt 外置，无任何动态路由或消融收益数据。 |
| **在线监控异常检测与动态路由降权闭环** | `monitor/performance_monitor.py`, `agents/agent_orchestrator.py` | **C** | 无生产流量、无压测回放验证，专业 Agent 单实例池使“同类多实例择优”形同虚设。 |
| **一键复现实验与数据集冻结保障** | （缺失） | **C** | 无 `Makefile`、无结果目录版本化 diff 机制、无 hash 冻结测试。 |

---

## 4. 一句话结论

**这个项目现在在讲一个“我把 2026 年 AI 面试热词（多 Agent、BGE-M3、HyDE/Step-Back、Qwen3-Reranker、PG+pgvector+Redis+Outbox、MCP、Skills、LLM-as-a-Jury、4 套大屏）全塞进了一个 3.45 万行健身问答仓库，并跑出了 62/62 满分”的故事。**

**为什么面试官问两句就换话题：**
1. **没有主线，只有采购清单**：六个子系统各起炉灶，彼此割裂（6,032 行 Memory V2 没进 E2E 评测，MCP 配置是空的，Skills 关键词是空的，RAG 评测 1.4 万行比业务代码还重，生产代码甚至反向 import `evaluation`）。
2. **没有取舍，只有往上叠**：明明自己的消融数据已经显示“BGE-M3 + 无冗余父子分块”拿走了绝大部分收益，四路异构改写带来了 0 精度增益和 +1.93s P95 延迟，代码和 README 依然把它当亮点保留并吹成“SOTA”。
3. **数字经不起追问**：一问“62/62 前后对比”就发现优化前就已经 62/62 且中途改了题；一问“Qwen3 精排提升多少”就发现消融测的双路方案 P95 高达 14.9 秒，而线上改成了没测过的单次拼接；一问“人机校准”就发现主盲标包 Kappa 为 0、`passed_gate=False`；一问“Memory V2 压测和故障恢复”就发现全在 `InMemoryMemoryStore` 假数据里跑了 5 条 fixture。

---

## 5. Phase 0.5 复核修订（交叉审查补充）

经独立核对 git 跟踪视图与本机磁盘状态，补充三项关键修正：

1. **比“数字经不起追问”更致命的根因：`.gitignore` 导致仓库内零证据实物**
   - `.gitignore`（L15-L20）整段忽略 `data/*`、仅放行 `data/eval/suites/*.json`。因此本报告第 2/3 节引用的 `step4_5_sota_rerank.json`、`step3_baseline.json`、`latest_calibration.json` 仅存在于本机未跟踪目录，**从未进入版本库**。
   - 任何从 git 克隆的审阅者看到的是“零消融报告、零校准结果、零基线物证”。在没有物证入库并冻结复现前，删除四路改写等决策本身也会沦为无证据断言。因此必须在 Phase 1 定主线与 Phase 2 删除代码之前，先完成 **Phase 0.5（证据入库 + 数据集 hash 冻结 + `Makefile` 一键复现 + 重跑关键消融）**。
2. **口径精确化：`e2e_fitness_v1.json` 为 57 组对话 / 62 轮交互**
   - `data/eval/suites/e2e_fitness_v1.json` 顶层 `dialog_cases` 为 **57 条**（含多轮对话），展开后共 **62 轮**；后续文档一律写作 `57 组 / 62 轮`，避免歧义。
3. **资产价值重估：把“白拿的硬资产”从 B 级噪声中提纯出来**
   - **无冗余父子分块（Sibling Stitching）是全库唯一一条“连续单变量阶梯 + 零延迟代价 + 省 77.7% 存储 + 与模型换代无关”的硬资产**（`longdoc_hard` 上 `40.9% → 45.5% → 54.5% → 68.2%` Hit@1，P95 828 ms 不涨），不应与缺乏实验的 B 级模块混为一谈。
   - **Skills（338L）、MCP（450L）、Monitor（367L）合计不足 1,200 行**：砍掉它们是必要的清理工作，但绝不是改造的主成果；改造的核心是围绕高含金量技术主线补齐不可辩驳的证据链，而非把 3.4 万行平庸系统砍成 1.2 万行平庸系统。

