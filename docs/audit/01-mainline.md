# Phase 1 定主线与砍掉清单（零代码改动）

> 基线 Commit：`2ecb699`（Phase 0.5 已通过独立干净环境验证：`freeze-check` PASS、`6 passed in 0.02s`）
> 约束声明：本阶段严格不改动任何业务/测试代码，只定技术主线、指标冲突应答、硬伤补齐计划与具体砍掉清单，待人工拍板后进入 Phase 2。

---

## 0. 前置口径锁死（吸收 Phase 0.5 复核的四条硬约束）

在比较候选主线之前，先锁死四条事实底线（所有后续文档与讲稿不得违背）：

1. **饱和样本隔离协议**：`data/eval/suites/rag_longdoc_v1.json`（45 正 + 5 负）在 `parent_child` 下于 `raw_5` 即达到 **100.0%（45/45）**，对改写与重排对比**零信息量**。从本阶段起，该 45 条正样本正式标记为 **「已饱和回归集（Saturated Regression Guard）」**，**严禁进入任何决策统计或合并分母（不再使用 `n=67`）**；仅保留用于防退化回归。当前所有检索决策严格基于 `rag_longdoc_hard_v1.json`（`n=22` 正样本，附 95% Wilson CI 与双侧精确 McNemar），并在 Phase 3 新增独立 `v2` 难例 + ≥30 条负样本集（不动已冻结的 `v1`）。
2. **机制解释降级（诚实标注待查）**：撤回此前未经证实的“高相似度硬负样本稀释”命名。严格按实测陈述：**候选池加深时 BGE Hit@3 单调退化（`K=10` 95.5% → `K=20` 90.9% → `K=40` 86.4%），Qwen3 在 `K=10→20` 保持 100% 不动，且注入 10 条同主题随机块对两者均为 0.0pp 影响——差异根因待查**。
3. **延迟测量口径限定**：`bench/results/mechanism-phase0_5/summary.json` 中的 `TotP50 / TotP95` 是在 `concurrency=4` 批量并发（`asyncio.gather`）下测得，包含上游 API 限流排队时间，**不能直接等同于线上单请求延迟**；Phase 3 补测 `concurrency=1` 单请求重复 5 次的稳定分位。
4. **线上真实成本漏洞登记**：[tooling/tool_manager.py](../../tooling/tool_manager.py#L539) 线上调用完整四路异构改写（生成原句 / 术语 / HyDE / Step-Back 共 4 个视角，25 题输出 ~4,455 Token 并触发 4 路并行向量召回），但到 [L611](../../tooling/tool_manager.py#L611) 精排阶段只消费 `perspectives["terminology"]` 1 个字段。

---

## 1. 三个候选主线对比

### 候选主线 1（推荐）：父子分块打满召回后，精确裁掉改写扩张并收实系统闭环

- **主线一句话（技术判断）**：
  > 在无冗余父子分块（省 77.71% 存储）+ Top-10 已打满 100% 召回之后，四路改写层买到的不是召回，而是 Top-1 稳定性（90.9% vs 86.4%），代价是批测 5.0s 延迟、4,455 输出 Token 与 Top-3 覆盖率倒退（100% → 90.9%）；因此砍掉 HyDE / Step-Back 两路召回扩张，将候选池固定回 Top-10，仅保留单视角术语提示开关做正面对照，并同步以 B+ 路线把 Memory V2 做实为可故障注入验证的系统底座。
- **指标冲突怎么讲（Hit@1 `90.9% → 86.4%` 如何对产品与面试官解释）**：
  1. **产品形态决定指标权重**：FitQNA 是生成式 RAG，LLM 合成答案吃的是 Top-3~Top-5 拼接上下文，不是只展示首条链接的传统搜索。只要目标父段在 Top-3 内，LLM 就能基于原文正确作答；因此 **Top-3 覆盖率（`100.0%` vs `90.9%`，22/22 vs 20/22）与 Evidence Recall@5（`100.0%` vs `96.3%`）比 Top-1 排名直接关联最终问答质量**。
  2. **不把取舍包装成碾压，而是把耦合拆开验证**：承认 `qwen_rewrite_online` 在 Top-1 上赢了 1 题（McNemar 0:1），并且定位到它靠的不是 HyDE/Step-Back 扩张候选池，而是 L611 的单个 `terminology` 术语线索。因此 Phase 2 先砍掉 HyDE/Step-Back 召回扩张、固定候选池为 `parent_child Top-10`；Phase 3 直接在**同一个 `Top-10` 池**上跑 `纯原句 Qwen3` vs `单视角术语拼接 Qwen3`——如果单视角术语能在 `Top-10` 池里以 <600ms 延迟同时拿回 Hit@1 90.9% 且保住 Hit@3 100%，就留它；如果仍拉低 Top-3 或延迟不值，就凭数据关闭。
- **支撑模块（5 个）**：
  1. **文档切分与检索内核**：`tooling/chunking.py`（无冗余 `parent_child` Sibling Stitching）+ `tooling/knowledge_base.py` + 从 `evaluation` 迁出的 `tooling/rerankers.py`（仅留 `DedicatedReranker` / `QwenReranker` / `LLMReranker` 契约与 stub）+ 精简后的 `tooling/tool_manager.py`（只留单视角术语提示或关闭改写，删 HyDE/Step-Back）。
  2. **统一 Embedding 适配层**：把 3 套重复 BGE-M3 客户端收敛为单一 `core/embeddings.py`（真实 + stub 双实现）。
  3. **编排与确定性计算**：瘦身后的 `agents/agent_orchestrator.py` + `core/intent_recognizer.py` + `tooling/fitness/`（8 个零幻觉标准库计算工具）。
  4. **Memory V2 B+ 闭环**：保留 `memory/stores/protocols.py`、`postgres.py`、`redis_cache.py`、`in_memory.py`、`worker.py`、`service.py`、`models.py`、`registry.py`、`policies.py`、`extractors.py`、`state.py`、`writer.py`、`retrieval.py`、`context.py`、`consolidation.py` 最小可跑通内核（删 V0 全套，接进 E2E，实跑真 PG/Redis 5 项集成 + 4 条故障注入）。
  5. **可复现评测与冻结底座**：`bench/cli.py` + `bench/stats.py` + `bench/frozen_manifest.json` + `monitor/tracing.py` + `Makefile`。
- **需要砍掉的模块**：4 套大屏（4,696L）、Memory V0 全套（866L）、3 个死/未上线重排器（`JevReranker` / `CascadeReranker` / `QueryAugmentedReranker` / 无依赖 `LayaReranker`，~1,000L）、HyDE/Step-Back 多路改写扩张、空转 MCP 客户端/服务端（450L）、静态 Skills 加载器（338L）、无流量 `PerformanceMonitor`（367L）、2 套重复 Embedding 客户端、旧版 `LLMJudge` v1 与 `evaluation/` 冗余代码。
- **硬数字与测法**：
  - 存储物理事实：`make rescue-baseline` / `bench/cli.py` 复算两本 50 万字教材无冗余父子分块省 **77.71%** 字符存储（`3,750,563 → 836,047`）。
  - 分片四阶梯单变量曲线：`make ablate-key` 复现 `40.9% → 45.5% → 54.5% → 68.2%` Hit@1（`longdoc_hard` `n=22`，95% CI 标注）。
  - 池大小拐点 + 单视角术语 vs 无改写 + 单请求 `concurrency=1` 重复 5 次延迟与 Token 账单（Phase 3 `make mechanism-bench` 扩充 `v2` 难例 + ≥30 负样本）。
  - Memory V2 真实 PG+Redis 4 条故障注入矩阵（写事务中途杀 PG / 杀 Redis / Outbox 10k 积压恢复 / 同会话 20 并发幂等）+ `test_memory_v2_postgres.py` 0 skip 全绿。
- **三种 15 分钟岗位讲法（同一套代码与数字）**：
  - **算法岗（RAG/Agent）**：从“四路改写反而拖累 Top-3、只用 1/4 视角”的发现切入 → 拆解无冗余父子分块四阶梯增益 → 池大小拐点（BGE 退化 vs Qwen3 稳定 + 随机干扰证伪）→ 指标权衡（Top-1 vs Top-3 与生成式合成的关系）→ 诚实交代 `n=22` 统计边界、饱和样本剔除与 `v2` 扩容方案。
  - **后端岗**：从“切掉 60% 展示堆料、修掉生产反向依赖评测的架构倒挂”切入 → 77.71% 存储压缩的数据结构设计（偏移拼接替代冗余落盘）→ 单请求延迟与成本账单 → Memory V2 的 PG 单事务 + `memory_epoch` 写栅栏 + Redis Cache-Aside 版本校对 + Outbox `SKIP LOCKED` 租约回收 + 4 条真实故障注入矩阵。
  - **AI 应用岗**：从“拆掉 3.4 万行功能采购清单”切入 → 每一层检索优化的投入产出账（哪一层免费白拿、哪一层 5 秒延迟换 -9pp Top-3）→ 8 个零幻觉计算工具与医疗红线确定性升级 → Memory V2 接进端到端对话后跨 5 轮伤情防漏与代问隔离的真实闭环。

---

### 候选主线 2：极端极简 RAG 内核（彻底零改写 + 砍掉多 Agent 外壳与 Memory V2）

- **主线一句话（技术判断）**：
  > 长文档问答的收益 90% 来自文档结构切分（无冗余父子分块）与专用精排，而非 Query 改写、多 Agent 路由或复杂长期记忆；砍掉全部改写层、多 Agent 编排外壳与 Memory V2，把系统压成“单编排 + 无冗余父子分块 Top-10 + 可插拔精排”的极简两跳 RAG 引擎。
- **指标冲突怎么讲（Hit@1 `90.9% → 86.4%`）**：
  - 直接承认放弃 4.5pp Hit@1（1/22 题），理由是两跳链路消灭了改写 LLM 故障面（少 1 个外部 LLM 依赖与超时点），把 Top-3 覆盖率拉到 100% 且延迟砍半。
  - **软肋**：没有保留单视角术语对照作为退路；如果面试官追问“用户就是用纯口语搜专业词导致首条不准，你连 100 Token 的术语抽取都一刀切了？”，防守面比主线 1 窄。
- **支撑模块（3 个）**：`tooling/chunking.py` + `tooling/knowledge_base.py` + `tooling/rerankers.py`；单一 `core/embeddings.py`；精简单 Agent API + `tooling/fitness/`。
- **需要砍掉的模块**：除主线 1 的砍掉项外，再砍掉全部 `memory/`（6,639L）、多 Agent 路由与 `ResponseComposer`、全部 `tooling/query_rewrite.py`。
- **硬数字与测法**：全部集中在 RAG 消融曲线、存储省 77.71%、延迟/Token 降幅、单请求压测与重排器降级故障注入。
- **三种岗位讲法差异**：
  - **算法岗**：非常聚焦，全讲 RAG 切分、重排与消融统计；
  - **后端岗**：**严重失血**——没有 PG 事务、没有 Outbox、没有分布式锁/幂等、没有缓存一致性，后端面试撑不到 10 分钟；
  - **AI 应用岗**：偏窄，变成单一知识库问答工具，缺乏多轮状态与安全红线记忆故事。

---

### 候选主线 3：确定性记忆与事务一致性内核（Memory V2 唱主角，RAG 降级为普通外挂工具）

- **主线一句话（技术判断）**：
  > 多轮健身助手的安全红线（ACL 术后跨 5 轮防漏升级）、代问隔离与多轮算术槽位不能靠 Prompt 约束，必须下沉为 PostgreSQL 单事务 + `memory_epoch` 写栅栏 + Outbox 状态机；检索仅作为无改写只读工具服务于确定性编排。
- **指标冲突怎么讲（Hit@1 `90.9% → 86.4%`）**：
  - 将检索锁定在 `parent_child Top-10 + 免费 BGE`（零成本、低延迟），主动放弃 Qwen3/改写带来的 Hit@1 增量，把整条请求的 50s 预算优先分配给 PG 事务、安全核验与模型推理；向产品承诺“普通科普靠 Top-3 兜底，医疗红线靠结构化钉选 0 漏检”。
- **支撑模块（4 个）**：`memory/*` 全套 V2 引擎（PG+pgvector / Redis / Outbox / Write-Gate / PendingTask）；`migrations/001_memory_v2.sql`；`api/main.py` 鉴权与幂等回执；最小只读 RAG + 8 个计算工具。
- **需要砍掉的模块**：Memory V0、4 套大屏、全部改写与多模型重排横评代码、MCP、Skills、Monitor。
- **硬数字与测法**：PG/Redis 并发压测、4~6 类故障注入矩阵、E2E 多轮记忆回归（需新建多轮记忆测试集，因为现有 57 组 E2E 不测跨会话记忆）。
- **三种岗位讲法差异**：
  - **后端岗**：最强（事务、锁、幂等、缓存一致性、Outbox）；
  - **算法岗**：**严重失血**——放弃了仓库里唯一已有完整连续单变量数据的无冗余父子分块与改写拐点实验；
  - **AI 应用岗**：重系统轻检索，容易被问“你的 RAG 效果怎么量化”。

---

## 2. 推荐结论与放弃另外两个的代价

### 推荐：**候选主线 1（RAG 精准减法主线 + Memory V2 B+ 最小系统闭环）**

**推荐理由（按三条面试官标准逐条过检）**：
1. **同一套代码同时打穿算法 / 后端 / 应用三类岗位**：算法讲分片四阶梯、拐点定位与机制修正；后端讲 77.71% 无冗余存储结构、架构去倒挂与 Memory V2 的 PG/Redis/Outbox 4 条真实故障注入；应用讲线上“生成 4 个视角只用 1 个”的成本漏洞修复与指标取舍。
2. **用同一套思维方式串起检索层与系统层**：不是“两个互不相关的项目各讲 10 分钟”，而是**同一种工程方法论在两层落地**——先测清代价，再砍掉负收益/未验证部分，只留下有硬数据或故障矩阵支撑的内核。
3. **砍两路（HyDE / Step-Back）比一刀切更有工程判断力**：既直面 `Hit@1 90.9% vs 86.4%` 的真实取舍，又在 Phase 3 留下 `raw_10` vs `raw_10 + terminology_only` 的干净单变量判决。

**放弃主线 2 的代价**：
- 放弃了极限代码瘦身（主线 2 能把代码压到 6k 行以内），保留 Memory V2 B+ 意味着 Phase 3 必须付出起真实 PG+Redis、接通 E2E 与编写 4 条故障注入脚本的工程成本。但这是投递后端岗必须支付的成本。

**放弃主线 3 的代价**：
- 不把 Memory V2 扩张成全量记忆评测平台（不再新建百题跨会话记忆基准），Memory V2 严格收敛在“接通 E2E + 5 项真库单测全绿 + 4 条故障注入矩阵”的 B+ 闭环，避免喧宾夺主。

---

## 3. 硬伤补齐计划与主线退路（Phase 2 vs Phase 3 明确分工）

| 遗留硬伤 | 补齐阶段 | 具体执行方案 | 若补不上/结果反转时的退路 |
|---|---|---|---|
| **硬伤一：50 题集饱和 + `longdoc_hard` 样本小（22 正 + 3 负）** | **Phase 3** | ① 立即在 `bench/cli.py` 将 `rag_longdoc_v1` 标记为 `regression_only`（不入决策汇总）；② 不改已冻结的 `v1`，新增独立冻结集 `rag_longdoc_hard_v2.json`（扩至 ≥50 正 + ≥30 负样本，覆盖口语/跨段/近似混淆负样本），补跑全量 Wilson CI 与 McNemar。 | 若在 `v2`（≥50 正）上仍不显著，则继续诚实保留“非劣效 + 延迟/Token 降幅显著”口径，绝不夸大精度显著性；若 `v2` 显示 `terminology_only` 在 Hit@1 上显著领先（`p<0.05`）且延迟可控，则线上默认开启单视角术语提示。 |
| **硬伤二：Hit@1 (`90.9%` vs `86.4%`) 冲突 + 线上 `tool_manager.py:539/611` 生成 4 路只用 1 路** | **Phase 2（改代码）+ Phase 3（实测）** | Phase 2 删掉 HyDE / Step-Back 两路召回扩张，固定候选池为 `parent_child Top-10`，把 `query_rewrite.py` 缩为极简可选的**单视角术语提取**；Phase 3 在同一 `Top-10` 池上实测 `纯无改写` vs `单视角术语拼接` 的 Hit@1 / Hit@3 / NDCG / 延迟 / Token，并把 Top-3 覆盖率与最终 LLM 生成质量的关系在 E2E 上验证。 | 若单视角术语在 `Top-10` 上同样拖累 Top-3 或延迟 >1s，直接把默认开关置 `off` 并记录为“被数据否决的实验”（满足铁律 7）。 |
| **硬伤三：BGE 深池退化 vs Qwen3 稳定 + 随机干扰 0 影响（机制待查）** | **Phase 3** | 抽出 `bge_raw_10` 赢而 `bge_raw_40` 输的 2~3 道具体题，打印 Top-11~40 中反超金标的干扰块分数、关键词重合度与语义相似度，对比 BGE（568M Cross-Encoder）与 Qwen3（8B LLM Reranker）的打分分布差异，做逐案归因（Case Study），不下无证据的通用机制断言。 | 若仅 2~3 个样本不足以归纳出通用规律，文档中就诚实写作“在 2 例长文档难题中观察到 BGE 对高词面重合邻近段落打分偏高，Qwen3 未受影响（样本小，仅作工程现象与选型依据）”。 |
| **硬伤四：并发延迟含限流排队 + 精确余弦 vs HNSW 上界对齐** | **Phase 3** | ① 在 `bench/cli.py` 新增 `concurrency=1` 单请求重复 5 次的延迟基准模式，分别报告“单请求 P50/P95”与“并发压测吞吐”；② 提供 Docker Linux Python 3.12 runner，在真实 ChromaDB HNSW 上抽 20~25 条 query 计算 exact vs HNSW 的 `recall@10`。 | 若本机 Docker 无法启动，明确在报告中将 HNSW 对齐标为 `OPEN_BLOCKER`（不伪造数字），并保留可一键运行的 `Dockerfile.bench` 供任何 Linux 环境复现。 |
| **Memory V2 B+ 两个硬条件（真库跑通 + E2E + 4 条故障注入）** | **Phase 2（删 V0/合 Embedder）+ Phase 3（实测闭环）** | Phase 2 删 V0 与重复客户端、确保 `_chat_v2` 成为唯一对话路径并接入 `EndToEndEvaluator`；Phase 3 起本地 PG+Redis 容器，跑通 `test_memory_v2_postgres.py` 全部用例（0 skip），并执行 4 条故障注入脚本落盘 `bench/results/<ts>/fault_matrix.json`。 | 若无真实 PG/Redis 实例运行，必须明写“未完成真库验收”，绝不用 `InMemoryMemoryStore` 冒充故障注入结果。 |

---

## 4. 砍掉清单（Phase 2 执行蓝图，精确到目录与文件）

> 原则：**行数不是 KPI，能跑通闭环才是标准**；下列删除完全出于消除展示堆料、解除架构倒挂、清除 V0/重复实现与砍掉负收益代码（预计自然净减 **~11,500–13,500 行**，含 4,696 行大屏模板与 ~7,000–9,000 行 Python）。

| 批次 | 具体目录 / 文件 | 现有行数 | 删掉原因（损失了什么 / 为何可接受） | 删后如何保证主流程完整 |
|---|---|---:|---|---|
| **B1. 解除生产反向依赖评测 & 清理死重排器** | 从 `evaluation/rerankers.py`（1,813L）拆分迁出生产适配层 `tooling/rerankers.py`（~350L，仅留 `BaseReranker` 契约 + `DedicatedReranker` + `QwenReranker` + `LLMReranker` + `StubReranker`），**删除** `JevReranker`(328L)、`LayaReranker`(311L，缺依赖)、`CascadeReranker`(177L)、`QueryAugmentedReranker`(161L) 与原 `evaluation/rerankers.py` | -1,460L（净） | 损失：已淘汰厂商 Jev、未装依赖的 Laya、线上零使用的级联/双路融合。可接受：线上 4 级容灾缩为真实可用的 **3 级实测容灾（Qwen3 → 免费 BGE → LLM[:800] → 裸向量兜底）**，且彻底消灭 `tooling → evaluation` 架构倒挂。 | `tooling/tool_manager.py` 与 `bench/cli.py` 改为 import `tooling.rerankers`；补 `StubReranker` 契约测试（同时提前铺垫 Phase 5 反过时）。 |
| **B2. 砍掉 4 套独立前端大屏** | `evaluation/dashboard.py`(138L)、`eval_dashboard.py`(108L)、`rag_dashboard.py`(82L)、`ablation_dashboard.py`(82L)、`evaluation/templates/*`（12 文件 4,286L）及 `api/main.py` 中 4 个 `/dashboard*` 路由 | -4,696L（含 410L Py + 4,286L Web） | 损失：浏览器里的白皮书风 HTML 图表页。可接受：大屏是展示型堆料，无法做 git diff；CLI Markdown 表格 + `bench/results/<ts>/summary.json` + `/trace/full` JSON 才是工程师可核验形态。 | `api/main.py` 保留 `/trace/full` JSON 端点；`bench/cli.py summary/diff` 替代大屏输出。 |
| **B3. 砍掉空转基础设施（MCP / Skills / Monitor）** | `tooling/mcp_client.py`(394L)、`tooling/mcp_server.py`(56L)、`config/mcp_servers.json`(3L)、`tests/mcp_fixture_server.py`(31L)、`tests/test_standard_mcp.py`(113L)、`core/skill_loader.py`(338L)、`monitor/performance_monitor.py`(367L)，及 `api/main.py` 中对应 `/integrations/mcp*`、`/mcp/`、`/skills*`、`/monitor` 路由 | -1,302L（+ `api/main.py` ~200L） | 损失：空配置外部 MCP 客户端、3 份无关键词动态 Skills 热加载、需 30 样本才工作的 Z-score 异常检测。可接受：MCP 配置本就是 `[]`；3 份 `skills/*/SKILL.md` 的核心业务边界合并进对应 Agent 的 `system_prompt` 常量（零行为退化）；单实例 Agent 池不需要监控动态择优。 | 三个 Agent 直接加载内置边界规范文本；Prometheus 基础 `/metrics` 若不需要可一并精简，保留 `monitor/tracing.py` 作为唯一可观测底座。 |
| **B4. 砍掉 Memory V0 全套与重复 Embedding 客户端** | `memory/conversation_memory.py`(607L)、`core/conversation_state.py`(34L)、`api/main.py` 中 V0 `chat()`(132L) 与 `ECHOMIND_MEMORY_VERSION` 分支、`tests/verify_chat_atomic.py`(50L)、`verify_memory_concurrency.py`(58L)、`verify_request_concurrency.py`(79L)、`verify_memory_keys.py`(38L)；合并 `core/intent_embedding.py`(95L) 与 `memory/retrieval.py:EpisodeEmbedder`(45L) 进单一 `core/embeddings.py`（补 `StubEmbeddingProvider`） | -1,140L（净） | 损失：旧版 V0 Redis+Chroma 记忆路径、3 个只测 V0 的旧脚本、2 套重复的 BGE-M3 HTTP 代码。可接受：V0 已被 ADR-0004 明确废弃；统一 Embedding 适配层后，意图/RAG/Memory 共享一套接口、重试与 stub。 | `POST /chat` 统一只走 `_chat_v2`（MemoryService）；`core/intent_recognizer.py` 与 `memory/retrieval.py` 全部注入统一 `EmbeddingProvider`；Phase 3 用真实 V2 故障注入与压测脚本替代 3 个旧 `verify_*.py`。 |
| **B5. 精准削减检索改写扩张（保留单视角术语开关）** | 瘦身 `tooling/query_rewrite.py`（334L → ~130L，删 HyDE / Step-Back / legacy 3 路扩张 prompt 与解析，仅留单视角 `terminology` 提取函数，支持 `RAG_TERM_HINT=off|on`）；修改 `tooling/tool_manager.py` 的 `search_with_rewrite` 改为单路 `parent_child Top-10` 召回 + 可选单视角术语拼接精排（消除 L539 生成 4 路只用 1 路的浪费与 3 路多余向量查询）；解除 `core → tooling` 循环（将计算工具名白名单抽成轻量常量或由调用方注入） | -350L（净） | 损失：HyDE 与 Step-Back 召回扩张。可接受：实测 `parent_child Top-10` 已达 100% 召回，HyDE/Step-Back 带来 3–4.7× 批测延迟、~4,400 Token 与 Top-3 倒退（100%→90.9%）。 | 保留 `search_knowledge_base` 外部工具签名不变，Agent 与上层编排零破坏；单测更新为覆盖 `Top-10` 召回 + `terminology` 开关。 |
| **B6. 瘦身 `evaluation/` 冗余历史脚本（保留核心评测能力）** | 删除 `evaluation/evaluator.py` 内旧版 `LLMJudge` v1（165L）；清理 `evaluation/step4_experiments.py`（1,011L）与 `evaluation/rag_evaluator.py`（1,292L）中已被 `bench/cli.py` 取代的重复跑批胶水（保留 `compute_ranking_metrics`、`load_rag_suite`、`EndToEndEvaluator`、`judge_v2`、`rubrics`、`judge_calibration` 并让 `EndToEndEvaluator` 支持直连 `MemoryService`） | -1,500L~-2,500L（净） | 损失：旧版 v1 单模型裁判与两套并行 CLI 跑批入口。可接受：统一收口到 `Makefile` + `bench/cli.py`（RAG 消融/机制/冻结）与 `evaluation/evaluator.py`（E2E + Memory V2 接入），不再维护多套重叠跑批脚本。 | `bench/cli.py` 与 `tests/test_rag_evaluator.py` / `test_judge_v2.py` 全部保持绿灯；`EndToEndEvaluator` 接通 Memory V2。 |

---

## 5. Phase 1 停止与人工确认门

本阶段一行业务代码未改。请你（及远程审查 Agent）确认以下三件事，再进入 Phase 2：

1. **是否选定主线 1**（还是改选主线 2 / 主线 3）？
2. **砍掉清单 B1~B6 是否有需要保留的项**（例如是否保留 `tooling/mcp_server.py` 仅 56 行对外只读端点，或整块砍掉 MCP）？
3. **推送同步方式**：确认是否需要将 [01-mainline.md](./01-mainline.md) 也先提交推送到 `onemore/main` 供远程审查 Agent 复核后再启动 Phase 2。
