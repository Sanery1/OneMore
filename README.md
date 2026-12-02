# FitQNA

FitQNA 是基于多 Agent 协同、Memory V2 与 SOTA RAG 架构构建的健身知识问答系统，由通用问答（`GeneralAgent`）、训练指导（`TrainingAgent`）、运动营养（`NutritionAgent`）三个专业角色按主题协作答疑，并保留确定性升级交接节点（`EscalationAgent`）。系统支持结合用户提供的条件给出一般性个人训练计划/负重参考及热量/营养/补剂参考估算（并明确标注前提、限制与库外补充边界）；对术后康复、严重伤情评估等医疗诊断与安全红线保持一票否决式零容忍升级。

产品名称已统一为 FitQNA。为兼容现有配置与数据，目录名、`ECHOMIND_*` 环境变量、Docker 服务/卷和 MCP 资源 URI 保留原技术标识；下文命令继续使用这些实际名称。

本仓库是 **Python 后端**，使用 FastAPI 提供 HTTP API、白皮书级可观测性/评测可视化大屏（`/dashboard*`）与标准 MCP 服务端。配套 Web 前端和 Java 后端位于独立项目中；只运行本仓库即可通过 Swagger、可视化大屏或 HTTP 客户端完整使用。

个人术后、严重伤情的具体评估请求，以及已约定的安全红线和主动人工请求，会生成核验原因和摘要交接；普通伤病科普、健身政策与范围外请求不会仅凭关键词升级。

---

## 目录

- [项目能力与工作流程](#overview)
- [快速启动](#quickstart)
- [配置说明](#configuration)
- [在线 Embedding 配置](#intent-embedding-setup)
- [对话与知识库使用](#usage)
- [MCP 外部数据接入](#mcp)
- [Skills 业务规则](#skills)
- [评测与监控](#evaluation)
- [本地开发与测试](#development)
- [部署与数据管理](#deployment)
- [常见问题](#faq)
- [项目结构与详细文档](#documentation)

<a id="overview"></a>

## 项目能力与工作流程

| 能力 | 当前实现 |
|---|---|
| 三路意图识别与切分门控 | LLM + `BAAI/bge-m3` 向量 + Pattern 规则融合识别意图、拆分子问题（`BusinessAnalysis.questions`）并执行确定性检索门控（纯纠偏/纯背景/纯计算免无效检索），全字段落入 Trace。 |
| 主辅 Agent 路由与合成 | 在 General、Training、Nutrition、Escalation 之间动态路由；跨领域问题并行执行主辅 Agent，经关思考优化的 `ResponseComposer` 统一去重合成。 |
| SOTA RAG 检索链路 | 全栈统一 `BAAI/bge-m3`（1024 维）+ 无冗余 `parent_child` 父子分块（Sibling Stitching，存储省 77.7%）+ 四路三视角异构改写（原句/术语化/HyDE/Step-Back）+ 百度千帆 `Qwen3-Reranker-8B` 术语拼接精排与 4 级容灾降级链。 |
| Memory V2 分层记忆 | PostgreSQL + pgvector 作为个人长期记忆唯一权威主库（按角色最小权限投影），Redis 负责会话锁、幂等回执与热缓存，Outbox 异步慢路径维护摘要与画像；开发环境缺省自动回退内存存储。 |
| 标准 MCP 与本地计算 | 通过官方 `mcp==1.26.0` SDK 暴露本地知识库并支持接入外部 MCP；内置 8 个零幻觉确定性健身/营养计算工具。 |
| 动态 Skills | 从 `skills/<名称>/SKILL.md` 加载业务规范，按 Agent 和关键词动态注入提示词，支持运行时热重载。 |
| 全链路可观测性 | 嵌套 `RequestTrace` / `Span`（支持多并发与双 Agent 并行隔离）、结构化 JSONL 落盘与白皮书风 Trace 瀑布流网页（`/dashboard`）。 |
| 多轨道评测体系 | 独立 RAG 三阶段评测（`cli rag`）、Before vs After 消融闭环（`cli ablate`）、Judge v2 多模型陪审团 + 4 层容灾 + `fitqna-rubric-v3.0` 端到端回归（`cli e2e`），配套 4 套在线/离线可视化大屏。 |

### 一条消息如何处理

以下使用纯文本流程图，普通 Markdown 预览器也能显示：

```text
用户 / Web 前端 / HTTP 客户端
             |
             v
POST /chat：鉴权、会话锁、重复请求回执检查
             |
             v
读取近期消息、摘要、相关情景记忆和用户画像
             |
             v
三路意图识别：LLM + Embedding + Pattern
             |
             v
路由决策
  |-- 需要澄清 ---------------------------> 澄清回复
  |-- 单 Agent --------------------------> 专业回复 / 失败回退
  `-- 主辅 Agent 并行 -------------------> 合成回复
             |
             |  Agent 执行期间可按需调用：
             |  共享 RAG 工具 / 角色工具 / 获准的外部 MCP 工具
             v
记录路由结果和工具轨迹
             |
             v
Redis 事务写入用户消息、助手回复和响应回执
             |
             +----------------------------> 返回 ChatResponse
             `----------------------------> 后台记忆维护、画像更新
```

**意图识别负责路由、问题切分与检索门控，RAG 由 Agent 通过工具自主调用。** 线上默认使用 1024 维隔离集合 `fitness_knowledge_bge_m3_v2`（本地 384 维 `fitness_knowledge_v1` 退居离线/故障兜底），按 `general`、`training`、`nutrition` 单值主题严格过滤；专业故障由通用角色沿原主题有限代答。

### 本地计算工具

聊天和 CLI 支持八个本地计算工具：BMI、成人体脂率估算、腰高比、腰臀比、外部负重训练量、平均配速/速度、营养标签份量换算、已知营养素能量换算。计算使用 Python 标准库，无需外部计算 API；聊天仍使用现有模型服务选择工具。

- 例如：“身高180厘米、体重75公斤，帮我算BMI”；“跑5公里用了25分钟，算配速”；“每100克含蛋白质8克，250克有多少”。
- 纯计算不要求知识库检索；解释指标含义或适用性时仍检索。缺必填参数或单位有歧义会追问，直接补充参数后继续原任务。
- 身体指标只输出数值，不自动做健康分类或诊断。体脂使用 [Deurenberg 1991 成人公式](https://pubmed.ncbi.nlm.nih.gov/2043597/)，本版仅支持18–83岁及研究样本BMI范围13.9–40.9；属于统计估算，不是测量，不能保证个体适用性。
- 标签换算只支持相同 g 或 ml 份量单位；能量按蛋白质4、脂肪9、可利用碳水4 kcal/g估算，不覆盖酒精、糖醇等来源。工具不推荐个人摄入量、剂量或负重。
- 计算函数可从 `tooling.fitness` 独立导入，不初始化模型或存储。身体参数不新增到长期实体或画像；身体计算工具轨迹的输入与结果会遮蔽，聊天原文仍按现有记忆策略保存。

工具沿用现有注册、Schema校验、角色权限、统计和评测隔离，未新增对外HTTP或MCP计算接口。实施方案见 [健身计算工具接入计划](docs/健身计算工具接入计划.md)。

意图融合默认权重为 LLM 0.7、Embedding 0.2、Pattern 0.1。正常投票先累计同领域的粗、细意图分数，再选择领域内的意图；Pattern 细化要求领域一致。默认低置信度阈值为 0.5，另有识别失败和细化分支。权重与阈值定义在 [意图识别器](core/intent_recognizer.py)，不是 `.env` 配置项；应根据业务标注集验证后调整，不能将融合分数直接视为准确率。

<a id="quickstart"></a>

## 快速启动

### 1. 准备环境

- 安装并启动 Docker，以及 Docker Compose v2（命令为 `docker compose`）。
- 准备支持 **Anthropic Messages 协议及工具调用**的模型服务、模型名称和 API Key。
- 首次构建需要联网拉取镜像、安装依赖，并下载 ChromaDB 使用的本地向量模型。

以下命令在本仓库根目录执行。Windows 用户可用 Docker Desktop，接口示例可直接在 Swagger 中填写，避免终端引号和换行差异。

### 2. 创建 `.env`

首次配置时复制 [.env.example](.env.example) 为 `.env`：

```bash
cp .env.example .env
```

Windows PowerShell 可使用 `Copy-Item .env.example .env`。已有 `.env` 时直接编辑，保留原配置。

至少核对下面这些值：

```dotenv
# 示例为 DeepSeek 的 Anthropic 兼容入口。
ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic
ANTHROPIC_MODEL=替换为服务商当前支持的模型ID
ANTHROPIC_API_KEY=替换为该模型服务的Key

# 本地演示模式
ECHOMIND_ENV=development
REDIS_PASSWORD=echomind123

# Docker 网络内的 ChromaDB 地址
CHROMA_HOST=chromadb
CHROMA_PORT=8000

# 可选的在线意图向量；没有硅基流动 Key 也能运行。
INTENT_EMBEDDING_PROVIDER=auto
SILICONFLOW_API_KEY=
```

模型名必须是所选平台实际提供、账号可调用的 ID；示例文件中的值不保证适用于所有账号。使用 Anthropic 官方服务时可留空 `ANTHROPIC_BASE_URL`，并填写对应的模型名和 Key。只有 OpenAI Chat Completions 接口的服务，不能直接填到这里使用。

### 3. 启动后端及依赖

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f echomind
```

根目录 Compose 启动 FitQNA API、PostgreSQL + pgvector（Memory V2）、Redis、ChromaDB、Prometheus 和 Nginx。**它不包含 Web 前端页面**，Nginx 在这里代理后端接口。

| 入口 | 地址 | 用途 |
|---|---|---|
| Swagger | `http://localhost:8000/docs` | 查看接口、填写请求并执行 |
| 健康检查 | `http://localhost:8000/health` | 确认应用已完成初始化 |
| Trace 瀑布流大屏 | `http://localhost:8000/dashboard` | 实时查看每次请求的意图切分、门控、改写、重排与耗时瀑布流 |
| 端到端评测大屏 | `http://localhost:8000/dashboard/eval` | 查看 Judge v2 陪审团评测总览、Rubric 热力矩阵与人机校准 |
| RAG 三阶段大屏 | `http://localhost:8000/dashboard/rag` | 查看裸向量 → 改写 → 重排三阶段漏斗与错题归因 |
| 消融对比大屏 | `http://localhost:8000/dashboard/ablation` | 查看 Before vs After Embedding / 分片 / 改写 / 重排多策略对比 |
| Prometheus | `http://localhost:9090` | 查询监控指标 |

健康检查成功后，在 Swagger 中执行一次 `POST /chat`，确认模型也能正常调用。`/health` 不验证模型 Key、额度或模型名称。

### 4. 使用配套 Web 前端（可选）

本机已有根目录 Compose 数据环境时，可以直接叠加 Web 配置，复用现有 Python、Redis 和 ChromaDB 数据：

```bash
docker compose -f docker-compose.yml -f docker-compose.web.yml up -d --build
```

此配置同时启动前端和 Java 后端，页面入口为 `http://localhost:5174` 或 `http://localhost`；Python API 保持 `http://localhost:8000`，Java API 为 `http://localhost:8080`。前端经同源路径代理请求，模型 Key 只传入后端。如需复用既有 Java 数据卷，可通过 `ECHOMIND_JAVA_DATA_VOLUME` 指定。后续启动、重建和停止这套环境时均携带上述两个 `-f` 参数。

如果同时拥有前端和 Java 项目，按配套 Compose 的相对路径摆放：

```text
同一个父目录/
  EchoMind/           Python 后端，.env 放在这里
  EchoMindFrontend/   Web 前端及全栈 Compose
  EchoMindJava/       Java 后端及其 .env
```

先按各项目说明配置环境，再在 `EchoMindFrontend` 目录执行：

```bash
docker compose --env-file ../EchoMind/.env up -d --build
```

该部署的前端默认入口为 `http://localhost:5174`，也可经网关 `http://localhost` 访问。Python 服务名为 `echomind-python`，通过 `env_file` 读取 `../EchoMind/.env`；命令中的 `--env-file` 同时让 Compose 插值使用该文件里的 Redis 密码等值。

两套 Compose 会使用重叠的端口和容器名，选择一种运行。切换部署方式前停止原来的那套；两套 Compose 的数据卷也相互独立，不会自动搬迁知识库和会话数据。

<a id="configuration"></a>

## 配置说明

所有后端凭据放在 **FitQNA 根目录 `.env`** 或服务端环境变量中，不放入前端 `VITE_*` 变量。

### 常用配置

| 配置项 | 用途与默认行为 |
|---|---|
| `ANTHROPIC_API_KEY` | 必填，聊天、意图 LLM、摘要和 Judge 等使用的模型服务 Key。 |
| `ANTHROPIC_BASE_URL` | Anthropic 兼容接口地址；留空时使用官方服务。 |
| `ANTHROPIC_MODEL` | 当前服务支持的模型 ID，建议显式填写。 |
| `ECHOMIND_MEMORY_VERSION` / `DATABASE_URL` | 记忆架构版本，默认 `v2`（PostgreSQL + pgvector 权威主库）；开发环境留空 `DATABASE_URL` 自动使用内存存储。 |
| `REDIS_PASSWORD` / `REDIS_URL` | Redis 密码与连接地址，用于会话锁、幂等回执、热缓存和工具轨迹；Compose 自动注入容器网络地址。 |
| `CHROMA_HOST` / `CHROMA_PORT` | Docker 使用 `chromadb:8000`；宿主机开发使用 `localhost:8001`。 |
| `CHROMA_PERSIST_DIRECTORY` | development 无法连接远端 ChromaDB 时的本地存储路径；容器内为 `/app/data/chroma`。production 连接失败时中止启动。 |
| `ECHOMIND_SEED_DEMO_DOCS` | development 空库是否自动导入 27 条精审健身短卡片，默认 `true`；production 始终禁止自动导入。 |
| `RAG_EMBEDDING_PROVIDER` / `RAG_CHUNKING_STRATEGY` | RAG 向量与分片策略，默认 `auto`（优先免费 `BAAI/bge-m3` 1024 维，隔离集合 `fitness_knowledge_bge_m3_v2`）+ `parent_child` 无冗余父子分块。 |
| `RAG_REWRITE_STRATEGY` / `RAG_RERANK_PROVIDER` | 默认 `heterogeneous` 四路三视角异构改写 + `auto`（优先千帆 `Qwen3-Reranker-8B` 单次术语拼接，4 级容灾降级至免费 BGE / 本地 Laya / LLM）。 |
| `ECHOMIND_INTENT_TIMEOUT_S` / `ECHOMIND_LLM_TIMEOUT_S` / `ECHOMIND_COMPOSER_TIMEOUT_S` | 意图识别、Agent 与汇总节点超时，默认 8 / 15 / 15 秒（Composer 默认关闭 thinking 避免空输出截断）；受聊天 50 秒总预算限制。 |
| `LOG_LEVEL` | 日志级别，默认 `INFO`。 |
| `INTENT_EMBEDDING_PROVIDER` | `auto`、`local` 或 `siliconflow`，默认 `auto`，见下一节。 |
| `SILICONFLOW_API_KEY` | 可选，在线意图向量使用的独立 Key。 |
| `MCP_EXTERNAL_ENABLED` | 默认 `true`；设为 `false` 关闭外部 MCP 客户端。 |
| `MCP_SERVERS_CONFIG` | 外部 MCP 配置文件路径，默认 `config/mcp_servers.json`。 |
| `ECHOMIND_SKILLS_DIR` | Skills 根目录；Compose 挂载为 `/app/skills`。 |
| `ECHOMIND_SKILLS_MAX_PROMPT_CHARS` | Skills 注入字符预算，默认 5000。 |
| `ECHOMIND_ENV` | 鉴权部署模式，默认 `development`；`production` 必须配置访问 Token。 |
| `ECHOMIND_API_TOKENS` | 访问 Token 与用户、角色的 JSON 映射，见部署章节。 |

`APP_ENV` 与 `ECHOMIND_ENV` 用途不同：前者控制 `python api/main.py` 的开发热重载，后者控制生产鉴权要求。Docker 镜像通过 Uvicorn 启动，监听地址和端口由镜像命令指定；修改 `API_HOST`、`API_PORT` 不会改变 Compose 的端口映射。

### 修改配置后如何生效

在根目录部署中：

```bash
# 只改 .env：重新创建应用容器，让它读入环境变量。
docker compose up -d --force-recreate echomind

# 改了应用代码或依赖：重新构建并启动。
docker compose up -d --build echomind
```

修改 Redis 密码时，需要同时更新 Redis 和应用，可执行 `docker compose up -d --force-recreate redis echomind`。只执行 `restart` 不会重新读取容器的 `.env`。

从前端目录部署时，使用对应的服务名和配置来源：

```bash
docker compose --env-file ../EchoMind/.env up -d --build --force-recreate echomind-python
```

<a id="intent-embedding-setup"></a>

## 在线 Embedding 与 RAG 配置

项目全栈已统一优先使用硅基流动免费 **`BAAI/bge-m3`（1024 维）**，并按维度隔离集合、内置本地离线兜底：

| 用途 | 默认模型与兜底机制 |
|---|---|
| 三路意图识别向量分支 | 优先硅基流动免费 `BAAI/bge-m3`，无 Key 或失败自动降级本地字符 n-gram。 |
| RAG 知识库检索（`core/embeddings.py`） | 优先 `BAAI/bge-m3`（1024 维，写入隔离集合 `fitness_knowledge_bge_m3_v2`）；远端不可用时自动切换至独立 384 维本地兜底集合 `fitness_knowledge_v1`，绝不混用不同维度向量。 |
| Memory V2 情景记忆检索 | PostgreSQL + pgvector 1024 维向量索引（与 `BAAI/bge-m3` 对齐）。 |

硅基流动的免费模型范围、账号权限和限流以[官方价格页](https://siliconflow.cn/pricing)为准；项目固定使用非 Pro 的 `BAAI/bge-m3`，不会自动切换到 `Pro/BAAI/bge-m3`。聊天、精排及评测的 LLM 费用由对应服务商计算。

### 1. 申请 Key 并填写配置

1. 在[硅基流动中国站控制台](https://cloud.siliconflow.cn/)注册或登录，按平台要求开通账号。
2. 进入 API 密钥管理，创建 Key，并确认账号可使用 `BAAI/bge-m3`。
3. 在 **EchoMind/.env** 中填写：

```dotenv
INTENT_EMBEDDING_PROVIDER=auto
SILICONFLOW_API_KEY=替换为你自己的硅基流动Key
```

| 模式 | 行为 |
|---|---|
| `auto` | 有 Key 时尝试在线匹配，无 Key 时使用本地 n-gram。 |
| `local` | 始终使用本地 n-gram。 |
| `siliconflow` | 指定在线提供方；缺少 Key 或调用失败时仍会本地降级。 |

地址固定为 `https://api.siliconflow.cn/v1/embeddings`，接口格式见[官方 Embedding 文档](https://api-docs.siliconflow.cn/docs/api/embeddings-post)。硅基流动 Key、聊天模型 Key、FitQNA API 访问 Token 是三种不同凭据，不能互换。

### 2. 重新创建容器

在 FitQNA 根目录执行：

```bash
docker compose up -d --force-recreate echomind
```

如果代码尚未构建过，加上 `--build`。从前端目录运行的用户，使用上一节中的 `echomind-python` 命令。

### 3. 验证实际调用

先查看 `GET /integrations/embedding`：

```json
{
  "configured_provider": "auto",
  "online_configured": true,
  "model": "BAAI/bge-m3",
  "cooldown": false,
  "last_error": null
}
```

`online_configured=true` 只表示已读取 Key。接着通过 `/chat` 发送一条新问题，例如“有氧和肌力训练有什么区别？”，查看响应里的 `intent_embedding_source`：

- `siliconflow/BAAI/bge-m3`：本次匹配实际使用了在线向量。
- `local-ngram`：本次使用本地向量，可能是未配置、主动关闭或调用失败后降级。

启用鉴权后，状态接口需要管理员访问 Token，聊天接口可使用用户访问 Token。完整聊天还需要有效的 LLM 配置。

首次在线匹配会分批生成意图模板向量，每批最多 32 条，缓存在进程内；后续只需生成问题向量。在线匹配总预算为 8 秒，失败后冷却 60 秒，降级识别结果也会缓存 60 秒。降级时查询和模板一起切换，避免混用向量空间。接口发送当前问题和意图模板，不自动发送会话历史或用户画像。

<a id="usage"></a>

## 对话与知识库使用

以下示例按本地未启用鉴权的服务编写。启用后，HTTP 请求还需添加 `Authorization: Bearer <FitQNA访问Token>`。

### 发送消息

在 Swagger 的 `POST /chat` 中填写：

```json
{
  "message": "有氧和肌力训练有什么区别？",
  "user_id": "demo_user",
  "client_request_id": "demo-fitness-001"
}
```

首次可不传 `conv_id`；后续对话携带响应中的 `conv_id`。每条新消息生成新的 `client_request_id`，同一消息因网络失败重试时复用原 ID。服务端回执保留 24 小时，同一 ID 携带不同消息返回 409。

响应中重点关注：

| 字段 | 如何使用 |
|---|---|
| `response`、`conv_id` | 展示回复、继续同一会话。 |
| `request_id` | 查询本次调用轨迹。 |
| `intent`、`intent_group`、`entities` | 查看细粒度意图、领域及提取实体。 |
| `intent_confidence`、`intent_source_scores` | 排查三路识别结果。 |
| `primary_agent`、`supporting_agents`、`routing_reason` | 了解主辅 Agent 的选择和路由依据。 |
| `tools_used`、`knowledge_used` | 查看工具使用情况；后者仅在知识库工具实际成功时为 true。 |
| `intent_embedding_source` | 确认本次向量分支使用在线模型还是本地 n-gram。 |
| `status` | `success` 为完整回复，`partial` 表示回复截断或仅部分 Agent 成功，`failed` 为执行失败。 |
| `retryable`、`error_code` | 执行失败返回 HTTP 503；仅 `retryable=true` 时可以复用请求 ID 重新执行。 |
| `latency_ms` | 从进入聊天处理、等待会话锁到生成回复的耗时；完整 HTTP 耗时（含存储提交）见 `Server-Timing` 响应头。 |

聊天总超时为 50 秒。同一会话串行处理，不同会话可并行；用户和助手消息一起写入 Redis。后台记忆压缩与画像更新不阻塞回复返回。

失败回执不会写入正常对话历史。可安全重试的失败在复用原 ID 时重新执行；成功和部分成功的回执直接返回。可能修改数据的工具执行前会保存不可重放标记，超时或连接中断后需要先核验业务结果，避免重复操作。自定义副作用工具必须将 `AgentToolSpec.retry_safe` 设置为 `false`；外部 MCP 工具按配置和只读声明确定。

会话继承明确表达的目标、动作、器械、经验、食物与补剂名称。纠正信息覆盖旧值，换人或新话题清除旧条件；相关训练背景可带入营养追问。字段来源可追踪，用户自述不作为诊断结论。

### 导入与检索知识库

在 `POST /knowledge/add` 中提交：

```json
{
  "documents": [
    {
      "document_id": "demo-fitness-scope",
      "title": "身体活动知识示例",
      "topic": "general",
      "content": "演示格式：正文应包含有限知识、适用范围与真实来源。正式资料请使用 knowledge/fitness_knowledge.json 中的已审定条目。"
    }
  ]
}
```

- 健身问答使用 `topic`：`general`、`training`、`nutrition`。未标主题文档保持兼容，但不会自动被任一专业健身角色按主题过滤检索。
- 正式短卡片种子文件为 `knowledge/fitness_knowledge.json`（27 条精审正文）；仅在 `development` 空库且 `ECHOMIND_SEED_DEMO_DOCS=true` 时自动导入。
- **一键导入专业长文档（自动 `parent_child` 切片 + `BAAI/bge-m3` 向量化 + 自动分配 `topic`）**：
  ```bash
  # Docker Compose 线上环境（直连 chromadb 容器并持久化到 chromadb-data 卷）
  docker compose exec echomind python -m tooling.ingest_longdocs --input-dir data/eval/long_docs

  # 本机持久化模式（写入指定目录，支持 --dry-run 预览）
  python -m tooling.ingest_longdocs --input-dir data/eval/long_docs --chroma-path ./data/chroma_online
  ```
- `POST /knowledge/upload` 支持 `.txt`、`.md`、`.json`（单文件最大 10 MB），并支持通过可选表单字段 `topic`（`general` / `training` / `nutrition`）为上传文件直接打标，自动按当前分片与向量配置入库：
  ```bash
  curl -X POST http://localhost:8000/knowledge/upload \
    -F "file=@data/eval/long_docs/基础肌动学.md" \
    -F "topic=training"
  ```
- 相同 `document_id` 表示更新同一文档；不传时按标题识别文档，同标题导入会覆盖。更新会删除多余旧片段，并使相关检索缓存失效；接口返回的数量是**子片段数**。
- `GET /knowledge/stats` 查看片段总数；`POST /search` 使用查询参数 `query`、`top_k` 独立验证检索效果。

先验证 `/search` 能召回文档，再通过 `/chat` 检查 Agent 是否按问题调用了知识库工具。

<a id="mcp"></a>

## MCP 外部数据接入

项目使用官方 `mcp==1.26.0` Python SDK，支持 Streamable HTTP 和 stdio 客户端。连接、工具发现及调用由 `tooling/mcp_client.py` 管理，工具执行继续经过缓存、超时、熔断和参数校验。

### 默认外部服务

`config/mcp_servers.json` 当前为 `{"servers": []}`，已移除不属于健身业务的 Microsoft Learn 默认连接。原 MCP 客户端、服务端、只读白名单与调试接口继续保留；本轮没有新增外部健身服务。

配置后通过 `GET /integrations/mcp` 查看连接状态，通过 `POST /integrations/mcp/call` 调试已允许的工具；轨迹中的 `source=external_mcp`、`mcp_server`、`mcp_tool` 用于确认实际调用。

### 配置其他服务

- HTTP 服务填写 `name`、`url`、工具白名单和允许使用的 Agent。
- 需要认证时，通过 `headers_env` 将请求头映射到服务端环境变量，例如 `{"Authorization":"PRIVATE_MCP_AUTH_HEADER"}`；该变量的值填写完整的 `Bearer ...`。
- stdio 服务使用 `transport: "stdio"`、`command`、`args`，所需可执行程序必须存在于应用运行环境；附加环境变量通过 `env_vars` 显式配置。
- `read_only=true` 时，工具还必须声明只读且未声明破坏性操作；缺少相应声明的工具不会开放。
- 配置文件已只读挂载进容器。只修改 JSON 后可 `docker compose restart echomind`；同时修改环境变量时应重新创建容器。

外部服务只收到调用参数，不自动收到聊天历史、画像或模型 Key。连接失败会标记断开并重试，本地工具仍可使用。返回内容超出上限会标记 `truncated=true`，预览不能当成完整原文。

### 让其他 MCP 客户端访问 FitQNA

连接地址为 **`http://localhost:8000/mcp/`**，保留末尾斜杠。当前提供：

- 工具：`search_local_knowledge(query, top_k)`。
- 资源：`echomind://knowledge/stats`。

这是标准 MCP 入口；`/integrations/mcp/*` 是外部客户端的 REST 调试接口。使用自定义域名时配置 `MCP_ALLOWED_HOSTS`，涉及浏览器来源时配置 `MCP_ALLOWED_ORIGINS`；启用接口鉴权后，MCP 客户端也需要发送访问 Token。

<a id="skills"></a>

## Skills 业务规则

内置通用健身、训练指导和运动营养三类规则，位于 `skills/<名称>/SKILL.md`。修改业务处理步骤、升级条件或回复约束时，可直接编辑对应文件。

```bash
# 重新加载规则
curl -X POST http://localhost:8000/skills/reload

# 查看加载结果与解析错误
curl http://localhost:8000/skills
```

规则通过 Agent 类型和关键词匹配后注入，受字符预算限制；把关键约束放在前面。文件格式与字段说明见 [Skills 使用说明](skills/README.md)。Skills 用于处理规范，带来源与适用范围的健身知识更适合放入知识库。

<a id="evaluation"></a>

## 评测与监控

### 提交评测任务

`POST /eval/run` 返回 **HTTP 202 和 `job_id`**。不传请求体时使用内置用例，也可提供自己的用例：

```json
{
  "intent_cases": [
    {
      "message": "深蹲是什么动作",
      "expected_intent": "exercise_technique"
    }
  ],
  "dialog_cases": [
    {
      "question": "走路属于身体活动吗？",
      "expected_agent": "general",
      "reference_answer": "属于身体活动，比有计划的锻炼范围更广。",
      "evidence": "WHO 身体活动定义包含日常行走。"
    }
  ]
}
```

通过 `GET /eval/jobs/{job_id}` 轮询：

```text
queued -> running -> completed
                  -> failed / cancelled
```

`completed`、`total` 字段表示进度；最终报告在 `result` 内。**任务执行完成不等于所有评分成功**，还要检查报告：

| 报告字段 | 含义 |
|---|---|
| `status` | `complete`、`partial`、`failed` 或 `empty`。 |
| `valid_total` / `evaluation_errors` | 有效用例数与评分执行失败数。 |
| `pass_rate` | 按有效用例计算；有效数为 0 时不能理解为正常的业务通过率。 |
| `results[].metadata.judge_error` | 评分失败原因；失败样本的 `scores` 为空，不以 0.5 代替失败。 |
| `suite_id` / `regression_note` | 回归比较使用的评测集合标识及跳过原因。 |

`intent_cases[].context.history` 可以提供历史消息；多轮对话用 `dialog_cases[].turns`。省略某一类用例时使用该类内置用例，明确传 `[]` 则跳过该类。字段结构以 Swagger 为准。

### Judge 配置

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `EVAL_JUDGE_MODEL` | 对话模型 | 仍使用相同的服务地址和模型 Key。 |
| `EVAL_JUDGE_MAX_TOKENS` | 4096 | 输出预算，截断重试时可加倍，最大 8192。 |
| `EVAL_JUDGE_TIMEOUT_S` | 45 | 每次评分请求超时，单位秒。 |
| `EVAL_BASELINE_PATH` | Compose 中为 `/app/data/eval/baseline.json` | 回归基线文件。 |

每条评分最多请求两次，401/403 等鉴权错误立即失败。解析支持代码围栏和前后说明文字，但缺字段、非法分值或不完整输出仍会记为失败。只有相同 `suite_id` 的完整评测参与基线比较；比较包含通过率，检测到回归的报告不会替换有效基线。

对话评分默认注入 5 个 Few-shot 校准示例，覆盖有依据的完整回答、诚实说明能力边界、笼统回答、编造操作成功及遗漏多轮已知信息。示例包含四维分数和评分依据，定义在 `evaluation/few_shot.py`；它们仅进入 Judge 提示词，不传给被测 Agent、不计入测试用例数量，也不新增模型请求。输入 token 会略有增加，Few-shot 用于校准评分尺度，不用于缩短评测时间。

每条对话结果记录 `judge_few_shot_version` 和 `judge_few_shot_count`。示例内容及版本纳入 `suite_id`，修改后首次完整评测会建立新的比较基线，不与旧评分标准直接比较。内置示例中的业务资料仅用于对应示例，当前用例仍以其参考答案、核验资料和对话历史为依据。

评测使用独立的 Orchestrator、统计、工具缓存和熔断状态，但共享真实知识库和外部服务，会消耗模型及外部接口额度。没有参考答案或证据的质量评分属于模型判断，应配合人工检查。

在线对话评测报告的 `scope=orchestrator`，覆盖编排、会话字段合并和工具调用；HTTP 鉴权、真实记忆生命周期及幂等回执由 API 回归和存储集成检查验证。内置对话用例提供参考答案和核验资料。自定义用例可设置 `expected_agent`、`expected_intent`、`required_tools`、`expected_entities`，对最后一轮进行确定性检查；执行失败、部分成功或检查未通过时，Judge 高分也不能使该轮通过。

评测 Agent 不获得可能修改数据的工具。生产部署的知识库和记忆服务连接失败时中止启动；新空库需要管理员导入实际业务文档。

### 在线监控、Trace 与白皮书可视化大屏

| 接口 | 用途 |
|---|---|
| `GET /dashboard` | 白皮书风实时 Trace 瀑布流大屏（意图切分、检索门控、改写、重排、耗时与 Token 下钻）。 |
| `GET /dashboard/eval` | 端到端 Judge v2 评测大屏（安全红线、陪审团健康度、Rubric 热力矩阵与人机校准）。 |
| `GET /dashboard/rag` | 独立 RAG 三阶段评测大屏（裸向量 → 改写 → 三方重排选型）。 |
| `GET /dashboard/ablation` | Step 4 / 4.5 Before vs After 多策略消融对比大屏。 |
| `GET /trace/full` | 返回完整嵌套 `RequestTrace` JSON（支持线上 `/chat` 与离线评测隔离）。 |
| `GET /trace/tool/{request_id}` / `GET /trace/tools` | 查看路由和工具轨迹。 |
| `GET /monitor` / `GET /metrics` | 在线运行统计与 Prometheus 指标（抓取配置在 `config/prometheus.yml`）。 |

离线评测命令行入口（`python -m evaluation.cli`）：

```bash
# 独立 RAG 三阶段与三方重排横评
python -m evaluation.cli rag --suite data/eval/suites/rag_retrieval_v1.json --rerankers llm,rerank,laya

# Step 4 / 4.5 Before vs After 消融闭环
python -m evaluation.cli ablate --datasets short_lite,longdoc_hard --include-sota-rerank

# 端到端 Judge v2（fitqna-rubric-v3.0 多模型陪审团 + 4 层容灾）全量回归
python -m evaluation.cli e2e --concurrency 2

# 14 例负样本锚点压测（验证裁判抓坏答案与防安全误放行能力）
python -m evaluation.cli calibrate-anchors
```

监控降权使用最近 300 秒、最多 50 次已完成调用，至少 5 个样本参与计算。专业 Agent 达到降权条件后进入冷却，默认 60 秒；之后通过一次恢复探测决定恢复还是继续冷却。可用 `ECHOMIND_MONITOR_COOLDOWN_SECONDS` 调整冷却时间。

聊天轨迹脱敏后存入 Redis，保留 7 天，最近列表最多 200 条；专业 Agent 失败回退时保留两次尝试的工具轨迹及回退事件。

`agent_latency_ms` 使用毫秒桶，`chat_latency_ms` 按 HTTP 状态码记录请求总耗时；将 `PROMETHEUS_PORT` 设为 0 可关闭独立指标端口，`/metrics` 仍提供业务指标。

<a id="development"></a>

## 本地开发与测试

推荐 Python 3.12，与 Docker 镜像一致。在项目根目录创建虚拟环境并安装依赖：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows 可使用 `py -3.12 -m venv .venv`，然后执行 `.venv\Scripts\Activate.ps1`。

只用 Docker 启动存储服务：

```bash
docker compose up -d redis chromadb
```

原生 Python 进程无法通过 Docker 服务名访问存储，在 `.env` 中改成宿主机地址：

```dotenv
REDIS_URL=redis://:echomind123@localhost:6379/0
CHROMA_HOST=localhost
CHROMA_PORT=8001
CHROMA_PERSIST_DIRECTORY=./data/chroma
```

Redis URL 中的密码应与实际密码一致。回到 Docker 部署时，把 ChromaDB 地址恢复为 `chromadb:8000`。

启动 API：

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

还可执行 `python api/main.py --cli` 进行终端交互。CLI 用于直接调试编排和工具；HTTP 鉴权、请求回执、异步评测等接口行为应通过 API 验证。

### 执行检查

```bash
# 测试依赖单独安装，不需要加到生产镜像中。
python -m pip install -r requirements-dev.txt
python -m pytest -q

# 真实 Redis / ChromaDB 的集成检查，在已启动的根目录部署中执行。
docker compose exec -T echomind python tests/verify_request_concurrency.py
docker compose exec -T echomind python tests/verify_chat_atomic.py
```

集成检查使用临时测试数据并清理。单元测试通过不代表模型平台鉴权成功，部署后仍需验证真实 `/chat`；在线 Embedding 和外部 MCP 分别按前文确认调用来源和工具结果。

<a id="deployment"></a>

## 部署与数据管理

### API 访问鉴权

本地演示可使用 `ECHOMIND_ENV=development` 并留空 `ECHOMIND_API_TOKENS`。对外部署设置：

```dotenv
ECHOMIND_ENV=production
ECHOMIND_API_TOKENS='{"替换为至少24字符的随机用户Token":{"user_id":"u1","role":"user"},"替换为至少24字符的随机管理员Token":{"user_id":"admin","role":"admin"}}'
```

用独立随机值替换示例中的 Token，可通过 `python -c "import secrets; print(secrets.token_urlsafe(32))"` 生成。生产模式缺少或配置无效时启动失败。客户端发送：

```http
Authorization: Bearer <FitQNA访问Token>
```

- 普通用户可访问聊天、共享知识查询、Skills 列表和本地 MCP；聊天身份来自 Token 中的 `user_id`。
- 管理员可访问评测、轨迹、知识库写入、监控、集成调试等接口。
- `/health` 无需认证；启用鉴权后不公开 Agent 明细。
- 配套前端在连接设置填写 Python API 访问 Token，仅保存在当前页面内存，刷新后需要重新填写。

启用鉴权后，直接打开 `/docs` 也需要认证头。可用支持设置请求头的 HTTP 客户端测试接口；不要把模型 Key 当作 API 访问 Token。

根目录 Compose 的端口绑定 `127.0.0.1`。对外访问应通过配置 HTTPS 的反向代理；Prometheus 抓取 `/metrics` 需要管理员凭据，可在抓取配置中通过 `authorization.type: Bearer` 和只读挂载的 `authorization.credentials_file` 提供。

### 数据保存位置

| 数据 | 根目录 Compose 中的位置 |
|---|---|
| Memory V2 长期记忆、情景卡片与画像 | PostgreSQL + pgvector 命名卷 `postgres-data`。 |
| 近期消息、会话锁、回执、工具轨迹 | Redis 命名卷 `redis-data`。 |
| 公共健身知识库向量（1024 维 `fitness_knowledge_bge_m3_v2`） | ChromaDB 命名卷 `chromadb-data`。 |
| ChromaDB 本地降级数据 | 项目 `data/chroma/` 挂载到 `/app/data/chroma`。 |
| 嵌套 Trace 与评测报告/基线 | 项目 `data/traces/` 与 `data/eval/`。 |
| Skills 与 MCP 配置 | 项目 `skills/` 和 `config/mcp_servers.json`。 |
| Prometheus 时序数据 | 命名卷 `prometheus-data`。 |

常用管理命令：

```bash
docker compose ps
docker compose logs --tail=100 echomind
docker compose down
```

`down` 停止并移除容器，保留命名卷；`down -v` 会删除命名卷及其中数据，不能当作普通重启命令。备份应覆盖实际使用的数据卷和项目挂载目录；远端 ChromaDB 不可达时的本地降级数据不会自动合并回远端。

### 当前运行边界

- 推荐单应用进程部署。评测任务、路由状态和工具缓存都在进程内，不支持多 worker 共享。
- 评测最多同时保留 8 个未完成任务，串行执行，单任务执行上限 1800 秒，保留最近 50 个任务。应用重启后任务状态丢失，需要重新提交。
- 知识库写入锁是进程内锁，多副本同时导入需要另行协调；ChromaDB 的更新和删除不是跨进程原子事务。
- 重试回执避免已完成聊天重复写入，但无法保证进程崩溃前后的模型调用恰好执行一次。
- 当前知识库是共享库，用户会话隔离不等于知识库按租户隔离。接入真实业务数据时，应按实际访问范围扩展权限模型。

<a id="faq"></a>

## 常见问题

| 现象 | 检查与处理 |
|---|---|
| 容器构建失败或长时间停留在下载 | 查看构建日志，区分镜像拉取、Python 依赖安装和 ONNX 模型下载；首次构建需要这些网络资源。 |
| 健康检查正常，但聊天失败 | 查看应用日志和模型服务响应，核对 Key、Anthropic 兼容地址、模型 ID、额度及工具调用支持。 |
| 修改 `.env` 后不生效 | 重新创建应用容器；`restart` 只重启原容器。确认编辑的是 Python 项目的 `.env`。 |
| 前端选择 Python 后不可用 | 在前端目录查看 `docker compose logs --tail=100 echomind-python`，检查 Python 健康接口及连接设置；按前文带 `--env-file` 的命令启动。 |
| Redis 认证失败 | 检查 Redis 启动密码与应用 `REDIS_URL` 是否一致。改变密码后同时重新创建 Redis 和应用。 |
| Embedding 的 `online_configured=false` | 检查 Key 是否为空、模式是否为 `local`、容器是否重新创建。 |
| Embedding 返回 `http_401` / `http_403` | 检查是否使用硅基流动 Key，以及账号对当前模型的权限。 |
| Embedding 返回 `http_429`、超时或 `ValueError` | 分别检查限流、网络、响应向量格式；服务会本地降级。等待冷却和缓存过期后，用新问题验证。 |
| 知识库导入成功但召回异常 | 先检查片段数并独立调用 `/search`；核对文档内容、文档身份及实际连接的 ChromaDB 地址。 |
| MCP 工具没有出现 | 查看 `/integrations/mcp`、网络和白名单；核对 Agent 范围及只读声明。修改配置后重启应用。 |
| 评测只有任务 ID，没有分数 | 使用 `/eval/jobs/{job_id}` 轮询，在任务完成后读取 `result`。 |
| 评测失败较多 | 查看 `judge_error_type`、`judge_stop_reason`、`judge_attempts`；区分鉴权、超时、截断、JSON 格式和评分字段错误。 |
| 评测任务返回 404 / 提交返回 429 | 分别表示任务不存在或已过期、未完成队列已满；重启会清空任务状态，避免重复提交堆积。 |
| API 返回 401 / 403 | 检查 FitQNA 访问 Token 和角色；管理员接口不能使用普通用户 Token。 |
| 端口或容器名冲突 | 检查是否同时启动了根目录和前端目录两套 Compose，停止不使用的一套。 |

<a id="documentation"></a>

## 项目结构与核心文档

```text
api/main.py                     HTTP API、应用初始化、大屏路由与 CLI 入口
agents/agent_orchestrator.py    多 Agent 路由、并行协作、检索门控与 ResponseComposer 合成
agents/tools.py                 Agent 共享 RAG 与本地健身计算工具封装
core/intent_recognizer.py       三路意图识别、子问题切分与边界 Few-shot 锚点
core/intent_embedding.py        意图在线向量、本地降级与模板缓存
core/embeddings.py              全栈统一 RAG EmbeddingProvider（BGE-M3 1024 维 + 本地兜底）
core/skill_loader.py            Skills 动态加载、匹配与热重载
core/access.py                  API 身份与角色校验
memory/                         Memory V2（PostgreSQL + pgvector 主库、Redis 缓存与 Outbox 慢路径）
tooling/                        工具框架与 RAG 管线
  tool_manager.py               缓存、超时、熔断、四路改写与 4 级容灾重排链路
  knowledge_base.py             ChromaDB 维度隔离集合、分片入库与父子拼接回填
  chunking.py                   4 种可插拔分片器（含无冗余 parent_child Sibling Stitching）
  query_rewrite.py              四路三视角异构改写（原句 / 术语化 / HyDE / Step-Back）
  ingest_longdocs.py            专业长文档一键自动切片与按 topic 入库 CLI
  mcp_client.py / mcp_server.py 标准 MCP 客户端与服务端
monitor/                        全链路可观测性与性能监控
  tracing.py                    嵌套 RequestTrace / Span、并发隔离与 JSONL 存储
  performance_monitor.py        运行统计、降权恢复与 Prometheus 指标
evaluation/                     多轨道评测与白皮书大屏
  cli.py                        统一评测 CLI（rag / longdoc-ingest / ablate / e2e / calibrate-*）
  rag_evaluator.py / rerankers.py  独立 RAG 三阶段评测与 SOTA 重排横评
  step4_experiments.py          Before vs After 全量消融实验引擎
  evaluator.py / judge_v2.py / rubrics.py  端到端 Judge v2 多模型陪审团 + 4 层容灾 + Rubric v3.0
  dashboard.py / *_dashboard.py 4 套白皮书级在线/离线 HTML 可视化大屏
config/                         MCP、Nginx、Prometheus 配置
skills/                         业务处理规范（general / training / nutrition）
docs/                           核心架构与实施方案文档（Memory V2 / 评测与可观测性 / 计算工具 / ADR）
data/eval/suites/               全部版本化评测金标题集（E2E 57组 / RAG短集91+33 / 长文档+Hard Set / Judge负样本锚点）
tests/                          单元测试与集成检查
.env.example                    环境变量模板
docker-compose.yml              后端及全套依赖部署
```

| 核心文档 | 说明 |
|---|---|
| [评测与可观测性实施总方案](docs/评测与可观测性实施总方案.md) | Step 1~4.5 全链路观测、RAG 消融、Judge v2 陪审团与 62/62 端到端闭环实测记录。 |
| [Memory V2 架构设计](docs/memory-v2-design.md) | PostgreSQL + pgvector 长期记忆主库、角色最小权限投影与 Outbox 慢路径设计。 |
| [健身计算工具接入计划](docs/健身计算工具接入计划.md) | 8 个零幻觉本地健身/营养计算工具的接口与校验规范。 |
| [架构决策记录（ADR）](docs/adr/) | 角色分工、共享知识库、处理复用与 Memory V2 决策留档。 |
| [Skills 使用说明](skills/README.md) | 自定义业务规则的格式与热重载说明。 |
| [术语表](GLOSSARY.md) | 项目统一核心术语定义。 |
