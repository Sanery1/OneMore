# EchoMind Memory V2：领域感知记忆系统定稿设计（v5）

> **状态**：**核心代码与单元测试/模拟集成已实现并完成第一轮审查返工（待真实 PG + 57 组意图实测收口）**。已吸收架构审计与落地复盘的全部最终取舍。
> **适用范围**：EchoMind / FitQNA 健身问答、训练/营养/通用多 Agent 协作与 8 个本地计算工具。
> **核心改造入口**：[conversation_memory.py](file:///d:/Code/Project/EchoMind所有代码+详细文档+简历/EchoMind/memory/conversation_memory.py)、[conversation_state.py](file:///d:/Code/Project/EchoMind所有代码+详细文档+简历/EchoMind/core/conversation_state.py)、[concurrency.py](file:///d:/Code/Project/EchoMind所有代码+详细文档+简历/EchoMind/core/concurrency.py)、[intent_recognizer.py](file:///d:/Code/Project/EchoMind所有代码+详细文档+简历/EchoMind/core/intent_recognizer.py)、[agent_orchestrator.py](file:///d:/Code/Project/EchoMind所有代码+详细文档+简历/EchoMind/agents/agent_orchestrator.py)、[main.py](file:///d:/Code/Project/EchoMind所有代码+详细文档+简历/EchoMind/api/main.py)。

> [!WARNING]
> 本设计推翻 [ADR-0003](file:///d:/Code/Project/EchoMind所有代码+详细文档+简历/EchoMind/docs/adr/0003-reuse-existing-processing.md) 中“撤出记忆生命周期改造、不更换存储”的决策。Phase 0 须先新增 **ADR-0004** 记录架构演进原因、取舍与旧数据处置方案。

---

## 0. 总体架构与核心决策

### 0.1 总体架构图

```mermaid
flowchart TD
    U["用户发来消息"] --> S1["1. 会话排队锁 + 请求幂等检查 + 查 PG 轻量版本元数据"]
    S1 --> S2["2. 加载会话热状态（版本一致走 Redis 缓存，不一致回源 PG 重建）"]

    subgraph ANALYZE["3. 并行分析与抽取（快路径零额外记忆 LLM）"]
        direction LR
        A1["IntentRecognizer：意图 + 极简候选（主体提示 / 立场 / 安全）"]
        A2["规则引擎：身高体重数值与单位 / 否定词 / 换人硬信号 / 单任务填槽"]
    end

    S2 --> A1
    S2 --> A2
    A1 --> S4["4. Write-Gate 第一段：静态校验（原文证据 / 假设过滤 / 主体裁决 / 白名单）"]
    A2 --> S4

    S4 --> S5{"5. Memory Router（合并待更新字段 + 角色所需字段）"}
    S5 -->|"问候 / 闲聊"| N1["零长期召回"]
    S5 -->|"需更新档案 / 要个人建议 / 计算"| N2["PG 一次参数化 SQL 查旧事实与指标"]
    S5 -->|"训练 / 恢复 / 负重"| N3["PG 强制查活跃安全约束"]
    S5 -->|"明确翻旧账"| N4["pgvector 搜情景卡片 + 按需 SQL 回查原文"]

    N1 --> S6["6. Write-Gate 第二段：结合旧事实执行字段级冲突合并 → 生成本轮临时视图"]
    N2 --> S6
    N3 --> S6
    N4 --> S6

    S6 --> S7{"7. 结构化安全检查（术后或重伤问负重？）"}
    S7 -->|"命中"| ESC["EscalationAgent 升级交接"]
    S7 -->|"通过"| COMP["8. Context Compiler（角色投影 + 三级水位 Token 预算 + 原生 messages）"]

    COMP --> AGENT["业务 Agent 执行（本地计算工具 / 公共知识库 RAG）"]
    ESC --> S9
    AGENT --> S9["9. PG 单事务提交（校验 memory_epoch + 原文 + 状态 + 任务 + 事实 + 回执 + Outbox 小票）"]
    S9 --> REPLY["刷新或失效 Redis 会话缓存，返回用户"]

    subgraph STORAGE["底层存储（多级架构，各司其职）"]
        direction LR
        REDIS[("Redis（锁 + 热缓存 + 日志）\nlock:conv / cache:session(带version) / trace")]
        PG[("PostgreSQL + pgvector（唯一权威主库）\n原文与摘要 / 任务 / 事实与安全 / 指标时序 / 情景向量 / Outbox")]
        CHROMA[("Chroma（公共知识库）\n与个人记忆物理隔离")]
    end

    subgraph BG["后台慢路径（Outbox Worker，便宜模型）"]
        direction LR
        W1["SKIP LOCKED 领待办与超时任务 + 租约续期"] --> W2["游标增量摘要 / 主题情景卡片"]
        W2 --> W3["事务内校验 claim_version + 游标 CAS + memory_epoch 后写回"]
    end

    S2 -.->|"Cache-Aside + 版本比对"| REDIS
    N2 -.->|"写死的 SQL 模板"| PG
    N3 -.->|"写死的 SQL 模板"| PG
    N4 -.->|"向量检索与原文回查"| PG
    AGENT -.->|"只读公共知识"| CHROMA
    S9 -->|"事务落盘"| PG
    S9 -.->|"刷新或清缓存"| REDIS
    PG -.->|"轮询领取"| W1
    W3 -->|"事务写回"| PG
```

### 0.2 核心决策总览

| 维度 | 最终决策 | 核心理由 |
|---|---|---|
| **逻辑记忆** | 会话 / 任务 / 事实 / 情景四类；身体指标、安全自述为事实子类型 | 原始对话（Transcript）是来源底稿，不算第五类业务记忆 |
| **权威存储** | PostgreSQL + pgvector | 个人记忆 80% 为精确查改与事务提交；单用户向量量小，消灭跨库不一致 |
| **Redis 职责** | 会话排队锁（lease）+ **近期会话热缓存（Cache-Aside + PG 版本校对）** + 诊断 trace | 经典多级缓存架构；靠 PG 轻量版本号查询彻底闭合缓存一致性漏洞 |
| **公共知识库** | 保留 Chroma RAG | 公共只读知识与个人记忆物理隔离（ADR-0002） |
| **编排 vs 工具边界** | 写记忆 100% 走编排代码；常规读走前置参数化 SQL；原文回查走编排层 SQL 二次回捞 | 大模型绝不生成 SQL、不自主决定写入；确定性代码保障安全与事务 |
| **写入与冲突** | 两段式 Write-Gate（静态校验 → 查旧事实 → 代码纯函数动态合并建临时视图）+ PG 单事务提交 | 复用意图识别顺手抽取，省去 Mem0 式的第二次 LLM 比对调用 |
| **主体切换** | 明确主体切换 > 明确任务绑定 > **当前主体延续** > 意图模型 `subject_hint` 辅助 > 主动澄清 | 规则为主、模型为辅；换话题或 30 分钟空闲自动重置回本人 |
| **本人数据策略** | **本人（`self`）的偏好、身高/体重、伤病默认长期保存**（保留随时关闭与一键清空 API）；代问对象仅限会话内 | 贴合健身助手产品直觉，减少不必要交互摩擦与复杂生命周期分支 |
| **并发与防复活** | Redis 会话锁 + 跨会话按请求时间防旧覆新 + **`memory_epoch` 纯写栅栏（覆盖前台与后台所有写入者）** | 杜绝慢请求覆盖新事实、杜绝删除后异步/在途写入复活、杜绝局部删除误杀 |
| **后台队列与压缩** | PG Outbox（含 `running` 超时回收 + 租约续期 + 游标 CAS + Episode 唯一约束）+ 三级摘要水位 | 不引入 Kafka / Redis Streams；后台积压时硬水位兜底不撑爆窗口 |
| **旧数据** | 直接废弃，不写迁移工具；V0 开关保留至阶段 3 | 无真实生产历史包袱 |

---

## 1. 业务痛点与改造动因

| # | 业务场景 | 现状问题 | V2 解法 |
|---|---|---|---|
| **S1** | 代问：“帮我爸算 BMI，他 170、80kg” | 仅靠 Prompt 约束，父亲数据可能污染本人画像 | 会话内稳定 `subject_id` + 独立状态帧，代问绝不落长期本人档案 |
| **S2** | 计算工具需要身高/体重/腰围/年龄/性别 | 完全不记体验差；静默回填过时体重又不准 | 身体指标时序表 + 新鲜度策略（会话内带出处复用，跨会话过期先确认） |
| **S3** | 多轮计算追问补参（“算体脂”→“30，男”） | 靠 LLM 从历史猜任务，无 ID/超时，已结束任务可能复活 | 由工具 JSON Schema 自动生成 `PendingTask` 槽位与显式状态机 |
| **S4** | 术后/严重伤情安全拦截 | 兜底正则仅看最近 3 条用户消息（[L466](file:///d:/Code/Project/EchoMind所有代码+详细文档+简历/EchoMind/core/intent_recognizer.py#L466)），摘要会压丢伤情，第 1 轮说 ACL 术后、第 5 轮问负重**漏升级** | 安全自述钉选（不参与压缩与裁剪），作为 `escalation_reason()` 结构化输入 |
| **S5** | 讨论 ≠ 使用；显式否定 | 独立画像 LLM 每轮重写，把“肌酸有什么用”误记成“在吃肌酸”，丢弃“不用哑铃了” | 立场建模（`uses / owns / wants / rejects / discussed`）+ 证据锚定 + 字段级增量更新 |
| **S6** | 三角色按主题分工 | 所有 Agent 拿同一大段 `[背景信息]`，串扰且废 Token | Context Compiler 按角色做最小权限视图投影 |
| **V0 工程缺陷** | — | 15 条压缩 vs 8 条注入造成 9～14 条盲区；短会话 24h 蒸发；`ensure_ascii=True` 转义中文；Chroma 英文 embedding 且无阈值；摘要合并 `max_tokens=256` 截断；每请求跑 6～8 次 legacy key `EVAL`；内存队列重启丢任务 | 全量重构消除 |

---

## 2. 类型化记忆模型与领域规则

### 2.1 四类记忆与来源底稿

| 类型 | 核心内容 | 权威存储 | 查询方式 |
|---|---|---|---|
| **① 会话记忆** | 完整轮次、结构化摘要、当前主体帧、话题焦点栈 | PG（`conversations` / `conversation_turns` / `conversation_summaries`）+ Redis 热缓存 | 按 `conv_id` + `turn_seq` |
| **② 任务记忆** | `PendingTask`、参数槽位、状态、参数来源 | PG（`task_states`） | 按 `conv_id` + `subject_id` + 活跃状态 |
| **③ 事实记忆** | 偏好、器械、目标、经验、**身体指标观测**、**安全自述** | PG（`memory_facts` + `body_metric_observations`） | 按 `(user_id, subject_id, field, status)` 精确 SQL 查询 |
| **④ 情景记忆** | 跨会话主题卡片：讨论要点、采纳决策、未决问题 | PG + pgvector（`episodic_memories`） | 用户过滤 + 向量相似度 + 主题/时间过滤 |

> `conversation_turns`（原始对话）为受保留期约束的来源底稿。摘要与情景卡片为派生视图，**严禁将派生摘要当作用户明确陈述的证据**。

### 2.2 主体隔离（Subject）与换人策略（规则为主 + 模型为辅）

- `user_id` 是账户所有者；`subject_id` 是信息描述对象。本人固定为 `"self"`；代问对象在会话内分配稳定 ID（如 `"s_1"`）并附带标签（如 `"父亲"`）。
- 会话记录 `active_subject_id`（初始 `"self"`）与 `subject_frames`（每个主体独立维护焦点栈、临时实体、活跃任务）。
- **代问红线**：非 `"self"` 主体的数据仅在当前会话/任务有效，绝不写入本人长期档案、长期指标或跨会话情景卡片。

**主体判断优先级（规则先拍板，无硬信号时参考意图模型顺手输出的 `subject_hint`）**：

| 优先级 | 判断方式 | 信号示例 | 裁决结果 |
|---|---|---|---|
| **1. 明确换人（规则）** | 正则匹配称谓 / 切回本人 / 重置话题 | “帮我爸”“给女朋友” / “我自己怎么练”“帮我也算” / “换个话题”或空闲 >30 分钟 | 切到对应代问帧 / 切回 `self` / 重置回 `self` |
| **2. 多主体并列（规则）** | 同句出现多个主体 | “我 175 70kg，我爸 170 80kg” | 仅作当轮参考/澄清，**严禁写入任何人的长期表或会话帧**，零污染 |
| **3. 明确任务绑定（规则）** | 存在唯一活跃计算任务且本轮为补参数值 | 正帮父亲算 BMI 缺体重，用户回“80 公斤” | 延续该任务的 `subject_id` |
| **4. 语义换人提示（模型辅助）** | 规则无硬信号，但意图识别顺手输出的 `subject_hint` 给出切换建议 | “对了，老人家膝盖也不好” | 采纳 `subject_hint`（不额外调用模型） |
| **5. 当前主体延续（默认）** | 无主语追问，规则与模型均未提示切换 | 第 1 句“帮我爸定计划” → 第 2 句“每天练多久？” → 第 3 句“饮食呢？” | **沿用 `active_subject_id`**（仍是父亲） |
| **6. 主动澄清（兜底）** | 存在歧义且涉及个人计算或安全评估 | 无法判定数据归属 | 主动澄清，**严禁跨主体自动填参** |

### 2.3 任务记忆（PendingTask）

- **Schema 自动派生与职责收敛**：读取 [`tooling/fitness/__init__.py`](file:///d:/Code/Project/EchoMind所有代码+详细文档+简历/EchoMind/tooling/fitness/__init__.py) 中 4 个身体指标计算工具（BMI / 体脂 / 腰高比 / 腰臀比）的 JSON Schema 自动生成必填槽位与范围校验；其余 4 个一次性纯算术工具（配速 / 训练量 / 营养标签 / 宏量能量）不涉及个人身体档案，直接走大模型原生多轮对话与工具调用。
- 每个槽位记录：`value, unit, source (current_turn | session | memory_confirmed), source_turn_id, observed_at, confirmation_state`。

```mermaid
stateDiagram-v2
    [*] --> COLLECTING: 计算请求缺参
    COLLECTING --> COLLECTING: 补齐部分参数
    COLLECTING --> SUSPENDED: 插入其他话题
    SUSPENDED --> COLLECTING: 回到任务或补参
    COLLECTING --> READY: 槽位齐全且 Schema 校验通过
    READY --> EXECUTING
    EXECUTING --> COMPLETED
    EXECUTING --> FAILED
    COLLECTING --> CANCELLED: 用户明确取消
    COLLECTING --> EXPIRED: 30 分钟不活动（可配置）
    SUSPENDED --> EXPIRED
    COMPLETED --> [*]
```

- 已完成/取消/过期任务**绝不复活**；用户明确要求修改结果时新建关联修订任务。

### 2.4 字段注册表：白名单 `field` + 开放 `value` + 两层兜底

1. **`field`（格子名）严格白名单**：LLM 禁止自创字段，只能从注册表枚举中选择：

| 注册字段族 | 合并策略（纯函数） | 允许立场 | 默认范围（`self`） | 活跃上限 |
|---|---|---|---|---|
| `primary_goal` | `SUPERSEDE`（犹豫进待确认） | `wants` | 跨会话 | 单值（1） |
| `equipment` | `SET_ADD / SET_REMOVE` | `owns / available / rejects` | 跨会话 | 20 |
| `experience` | `REPLACE` | `owns` | 跨会话 | 单值（1） |
| `location` | `REPLACE` | `uses` | 跨会话 | 单值（1） |
| `diet_preference` | `SET_ADD / SET_REMOVE` | `prefers / rejects` | 跨会话 | 20 |
| `supplement` | `SET_ADD / SET_REMOVE` | `uses / rejects`（`discussed` 不入库） | 跨会话 | 15 |
| `general_preference` | `SET_ADD / SET_REMOVE`（结构化兜底格） | `prefers / rejects` | 跨会话 | 15 |
| `body_metric` | `APPEND_OBSERVATION`（观测表） | `observed` | 跨会话（带保质期） | 按保留期清理 |
| `safety_flag` | `SAFETY_STATE_MACHINE` | `reported / denied / self_recovered` | 跨会话（180 天复核） | 10 |

2. **`value` 开放接收 + 归一化**：不限死本地词典（如“壶铃”“TRX”均可收），通过归一化函数生成 `canonical_key`（去修饰词、同义词映射、单位换算“斤→kg”）。
3. **两层兜底（范围外信息绝不丢）**：
   - 属于长期个人习惯/限制但不在前 6 格的（如“晚上 9 点后才能练”“乳糖不耐受”）→ 落入 `general_preference`；
   - 属于一次性/长尾背景的（如“下个月参加公司 10 公里跑”“这周出差住酒店”）→ 自然留在**近期原文、结构化摘要和情景记忆卡片**中，后续靠语义召回。

### 2.5 健身业务专项策略与隐私控制

**本人数据默认保存 + 可关可删**
- 账户设置 `users_memory_settings.preferences` 默认开启：`{profile: true, body_metrics: true, health: true, metric_auto_reuse: false}`。
- 用户随时可通过 API 关闭某类开关或一键彻底删除；代问对象数据始终仅限会话内有效，不落长期表、不进跨会话 Episode。

**身体指标（`body_metric_observations`）**
- **规则抽取**：正则解析数值 + 单位（cm/厘米、kg/公斤/斤、岁、男女）并关联主体，零 LLM 成本、天然带原文 `evidence`。
- **优先级与保质期**：当前轮输入 > 同会话同主体观测 > 跨会话历史观测。
  - 同会话内同主体：直接复用并在回答中注明出处（如“按你前面说的 175cm 计算”）。
  - 跨会话：默认带旧值请用户确认（如“你之前提到体重 75kg，现在还是这个数吗？”）；仅当用户开启 `metric_auto_reuse` 且数据新鲜时直接带出处回填。过期数据（初始配置：成人身高 730 天、体重 14 天、腰/臀围 30 天）一律先确认。
- **年龄与估算红线**：年龄不按年份自动 +1（仅有年份存在 ±1 岁误差），缺少明确当前年龄时追问；公式算出的 BMI / 体脂率标记 `is_estimate=true`，不冒充实测观测。

**安全自述（`safety_flag`）**
- 活跃的 `safety_flag` **钉选**：不参与摘要压缩、不受 Token 预算裁剪、不随普通话题切换消失。
- 训练、恢复、负重相关请求执行前**强制**读取活跃安全约束并传入 `escalation_reason()`，彻底修复 S4。问候等无关问题不注入安全史。
- 明确否认转 `user_denied`；用户自述恢复转 `self_recovered` 或待确认，**不推断医学康复**；超过 180 天转 `needs_confirmation`。安全检查异常时采取保守提示或澄清，绝不默认无风险。
- **隐私出口统一治理**：若用户关闭 `health` 或 `body_metrics` 开关，相应敏感信息不得写入摘要与情景卡片，原文回查前校验账户开关，Trace 和缓存做脱敏与级联失效。

---

## 3. 读路径、参数化查询与上下文编译

### 3.1 编排代码 vs Agent 工具边界（大模型绝不写 SQL）

| 动作 | 执行者 | 具体机制 |
|---|---|---|
| **写记忆** | **100% 系统编排代码** | 意图识别顺手吐 JSON 候选 + 正则抓指标 → 两段式 Write-Gate → PG 单事务提交 |
| **常规读记忆** | **100% 系统编排代码** | 由 `update_fields ∪ role_fields` 确定字段列表，调用 Python Repository 里**写死的参数化 SQL**（`$1, $2, $3` 占位符），大模型不接触 SQL |
| **回查原始对话** | **编排层自动 SQL 回捞** | 命中带 `source_turn_range` 的情景卡片且用户追问历史细节时，执行写死的 `SELECT ... FROM conversation_turns WHERE conv_id=$1 AND user_id=$2 AND turn_seq BETWEEN $3 AND $4` |

### 3.2 端到端读路径（含两段式 Write-Gate）

1. **轻量版本检查 + 热状态加载**：
   - 主键查询 PG `conversations` + `users_memory_settings` 轻量行，拿到 `(conv_version, summary_version, memory_epoch)`（单次 PK 查询 < 1ms），并快照 `memory_epoch` 与 `request_received_at`。
   - 查 Redis `cache:session:{sha256(user_id,conv_id)}`：若命中且 `(version, summary_version, memory_epoch, preferences)` 完全一致，直接使用缓存中的近期原文与摘要；同时从 PG 轻量并行带出最新活跃任务与用户级“对齐小抄”（`known_keys`：已有器械名称列表 + 带短编号 `p1/p2` 的通用偏好列表，约 20～50 字，解耦出单会话缓存杜绝多窗口陈旧）；否则从 PG 重建并刷回 Redis。
2. **并行分析（解析隔离，绝不连坐）**：
   - `IntentRecognizer`（缩小输出面）：接收轻量 `known_keys` 小抄，原有 `BusinessAnalysis` 仅新增 `subject_hint` 与 `memory_candidates`（立场类 + 安全自述；修改已有器械时尽量复写原名，更新通用偏好时可标明 `replaces: "p1"`）。**容错隔离**：先解析主体（意图 + 子问题），再逐条容错解析 `memory_candidates`，记忆段格式出错仅丢弃该条，绝不拖崩主意图。
   - 规则引擎（并行）：抽取身体指标、否定/假设、换人硬信号、单任务直接填槽。即使意图大模型超时降级，规则引擎与 PG 活跃 `safety_flag` 检查仍独立执行，安全防线不失效。
3. **Write-Gate 第一段（静态校验 + 写入熔断）**：
   - 对每条候选逐条校验：`evidence` 逐字存在于原文 → 排除假设/纯讨论 → 主体裁决 → 字段白名单与单位范围 → `replaces` 编号归属校验 → 账户开关检查 → **频率与长度熔断**（单轮最多接收 5 条事实变更，单个 `value` ≤ 50 字，超限截断/拒收并告警）。
   - 得到合法候选列表及其涉及的 `update_fields`。
4. **Memory Router（一次并行查 PG，零额外往返）**：
   - 合并 `update_fields`（用于动态冲突合并）与 `ROLE_PROJECTION[role]`（用于本轮回答），发**一条**参数化 SQL 查 `memory_facts`（训练/负重强制含 `safety_flag`）；按需并行查 `body_metric_observations` 与 `episodic_memories`（问候/纯知识跳过向量检索）。
5. **Write-Gate 第二段（动态冲突合并 + 构建临时视图）**：
   - 用纯 Python 冲突策略函数，将**刚查出的旧事实**与**本轮合法候选**合并，产出 `WritePlan` 与本轮**内存临时有效视图**（保证当轮回答立刻用上新变更，但此时尚未写盘）。
6. **安全检查 → Context Compiler → Agent 执行**。

### 3.3 角色投影与三级 Token 水位

**角色投影**：
- `training`：目标、经验、场地、器械（含 `rejects`）、偏好、**活跃安全约束**、必要时本主体身高体重。
- `nutrition`：目标、饮食偏好/忌口、补剂（仅 `uses/rejects`）、身体指标。
- `general`：仅当前子问题所需最少字段。
- `escalation`：风险自述、主体与交接上下文。
- 专业故障降级代答：仅按被委托子任务授权，不透传全量画像。

**Token 预算分配（默认总预算 2,500～3,000 tokens，原生多轮 messages + 数据块隔离防注入）**：

| 优先级 | 区块 | 初始参考上限 | 裁剪策略 |
|---|---|---|---|
| **P0（硬保）** | 钉选安全提醒 + 活跃任务槽位 | ~300t | **绝不裁剪** |
| **P1** | 近期完整问答对（user+assistant 成对） | ~1,200t（约 4～6 轮） | 按完整问答对从最早移出 |
| **P2** | 角色投影事实 + 身体指标 | ~400t | 优先保留 `rejects` 与任务相关项 |
| **P3** | 结构化会话摘要 | ~400t（~300 汉字） | 生成时硬控上限 |
| **P4（先裁）** | 跨会话情景卡片（+ 回查原文） | ~400t（最多 2～3 条） | 最先裁剪；闲聊占 0 |

**三级摘要水位（解耦“数据不丢”与“上下文硬预算”）**：
- **正常水位**：窗口外未摘要轮次 ≤ 800 tokens → 直接按预算注入原文。
- **软水位**：窗口外未摘要轮次 > 800 tokens → 向 Outbox 投递异步摘要任务，不阻塞当前请求。
- **硬水位**：若后台积压/故障导致未摘要原文冲破预算硬上限（如 > 2,000 tokens）→ **不做阻塞式在线同步 LLM 压缩**，直接按完整轮次裁剪掉最旧未摘要轮次以保住预算并照常投递 Outbox 异步补压，**PG 原文表一字不删**，避免热路径延迟抖动与前后台游标竞争。

---

## 4. 写路径、并发控制与宕机一致性

### 4.1 复合 Query 独立拆条与单条隔离

例：*“我不用哑铃了，改减脂，体重 73 公斤，另外上个月刚做完腰椎手术”*
- 规则抓 `weight_kg=73`，意图模型顺手吐出 3 条带逐字 `evidence` 的 JSON 候选；
- 静态校验与动态合并**逐条独立执行**——若其中某条含假设语境（如“如果改减脂”），仅拦掉该条，其余 3 条照常通过；
- 整句原话始终原封不动存进 `conversation_turns` 并传给近期 Agent，每条事实挂接 `evidence` + `source_turn_id` 保证可追溯。

### 4.2 精确落盘清单与事务提交

- **同步落盘（单次 `orchestrator.run()` 成功后、HTTP 响应前，PG 单事务完成）**：
  1. 锁用户设置行做 `FOR SHARE` 校验：**`current_epoch == snapshot_epoch`**（若用户并发点了删除，直接跳过写旧记忆，不复活）；
  2. 写入 `conversation_turns` + 更新 `conversations`（`version += 1`，CAS 校验原 `version`）；
  3. 写入/更新 `task_states`；
  4. 执行 `WritePlan` 更新 `memory_facts` / `body_metric_observations` + 写入 `fact_events`；
  5. 写入 `request_receipts`（幂等回执）；
  6. 若触及软水位或话题关闭，插入 `memory_outbox` 小票。
  - *PG 提交成功后*：用新版本刷新（或删掉）Redis `cache:session:{conv_id}`；写入诊断 `trace:{request_id}`。

### 4.3 并发控制（会话内 + 跨会话）与 4 种宕机恢复

- **同会话并发**：Redis `lock:conv:{hash}` 主串行化 + `conversations.version` CAS 兜底（若冲突来自后台摘要写入，重放显式变更；若来自另一在线请求，返回 `503` 用同 `request_id` 重试）。
- **跨会话并发（用户同时开两个窗口改同一长期事实）**：每条事实记录写入时的 `source_received_at`（请求到达服务端时间）与 `version`。
  - 单值字段（如 `primary_goal`）：若库中 `active` 行的 `source_received_at` 晚于当前请求，迟到的旧请求跳过不覆盖；
  - 集合字段（如 `equipment`）：按 `canonical_key` 单元素独立处理，不同器械互不覆盖；
  - 身体指标：只追加观测，按 `observed_at` 排序。
- **4 种宕机场景闭环**：
  1. **两轮间宕机 / Redis 挂了**：下轮查 PG 轻量版本发现缓存缺失 → 从 PG 重建 `cache:session` 写回 Redis，用户无感知续聊；
  2. **PG 提交前崩溃**：内存临时视图丢弃，PG 零脏数据，同 `request_id` 重试；
  3. **PG 提交后、刷 Redis 前崩溃**：下轮先查 PG 拿到最新 `(version, summary_version, memory_epoch)`，与 Redis 旧版本不符，立刻回源 PG 重建；
  4. **后台 Worker 崩溃**：Outbox 小票带 `lease_until`，超时后其他 Worker 自动重领，旧 Worker 晚到提交被 `claim_version` 拒绝。

### 4.4 数据库抖动时的优雅降级

记忆系统作为增强能力，不把普通健身问答拖死成强依赖单点：
- 给 PG 记忆读取设置短超时（默认 2 秒）。
- 超时或临时不可用时：**纯科普、闲聊自动降级为无记忆直答**，响应与监控记录 `memory_degraded=true` 并触发告警；
- **涉及伤病安全评估或依赖历史参数的计算任务**采取保守策略，不瞎猜，明确提示用户稍后重试。

---

## 5. 后台整理（PG Outbox）与上下文压缩

### 5.1 Outbox 可靠消费机制

- **领取 SQL（同时回收崩溃遗留的超时 `running` 任务）**：
  ```sql
  SELECT event_id, user_id, conv_id, job_type, source_range, claim_version, epoch
  FROM memory_outbox
  WHERE (status = 'pending' AND next_run_at <= NOW())
     OR (status = 'running' AND lease_until <= NOW())
  ORDER BY next_run_at ASC
  LIMIT 1
  FOR UPDATE SKIP LOCKED;
  ```
- 领取后短事务置 `status = 'running'`, `claim_version = claim_version + 1`, `lease_until = NOW() + INTERVAL '60 seconds'`。
- 长 LLM/Embedding 调用放在**事务外**，期间按需延长 `lease_until`（租约续期）。
- 写回短事务内同时校验 3 道护栏：
  1. `memory_outbox.claim_version == expected`（拒绝超时复活的旧 Worker）；
  2. `users_memory_settings.memory_epoch == job.epoch`（`FOR SHARE` 锁，拒绝写回已删用户记忆）；
  3. 摘要更新加游标 CAS：`WHERE conv_id = $1 AND summarized_upto = $expected_upto`（防止乱序覆盖），同时更新 `conversations.summary_version += 1`。
- Episode 表按 `(conv_id, source_turn_range, subject_scope)` 建唯一约束，防止扫描器重复投递产生重复卡片。

### 5.2 游标增量结构化摘要

- **单次增量**：输入 = `旧摘要（1～k 轮）` + `新滑出窗口轮次（k+1～m 轮）`，调用便宜模型（`MEMORY_MODEL`）一次生成固定 4 槽 JSON（`topics / answered_questions / decisions / open_questions`，硬限 ~300 汉字）。
- **防截断**：严格校验合法 JSON 且 `stop_reason != "max_tokens"`；失败则保留旧摘要，由 Outbox 指数退避重试。
- **防累积漂移**：记录 `incremental_count`，累计达 5 次时从 PG 原文全量重算一次清零漂移；且核心事实/安全/任务不依赖摘要。
- **情景卡片**：话题结束、形成明确决定或会话空闲 30 分钟时生成（仅限 `self` 主体，且避开已关闭开关的敏感字段），bge-m3 向量写入 `episodic_memories`（Embedding 失败标待重试，绝不写入 256 维本地向量）。

---

## 6. 冲突解决与彻底遗忘（`memory_epoch` 纯写栅栏）

### 6.1 字段级冲突纯函数

拆成 `(subject_id, field, canonical_key)` 后查注册表执行纯函数：
- 不同 `subject_id` → 互不冲突；
- `primary_goal`：明确改目标 → `SUPERSEDE`；“考虑 X” → 待确认，不替换；
- `equipment / diet_preference / supplement / general_preference`：按元素 `SET_ADD / SET_REMOVE / REJECT`；
- `body_metric`：`APPEND_OBSERVATION`（按 `observed_at` 排序，历史补录不覆盖更新值）；
- `safety_flag`：状态转换与确认，不推断医学康复；
- 唯一约束：单值活跃事实部分唯一索引 `UNIQUE (user_id, subject_id, field) WHERE status='active' AND is_single_value=true`；集合事实按 `(user_id, subject_id, field, canonical_key) WHERE status='active'` 唯一约束。

### 6.2 彻底遗忘（Forget，修复局部删除误杀 Bug）

- **关键原则**：**`memory_epoch` 只作“写入栅栏（Write Fence）”，绝不用于“读取过滤”！** 读取一律按行自身的 `status = 'active'` 过滤。
- **执行步骤**：
  1. PG 事务内 `SELECT ... FROM users_memory_settings WHERE user_id = $1 FOR UPDATE`，执行 `memory_epoch = memory_epoch + 1`；
  2. 同一事务内直接删除（或标 `deleted`）指定范围（全量或单条/单类）的事实、观测、情景卡片、摘要、原文及任务；
  3. 提交后立即清理对应 Redis `cache:session`；
  4. 此时**所有在删除前出发的写入者**（包括正在执行的**前台在线请求**、摘要 Worker、Episode Worker、Embedding 重试、缓存重建）在提交校验 `memory_epoch` 时全都会发现版本不符而自动放弃写入，**彻底杜绝复活**；同时局部删除**绝不会误隐藏其他未删除的合法记忆**。

---

## 7. 存储详细设计与代码结构

### 7.1 PostgreSQL 表清单

| 表名 | 阶段 | 核心字段与关键约束 | 保留期 |
|---|---|---|---|
| `users_memory_settings` | 1 | `user_id (PK)`, `preferences (JSONB, 默认全开除了自动复用)`, `memory_epoch (BIGINT DEFAULT 1)`, `updated_at` | 随账户 |
| `conversations` | 1 | `conv_id (PK)`, `user_id`, `version (BIGINT)`, `summary_version (BIGINT DEFAULT 0)`, `active_subject_id`, `subject_frames (JSONB)`, `summarized_upto (INT DEFAULT 0)`, `last_active_at`, `updated_at` | 30 天 |
| `conversation_turns` | 1 | `turn_id (PK)`, `conv_id (FK)`, `user_id`, `turn_seq (INT)`, `subject_id`, `subjects_involved (TEXT[])`, `user_msg`, `assistant_msg`, `created_at`；唯一 `(conv_id, turn_seq)` | 30 天 |
| `memory_facts` | 1 | `fact_id (PK)`, `user_id`, `subject_id`, `field`, `canonical_key`, `value (JSONB)`, `stance`, `status`, `is_single_value (BOOL)`, `version`, `evidence`, `source_turn_id`, `source_received_at`, `valid_from`, `valid_to`, `expires_at`；索引 `(user_id, subject_id, field, status)` + 活跃唯一索引 | 随开关与删除（安全 180 天复核） |
| `fact_events` | 1 | `event_id (PK)`, `fact_id`, `user_id`, `action`, `reason`, `old_version`, `new_version`, `source_turn_id`, `created_at`（无敏感原值） | 90 天 |
| `task_states` | 2 | `task_id (PK)`, `user_id`, `conv_id`, `subject_id`, `tool_name`, `slots (JSONB)`, `status`, `version`, `updated_at`, `expires_at` | 过期 24h 后清理 |
| `body_metric_observations` | 2 | `obs_id (PK)`, `user_id`, `subject_id`, `conv_id`, `metric`, `value`, `unit`, `is_estimate (BOOL)`, `scope (session/long_term)`, `evidence`, `source_turn_id`, `observed_at`, `expires_at`；索引 `(user_id, subject_id, metric, observed_at DESC)` | 代问 24h；本人按保留期 |
| `request_receipts` | 2 | `(user_id, conv_id, request_id) PK`, `message_hash`, `response (JSONB)`, `created_at`, `expires_at` | 24h |
| `memory_outbox` | 4 | `event_id (PK)`, `user_id`, `conv_id`, `job_type`, `source_range`, `dedupe_key`, `status`, `attempts`, `next_run_at`, `lease_until`, `claim_version`, `epoch`；索引 `(status, next_run_at)`、`(status, lease_until)` | 完成后 7 天 |
| `conversation_summaries` | 4 | `conv_id (PK)`, `user_id`, `upto_turn_seq`, `incremental_count`, `content (JSONB)`, `updated_at` | 随会话 30 天 |
| `episodic_memories` | 4 | `episode_id (PK)`, `user_id`, `conv_id`, `subject_scope`, `source_turn_range`, `topic`, `summary`, `importance`, `embedding (vector(1024))`, `embedding_model`, `status`, `created_at`；唯一 `(conv_id, source_turn_range, subject_scope)` | 180 天或用户删除 |

### 7.2 Redis Key 设计

| Key 格式 | 类型 / TTL | 用途与一致性闭环 |
|---|---|---|
| `lock:conv:{sha256(user_id,conv_id)}` | String / 120s（自动续租） | 会话串行化分布式锁（沿用 `redis_lease`） |
| `cache:session:{conv_id}` | String (JSON) / 24h | 近期对话原文 + 摘要 + 主体帧 + 轻量 `known_keys`（已有器械名、带编号通用偏好）缓存，携带 `{version, summary_version, memory_epoch}`；与 PG 轻量 PK 查询结果比对一致即命中，否则回源 PG 重建 |
| `trace:{request_id}` + `trace:recent` | String / List / 7d | 排查轨迹（脱敏后），非权威数据 |

### 7.3 代码模块规划

```text
memory/
  models.py            # Candidate / Fact / Observation / PendingTask / Episode / SubjectFrame
  registry.py          # 字段白名单注册表 + 归一化 + 冲突纯函数（零 IO）
  policies.py          # 主体消解、隐私开关、新鲜度、角色投影、三级 Token 水位（零 IO）
  extractors.py        # 规则抽取：指标/单位、换人硬信号、否定/假设、单任务填槽（零 IO）
  state.py             # 主体帧、焦点栈、Schema 驱动 PendingTask 状态机
  writer.py            # 两段式 Write-Gate：静态校验 + 结合旧事实生成 WritePlan 与临时视图
  retrieval.py         # MemoryRouter + 参数化 SQL 精确查询 + pgvector 情景检索 + 原文 SQL 回查
  context.py           # ContextCompiler：角色投影 + 优先级预算 + 原生 messages
  consolidation.py     # 游标增量摘要（防截断/防漂移）+ 情景卡片（唯一调便宜 LLM 处）
  worker.py            # PG Outbox Worker：SKIP LOCKED + running 超时回收 + 续租 + epoch/CAS
  service.py           # MemoryService 统一门面：prepare / retrieve / compile / commit_turn / forget
  stores/
    protocols.py  postgres.py  redis_cache.py  in_memory.py
api/routes/memory.py   # GET /memory, PUT /memory/settings, DELETE /memory[/{id}]
migrations/            # 版本化 SQL DDL
```

---

## 8. 分层评测与可观测性

- **四层测试**：
  1. **策略纯单测**（零 IO）：注册表、主体延续与切换、复合拆条单条拦截、冲突函数、新鲜度、任务状态机、三级水位。
  2. **录制夹具（Fixture）回放**：将真实 LLM 抽取结果录制成静态 JSON，CI 零成本确定性回放，**精准拆分“模型抽错了”和“策略写错了”**。
  3. **PG/Redis 集成与故障注入**：单事务回滚、CAS、跨会话乱序覆盖、前台+后台 `memory_epoch` 防复活、局部删除不误杀、Outbox 崩溃超时重领、Redis 缓存版本失配重建。
  4. **在线专项评测**：规划约 100 组多轮/跨会话用例（固定模型与温度），标注期望事实、禁止注入 ID、槽位与最终行为，不只靠 LLM-as-Judge。
- **验收参考目标（规划基线，非实测结果）**：
  - 主体串扰 / 已删记忆复活 / 过期事实误用 / 同会话安全漏检：专项集 **0 次**；
  - 事实 Precision & Recall ≥ 95%，任务恢复率 ≥ 98%；
  - 问候类向量调用 = 0，Fast Path 额外记忆 LLM 调用 = 0；
  - **既有 57 组意图评测 0 回退**（阶段 2 硬闸门；若回退则切换至“便宜模型并行抽取”备选）；
  - 记忆 Token −30%、额外记忆 LLM 调用 −50%（对比 V0 探索目标），并做消融实验量化每层收益。
- **可观测**：Trace 记录路由/拦截原因/注入与裁剪 ID/耗时（脱敏）；Prometheus 记录候选统计、注入 Token、缓存命中/回源率、Outbox 积压与重试（标签不含 `user_id` 或原值）。

---

## 9. 分阶段实施路线（已精简）

| 阶段 | 档位 | 核心内容 | 验收闸门 | 估时 |
|---|---|---|---|---|
| **0 基线与 ADR** | **必须** | 新增 ADR-0004；搭建专项用例 v1（覆盖 S1～S6）与 Fixture 录制框架；跑出 V0 基线 | 复现 V0 的 S4 漏升级、S1 串数据与成本基线 | 1.5 天 |
| **1 正确性骨架** | **必须** | Compose 加 `pgvector:pg16`；PG DDL 迁移；`stores/`（PG / Redis 版本校验缓存 / 内存）；注册表、新主体消解、设置表、`MemoryService` 门面；删 legacy key 迁移 | 策略/主体延续/冲突/缓存版本单测通过；公共 Chroma RAG 不变 | 3 天 |
| **2 业务与快路径** | **必须** | 规则抽取器；Schema 驱动 `PendingTask`；缩小版意图扩展；两段式 Write-Gate；安全接入升级；PG 单事务 + 回执 + 跨会话时间戳防旧覆新 + `memory_epoch` 前台写栅栏 | S1～S5 专项用例转绿；**57 组意图 0 回退** | 4 天 |
| **3 读链路与编译** | **必须** | MemoryRouter；ContextCompiler（角色投影 + 三级水位 Token 预算 + 原生 messages） | 问候向量=0；角色隔离与硬水位测试通过；Token 对比 V0 | 2 天 |
| **4 慢路径与情景** | **应该** | PG Outbox Worker（含 `running` 超时回收/续租/游标 CAS/epoch 校验）；游标增量摘要；主题情景卡片（唯一约束）+ bge-m3 + 原文 SQL 回查 | 故障注入（崩溃/重领/乱序/缓存失效/局部删除）+ 短会话召回通过 | 3 天 |
| **5 治理与交付** | **应该** | `GET/PUT/DELETE /memory` API；Trace 与指标；消融实验报告；更新文档；下线 V0 开关 | 基准前后对比报告 + 全链路回归通过 | 2 天 |
| **6 按需增强** | **可以** | 混合检索 RRF；对话内主动询问授权；身体指标趋势；受控只读原文工具；临时时间覆盖；HNSW | 仅当业务明确需要且评测有收益时启用 | 按需 |

---

## 10. 面试硬核亮点（实测后方可写入简历）

1. **真实业务漏洞驱动的领域建模**：从 V0 复现的 ACL 术后第 5 轮漏升级（S4）与代问污染（S1）切入，用 `Subject × Stance × Freshness × Safety Pinning` 把确定性底线从 Prompt 搬进数据结构。
2. **比 Mem0 更轻更稳的零额外 LLM 快路径**：意图模型顺手做“自然语言→标准格子”翻译，Python 纯函数做字段级字典比对与增量合并，省去 Mem0 的第二次 LLM 裁决调用；配合逐字 `evidence` 校验与 57 组意图回归闸门。
3. **Schema 驱动的任务记忆**：从 8 个计算工具 JSON Schema 自动派生 `PendingTask` 槽位与校验，配合身体指标保质期实现会话内复用与跨会话确认。
4. **生产级一致性与故障闭环**：Redis Cache-Aside + PG 轻量版本校验、两段式 Write-Gate + 临时视图 + PG 单事务、跨会话时间戳防旧覆新、PG Outbox 超时回收与游标 CAS、以及 **`memory_epoch` 纯写栅栏**（同时拦住前台在途请求与后台 Worker 防复活，且局部删除零误杀）。
5. **录制夹具分层评测与错误归因**：把模型抽取错误和策略代码错误彻底拆开评测，并用消融实验给出端到端量化收益。

---

## 11. 方案优缺点与诚实自省

| 维度 | 说明 |
|---|---|
| **核心优点** | 快路径零额外记忆 LLM 调用、查档案 <1ms；安全/代问/冲突 100% 确定性可控且可单测；Redis+PG+Outbox 闭环扎实，经得起后端高阶面试追问 |
| **缺点 1：意图 LLM 成为单点** | 复用意图识别顺手抽取虽省钱，但 Prompt 变长可能拉低意图准确率或漏抽。**缓解**：缩小输出面 + 阶段 2 用 57 组意图评测作硬闸门，掉点即拆为独立便宜模型并行调用 |
| **缺点 2：领域强绑定、通用性弱于 Mem0** | 白名单注册表、正则抽取、角色投影专为健身问答定制，换其他业务领域需重写配置；不像 Mem0 那样通用开箱即用 |
| **缺点 3：开放值存在同义词分裂风险** | 不调第二次 LLM 做语义比对的必然代价：用户今天说“哑铃”、明天说“5kg 铁疙瘩”可能对不上。**缓解**：进门顺手把已有器械列表（~15 字）作为小抄放进意图 Prompt，引导模型直接复写已有名称 |
| **缺点 4：兜底格 `general_preference` 冲突粒度粗** | 落入通用偏好的自由短语（如“晚上 9 点后练”与“最近改早上练”）缺少细分子字段。**缓解**：在意图小抄里附带短编号 `p1/p2`，允许模型顺手输出 `replaces: "p1"`，程序校验归属后精准替换 |
| **缺点 5：个人项目工程量偏重** | PG + pgvector + Redis + Outbox + 评测夹具完整做透约需 2～2.5 周。**缓解**：已主动砍掉趋势分析、隐式学习、对话追问授权、自主回查工具等 4 项花活，严格按阶段 0～3（必须）→ 4～5（应该）推进 |

## 12. 明确不做

图数据库、独立向量库、复杂 Reranker、Kafka / Redis Streams、全量事件溯源、完整双时态模型、复杂概率置信度、隐式偏好自动学习、身体指标长期趋势、对话内主动追问授权、Agent 自主原文回查工具、子句级切碎原文过滤、旧数据迁移脚本。
