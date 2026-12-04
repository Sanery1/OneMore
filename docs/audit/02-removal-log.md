# 第 2 批删除与测试覆盖接管登记（02-removal-log）

本文件记录第 2 批清理（B4 记忆/Embedding 收口 + B6 评测解耦与死代码清理）中所有被删除或改写的测试用例、原覆盖点、可删理由以及接管测试，确保不出现静默测试覆盖缺失。

---

## 一、B4-a：删除 Memory V0（`memory/conversation_memory.py`、`core/conversation_state.py`）

### 1.1 改写为 Memory V2 的测试与验证脚本（保留覆盖）

| 文件 / 用例 | 改动方式 | 验证能力 |
|---|---|---|
| `tests/test_chat_reliability.py`（其余 8 条用例） | `services` fixture 切换为 `MemoryService(InMemoryMemoryStore, RedisSessionCacheStore(FakeRedis))` | 失败可重试幂等、409 冲突检测、截断/空响应保护、副作用工具前写回执、单轮去重、超时保回执、并发幂等与 Bearer 身份绑定、`Server-Timing` 与 `/metrics` |
| `tests/test_tracing.py::test_chat_http_intent_cache_hit_and_timeout_trace_persistence` | 切换为 Memory V2 `MemoryService` 跑 `/chat` | 跨会话意图缓存命中 Trace 记账与超时部分 Trace 落盘 |
| `tests/test_fitness_calculation_integration.py::test_cli_uses_registered_local_calculators` | 适配 `_cli()` 切换至 `MemoryService` | CLI 本地计算器注册与 `commit_turn` 落盘 |
| `tests/test_fitness_business.py::test_entity_extraction_handles_corrections_and_negations` 与 `test_explicit_corrections_replace_values_in_every_entity_field`（7 条用例） | 去掉 V0 `merge_state`，直接断言 `IntentRecognizer._extract_entities` 纠偏与否定提取 | 6 类业务字段替换与否定提取 |
| `tests/test_fitness_semantics.py::test_one_intent_call_handles_unknown_names_corrections_and_cache` | 去掉 V0 `merge_state`，直接断言 `result.entities` | 未知器械/目标纠偏、意图缓存命中、`thinking=disabled` |
| `tests/verify_chat_atomic.py` | 改写为 Memory V2 + 真实 Redis | 原子回执、并发幂等、身份绑定、401/403 权限与脱敏轨迹 |
| `tests/verify_request_concurrency.py` | 改写为 Memory V2 + 真实 Redis | `/chat` 并发串行化、第二条读取第一条历史、`redis_lease` 续租与释放 |
| `tests/verify_memory_keys.py` | 改写为 `RedisSessionCacheStore` | 冒号抗歧义键隔离（`_session_key`/`_lock_key`）、TTL 保留与缓存失效 |
| `tests/verify_memory_concurrency.py` | 改写为 `MemoryOutboxWorker` + 真实 Redis | Outbox 并发认领互斥、模型失败时原始对话零丢失 |

### 1.2 删除的 V0 专属测试用例（共 7 条）

| 原用例 | 原覆盖内容 | 删除理由 | 接管测试 |
|---|---|---|---|
| `tests/test_chat_reliability.py::test_slots_survive_person_mentions_but_reset_for_new_question_or_conversation` | V0 `merge_state` 跨轮槽位继承、`_state_key` 来源追踪及代问不重置 | 测的是已删除的 V0 `conversation_state` 与旧代问污染契约（ADR-0004 明确弃用） | `tests/test_memory_v2_core.py`（主体帧切换与隔离）、`tests/test_memory_v2_integration.py`（S1 代问隔离与多轮接续） |
| `tests/test_chat_reliability.py::test_dialog_evaluation_uses_same_slot_merge_as_chat` | `EndToEndEvaluator._evaluate_dialog_case` 调用 V0 `merge_state` | V0 槽位合并已移除，不再存在于评测或聊天路径 | `tests/test_judge_v2.py`（端到端多轮评测）、`tests/test_memory_v2_integration.py`（多轮记忆路由） |
| `tests/test_chat_reliability.py::test_background_compression_does_not_block_chat_or_drop_new_messages` | V0 `MemoryManager.maintain` 后台压缩 Redis list 不阻塞 `/chat` 且不丢新消息 | V2 不再裁剪 Redis 列表，改为 PG 事务落盘 + Outbox 异步整理 | `tests/test_memory_v2_integration.py`（Outbox 异步整理与并发提交）、`tests/verify_memory_concurrency.py` |
| `tests/test_chat_reliability.py::test_concurrent_compression_commits_only_one_snapshot` | V0 `MemoryManager._compress` 并发压缩仅提交一份快照 | V0 `_compress` 已随 V0 删除；V2 并发互斥由 Outbox 租约 + `claim_version` + 游标 CAS 保证 | `tests/test_memory_v2_integration.py`（Outbox 租约与幂等恢复）、`tests/test_memory_v2_postgres.py`、`tests/verify_memory_concurrency.py` |
| `tests/test_optimization_regressions.py::test_production_storage_connection_failure_never_switches_to_local[MemoryManager-memory.conversation_memory]` | V0 `MemoryManager` 在生产环境连接 ChromaDB 失败时拒绝降级本地存储 | V0 `MemoryManager` 已删除（同用例的 `KnowledgeBase` 参数化分支完整保留） | `api/main.py` lifespan 生产环境 PG 强校验（无 `DATABASE_URL` 或连接失败直接抛 `RuntimeError`）及 `tests/test_memory_v2_integration.py`（PG 故障保守降级测试） |
| `tests/test_optimization_regressions.py::test_switching_fitness_domain_keeps_relevant_fields_and_discards_legacy_fields` | V0 `merge_state` 丢弃旧客服 `order_id` 并保留健身字段 | V0 `merge_state` 已删除 | `tests/test_memory_v2_core.py`（两段式 Write-Gate 严格字段白名单拦截非法字段） |
| `tests/test_optimization_regressions.py::test_person_mentions_keep_previous_fitness_fields_until_new_task` | V0 `merge_state` 在“帮我父亲问”时保留本人器械直至换话题 | ADR-0004 明确废弃该旧契约，V2 强制按主体帧隔离避免代问污染 | `tests/test_memory_v2_core.py`、`tests/test_memory_v2_integration.py::test_v0_vs_v2_baseline_benchmark_proves_all_regressions_fixed` |


---

## 二、B4-b：三个 Embedding 客户端合一（新增测试）

| 新增用例 | 覆盖内容 |
|---|---|
| `tests/test_intent_embedding.py::test_stub_embedding_provider_sync_and_async_contract` | `StubEmbeddingProvider` 同步/异步维度、确定性与 L2 归一化契约 |
| `tests/test_intent_embedding.py::test_embedding_provider_sync_and_async_produce_identical_vectors` | 唯一 `EmbeddingProvider` 同步 `embed_texts()` 与异步 `embed_texts_async()` 共享配置/缓存/归一化，及 `IntentEmbedding` / `EpisodeEmbedder` 薄封装委托行为 |

---

## 三、B6-b：清理 `evaluation/` 死代码（旧版单模型 `LLMJudge` 与已被 `bench/` 取代的重复 RAG 批跑胶水）

### 3.1 改写为 Judge v2 的端到端评测测试（保留覆盖）

| 文件 / 用例 | 改动方式 | 验证能力 |
|---|---|---|
| `tests/test_evaluator.py::test_partial_report_excludes_failed_scores_and_preserves_baseline` | 从 mock 旧版 `LLMJudge` 改为 mock `JudgeV2Result` | 部分裁判失败时不污染均分/基线、全失败不输出“所有指标均达标” |
| `tests/test_evaluator.py::test_regression_only_compares_matching_suite_and_scoring_config` | 从 mock 旧版 `LLMJudge` 改为 mock `JudgeV2` `config_fingerprint` | 仅在相同用例集且相同裁判配置时触发回归告警 |
| `tests/test_evaluator.py::test_missing_judge_v2_raises_without_self_eval_fallback`（新增） | 新增防自审护栏断言 | 未配置独立外部裁判 Judge v2 时直接抛 `RuntimeError`，绝不静默回退自审 |
| `tests/test_fitness_calculation_integration.py::test_evaluator_rejects_named_but_failed_calculation` | 从 `QualityScores` 改为 `JudgeV2Result` | 裁判通过也无法掩盖计算工具 `result_success=False` 的确定性失败 |
| `tests/test_optimization_regressions.py::test_route_regression_does_not_replace_baseline_even_after_repeated_runs` | 从 `QualityScores` 改为 `JudgeV2Result` | 路由回归连续多次运行绝不覆盖健康基线 |
| `tests/test_optimization_regressions.py::test_judge_cannot_turn_execution_failure_or_wrong_route_into_a_pass`（3 条参数化） | 从 `QualityScores` 改为 `JudgeV2Result` | 执行失败/部分失败/路由错误时裁判无法将其翻盘为 PASS，且失败时不调用裁判 |

### 3.2 删除的旧版死代码专属测试用例（共 17 个测试函数 / 25 条 pytest 用例）

| 原用例 | 条数 | 原覆盖内容 | 删除理由 | 接管测试 |
|---|---|---|---|---|
| `tests/test_evaluator.py::test_judge_receives_calibration_examples_on_first_attempt_and_retry` | 1 | 旧版单模型 `LLMJudge` 首轮与重试 prompt 注入 `few_shot` 校准示例 | `LLMJudge` 已被 `Judge v2`（`evaluation/judge_v2.py` + `evaluation/rubrics.py`）全面取代并删除 | `tests/test_judge_v2.py`（Judge v2 规则提示词与多模型陪审团调用）、`evaluation/judge_calibration.py` |
| `tests/test_evaluator.py::test_calibration_covers_pass_partial_and_unsubstantiated_actions_with_bounded_prompt` | 1 | 旧版 `LLMJudge._parse_scores` 与 `LLMJudge.few_shot_prompt()` 长度上限 | 测已删除的 `LLMJudge` 类方法；`evaluation/few_shot.py` 本身因在冻结清单中已原样保留 | `tests/test_judge_v2.py`（`fitqna-rubric-v3.0` 安全红线 V3~V5 + 质量项 Q1~Q6 边界验证） |
| `tests/test_evaluator.py::test_calibration_version_and_content_both_change_baseline_identity` | 1 | 旧版 `LLMJudge` 下 `JUDGE_FEW_SHOT_VERSION` / 内容变化影响 `suite_id` | `EndToEndEvaluator._suite_id` 现以 `judge_v2.config_fingerprint()` 与 `RUBRIC_VERSION` 标识配置 | `tests/test_evaluator.py::test_regression_only_compares_matching_suite_and_scoring_config`、`tests/test_judge_v2.py` |
| `tests/test_evaluator.py::test_calibration_is_only_judge_input_and_is_recorded_in_report` | 1 | 旧版 `LLMJudge` 不向被测 Agent 泄露校准示例并在 metadata 记录 `judge_few_shot_*` | 测已删除的 `LLMJudge` v1 metadata 字段 | `tests/test_judge_v2.py`（验证 Judge v2 独立输入与 `rubric_version`/`judge_mode` 记录） |
| `tests/test_evaluator.py::test_truncated_output_retries_with_larger_budget` | 1 | 旧版 `LLMJudge` 在 `stop_reason=max_tokens` 时扩大 `max_tokens` 重试 | `LLMJudge` 已删除 | `tests/test_judge_v2.py`（Judge v2 单裁判解析异常重试与候补模型顶替） |
| `tests/test_evaluator.py::test_code_fence_and_explanation_are_accepted` | 1 | 旧版 `LLMJudge._parse_scores` 提取 Markdown 代码块内 4 维分数 JSON | `LLMJudge._parse_scores` 已删除 | `tests/test_judge_v2.py`（`parse_juror_response` 容错提取代码块 JSON） |
| `tests/test_evaluator.py::test_invalid_scores_are_not_defaulted_or_clamped`（6 组参数化） | 6 | 旧版 `LLMJudge._parse_scores` 拒绝空串、缺字段、布尔值、越界分、NaN | `LLMJudge._parse_scores` 已删除 | `tests/test_judge_v2.py`（Judge v2 严格校验 `pass/fail/unknown` 枚举，拒绝静默填充） |
| `tests/test_evaluator.py::test_invalid_output_is_retried_and_remains_unscored` | 1 | 旧版 `LLMJudge` 连续非法 JSON 返回 `judge_failed=True` 且无分数 | `LLMJudge` 已删除 | `tests/test_judge_v2.py`（裁判输出损坏时判 `judge_failed` 或触发陪审团容灾） |
| `tests/test_evaluator.py::test_authentication_failure_is_not_retried_or_exposed` | 1 | 旧版 `LLMJudge` 对 401 鉴权失败不重试且脱敏错误文本 | `LLMJudge` 已删除 | `tests/test_judge_v2.py`（Judge v2 4 层容灾对鉴权/网络异常分类处理与脱敏） |
| `tests/test_evaluator.py::test_transient_failure_recovers` | 1 | 旧版 `LLMJudge` 对 503 临时故障重试恢复 | `LLMJudge` 已删除 | `tests/test_judge_v2.py`（Judge v2 瞬态错误重试与候补模型顶替） |
| `tests/test_evaluator.py::test_output_errors_have_specific_causes`（4 组参数化） | 4 | 旧版 `JudgeOutputError.kind` 细化错误分类 | `JudgeOutputError` 随 `LLMJudge` 一并删除 | `tests/test_judge_v2.py`（`JudgeV2Result.error_type` 错误归因） |
| `tests/test_evaluator.py::test_json_retry_adds_format_correction_and_can_recover` | 1 | 旧版 `LLMJudge` 重试时追加格式修正提示词并恢复 | `LLMJudge` 已删除 | `tests/test_judge_v2.py`（Judge v2 JSON 解析失败重调与容灾） |
| `tests/test_evaluator.py::test_fragmented_text_blocks_preserve_json_tokens_and_skip_thinking` | 1 | 旧版 `LLMJudge` 跳过 thinking 块并拼接碎片 text 块 | `LLMJudge` 已删除 | `tests/test_judge_v2.py`（Judge v2 兼容 OpenAI/Anthropic 响应与 thinking 剥离） |
| `tests/test_evaluator.py::test_nested_scores_are_read_without_default_values` | 1 | 旧版 `LLMJudge._parse_scores` 解析嵌套 `{"scores": ...}` | `LLMJudge._parse_scores` 已删除 | `tests/test_judge_v2.py`（`parse_juror_response` 结构化 Rubric 解析） |
| `tests/test_evaluator.py::test_continued_truncation_has_no_score` | 1 | 旧版 `LLMJudge` 两次截断后置 `error_type='truncated'` 且无分数 | `LLMJudge` 已删除 | `tests/test_judge_v2.py`（Judge v2 裁判失败保持无分且不计入通过率） |
| `tests/test_rag_evaluator.py::test_rag_evaluator_three_stages_and_trace_replay` | 1 | 旧版 Step 2 `RAGEvaluator` 三阶段批跑与离线 Trace 回放 | `RAGEvaluator` 批跑胶水已被 `bench/cli.py` 取代并删除；底层纯指标计算函数已迁入 `bench/metrics.py` 并由 `evaluation/rag_evaluator.py` 重导出 | `tests/test_rag_evaluator.py`（保留指标、重排器、91 题金标、长文档 6 条测试）、`tests/test_eval_freeze.py`（冻结校验）、`tests/test_tracing.py`（Trace 落盘与读取） |
| `tests/test_step4_rag_optimizations.py::test_saved_cases_computation` | 1 | 已删除的 `evaluation/step4_experiments.py::_compute_saved_cases` 救回错题辅助函数 | `evaluation/step4_experiments.py` 已被 `bench/cli.py ablate-key` 取代并整文件删除 | `bench/metrics.py::saved_case_ids` 与 `bench/cli.py ablate-key` 恢复逐题归因，由 `bench/test_rewrite_experiments.py::test_saved_cases_computation` 覆盖 |
