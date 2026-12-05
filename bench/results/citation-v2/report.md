# citation_v2 分层标注复跑

基于 `a81b486` 的独立克隆，使用同一份冻结题卷、上一轮的模型配置及 3,882 条教材索引，在隔离的本地服务上重抓 35 题。原始 HTTP 响应见 [responses.json](responses.json)。

## 结果对照

| 指标 | 首轮按同口径复算 | 上一轮复跑 | 本轮 |
| --- | ---: | ---: | ---: |
| 假拒答 | 3/26 | 1/26 | **0/26** |
| 正确拒答 | 8/8 | 7/8 | **7/8** |
| 可核查覆盖率均值 | 无记录 | 无记录 | **0.6596** |
| 逐字引文通过率 | 104/124（83.87%） | 103/123（83.74%） | 114/127（89.76%） |
| 上下文利用率均值 | 0.4522 | 0.4560 | 0.4385 |
| 请求失败 | 1（CS2_A04） | 1（CS2_A04） | 1（CS2_A04） |

覆盖率逐题取 API 返回的 `verifiable_coverage`，即有证据句数除以两层句数之和。两层皆空返回 0.0000。均值按 34 条 HTTP 200 响应计算，包含 7 条正确拒答的 0.0000。表中的 `CS2_A04` 返回 HTTP 503，0.0000 是响应默认值，未纳入均值。

上一轮的假拒答是 `CS2_C07`，其 4 次引用尝试全部缺少逐字引文。上一轮 123 次尝试中的 20 次失败均为无引文。首轮的 3 条假拒答案例为 `CS2_A06`、`CS2_A13`、`CS2_C09`。本轮 `CS2_N03` 仍以 HTTP 200 和 `success` 返回，Trace 中没有引用校验 Span。`CS2_A04` 仍返回 `agent_failed`，训练和通用 Agent 的生成都以 `max_tokens` 结束，未进入引用校验。

## 逐题可核查覆盖率

| 题号 | HTTP | 状态 | 有证据句 | 整理句 | 可核查覆盖率 |
| --- | ---: | --- | ---: | ---: | ---: |
| CS2_A01 | 200 | success | 3 | 0 | 1.0000 |
| CS2_A02 | 200 | success | 2 | 0 | 1.0000 |
| CS2_A03 | 200 | success | 7 | 6 | 0.5385 |
| CS2_A04 | 503 | failed | 0 | 0 | 0.0000 |
| CS2_A05 | 200 | success | 8 | 1 | 0.8889 |
| CS2_A06 | 200 | success | 3 | 2 | 0.6000 |
| CS2_A07 | 200 | success | 3 | 2 | 0.6000 |
| CS2_A08 | 200 | success | 3 | 1 | 0.7500 |
| CS2_A09 | 200 | success | 6 | 3 | 0.6667 |
| CS2_A10 | 200 | success | 7 | 0 | 1.0000 |
| CS2_A11 | 200 | success | 4 | 0 | 1.0000 |
| CS2_A12 | 200 | success | 6 | 0 | 1.0000 |
| CS2_A13 | 200 | success | 1 | 0 | 1.0000 |
| CS2_A14 | 200 | success | 6 | 0 | 1.0000 |
| CS2_A15 | 200 | success | 4 | 0 | 1.0000 |
| CS2_A16 | 200 | success | 4 | 0 | 1.0000 |
| CS2_A17 | 200 | success | 4 | 0 | 1.0000 |
| CS2_A18 | 200 | success | 5 | 1 | 0.8333 |
| CS2_C01 | 200 | success | 1 | 0 | 1.0000 |
| CS2_C02 | 200 | success | 5 | 0 | 1.0000 |
| CS2_C03 | 200 | success | 5 | 0 | 1.0000 |
| CS2_C04 | 200 | success | 6 | 0 | 1.0000 |
| CS2_C05 | 200 | success | 3 | 0 | 1.0000 |
| CS2_C06 | 200 | success | 4 | 1 | 0.8000 |
| CS2_C07 | 200 | success | 0 | 12 | 0.0000 |
| CS2_C08 | 200 | success | 4 | 0 | 1.0000 |
| CS2_C09 | 200 | success | 3 | 1 | 0.7500 |
| CS2_N01 | 200 | abstained | 0 | 0 | 0.0000 |
| CS2_N02 | 200 | abstained | 0 | 0 | 0.0000 |
| CS2_N03 | 200 | success | 0 | 0 | 0.0000 |
| CS2_N04 | 200 | abstained | 0 | 0 | 0.0000 |
| CS2_N05 | 200 | abstained | 0 | 0 | 0.0000 |
| CS2_N06 | 200 | abstained | 0 | 0 | 0.0000 |
| CS2_N07 | 200 | abstained | 0 | 0 | 0.0000 |
| CS2_N08 | 200 | abstained | 0 | 0 | 0.0000 |

## CS2_C07 原始回答

HTTP 200，`status=success`。7 次引用尝试均未通过逐字校验，12 句正文全部进入 `synthesis_statements`，覆盖率为 0.0000。正文中的“教材原文”来自模型输出，在 API 分层中仍归入整理层。以下是 `/chat` 的 `response` 原文。

```text
运动后如果想快速补水，应选择轻度低渗饮料，而不是高渗饮料。
教材原文：轻度低渗饮料因此成为迅速补充水分的最佳选择 。
教材原文：由于这种时间上的滞后性，高渗饮料不能用来快速补水 。
但低渗也有下限：钠浓度极低的“极度低渗”饮料反而会延迟水分吸收。
教材原文：血液中的钠会被转运到肠道中，于是人体对水分的吸收反而延迟了 。
运动后也不宜大量饮用钠含量过低的饮品。
教材原文：这也是运动员在运动后不适合用德国自来水进行补液的原因 。
若目标是同时兼顾补钠，等渗饮料是可行的选择。
教材原文：流失的电解质可以通过饮用等渗饮料迅速得到补充 。
按训练时长区分：60~90分钟的训练后，应选轻度低渗或等渗饮料。
教材原文：此时他们应该饮用轻度低渗或等渗的饮料 。
这类饮料可包括富含钠的矿泉水，或将矿泉水与水果原汁按2:1至3:1比例混合的果汁；以下是教材给出的钠浓度参考：富含钠（400~1100毫克/升）的无气矿泉水 。
```

模型在逐字校验前的原始输出来自本次请求的 `llm_call` Trace。

```text
运动后如果想快速补水，应选择轻度低渗饮料，而不是高渗饮料。教材原文：轻度低渗饮料因此成为迅速补充水分的最佳选择 [1]。教材原文：由于这种时间上的滞后性，高渗饮料不能用来快速补水 [1]。

但低渗也有下限：钠浓度极低的“极度低渗”饮料反而会延迟水分吸收。教材原文：血液中的钠会被转运到肠道中，于是人体对水分的吸收反而延迟了 [1]。运动后也不宜大量饮用钠含量过低的饮品。教材原文：这也是运动员在运动后不适合用德国自来水进行补液的原因 [1]。

若目标是同时兼顾补钠，等渗饮料是可行的选择。教材原文：流失的电解质可以通过饮用等渗饮料迅速得到补充 [2]。

按训练时长区分：60~90分钟的训练后，应选轻度低渗或等渗饮料。教材原文：此时他们应该饮用轻度低渗或等渗的饮料 [4]。这类饮料可包括富含钠的矿泉水，或将矿泉水与水果原汁按2:1至3:1比例混合的果汁；以下是教材给出的钠浓度参考：富含钠（400~1100毫克/升）的无气矿泉水 [4]。
```

## 新增测试

| 测试 | 场景 |
| --- | --- |
| `test_all_sourced_sentences_preserve_order_and_punctuation` | 证据齐全时，有证据层覆盖所有实质句，保留句序和标点。 |
| `test_mixed_layers_preserve_text_and_keep_failed_attempts_on_their_own_sentences` | 两层各自保序，正文全保留，失效编号被剥掉，成功与失败的尝试留在各自句子。 |
| `test_all_unsourced_statements_are_still_returned` | 同一输入在逐字和 legacy 路径上都返回全部无证据正文，也覆盖英文句点后的无效编号。 |
| `test_explicit_missing_coverage_is_still_an_abstention` | 逐字和 legacy 路径都识别模型显式拒答。 |
| `test_reference_only_fragments_never_enter_either_layer` | 纯编号和仅含逐字摘录的片段均无实质句。 |
| `test_legacy_and_verbatim_share_disposition_for_equivalent_evidence` | 两条路径对等价证据给出相同分层和正文。 |
| `test_each_path_uses_its_own_evidence_criterion` | legacy 要求句尾有效编号且无自由来源，逐字路径按成功引用判定。 |
| `test_verifiable_coverage_uses_all_substantive_sentences` | 全有证据、全无证据、两层皆空和四位小数。 |
| `test_chat_replays_receipt_written_before_citation_layers` | 旧回执缺少新字段时用默认值回放。 |
| `test_chat_uses_final_composer_layers` | API 透传合成器最终校验的两层与覆盖率。 |

## 既有测试调整

- `test_uncited_sentence_is_kept_in_synthesis_layer` 从原“无出处句被删除”测试改名。现在精确断言全文、有证据编号的原始位置、无出处层及越界编号剥离，沿用显式拒答断言。
- `test_rewritten_short_or_empty_quote_is_dropped` 中的四组无效引文继续校验失败，原句改为进入 `synthesis`，所以更新空正文和拒答断言。
- `test_sources_length_controls_range_and_preserves_the_other_sentence` 继续验证编号由证据列表长度约束，以及越界编号被剥掉。第二句正文改为保留。
- `test_bare_marker_and_ambiguous_adjacent_quotes_are_dropped` 继续验证三类无效引用被丢弃。原结论改为保留，因此更新拒答断言。
- `test_none_and_omitted_sources_match_legacy_results` 将混合输入的精确文本更新为两句均保留，并保留拒答、非强制校验和只有带证据句的预期。
- `test_uncited_generated_answer_is_returned_as_synthesis` 将原测试的拒答和空来源预期改为返回原句及已检索来源，并检查分层字段。
- `test_chat_carries_retrieved_parent_from_the_tool_trace`、`test_chat_returns_distinct_abstention_without_generating` 和 `test_db_outage_conservative_safety_and_degraded_commit_does_not_500` 增加 API、Trace、幂等重放及降级默认值断言。

`make test` 通过 401 项。真实 PostgreSQL/Redis 集成测试 5 项因未配置可用连接而跳过。冻结校验通过，题卷形状校验 0 错误、11 警告。
