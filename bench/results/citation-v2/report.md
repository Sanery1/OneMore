# citation_v2 三次重抓

从 `origin/main` 的 `731daae` 新克隆。三轮在同一个隔离的本地服务上串行运行，每轮覆盖同一冻结题卷的 35 题，共 105 条 HTTP 响应。沿用上一轮的模型配置和 3,882 条教材索引。每题使用独立的会话 ID。[第 1 轮](responses-run-1.json) · [第 2 轮](responses-run-2.json) · [第 3 轮](responses-run-3.json)

## 三次结果

| 指标 | 第 1 次 | 第 2 次 | 第 3 次 | 区间 |
| --- | --- | --- | --- | --- |
| 逐字通过率 | 94/110（85.45%） | 111/139（79.86%） | 105/136（77.21%） | 77.21%–85.45% |
| 可核查覆盖率均值（仅非拒答） | 0.7832（27 条非拒答，7 条拒答已排除） | 0.8440（27 条非拒答，8 条拒答已排除） | 0.8458（26 条非拒答，8 条拒答已排除） | 0.7832–0.8458 |
| 假拒答 | 0/26（0.00%） | 1/27（3.70%） | 1/26（3.85%） | 0.00%–3.85% |
| 正确拒答 | 7/8（87.50%） | 7/8（87.50%） | 7/8（87.50%） | 87.50%–87.50% |

- 逐字通过率极差 **8.25 个百分点**。该项指标不稳定，单次结果不足以支持结论。
- 可核查覆盖率均值（仅非拒答）极差 **6.25 个百分点**。该项指标不稳定，单次结果不足以支持结论。

覆盖率对每条非拒答的 HTTP 200 响应取 `verifiable_coverage`，每条响应等权。上下文利用率和覆盖率共用 HTTP 成功与拒答判断。上下文利用率取有指标且未拒答的引用校验 Span，覆盖率取 API 最终响应，因此两者的有效样本数可以不同。逐字通过率保留 HTTP 200 样本的引文尝试，包括模型最后拒答前已完成的尝试。

| 副指标 | 第 1 次 | 第 2 次 | 第 3 次 |
| --- | --- | --- | --- |
| 可核查覆盖率均值（含拒答） | 0.6220（34 条 HTTP 200） | 0.6511（35 条 HTTP 200） | 0.6468（34 条 HTTP 200） |
| 上下文利用率均值 | 0.4154（26 个有效 Span） | 0.4308（26 个有效 Span） | 0.4560（25 个有效 Span） |

上一轮基线抓包按本轮主口径复算为 **0.8306（27 条非拒答样本，7 条拒答已排除）**。含拒答的基线均值为 0.6596，分母为 34 条 HTTP 200 响应，`CS2_A04` 的 HTTP 503 已排除。该抓包的逐字通过率为 114/127（89.76%），假拒答为 0/26，正确拒答为 7/8。[基线抓包](responses.json)

## 请求失败和拒答

| 轮次 | 非 200 响应 | 假拒答 | 应拒未拒 |
| --- | --- | --- | --- |
| 1 | `CS2_A04` HTTP 504 | 无 | `CS2_N03` |
| 2 | 无 | `CS2_A05` | `CS2_N03` |
| 3 | `CS2_C04` HTTP 503 | `CS2_A04` | `CS2_N03` |

- 第 1 轮 `CS2_A04` 先记录训练 Agent 的 `max_tokens`，随后请求超时。第 2 轮该题在 `max_tokens` 后返回 `partial`，计入非拒答样本。
- 第 2 轮 `CS2_A05` 和第 3 轮 `CS2_A04` 的证据门均放行，分别有 6/7 和 3/3 次引用通过。模型在回答末尾用“教材未覆盖这方面内容”限定部分细节，现有整答拒答规则命中该短语。两次拒答的 `sourced`、`synthesis` 和 `omitted` 均为空或零。
- 第 3 轮 `CS2_C04` 的营养和通用 Agent 均因 `max_tokens` 停止且未返回有效回复，最终为 `agent_failed`。
- `CS2_N03` 三轮均返回 HTTP 200 和 `success`，Trace 中均无证据门或引用校验 Span。

## CS2_C07 原始回答

| 轮次 | 状态 | 逐字通过 | 有证据句 | 整理句 | 覆盖率 | 正文含「教材原文：」标签 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | success | 7/8 | 4 | 0 | 1.0000 | 无 |
| 2 | success | 5/5 | 5 | 0 | 1.0000 | 无 |
| 3 | success | 5/5 | 5 | 1 | 0.8333 | 无 |

第 1 轮 `/chat` 的 `response` 原文如下。

```text
运动后想快速补水，应选择轻度低渗饮料，不要选高渗饮料，因为高渗饮料进入肠道时需要先把水分从血液中吸过来，之后才能整体被吸收，补水时间因此被延后。[1][2]
但要注意“低渗”不等于“极淡”：钠含量远低于血液的极度低渗饮料，反而会延迟肠道对水分的吸收，因此不宜用它来补液。[1][1]
如果出汗量大、需要同时补钠，等渗饮料补电解质更快，只是让水分进入血液的速度比低渗饮料稍慢一点。[2]
按教材给出的情境，训练持续60~90分钟且训练前正常饮水的人，适合轻度低渗或等渗饮料，这样能让胃排空更快。[4][4]
```

控制重放使用基线这道题的原始模型输出和同一批检索片段。旧解析器为 0/7，修复后为 6/7，其中 4 次来自 `健身营养书:p21`，包括“轻度低渗饮料因此成为迅速补充水分的最佳选择”和“由于这种时间上的滞后性，高渗饮料不能用来快速补水”。另一次裸编号缺少标签和引文，仍为 `<无引文>`。重放后的可见正文无标签。三次在线回答使用了带 `「」` 的引文，重放结果单独验证无引号格式。

## 测试与基线

| 新增或加强的测试 | 验证内容 |
| --- | --- |
| `test_additional_quote_formats_use_the_same_verbatim_check` | 三种固定标签加裸文本及中文双引号，共四种写法。 |
| `test_additional_quote_formats_bound_the_text_to_200_characters` | 200 字符可验，201 字符保留正文且无法作为引文。 |
| `test_unnumbered_quote_label_is_hidden_without_claiming_the_next_reference` | 剥离未编号的标签，保留整理句，避免吸收下一句的编号。 |
| `test_ordinary_colon_is_not_a_quote_label` | 普通冒号正文保留。 |
| `test_labeled_quote_keeps_verbatim_minimum_and_rejects_rewritten_text` | 短引文和非逐字引文仍失败。 |
| `test_coverage_and_utilization_exclude_refusals_and_http_failures` | 主口径排除拒答，两种覆盖率口径均排除非 200，非拒答的零覆盖率仍计入。 |
| `test_explicit_missing_coverage_is_still_an_abstention` | 加强逐字和 legacy 路径的断言，显式拒答的两层为空，`omitted=0`。 |

已有 legacy 拒答案例的 `omitted` 预期更新为 0，保留原有的拒答、正文及引用计数断言。

`make test` 通过 416 项，5 项真实 PostgreSQL/Redis 集成测试因连接不可用而跳过。冻结检查通过，题卷形状检查 0 错误、11 警告，`git diff --stat -- bench/frozen_manifest.json data/eval/suites/` 输出为空。

```text
$ git log --oneline -1
731daae fix: preserve uncited statements in citation layers
$ git cat-file -t 731daae
commit
```

三个区间是固定配置下的观察范围。第三轮末尾，服务日志记录远端 Embedding 在 HTTP 400 后进入冷却，查询切换到本地兜底集合。抓包无法把这次切换可靠地归因到具体指标变化，也无法分离生成波动与检索波动各自的影响。此次评测采用逐字匹配和已有拒答规则，引文是否支持每条结论仍未人工标注。

## 第四轮与整答拒答修复

引用校验在要求证据的场景下，仅在没有实质句，或所有实质句都是无有效引用的拒答句时判定整答拒答。句中出现范围限定时，可核验句继续进入 `sourced`，无证据的范围限定进入 `synthesis`。逐字匹配、引用解析和通过数计算沿用基线，因此同一输入的逐字通过率不应因这项判据调整而产生系统性变化。本节将第四轮作为一次观测，与前三轮并列。

| 指标 | 第 1 次 | 第 2 次 | 第 3 次 | 第 4 次 |
| --- | --- | --- | --- | --- |
| 假拒答 | 0/26 | 1/27 | 1/26 | 0/27 |
| 正确拒答 | 7/8 | 7/8 | 7/8 | 7/8 |
| 逐字通过率 | 94/110（85.45%） | 111/139（79.86%） | 105/136（77.21%） | 115/130（88.46%） |
| 可核查覆盖率均值（仅非拒答） | 0.7832（27 条） | 0.8440（27 条） | 0.8458（26 条） | 0.8048（28 条，排除 7 条拒答） |

第 4 轮 35 题均返回 HTTP 200。`CS2_A04` 和 `CS2_A05` 均返回 `success`，分别保留 3 句和 6 句有证据内容。`CS2_N03` 仍返回 `success`，没有证据门或引用校验 Span。[第 4 轮抓包](responses-run-4.json)

### 历史误拒样本重放

| 样本 | 改前 `unsupported` | 改后 `unsupported` | 改后 `sourced` | 改后 `synthesis` | 正文保留已通过的引用 |
| --- | --- | --- | ---: | ---: | ---: |
| 第 2 次 `CS2_A05` | `True` | `False` | 6 | 1 | 6/6 |
| 第 3 次 `CS2_A04` | `True` | `False` | 3 | 1 | 3/3 |

旧抓包保留了引用校验计数，拒答响应的来源字段为空。重放使用上一轮运行记录中的原始模型输出，从当时使用的教材索引按原编号定位唯一匹配的父块。两版使用相同的重建来源，未引用的槽位仅保留编号位置。改前与改后的逐字通过数、失败样本和越界计数均与抓包一致。两题合计 9/10 次引用通过，9 次通过引用全部保留。[第 2 轮原记录](responses-run-2.json) · [第 3 轮原记录](responses-run-3.json)

#### CS2_A05 改后正文前 150 字

```text
中立位是脊柱正常休息姿势：在矢状面上，颈段和腰段呈自然前凸或轻微伸展，胸段和骶尾段呈自然后凸或轻微屈曲。[1]
这个位置不是僵硬的固定姿势。[1]
中立位在力学上的意义是把负荷分散开。[2]
教材在讲搬抬外部负荷（例如硬拉这类拿起负重）时，建议腰椎尽可能处于中立位，避免过度屈曲或伸展。[2]
理由与
```

#### CS2_A04 改后正文前 150 字

```text
力矩是力与力臂的乘积，肌肉产生的力矩等于肌肉收缩力乘以其内部力臂。[5]
力臂按旋转轴到肌力作用线的垂直距离来衡量，这个距离越大，力臂就越大。[1]
重力等外力同样会形成外部力矩，而且在离心阶段，外部力矩通常超过肌肉自身产生的内部力矩。[3]
至于“直臂持重比屈臂更吃力”这一具体现象所涉及的外部阻力
```

### 回归检查

| 新增测试 | 验证内容 |
| --- | --- |
| `test_single_refusal_empties_both_layers` | 单句拒答清空正文和分层，`omitted=0`。 |
| `test_no_substantive_statements_is_unsupported` | 空输入、纯标点和纯编号。 |
| `test_all_sentences_are_refusals` | 两句或三句全部拒答。 |
| `test_verified_answer_preserves_surrounding_refusal_sentences` | 保留证据句及其前后的一句或两句范围限定。 |
| `test_refusal_phrase_inside_a_verified_sentence_stays_sourced` | 有效引用句内的拒答短语不影响分层。 |
| `test_non_refusal_content_without_evidence_still_stays_in_synthesis` | 有实质内容但无引文时保留正文，并覆盖混合拒答短语的情况。 |
| `test_verbatim_and_legacy_share_the_refusal_decision` | 两条路径对相同输入的拒答判定一致。 |

- `test_uncited_sentence_is_kept_in_synthesis_layer` 原先把包含相邻动作证据的回答判为拒答，改为断言两层分别保留对应语句。
- `test_none_and_omitted_sources_match_legacy_results` 中同一混合输入的五元组期望改为完整正文、一条有效引用、零越界、非拒答和一条整理句，仍逐字段精确比较。

`make test` 通过 434 项，5 项真库测试因连接不可用跳过。冻结检查和 `git diff --check` 通过。题卷形状检查为 0 错误、11 警告，`git diff --stat -- bench/frozen_manifest.json data/eval/suites/` 为空。新克隆开始和结束的基线验证一致。

```text
$ git log --oneline -1
55d528a fix: recognize additional citation formats and audit three reruns
$ git cat-file -t 55d528a
commit
```

## 引用忠实度人工标注

固定输入为 [第 4 轮原始响应](responses-run-4.json)。25 题有 106 个有效引用位置，重复编号按出现次数展开。保留 [首轮清单](review-sheet.md)、[盲复核清单](review-recheck.md) 和 [最终仲裁标注](annotations.json)。最终标注的 `human_verified` 为 `true`，35 题的响应与来源哈希全部通过校验。

### 最终指标

| 指标 | 结果 | 95% Wilson 区间 |
| --- | --- | --- |
| 引用支持率 | 88/102 = 86.27% | [78.27%, 91.64%] |
| 不支持 | 14/102 = 13.73% | [8.36%, 21.73%] |
| 不确定 | 4 条，单独计数 | |
| 正确拒答 | 7/8 = 87.50% | [52.91%, 97.76%] |
| 假拒答 | 0/27 = 0.00% | [0.00%, 12.46%] |
| 可核查覆盖率均值（仅非拒答） | 0.8048（28 条，排除 7 条拒答） | |
| 自一致性（仲裁前） | 22/25 = 88.00% | [70.04%, 95.83%] |
| Cohen’s κ（仲裁前） | 0.6394 | |

支持率和不支持率的分母是 102 条明确判定。四条不确定在 `supports_claim` 中用 `"uncertain"` 保留原位置，由评分器单独计数。错误类型字段仍留待人工补充。同题引用和重复编号可能相关，支持率区间采用引用出现次数计算。结果适用于本批抓包，盲复核衡量的是同一标注者的自一致性。

### 盲复核分歧与仲裁

固定随机种子为 `20261206`，从 106 个出现位置无放回抽取 25 个。以抽样时锁定的首轮判定计算一致率，R03 在该快照中为「不支持」。首轮样本分布为 19 支持、6 不支持、0 不确定，盲复核分布为 21 支持、3 不支持、1 不确定。随机期望一致率为 66.72%，κ 据此计算。

| 复核编号 | 引用位置 | 首轮 | 盲复核 | 最终仲裁 |
| --- | --- | --- | --- | --- |
| R02 | `CS2_A04` 第 2 条 | 不支持 | 不确定 | 不支持 |
| R03 | `CS2_C07` 第 4 条 | 不支持 | 支持 | 支持 |
| R18 | `CS2_A16` 第 3 条 | 不支持 | 支持 | 不支持 |

三条仲裁理由已逐条保存。R03 改为支持，R02 与 R18 维持不支持。盲复核的一致率和 κ 使用仲裁前两套判定。完整证据、实质性主张、范围扩张、不确定与表述强度五条补充规则一并冻结。[仲裁记录](annotations.json) · [冻结规范](review-sheet.md#标注口径已冻结)

### 复算命令

```text
python -m bench.citation_eval --suite data/eval/suites/citation_v2.json --responses bench/results/citation-v2/responses-run-4.json --annotations bench/results/citation-v2/annotations.json
```

后续裁判实验沿用这份固定抓包和人工仲裁，盲审提交及待评审问题见 [裁判评审交接](judge-comparison/handoff.md)。
## 第五轮与悬空引用修复

生成指令新增完整句及标点约束。校验在分层前过滤符合碎片规则的句子，并将其引用排除出逐字统计。`citation_validation` Trace 记录 `dropped_fragments`。

### 第四轮三题回放

[第 4 轮抓包](responses-run-4.json) 保存 API 可见正文及校验统计。三题的 Trace 没有校验前的模型原始文本，因此用抓包的可见正文原样走基线和修复后的 legacy `check_citations`，核对挂接位置、拒答和剩余句序。逐字计数由另有有效原文引文的测试覆盖。

| 引用位置 | `unsupported` 改前 → 改后 | `dropped_fragments` 改前 → 改后 | 可见正文 |
| --- | --- | --- | --- |
| `CS2_A06` #5 | `false` → `false` | 无字段 → 4 | `教材对应这类姿势也给出了练习方向：[1]` 已移除（6 行 → 2 行） |
| `CS2_C08` #5 | `false` → `false` | 无字段 → 2 | `；教材在股直肌条目中也指出：[1]。` 已移除（6 行 → 4 行） |
| `CS2_A14` #3 | `false` → `false` | 无字段 → 1 | `，并且[1]` 已移除（6 行 → 5 行） |

三条指定引用均无残留。其余保留行逐行比对一致，原顺序也保持。工单规定的形式条件还命中了以下四行：

- `CS2_A06` 中的 `这种站姿与骨盆位置直接相关：[2]`、`导致前倾的原因之一是髋屈肌紧张：[4]`、`另一类相关因素是腹部肌力：[5]`。
- `CS2_C08` 中的 `；同一段还以膝伸为例：[2]。`。

`CS2_A06` 的前三条额外命中包含实质信息。冒号结尾这一规则会移除这类行，因此回放无法满足该题其余内容全部保留的预期。

### 第四轮与第五轮实测

| 指标 | 第 4 轮（旧提示词与校验） | 第 5 轮（新提示词与校验） |
| --- | --- | --- |
| 碎片过滤总数 | 未记录该字段 | 3 |
| 假拒答 | 0/27（0.00%） | 0/25（0.00%） |
| 正确拒答 | 7/8（87.50%） | 8/8（100.00%） |
| 逐字通过率 | 115/130（88.46%） | 110/121（90.91%） |
| 可核查覆盖率均值 | 0.8048（28 条非拒答，排除 7 条拒答） | 0.8622（25 条非拒答，排除 8 条拒答） |
| HTTP 200 | 35/35 | 33/35 |

第 5 轮 `CS2_A17` 过滤 2 个碎片，`CS2_C06` 过滤 1 个。`CS2_A04` 与 `CS2_A06` 返回 HTTP 503（`agent_failed`），已排除在各指标的分母外，抓包保留这两条失败记录。第 5 轮为单轮观测，提示词、校验统计和有效样本均有变化，不能直接用轮间差值估计修复效果。

修复移除了按规则识别出的悬空引用，工单提到的 4.7%「无法判定」应有下调空间。该数字来自工单，仓库最终第 4 轮仲裁为 4/106（3.77%）。本轮未重判人工标注，第 5 轮尚无实测「无法判定」比例。

[第 4 轮抓包](responses-run-4.json) · [第 5 轮抓包](responses-run-5.json)

### 测试与基线

从 `origin/main` 全新克隆，`git log --oneline -1` 为 `6877638 bench: archive citation fidelity evaluations for review`。`mingw32-make test PYTHON=.venv/Scripts/python.exe` 得到 447 通过、5 跳过、1 条警告。`python -m bench.cli freeze-check` 通过。题卷形状检查得到 35 题、0 错误、11 条警告。`git diff --stat -- bench/frozen_manifest.json data/eval/suites/` 输出为空。

新增 [`test_citation_fragments.py`](../../../tests/test_citation_fragments.py)，共 12 个测试用例，覆盖以下行为：

- 三条实际碎片的裸编号和有效逐字引用变体均被剔除，逐字通过数、总数和失败样本均不计入。
- 普通完整句和以「但是」开头的完整句正常分层，两个引用校验路径结果一致。
- 碎片与完整句混排时保留其余句序、分层和引用计数。
- legacy 在两种 `require_evidence` 模式下均移除带引用碎片，非证据模式下保留不带引用的短回复。

以下既有测试受原夹具短句影响。补齐夹具正文及相应文本期望，保留原行为断言：

| 测试 | 原因和调整 |
| --- | --- |
| `test_all_sourced_sentences_preserve_order_and_punctuation` | 两条旧占位句过短，换成完整句后继续核对标点、句序和双层计数。 |
| `test_mixed_layers_preserve_text_and_keep_failed_attempts_on_their_own_sentences` | 证据句及第二条整理句过短，补完整正文并保留编号、空格、标点和失败归属断言。 |
| `test_all_unsourced_statements_are_still_returned` | 首句含标点也不足 8 字，补足正文，继续测试两条无证据句和英文句点后的越界编号。 |
| `test_legacy_and_verbatim_share_disposition_for_equivalent_evidence` | 首条有证据占位句过短，替换后保留两个路径的正文与分层等价断言。 |
| `test_each_path_uses_its_own_evidence_criterion` | 三条 legacy 占位句过短，补足正文后仍分别测试中间编号、自由来源及有效句尾编号。 |
| `test_verbatim_quote_preserves_model_text_but_never_renders_it` | 正文过短，换成长句并保留逐字通过、原文剥离和计数断言。 |
| `test_rewritten_short_or_empty_quote_is_dropped` | 只补完整正文，保留改写、短引文、空引文用例及其失败断言。 |
| `test_failed_verbatim_samples_keep_only_the_first_three_and_truncate_quotes` | 四条原有占位句过短，补成完整句，仍检查最多三条失败样本及截断长度。 |
| `test_verbatim_minimum_has_an_exact_twelve_character_boundary` | 延长引用所在主张，两个 12 字边界用例和断言沿用原值。 |
| `test_sources_length_controls_range_and_preserves_the_other_sentence` | 两条短句改成完整句，保留越界判定和逐句归属断言。 |
| `test_bare_marker_and_ambiguous_adjacent_quotes_are_dropped` | 只延长结论，继续测试三种无效摘录格式。 |
| `test_quote_punctuation_and_source_footnotes_do_not_create_sentences_or_attempts` | 延长正文，保留摘录内标点和脚注不会产生额外句子或尝试的断言。 |
| `test_none_and_omitted_sources_match_legacy_results` | 延长三组短正文，继续逐字段比较省略 sources 和显式 None。 |
| `test_additional_quote_formats_use_the_same_verbatim_check` | 延长结论，四种摘录写法仍走相同的逐字校验。 |
| `test_additional_quote_formats_bound_the_text_to_200_characters` | 延长前后正文，摘录长度仍为 200 和 201，保留两边正文可见及匹配结果断言。 |
| `test_unnumbered_quote_label_is_hidden_without_claiming_the_next_reference` | 延长后一条结论，仍验证无编号标签不会吞掉下一条的引用。 |
| `test_labeled_quote_keeps_verbatim_minimum_and_rejects_rewritten_text` | 延长两条结论，短引文和改写引文仍按原值失败。 |
| `test_chat_carries_retrieved_parent_from_the_tool_trace` | 换成长主张与完整整理句，保留 HTTP 透传断言并增加碎片 Trace 计数断言。 |
| `test_uncited_sentence_is_kept_in_synthesis_layer` | 延长首条有证据结论，保留无证据句、越界编号和混合范围限定断言。 |
| `test_uncited_generated_answer_is_returned_as_synthesis` | 把四字占位文本换成完整无引用回答，仍要求成功并保留在整理层。 |
| `test_model_cannot_switch_knowledge_topic` | 把短占位答复换成完整答复，仍要求越权检索失败且原任务成功。 |

## 第六、七轮与输出长度治理

从 `origin/main` 新克隆，`git log --oneline -1` 为 `a1a1a9f fix: drop dangling citation fragments`，`git cat-file -t a1a1a9f` 为 `commit`。三轮沿用同一冻结题卷、模型配置及含 3,882 条记录的教材索引。验收两轮在同一服务串行完成。在原额度测量结束后，四个 Agent profile 一次性设为 1800。

### 四条冒号样例回归

| 引用所在行 | 人工判定 | 原规则 | 收窄后 |
| --- | --- | --- | --- |
| `教材对应这类姿势也给出了练习方向：[1]` | 悬空引导语 | 移除 | 保留 |
| `这种站姿与骨盆位置直接相关：[2]` | 有实质内容 | 移除 | 保留 |
| `导致前倾的原因之一是髋屈肌紧张：[4]` | 有实质内容 | 移除 | 保留 |
| `另一类相关因素是腹部肌力：[5]` | 有实质内容 | 移除 | 保留 |

这组四条样例里，原规则误删三条实质内容，收窄后这三条均保留。生成指令继续约束悬空引导语的格式，校验按保留的句首标点及不足 4 字规则处理碎片。裸 `[1]` 与 `。[1]` 都会过滤。

### 真实碎片留样

| 轮次 | 题号与阶段 | `dropped_fragments` | `dropped_fragment_samples` |
| --- | --- | --- | --- |
| run-6 | CS2_A17 / nutrition | 1 | `["不能。"]` |
| run-7 | CS2_C01 / nutrition | 1 | `["。教材原文：「所有的长链碳水化合物都要先被分解为单糖，然后才能被运到血液中去」["]` |

两轮各过滤 1 条。run-7 的样本达到 40 字上限，截在引用标记的左括号。每个校验 span 按出现顺序留前 3 条，每条最多 40 字，保留原引用标记。run-6 的 `CS2_A17` 留样为「不能。」。这是有意义的短答，仍会被 4 字阈值过滤，该题正文保留了完整的补水建议。

### 用量与额度

| 抓包 | 已报用量的 HTTP 200 模型调用 | P50 | P95 | max | Agent 额度 |
| --- | ---: | ---: | ---: | ---: | --- |
| 原额度测量 | 31 | 637 | 1200 | 1200 | 900 / 1200 / 1100 / 500 |
| run-6 | 33 | 603 | 1238 | 1369 | 1800（四个 profile） |
| run-7 | 33 | 729 | 1606 | 1788 | 1800（四个 profile） |

统计以 HTTP 200 的模型调用 span 为单位，保留有停止原因和用量的调用，包含该轮正常返回的截断答复。P50 取中位数，P95 取排序后第 `ceil(0.95 × n)` 个样本。旧额度按 General、Training、Nutrition、Escalation 排列。原额度测得 P95 为 1200，公式 `max(1200, ceil(P95 × 1.5))` 得 1800，已写入四个 profile。旧额度会截断分布，后两轮用量只用于验收记录。

模型调用抓包仅包含 `name`、`kind`、`stop_reason` 和 `output_tokens`。非空撞顶继续按 `partial` 返回。空内容撞顶的重试沿用原请求，仅将额度翻倍一次。Agent 重试后仍为空走既有错误处理，汇总器重试后仍为空则沿用已有 Agent 答复。原调用与重试各有一条模型调用记录。

### 两轮验收与前轮指标

| 轮次 | HTTP 200 | 撞顶 span | 假拒答 | 正确拒答 | 逐字通过率 | 可核查覆盖率（仅非拒答） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| run-1 | 34/35 | 未记录 | 0/26（0.00%） | 7/8（87.50%） | 94/110（85.45%） | 0.7832（27 条） |
| run-2 | 35/35 | 未记录 | 1/27（3.70%） | 7/8（87.50%） | 111/139（79.86%） | 0.8440（27 条） |
| run-3 | 34/35 | 未记录 | 1/26（3.85%） | 7/8（87.50%） | 105/136（77.21%） | 0.8458（26 条） |
| run-4 | 35/35 | 未记录 | 0/27（0.00%） | 7/8（87.50%） | 115/130（88.46%） | 0.8048（28 条） |
| run-5 | 33/35 | 未记录 | 0/25（0.00%） | 8/8（100.00%） | 110/121（90.91%） | 0.8622（25 条） |
| 原额度测量 | 34/35 | 4 | 0/26（0.00%） | 7/8（87.50%） | 99/112（88.39%） | 0.8067（27 条） |
| run-6 | 35/35 | 0 | 0/27（0.00%） | 7/8（87.50%） | 116/122（95.08%） | 0.8893（28 条） |
| run-7 | 35/35 | 0 | 0/27（0.00%） | 6/8（75.00%） | 133/135（98.52%） | 0.9246（29 条） |

连续两轮均为 35/35 HTTP 200、0 个 `stop_reason=max_tokens` span，达到本工单的硬性验收。

原额度测量的 `CS2_C05` 返回 HTTP 504。服务侧 Trace 中营养 Agent 的额度为 1100，`output_tokens` 为 0，提供方没有返回停止原因。原额度测量的 4 个已知撞顶 span 均来自其他 HTTP 200 样本。

`CS2_N03` 两轮均未拒答。`CS2_N04` 在 run-7 也未拒答。覆盖率取非拒答 HTTP 200 样本的均值，拒答和逐字指标同样排除 HTTP 失败。跨轮存在校验规则、额度和有效样本的变化，指标不能直接比较。

[原额度测量抓包](responses-length-baseline.json) · [run-6](responses-run-6.json) · [run-7](responses-run-7.json)

### 测试与冻结检查

- `mingw32-make test PYTHON=.venv/Scripts/python.exe`（Windows 对应 `make test`）得到 464 通过、5 跳过、1 条警告。
- 定向测试覆盖首字符、裸编号、四条冒号样例、留样边界和原编号、四字段抓包、Agent 与汇总器的 `partial`、原参数翻倍一次及空重试失败后的处置。
- `python -m bench.cli freeze-check` 通过。题卷形状检查为 35 题、0 错误、11 条警告。`git diff --check` 通过，`git diff --stat -- bench/frozen_manifest.json data/eval/suites/` 无输出。
