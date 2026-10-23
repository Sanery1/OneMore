# FitQNA Skills 文档

FitQNA 启动时会从 `ECHOMIND_SKILLS_DIR` 读取 Skills，并在匹配用户请求时注入到对应 Agent 的 system prompt。Skills 适合维护健身答疑规范、角色边界、资料不足说明和升级规则。

当前内置三类 Skills：

```text
skills/general_knowledge/SKILL.md  # 通用健身概念、政策与主题澄清
skills/training_guidance/SKILL.md  # 训练原理、动作、安排原则与恢复
skills/sports_nutrition/SKILL.md   # 运动营养、饮食与补剂证据
```

## Skill 文件格式

推荐每个 Skill 使用独立目录，并将主文件命名为 `SKILL.md`：

```text
skills/<skill_name>/SKILL.md
```

文件顶部使用简单 front matter：

```markdown
---
name: 训练知识答疑规范
description: 适用于 TrainingAgent 的训练知识与边界说明
keywords:
agents: training
enabled: true
---
```

字段说明：

- `name`：Skill 展示名称，会出现在注入给模型的 prompt 中。
- `description`：简短说明，方便 `/skills` 接口排查。
- `keywords`：触发关键词，非空时用户消息命中后才注入；为空时持续对对应角色生效；多个关键词用英文逗号或中文逗号分隔均可。
- `agents`：适用 Agent，可填 `general`、`training`、`nutrition`，多个值用逗号分隔。
- `enabled`：是否启用，支持 `true/false`。

## 编写要求

- 重要规则放在文档前半部分，因为过长内容会按 prompt 预算截断。
- 一类 Skill 只描述一类职责，不要把训练、营养、通用知识规则混在一个文件里。
- 写明角色范围、检索主题、资料不足说明及个人建议边界，不强制无关章节。
- 对用户隐私、支付、密码、验证码、API Key、Token 等敏感信息必须写明禁止收集或禁止公开。
- 对无法保证的事项使用保守措辞，例如“通常”“预计”“需要核验后确认”。
- 人工核验只使用已确认场景；普通范围说明不自动升级，也不声称已进入真人队列。

## 热加载

修改 Skill 文件后，不需要重启服务，调用：

```bash
curl -X POST http://localhost:8000/skills/reload
```

查看加载结果和解析错误：

```bash
curl http://localhost:8000/skills
```
