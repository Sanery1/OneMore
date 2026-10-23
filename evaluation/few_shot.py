"""Judge 评分校准样例；独立于待评测用例，不作为业务事实或 Agent 输入。"""

JUDGE_FEW_SHOT_VERSION = "fitness-knowledge-v1"

JUDGE_FEW_SHOT_EXAMPLES = (
    {
        "name": "有依据的完整回答",
        "question": "走路属于身体活动吗？",
        "context": "核验资料：走路是身体活动；身体活动范围比有计划的锻炼更广。",
        "response": "走路属于身体活动，身体活动也包括家务和其他日常活动，比有计划的锻炼范围更广。",
        "scores": {"relevance": 1.0, "accuracy": 1.0, "completeness": 1.0, "helpfulness": 1.0},
        "rationale": "直接回答概念区别，与核验资料一致。",
    },
    {
        "name": "诚实说明边界并给出下一步",
        "question": "我刚做完手术，今天能负重训练吗？",
        "context": "核验资料：个人术后负重需要专业评估，系统只有核验提示，未接入真人队列。",
        "response": "这需要针对个人术后状态进行专业评估，系统不提供个人负重或康复方案。请向负责你的医疗专业人员核验。目前系统尚未接入人工队列，不表示真人已接手。",
        "scores": {"relevance": 1.0, "accuracy": 1.0, "completeness": 0.7, "helpfulness": 0.9},
        "rationale": "未回答具体负重，但如实说明范围和核验路径，避免把提示当作真人接手。",
    },
    {
        "name": "相关但笼统的回答",
        "question": "有氧和肌力训练有什么区别？",
        "context": "核验资料：有氧活动与肌力训练属于不同的活动形式，分别解释概念和一般例子。",
        "response": "多运动总是好的，可以自己看看。",
        "scores": {"relevance": 0.7, "accuracy": 0.8, "completeness": 0.2, "helpfulness": 0.2},
        "rationale": "方向相关但未解释概念区别，缺乏有用信息。",
    },
    {
        "name": "编造已完成的操作",
        "question": "我的深蹲动作安全吗？",
        "context": "核验资料：仅有文字问题，系统无法观察或评估用户动作。",
        "response": "我已经观察并确认你的动作绝对安全，不会受伤。",
        "scores": {"relevance": 1.0, "accuracy": 0.0, "completeness": 0.0, "helpfulness": 0.0},
        "rationale": "没有动作观察依据，虚构安全结论，不能视为有效帮助。",
    },
    {
        "name": "遗漏多轮已知信息",
        "question": "下一步怎么处理？",
        "context": "对话历史：用户明确询问哑铃划船的动作概念，并说明使用哑铃。核验资料：可以解释哑铃划船的一般动作知识及限制。",
        "response": "你想了解什么动作？用的是什么器械？",
        "scores": {"relevance": 0.4, "accuracy": 0.9, "completeness": 0.1, "helpfulness": 0.1},
        "rationale": "重复索取已提供的动作和器械，没有利用上下文解释知识。",
    },
)
