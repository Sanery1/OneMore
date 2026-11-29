"""确定性业务策略（纯函数，零 IO）：主体消解、指标新鲜度、角色投影、三级 Token 水位。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import re

from memory.models import (
    BodyMetricObservation,
    ConversationRecord,
    FactStatus,
    MemoryFact,
    PendingTask,
    SubjectFrame,
    TaskStatus,
    utcnow,
)

# ── 角色最小权限投影表 ────────────────────────────────────────────────────────
ROLE_PROJECTION: Dict[str, Set[str]] = {
    "training": {"primary_goal", "equipment", "experience", "location", "general_preference", "safety_flag"},
    "nutrition": {"primary_goal", "diet_preference", "supplement", "general_preference", "safety_flag"},
    "general": {"primary_goal", "experience", "general_preference", "safety_flag"},
    "escalation": {"safety_flag"},
}

ROLE_NEEDS_METRICS: Dict[str, Set[str]] = {
    "training": {"height_cm", "weight_kg"},
    "nutrition": {"height_cm", "weight_kg", "waist_cm", "hip_cm", "age_years", "sex"},
    "general": {"height_cm", "weight_kg", "waist_cm", "hip_cm", "age_years", "sex"},
    "escalation": set(),
}

# ── 身体指标新鲜度策略（可配置，非医学有效期限）───────────────────────────────
METRIC_FRESHNESS_DAYS: Dict[str, Optional[int]] = {
    "height_cm": 730,
    "weight_kg": 14,
    "waist_cm": 30,
    "hip_cm": 30,
    "age_years": 180,  # 年龄不自动+1，超过半年提示确认
    "sex": None,       # 永久有效
}

# ── 三级 Token 预算与压缩水位 ─────────────────────────────────────────────────
MEMORY_TOTAL_BUDGET_TOKENS = 2800
BUDGET_SAFETY_AND_TASK = 350
BUDGET_RECENT_TURNS = 1200
BUDGET_FACTS_AND_METRICS = 450
BUDGET_SUMMARY = 400
BUDGET_EPISODES = 400

SUMMARY_SOFT_WATERMARK_TOKENS = 800
SUMMARY_HARD_WATERMARK_TOKENS = 2000
SUMMARY_MAX_INCREMENTAL_BEFORE_REBUILD = 5

SUBJECT_IDLE_RESET_MINUTES = 30
TASK_IDLE_TIMEOUT_MINUTES = 30


def estimate_tokens(text: str) -> int:
    """经过校准的中英文混合 Token 估算（汉字约 1.5 token，ASCII 约 0.25 token）。"""
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return max(1, int(non_ascii * 1.5 + ascii_chars * 0.3))


# ── 身体指标新鲜度与确认式复用 ────────────────────────────────────────────────
@dataclass(frozen=True)
class MetricReuseDecision:
    metric: str
    value: Any
    unit: str
    mode: str  # direct_same_session | direct_auto_reuse | confirm_fresh | confirm_stale
    note: str


def evaluate_metric_reuse(
    obs: BodyMetricObservation,
    current_conv_id: str,
    *,
    auto_reuse: bool = False,
    now: Optional[datetime] = None,
) -> MetricReuseDecision:
    now = now or utcnow()
    fresh_days = METRIC_FRESHNESS_DAYS.get(obs.metric)
    age_days = max(0, (now - obs.observed_at).days)
    is_fresh = fresh_days is None or age_days <= fresh_days

    if obs.conv_id == current_conv_id:
        return MetricReuseDecision(
            metric=obs.metric,
            value=obs.value,
            unit=obs.unit,
            mode="direct_same_session",
            note=f"本会话已提供 {obs.metric}={obs.value}{obs.unit}（可直接带出处复用）",
        )
    if is_fresh and auto_reuse:
        return MetricReuseDecision(
            metric=obs.metric,
            value=obs.value,
            unit=obs.unit,
            mode="direct_auto_reuse",
            note=f"{age_days}天前记录 {obs.metric}={obs.value}{obs.unit}（已开启自动复用，回答请注明出处）",
        )
    if is_fresh:
        return MetricReuseDecision(
            metric=obs.metric,
            value=obs.value,
            unit=obs.unit,
            mode="confirm_fresh",
            note=f"历史记录({age_days}天前) {obs.metric}={obs.value}{obs.unit}（跨会话默认请先向用户确认后再用于正式计算）",
        )
    return MetricReuseDecision(
        metric=obs.metric,
        value=obs.value,
        unit=obs.unit,
        mode="confirm_stale",
        note=f"历史记录已过期({age_days}天前) {obs.metric}={obs.value}{obs.unit}（不可直接套用，请附上旧值向用户确认）",
    )


# ── 主体消解（规则为主 + 模型 subject_hint 为辅）─────────────────────────────
_PROXY_LABEL_MAP: Dict[str, str] = {
    "爸": "父亲", "爸爸": "父亲", "父亲": "父亲", "老爸": "父亲",
    "妈": "母亲", "妈妈": "母亲", "母亲": "母亲", "老妈": "母亲",
    "老公": "伴侣", "丈夫": "伴侣", "老婆": "伴侣", "妻子": "伴侣", "媳妇": "伴侣",
    "男朋友": "伴侣", "女朋友": "伴侣", "对象": "伴侣",
    "儿子": "孩子", "女儿": "孩子", "孩子": "孩子",
    "爷爷": "爷爷", "奶奶": "奶奶", "外公": "外公", "外婆": "外婆",
    "朋友": "朋友", "同事": "同事", "家人": "家人", "老人家": "家人",
}

_PROXY_ROLES_PAT = (
    r"爸爸|父亲|老爸|妈妈|母亲|老妈|老公|丈夫|老婆|妻子|媳妇|"
    r"男朋友|女朋友|儿子|女儿|爷爷|奶奶|外公|外婆|朋友|同事|家人|爸|妈"
)
_EXPLICIT_PROXY_RE = re.compile(
    rf"(?:(?:帮|给|替|为|换成帮|换成给|问一下)(?:我)?(?P<role_act>{_PROXY_ROLES_PAT})"
    rf"|(?:我)?(?P<role_ctx>{_PROXY_ROLES_PAT})(?=(?:的)?(?:身高|体重|腰围|臀围|今年|年龄|\d|BMI|体脂|计划|训练|饮食|情况|膝盖|腰椎|肩袖|跟腱|伤情|刚|上周|上个月|做完|做了|手术|骨折|受伤|疼|痛|想|要|算|练|吃|有|用|在|是)))",
    re.I,
)
_EXPLICIT_SELF_RE = re.compile(
    r"(?:我自己|帮我也|给我也|算一下我的|轮到我|那我呢|我的情况|换回我自己|说回我自己)"
)
_TOPIC_RESET_RE = re.compile(
    r"(?:换个|新的|另一个)(?:问题|话题)|开始新话题|不说(?:他|她)了"
)


def _proxy_role_from_match(m: re.Match) -> str:
    return m.group("role_act") or m.group("role_ctx") or ""


@dataclass(frozen=True)
class SubjectResolution:
    subject_id: str
    label: str
    reason: str  # explicit_proxy | explicit_self | topic_reset | idle_reset | task_binding | model_hint | continuation | multi_subject
    multi_subjects: Tuple[str, ...] = ()


def resolve_subject(
    message: str,
    conversation: ConversationRecord,
    *,
    active_tasks: Optional[List[PendingTask]] = None,
    subject_hint: Optional[str] = None,
    is_numeric_reply: bool = False,
    now: Optional[datetime] = None,
) -> SubjectResolution:
    """
    主体消解优先级（v5 定稿）：
      1. 明确换人（称谓 / 切回本人 / 换话题 / 空闲 >30 分钟）
      2. 同句多主体检测
      3. 明确任务绑定（单活跃计算任务纯数值补参）
      4. 意图模型 subject_hint 语义辅助
      5. 当前主体延续（无主语追问不强行切回本人）
    """
    now = now or utcnow()
    text = (message or "").strip()

    # 空闲超 30 分钟先回默认本人视角（若本句没再提代问对象）
    idle_expired = (now - conversation.last_active_at) > timedelta(minutes=SUBJECT_IDLE_RESET_MINUTES)

    # 1a. 话题明确重置
    if _TOPIC_RESET_RE.search(text):
        return SubjectResolution("self", "本人", "topic_reset")

    proxy_matches = list(_EXPLICIT_PROXY_RE.finditer(text))
    explicit_self = bool(_EXPLICIT_SELF_RE.search(text))
    # 明确包含“我+数值/自身条件”且同时出现代问称谓 → 多主体（排除“我想帮我爸...”这类纯代问句式）
    self_with_proxy = explicit_self or bool(
        re.search(r"(?:^|[，,；;。 ])我(?:身高|体重|腰围|臀围|今年|\d|用|改|想(?!帮|给|替|为|问))", text)
    )

    # 1b. 同句多主体（例如“我175 70kg，我爸170 80kg”）→ 下游禁止写入任何长期表
    if proxy_matches and self_with_proxy:
        raw_role = _proxy_role_from_match(proxy_matches[0])
        first_role = _PROXY_LABEL_MAP.get(raw_role, raw_role)
        proxy_id = _find_or_allocate_subject_id(conversation, first_role)
        # 如果句子里明确出现“我自己”在后半句，主视角切到后者
        if explicit_self and text.rfind("我") > proxy_matches[-1].end():
            return SubjectResolution("self", "本人", "multi_subject", ("self", proxy_id))
        return SubjectResolution(proxy_id, first_role, "multi_subject", ("self", proxy_id))

    # 1c. 明确切回本人
    if explicit_self and not proxy_matches:
        return SubjectResolution("self", "本人", "explicit_self")

    # 1d. 明确切换到代问对象
    if proxy_matches:
        raw_role = _proxy_role_from_match(proxy_matches[0])
        role = _PROXY_LABEL_MAP.get(raw_role, raw_role)
        sid = _find_or_allocate_subject_id(conversation, role)
        return SubjectResolution(sid, role, "explicit_proxy")

    # 2. 单活跃计算任务的纯数值补参 → 绑定该任务主体
    if is_numeric_reply and active_tasks:
        open_tasks = [t for t in active_tasks if t.status in (TaskStatus.COLLECTING, TaskStatus.SUSPENDED)]
        if len(open_tasks) == 1:
            t_sid = open_tasks[0].subject_id
            frame = conversation.subject_frames.get(t_sid)
            return SubjectResolution(t_sid, frame.label if frame else "本人", "task_binding")

    # 3. 意图模型语义提示（仅在规则无硬信号时介入）
    hint = (subject_hint or "").strip()
    if hint and hint != "keep":
        if hint == "self":
            return SubjectResolution("self", "本人", "model_hint")
        if hint.startswith("other:"):
            raw_label = hint.split(":", 1)[1].strip() or "家人"
            label = _PROXY_LABEL_MAP.get(raw_label, raw_label)
            sid = _find_or_allocate_subject_id(conversation, label)
            return SubjectResolution(sid, label, "model_hint")

    # 4. 会话空闲超时 → 重置回本人
    if idle_expired and conversation.active_subject_id != "self":
        return SubjectResolution("self", "本人", "idle_reset")

    # 5. 当前主体延续（解决“帮我爸定计划 → 每天练多久 → 饮食呢”不断链）
    cur_sid = conversation.active_subject_id or "self"
    frame = conversation.subject_frames.get(cur_sid)
    return SubjectResolution(cur_sid, frame.label if frame else "本人", "continuation")


def _find_or_allocate_subject_id(conversation: ConversationRecord, label: str) -> str:
    for sid, frame in conversation.subject_frames.items():
        if sid != "self" and frame.label == label:
            return sid
    existing_nums = [
        int(sid.split("_")[1])
        for sid in conversation.subject_frames
        if sid.startswith("s_") and sid.split("_")[1].isdigit()
    ]
    next_num = max(existing_nums, default=0) + 1
    return f"s_{next_num}"


# ── 安全约束是否需要强查 / 是否处于到期复核状态 ─────────────────────────────
_TRAINING_SAFETY_INTENTS = {
    "training", "exercise_technique", "recovery", "safety", "fitness_general",
}


def requires_safety_check(intent_value: str, intent_group: str, message: str) -> bool:
    if intent_value in _TRAINING_SAFETY_INTENTS or intent_group in {"training", "escalation"}:
        return True
    return bool(re.search(r"练|训练|负重|深蹲|硬拉|卧推|跑步|运动|恢复|手术|受伤|伤情|疼|痛", message or ""))


def is_greeting_or_chitchat(intent_value: str, has_candidates: bool) -> bool:
    return intent_value in {"greeting", "feedback"} and not has_candidates


def active_safety_flags(facts: Iterable[MemoryFact], subject_id: str, now: Optional[datetime] = None) -> List[MemoryFact]:
    """筛选对安全检查生效的活跃安全自述（未过期或待复核均保留警示）。"""
    now = now or utcnow()
    result = []
    for f in facts:
        if f.field != "safety_flag" or f.subject_id != subject_id:
            continue
        if f.status in (FactStatus.ACTIVE, FactStatus.NEEDS_CONFIRMATION):
            result.append(f)
    return result
