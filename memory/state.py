"""会话主体帧、焦点栈与由工具 JSON Schema 自动派生的 PendingTask 状态机（零 IO）。"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple
import re

from memory.models import (
    BodyMetricObservation,
    ConversationRecord,
    PendingTask,
    SlotValue,
    SubjectFrame,
    TaskStatus,
    new_id,
    utcnow,
)
from memory.policies import TASK_IDLE_TIMEOUT_MINUTES, evaluate_metric_reuse

_CANCEL_TASK_RE = re.compile(r"不算了|取消计算|不用算了|别算了")

# PendingTask 状态机聚焦于涉及个人身体档案/过期复核/代问隔离的 4 个身体指标计算工具；
# 其余 4 个一次性纯算术工具（配速、训练量、营养标签、宏量能量）直接由大模型原生多轮对话与工具调用处理。
BODY_METRIC_TASK_TOOLS: Set[str] = {
    "calculate_bmi",
    "estimate_body_fat",
    "calculate_waist_height_ratio",
    "calculate_waist_hip_ratio",
}


def expected_body_slots_for_turn(
    existing_tasks: List[PendingTask],
    subject_id: str,
    requested_tool: Optional[str],
) -> Set[str]:
    """返回本轮待补参数的身体指标槽位集合，供规则抽取器在缺参语境下识别口语简写（如“30，男”“170、80kg”）。"""
    if requested_tool and requested_tool in BODY_METRIC_TASK_TOOLS:
        required, _ = tool_required_slots(requested_tool)
        return set(required)
    open_tasks = [
        t for t in existing_tasks
        if t.subject_id == subject_id
        and t.tool_name in BODY_METRIC_TASK_TOOLS
        and t.status in (TaskStatus.COLLECTING, TaskStatus.SUSPENDED)
    ]
    collecting = [t for t in open_tasks if t.status == TaskStatus.COLLECTING]
    target = collecting[0] if len(collecting) == 1 else (open_tasks[0] if len(open_tasks) == 1 else None)
    return set(target.missing_slots) if target is not None else set()


def tool_required_slots(tool_name: str) -> Tuple[List[str], Dict[str, Any]]:
    """直接从既有计算工具 JSON Schema 读取必填槽位与属性定义，不为 8 个工具手写状态机。"""
    from tooling.fitness import TOOL_DEFINITIONS
    spec = TOOL_DEFINITIONS.get(tool_name)
    if spec is None:
        return [], {}
    schema = spec[3]
    required = list(schema.get("required") or [])
    props = dict(schema.get("properties") or {})
    return required, props


def validate_slot_value(tool_name: str, slot_name: str, value: Any) -> bool:
    """复用工具 Schema 的类型、枚举与数值范围校验槽位值。"""
    _, props = tool_required_slots(tool_name)
    rule = props.get(slot_name)
    if not rule:
        return False
    expected_type = rule.get("type")
    if expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if "exclusiveMinimum" in rule and not (value > rule["exclusiveMinimum"]):
            return False
        if "minimum" in rule and value < rule["minimum"]:
            return False
        return True
    if expected_type == "string":
        if not isinstance(value, str):
            return False
        if "enum" in rule and value not in rule["enum"]:
            return False
        return True
    return True


def ensure_subject_frame(conversation: ConversationRecord, subject_id: str, label: str, turn_seq: int) -> SubjectFrame:
    frame = conversation.subject_frames.get(subject_id)
    if frame is None:
        frame = SubjectFrame(subject_id=subject_id, label=label, last_mentioned_turn=turn_seq)
        conversation.subject_frames[subject_id] = frame
    else:
        if label and frame.label != label and subject_id != "self":
            frame.label = label
        frame.last_mentioned_turn = turn_seq
    conversation.active_subject_id = subject_id
    return frame


def update_focus_stack(frame: SubjectFrame, entities: Dict[str, List[str]]) -> None:
    """记录最近讨论的动作、食物、补剂，支持后续指代消解（如“它适合新手吗”）。"""
    for kind in ("exercise_name", "food_name", "supplement_name", "equipment"):
        for val in entities.get(kind) or []:
            entry = {"kind": kind, "value": val}
            frame.focus_stack = [item for item in frame.focus_stack if item != entry]
            frame.focus_stack.append(entry)
    frame.focus_stack = frame.focus_stack[-6:]
    for k, vals in entities.items():
        if vals:
            frame.entities[k] = list(vals)


def expire_stale_tasks(tasks: List[PendingTask], now: Optional[datetime] = None) -> List[PendingTask]:
    now = now or utcnow()
    changed = []
    for task in tasks:
        if task.status in (TaskStatus.COLLECTING, TaskStatus.SUSPENDED, TaskStatus.READY):
            if task.expires_at is not None and task.expires_at <= now:
                task.status = TaskStatus.EXPIRED
                task.version += 1
                task.updated_at = now
                changed.append(task)
    return changed


def advance_pending_tasks(
    *,
    user_id: str,
    conv_id: str,
    subject_id: str,
    message: str,
    existing_tasks: List[PendingTask],
    requested_tool: Optional[str],
    metric_values: Dict[str, Tuple[Any, str]],  # metric -> (value, unit) from current turn
    historical_metrics: Dict[str, BodyMetricObservation],
    auto_reuse: bool = False,
    turn_id: str = "",
    now: Optional[datetime] = None,
) -> Tuple[Optional[PendingTask], List[PendingTask], List[str]]:
    """
    推进当前主体的计算任务状态机（纯函数）。

    返回：(本轮活跃任务, 需要持久化的任务变更列表, 指标回填/确认提示列表)。
    """
    now = now or utcnow()
    to_save: List[PendingTask] = []
    metric_notes: List[str] = []

    # 1. 先清理过期任务（30 分钟不活动即 EXPIRED，绝不复活）
    to_save.extend(expire_stale_tasks(existing_tasks, now))

    subject_open = [
        t for t in existing_tasks
        if t.subject_id == subject_id
        and t.tool_name in BODY_METRIC_TASK_TOOLS
        and t.status in (TaskStatus.COLLECTING, TaskStatus.SUSPENDED, TaskStatus.READY)
    ]

    # 2. 用户明确取消
    if _CANCEL_TASK_RE.search(message or ""):
        for t in subject_open:
            t.status = TaskStatus.CANCELLED
            t.version += 1
            t.updated_at = now
            to_save.append(t)
        return None, to_save, metric_notes

    active: Optional[PendingTask] = None

    # 非身体指标的一次性纯算术工具不建 PendingTask，直接交给大模型原生多轮处理；若有进行中身体任务则先挂起
    if requested_tool and requested_tool not in BODY_METRIC_TASK_TOOLS:
        for t in subject_open:
            if t.status == TaskStatus.COLLECTING:
                t.status = TaskStatus.SUSPENDED
                t.version += 1
                t.updated_at = now
                to_save.append(t)
        return None, to_save, metric_notes

    # 3. 显式发起身体指标计算工具（复用同工具未完成任务，或新建任务）
    if requested_tool:
        required, _ = tool_required_slots(requested_tool)
        if required:
            same_tool = next((t for t in subject_open if t.tool_name == requested_tool), None)
            if same_tool is not None:
                active = same_tool
                if active.status == TaskStatus.SUSPENDED:
                    active.status = TaskStatus.COLLECTING
            else:
                # 挂起其他未完成任务
                for other in subject_open:
                    if other.status == TaskStatus.COLLECTING:
                        other.status = TaskStatus.SUSPENDED
                        other.version += 1
                        other.updated_at = now
                        to_save.append(other)
                active = PendingTask(
                    task_id=new_id("tsk"),
                    user_id=user_id,
                    conv_id=conv_id,
                    subject_id=subject_id,
                    tool_name=requested_tool,
                    required_slots=required,
                    status=TaskStatus.COLLECTING,
                    created_at=now,
                    updated_at=now,
                    expires_at=now + timedelta(minutes=TASK_IDLE_TIMEOUT_MINUTES),
                )
    elif subject_open:
        # 4. 本轮未显式指定工具：若收到匹配缺失槽位的数值，绑定到唯一活跃任务；否则挂起
        incomplete = [t for t in subject_open if t.status in (TaskStatus.COLLECTING, TaskStatus.SUSPENDED)]
        collecting = [t for t in incomplete if t.status == TaskStatus.COLLECTING]
        candidate = collecting[0] if len(collecting) == 1 else (incomplete[0] if len(incomplete) == 1 else None)
        if candidate is not None and any(k in candidate.missing_slots for k in metric_values):
            active = candidate
            active.status = TaskStatus.COLLECTING
        else:
            # 插入其他话题时挂起，不丢失
            for t in collecting:
                t.status = TaskStatus.SUSPENDED
                t.version += 1
                t.updated_at = now
                to_save.append(t)
            return None, to_save, metric_notes

    if active is None:
        return None, to_save, metric_notes

    # 5. 本轮显式提供的参数优先填槽
    for slot_name, (val, unit) in metric_values.items():
        if slot_name in active.required_slots and validate_slot_value(active.tool_name, slot_name, val):
            active.slots[slot_name] = SlotValue(
                value=val,
                unit=unit,
                source="current_turn",
                source_turn_id=turn_id,
                observed_at=now.isoformat(),
                confirmation_state="confirmed",
            )

    # 6. 仍缺失的槽位：按新鲜度策略检查本主体历史指标（同会话直接复用，跨会话默认先确认）
    for missing in list(active.missing_slots):
        obs = historical_metrics.get(missing)
        if obs is None or obs.subject_id != subject_id:
            continue
        decision = evaluate_metric_reuse(obs, conv_id, auto_reuse=auto_reuse, now=now)
        metric_notes.append(decision.note)
        if decision.mode in ("direct_same_session", "direct_auto_reuse"):
            if validate_slot_value(active.tool_name, missing, obs.value):
                active.slots[missing] = SlotValue(
                    value=obs.value,
                    unit=obs.unit,
                    source="session" if decision.mode == "direct_same_session" else "memory_confirmed",
                    source_turn_id=obs.source_turn_id,
                    observed_at=obs.observed_at.isoformat(),
                    confirmation_state="confirmed",
                )

    # 7. 更新任务状态与续期
    active.status = TaskStatus.READY if not active.missing_slots else TaskStatus.COLLECTING
    active.version += 1
    active.updated_at = now
    active.expires_at = now + timedelta(minutes=TASK_IDLE_TIMEOUT_MINUTES)
    if active not in to_save:
        to_save.append(active)
    return active, to_save, metric_notes


def finalize_task_after_execution(
    active_task: Optional[PendingTask],
    tool_traces: List[Dict[str, Any]],
    now: Optional[datetime] = None,
) -> Optional[PendingTask]:
    """根据本轮工具真实执行轨迹收口任务状态（失败绝不记成 COMPLETED）。"""
    if active_task is None:
        return None
    now = now or utcnow()
    matched = [t for t in (tool_traces or []) if t.get("tool_name") == active_task.tool_name]
    if not matched:
        return active_task
    succeeded = any(t.get("success") is True and t.get("result_success") is not False for t in matched)
    active_task.status = TaskStatus.COMPLETED if succeeded else TaskStatus.FAILED
    active_task.version += 1
    active_task.updated_at = now
    return active_task
