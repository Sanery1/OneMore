"""EchoMind Memory V2 核心领域数据模型（纯数据结构，零 IO）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import uuid


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str = "") -> str:
    raw = uuid.uuid4().hex[:16]
    return f"{prefix}_{raw}" if prefix else raw


class TaskStatus(str, Enum):
    COLLECTING = "COLLECTING"
    SUSPENDED = "SUSPENDED"
    READY = "READY"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"
    EXPIRED = "EXPIRED"


class FactStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DELETED = "deleted"
    PENDING_CONFIRM = "pending_confirm"
    USER_DENIED = "user_denied"
    SELF_RECOVERED = "self_recovered"
    NEEDS_CONFIRMATION = "needs_confirmation"


class OutboxStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class MemorySettings:
    user_id: str
    profile: bool = True
    body_metrics: bool = True
    health: bool = True
    metric_auto_reuse: bool = False
    memory_epoch: int = 1
    updated_at: datetime = field(default_factory=utcnow)

    def to_preferences_dict(self) -> Dict[str, bool]:
        return {
            "profile": self.profile,
            "body_metrics": self.body_metrics,
            "health": self.health,
            "metric_auto_reuse": self.metric_auto_reuse,
        }

    @classmethod
    def from_row(cls, user_id: str, prefs: Optional[Dict[str, Any]], epoch: int = 1,
                 updated_at: Optional[datetime] = None) -> "MemorySettings":
        p = prefs or {}
        return cls(
            user_id=user_id,
            profile=bool(p.get("profile", True)),
            body_metrics=bool(p.get("body_metrics", True)),
            health=bool(p.get("health", True)),
            metric_auto_reuse=bool(p.get("metric_auto_reuse", False)),
            memory_epoch=int(epoch or 1),
            updated_at=updated_at or utcnow(),
        )


@dataclass
class SubjectFrame:
    subject_id: str
    label: str = "本人"
    focus_stack: List[Dict[str, str]] = field(default_factory=list)
    entities: Dict[str, List[str]] = field(default_factory=dict)
    session_facts: List[Dict[str, Any]] = field(default_factory=list)
    session_metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    last_mentioned_turn: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "label": self.label,
            "focus_stack": list(self.focus_stack[-6:]),
            "entities": {k: list(v) for k, v in self.entities.items()},
            "session_facts": list(self.session_facts[-20:]),
            "session_metrics": dict(self.session_metrics),
            "last_mentioned_turn": self.last_mentioned_turn,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubjectFrame":
        return cls(
            subject_id=str(data.get("subject_id", "self")),
            label=str(data.get("label", "本人")),
            focus_stack=list(data.get("focus_stack", [])),
            entities={k: list(v) for k, v in (data.get("entities") or {}).items() if isinstance(v, list)},
            session_facts=list(data.get("session_facts", [])),
            session_metrics=dict(data.get("session_metrics", {})),
            last_mentioned_turn=int(data.get("last_mentioned_turn", 0)),
        )


@dataclass
class ConversationRecord:
    conv_id: str
    user_id: str
    version: int = 0
    summary_version: int = 0
    active_subject_id: str = "self"
    subject_frames: Dict[str, SubjectFrame] = field(default_factory=lambda: {"self": SubjectFrame("self", "本人")})
    summarized_upto: int = 0
    last_active_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)


@dataclass
class TurnRecord:
    turn_id: str
    conv_id: str
    user_id: str
    turn_seq: int
    subject_id: str
    user_msg: str
    assistant_msg: str
    subjects_involved: List[str] = field(default_factory=lambda: ["self"])
    request_id: str = ""
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class ConversationSummary:
    conv_id: str
    user_id: str
    upto_turn_seq: int = 0
    incremental_count: int = 0
    topics: List[str] = field(default_factory=list)
    answered_questions: List[str] = field(default_factory=list)
    decisions: List[str] = field(default_factory=list)
    open_questions: List[str] = field(default_factory=list)
    updated_at: datetime = field(default_factory=utcnow)

    def to_content_dict(self) -> Dict[str, List[str]]:
        return {
            "topics": list(self.topics),
            "answered_questions": list(self.answered_questions),
            "decisions": list(self.decisions),
            "open_questions": list(self.open_questions),
        }

    def is_empty(self) -> bool:
        return not (self.topics or self.answered_questions or self.decisions or self.open_questions)

    @classmethod
    def from_content(cls, conv_id: str, user_id: str, upto_turn_seq: int,
                     content: Dict[str, Any], incremental_count: int = 0,
                     updated_at: Optional[datetime] = None) -> "ConversationSummary":
        c = content or {}
        return cls(
            conv_id=conv_id,
            user_id=user_id,
            upto_turn_seq=int(upto_turn_seq),
            incremental_count=int(incremental_count),
            topics=[str(x) for x in c.get("topics", []) if str(x).strip()],
            answered_questions=[str(x) for x in c.get("answered_questions", []) if str(x).strip()],
            decisions=[str(x) for x in c.get("decisions", []) if str(x).strip()],
            open_questions=[str(x) for x in c.get("open_questions", []) if str(x).strip()],
            updated_at=updated_at or utcnow(),
        )


@dataclass
class SlotValue:
    value: Any
    unit: str = ""
    source: str = "current_turn"  # current_turn | session | memory_confirmed
    source_turn_id: str = ""
    observed_at: Optional[str] = None
    confirmation_state: str = "confirmed"  # confirmed | needs_confirmation

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "unit": self.unit,
            "source": self.source,
            "source_turn_id": self.source_turn_id,
            "observed_at": self.observed_at,
            "confirmation_state": self.confirmation_state,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SlotValue":
        return cls(
            value=data.get("value"),
            unit=str(data.get("unit", "")),
            source=str(data.get("source", "current_turn")),
            source_turn_id=str(data.get("source_turn_id", "")),
            observed_at=data.get("observed_at"),
            confirmation_state=str(data.get("confirmation_state", "confirmed")),
        )


@dataclass
class PendingTask:
    task_id: str
    user_id: str
    conv_id: str
    subject_id: str
    tool_name: str
    slots: Dict[str, SlotValue] = field(default_factory=dict)
    required_slots: List[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.COLLECTING
    version: int = 1
    parent_task_id: Optional[str] = None
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)
    expires_at: Optional[datetime] = None

    @property
    def missing_slots(self) -> List[str]:
        return [s for s in self.required_slots if s not in self.slots or self.slots[s].value is None]

    def to_slots_json(self) -> Dict[str, Any]:
        return {
            "required": list(self.required_slots),
            "filled": {k: v.to_dict() for k, v in self.slots.items()},
        }

    @classmethod
    def from_slots_json(cls, task_id: str, user_id: str, conv_id: str, subject_id: str,
                        tool_name: str, slots_json: Dict[str, Any], status: str,
                        version: int, expires_at: datetime,
                        parent_task_id: Optional[str] = None,
                        created_at: Optional[datetime] = None,
                        updated_at: Optional[datetime] = None) -> "PendingTask":
        raw = slots_json or {}
        filled = {k: SlotValue.from_dict(v) for k, v in (raw.get("filled") or {}).items() if isinstance(v, dict)}
        required = list(raw.get("required") or [])
        return cls(
            task_id=task_id,
            user_id=user_id,
            conv_id=conv_id,
            subject_id=subject_id,
            tool_name=tool_name,
            slots=filled,
            required_slots=required,
            status=TaskStatus(status),
            version=int(version),
            parent_task_id=parent_task_id,
            created_at=created_at or utcnow(),
            updated_at=updated_at or utcnow(),
            expires_at=expires_at,
        )


@dataclass
class MemoryCandidate:
    field: str
    value: Any
    stance: str = "wants"
    subject_id: str = "self"
    operation: str = "set"  # set | add | remove | reject | observe | report | deny | recover
    source_type: str = "explicit"  # explicit | rule
    evidence: str = ""
    unit: str = ""
    severity: str = ""
    replaces: Optional[str] = None  # short id like "p1" for general_preference
    tentative: bool = False  # e.g. "在考虑减脂"
    is_estimate: bool = False
    observed_at: Optional[datetime] = None
    source_turn_id: str = ""


@dataclass
class MemoryFact:
    fact_id: str
    user_id: str
    subject_id: str
    field: str
    canonical_key: str
    value: Any
    stance: str
    status: FactStatus = FactStatus.ACTIVE
    is_single_value: bool = False
    version: int = 1
    evidence: str = ""
    source_turn_id: str = ""
    source_received_at: datetime = field(default_factory=utcnow)
    valid_from: datetime = field(default_factory=utcnow)
    valid_to: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    superseded_by: Optional[str] = None
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)


@dataclass
class FactEvent:
    event_id: str
    fact_id: str
    user_id: str
    action: str
    reason: str
    old_version: int = 0
    new_version: int = 1
    source_turn_id: str = ""
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class BodyMetricObservation:
    obs_id: str
    user_id: str
    subject_id: str
    conv_id: str
    metric: str
    value: Any
    unit: str
    is_estimate: bool = False
    scope: str = "long_term"  # session | long_term
    status: str = "active"
    evidence: str = ""
    source_turn_id: str = ""
    observed_at: datetime = field(default_factory=utcnow)
    expires_at: Optional[datetime] = None


@dataclass
class EpisodicMemory:
    episode_id: str
    user_id: str
    conv_id: str
    subject_scope: str
    source_turn_range: str  # "3-6"
    topic: str
    summary: str
    importance: float = 0.5
    embedding: Optional[List[float]] = None
    embedding_model: str = ""
    status: str = "active"
    created_at: datetime = field(default_factory=utcnow)
    score: float = 0.0  # runtime similarity score, not persisted


@dataclass
class OutboxJob:
    event_id: str
    user_id: str
    conv_id: str
    job_type: str  # summarize | episode
    source_range: str
    dedupe_key: str
    payload: Dict[str, Any] = field(default_factory=dict)
    status: OutboxStatus = OutboxStatus.PENDING
    attempts: int = 0
    max_attempts: int = 5
    next_run_at: datetime = field(default_factory=utcnow)
    lease_until: Optional[datetime] = None
    claim_version: int = 0
    epoch: int = 1
    last_error: Optional[str] = None


@dataclass
class KnownKeysCheatSheet:
    """进门随缓存带出的轻量小抄（~20-50字），用于意图模型对齐同义词与通用偏好编号。"""
    equipment: List[str] = field(default_factory=list)
    preferences: List[Tuple[str, str, str]] = field(default_factory=list)  # [(short_id "p1", fact_id, value_text)]

    def to_prompt_line(self) -> str:
        parts = []
        if self.equipment:
            parts.append("已有器械：[" + "、".join(self.equipment[:10]) + "]")
        if self.preferences:
            pref_text = "、".join(f"{sid}:{val}" for sid, _, val in self.preferences[:8])
            parts.append(f"已有偏好：[{pref_text}]")
        return "；".join(parts)

    def resolve_preference_id(self, short_id: str) -> Optional[str]:
        for sid, fact_id, _ in self.preferences:
            if sid == short_id:
                return fact_id
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "equipment": list(self.equipment),
            "preferences": [[sid, fid, val] for sid, fid, val in self.preferences],
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "KnownKeysCheatSheet":
        if not isinstance(data, dict):
            return cls()
        prefs = []
        for item in data.get("preferences") or []:
            if isinstance(item, (list, tuple)) and len(item) == 3:
                prefs.append((str(item[0]), str(item[1]), str(item[2])))
        return cls(
            equipment=[str(x) for x in (data.get("equipment") or []) if str(x).strip()],
            preferences=prefs,
        )


@dataclass
class SessionHotState:
    conversation: ConversationRecord
    settings: MemorySettings
    recent_turns: List[TurnRecord] = field(default_factory=list)
    summary: Optional[ConversationSummary] = None
    active_tasks: List[PendingTask] = field(default_factory=list)
    known_keys: KnownKeysCheatSheet = field(default_factory=KnownKeysCheatSheet)
    cache_hit: bool = False
    snapshot_epoch: int = 1
    request_received_at: datetime = field(default_factory=utcnow)
    degraded: bool = False


@dataclass
class WritePlan:
    facts_to_upsert: List[MemoryFact] = field(default_factory=list)
    facts_to_supersede: List[Tuple[str, str]] = field(default_factory=list)  # [(old_fact_id, new_fact_id)]
    facts_to_update_status: List[Tuple[str, FactStatus, int]] = field(default_factory=list)  # [(fact_id, status, new_ver)]
    fact_events: List[FactEvent] = field(default_factory=list)
    observations_to_append: List[BodyMetricObservation] = field(default_factory=list)
    rejected_candidates: List[Dict[str, Any]] = field(default_factory=list)
    session_only_facts: List[Dict[str, Any]] = field(default_factory=list)
    session_only_metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class CompiledContext:
    system_memory_block: str
    history_messages: List[Dict[str, str]]
    injected_ids: List[str] = field(default_factory=list)
    trimmed_ids: List[str] = field(default_factory=list)
    token_estimate: int = 0
    watermark_level: str = "normal"  # normal | soft | hard
    sync_summary_needed: bool = False
    outbox_summary_range: Optional[Tuple[int, int]] = None
    safety_flags: List[MemoryFact] = field(default_factory=list)
    active_task: Optional[PendingTask] = None
    metric_notes: List[str] = field(default_factory=list)


@dataclass
class TurnMemoryBundle:
    """一次请求在 MemoryService 中流转的完整记忆上下文包。"""
    hot: SessionHotState
    subject_id: str = "self"
    subject_label: str = "本人"
    subject_reason: str = "continuation"
    write_plan: WritePlan = field(default_factory=WritePlan)
    effective_facts: List[MemoryFact] = field(default_factory=list)
    effective_safety_flags: List[MemoryFact] = field(default_factory=list)
    effective_metrics: Dict[str, BodyMetricObservation] = field(default_factory=dict)
    episodes: List[EpisodicMemory] = field(default_factory=list)
    recalled_raw_turns: List[TurnRecord] = field(default_factory=list)
    active_task: Optional[PendingTask] = None
    tasks_to_save: List[PendingTask] = field(default_factory=list)
    route_decision: Dict[str, Any] = field(default_factory=dict)
    degraded: bool = False
    compiled_by_role: Dict[str, CompiledContext] = field(default_factory=dict)
