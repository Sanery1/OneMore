"""Memory V2 存储协议定义（隔离业务与数据库/缓存 IO）。"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from memory.models import (
    BodyMetricObservation,
    ConversationRecord,
    ConversationSummary,
    EpisodicMemory,
    MemoryFact,
    MemorySettings,
    OutboxJob,
    PendingTask,
    TurnRecord,
    WritePlan,
)


class ConcurrencyConflictError(RuntimeError):
    """会话版本 CAS 冲突。"""


class EpochMismatchError(RuntimeError):
    """memory_epoch 写栅栏不匹配（用户中途执行过遗忘/删除）。"""


class MemoryStore(Protocol):
    async def init_schema(self) -> None: ...
    async def close(self) -> None: ...

    # 轻量元数据与设置
    async def get_settings(self, user_id: str) -> MemorySettings: ...
    async def update_settings(self, user_id: str, preferences: Dict[str, bool]) -> MemorySettings: ...
    async def get_conversation_meta(self, user_id: str, conv_id: str) -> Tuple[ConversationRecord, MemorySettings]: ...

    # 会话原文、摘要与任务
    async def get_turns_after(self, user_id: str, conv_id: str, after_turn_seq: int, limit: int = 50) -> List[TurnRecord]: ...
    async def get_turns_in_range(self, user_id: str, conv_id: str, start_seq: int, end_seq: int) -> List[TurnRecord]: ...
    async def get_summary(self, user_id: str, conv_id: str) -> Optional[ConversationSummary]: ...
    async def get_active_tasks(self, user_id: str, conv_id: str, subject_id: Optional[str] = None) -> List[PendingTask]: ...

    # 精确事实、指标与情景检索
    async def get_active_facts(self, user_id: str, subject_id: str, fields: Optional[Sequence[str]] = None) -> List[MemoryFact]: ...
    async def get_latest_metrics(self, user_id: str, subject_id: str, metrics: Optional[Sequence[str]] = None) -> Dict[str, BodyMetricObservation]: ...
    async def search_episodes(
        self,
        user_id: str,
        query_embedding: List[float],
        *,
        exclude_conv_id: Optional[str] = None,
        topic: Optional[str] = None,
        top_k: int = 3,
        min_score: float = 0.35,
    ) -> List[EpisodicMemory]: ...

    # 幂等回执与单事务提交
    async def get_receipt(self, user_id: str, conv_id: str, request_id: str) -> Optional[Dict[str, Any]]: ...
    async def save_receipt_only(self, user_id: str, conv_id: str, request_id: str, message: str, response: Dict[str, Any]) -> None: ...
    async def commit_turn_atomic(
        self,
        *,
        user_id: str,
        conv_id: str,
        request_id: str,
        message: str,
        response: Dict[str, Any],
        subject_id: str,
        subjects_involved: List[str],
        conversation: ConversationRecord,
        expected_version: int,
        snapshot_epoch: int,
        write_plan: WritePlan,
        tasks_to_save: List[PendingTask],
        outbox_jobs: List[OutboxJob],
        commit_memory: bool = True,
    ) -> Tuple[int, Optional[TurnRecord], bool]:
        """返回 (new_conv_version, created_turn, epoch_fenced)。"""
        ...

    # Outbox 后台任务
    async def claim_outbox_job(self, lease_seconds: int = 60) -> Optional[OutboxJob]: ...
    async def renew_outbox_lease(self, event_id: str, claim_version: int, lease_seconds: int = 60) -> bool: ...
    async def complete_summary_job(
        self,
        *,
        event_id: str,
        claim_version: int,
        expected_epoch: int,
        expected_upto: int,
        summary: ConversationSummary,
    ) -> bool: ...
    async def complete_episode_job(
        self,
        *,
        event_id: str,
        claim_version: int,
        expected_epoch: int,
        episode: EpisodicMemory,
    ) -> bool: ...
    async def fail_outbox_job(self, event_id: str, claim_version: int, error: str) -> None: ...
    async def mark_outbox_done(self, event_id: str, claim_version: int, note: str = "") -> None: ...
    async def enqueue_idle_episode_jobs(self, idle_minutes: int = 30) -> int: ...
    async def outbox_backlog_count(self) -> int: ...

    # 查看与遗忘（Forget + memory_epoch 写栅栏）
    async def list_user_memory(self, user_id: str) -> Dict[str, Any]: ...
    async def forget(self, user_id: str, *, fact_id: Optional[str] = None, scope: str = "all") -> Dict[str, Any]: ...


class SessionCacheStore(Protocol):
    async def get_session_cache(self, conv_id: str, *, user_id: str = "") -> Optional[Dict[str, Any]]: ...
    async def set_session_cache(self, conv_id: str, payload: Dict[str, Any], ttl_s: int = 86400, *, user_id: str = "") -> None: ...
    async def invalidate_session_cache(self, conv_id: str, *, user_id: str = "") -> None: ...
    async def save_trace(self, request_id: str, trace: Dict[str, Any], ttl_s: int = 7 * 86400) -> None: ...
    async def get_trace(self, request_id: str) -> Optional[Dict[str, Any]]: ...
    async def recent_traces(self, limit: int = 20) -> List[Dict[str, Any]]: ...
    def conversation_lock(self, user_id: str, conv_id: str): ...
    async def close(self) -> None: ...
