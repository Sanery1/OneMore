"""内存版 MemoryStore 与 SessionCacheStore（忠实模拟事务、CAS、epoch 写栅栏、Outbox 租约与向量相似度，供单测/夹具/故障注入使用）。"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import math
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.concurrency import KeyedLocks
from memory.models import (
    BodyMetricObservation,
    ConversationRecord,
    ConversationSummary,
    EpisodicMemory,
    FactEvent,
    FactStatus,
    MemoryFact,
    MemorySettings,
    OutboxJob,
    OutboxStatus,
    PendingTask,
    SubjectFrame,
    TurnRecord,
    WritePlan,
    new_id,
    utcnow,
)
from memory.stores.protocols import ConcurrencyConflictError


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class InMemoryMemoryStore:
    """线程/协程安全的全功能内存存储，完整模拟 PG 约束与故障语义。"""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.settings: Dict[str, MemorySettings] = {}
        self.conversations: Dict[str, ConversationRecord] = {}
        self.turns: Dict[str, List[TurnRecord]] = {}  # conv_id -> ordered turns
        self.summaries: Dict[str, ConversationSummary] = {}
        self.tasks: Dict[str, PendingTask] = {}
        self.facts: Dict[str, MemoryFact] = {}
        self.fact_events: List[FactEvent] = []
        self.metrics: Dict[str, BodyMetricObservation] = {}
        self.receipts: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self.outbox: Dict[str, OutboxJob] = {}
        self.episodes: Dict[str, EpisodicMemory] = {}

    async def init_schema(self) -> None:
        return None

    async def close(self) -> None:
        return None

    def _ensure_settings(self, user_id: str) -> MemorySettings:
        s = self.settings.get(user_id)
        if s is None:
            s = MemorySettings(user_id=user_id)
            self.settings[user_id] = s
        return s

    async def get_settings(self, user_id: str) -> MemorySettings:
        async with self._lock:
            return copy.deepcopy(self._ensure_settings(user_id))

    async def update_settings(self, user_id: str, preferences: Dict[str, bool]) -> MemorySettings:
        async with self._lock:
            s = self._ensure_settings(user_id)
            for key in ("profile", "body_metrics", "health", "metric_auto_reuse"):
                if key in preferences:
                    setattr(s, key, bool(preferences[key]))
            s.updated_at = utcnow()
            return copy.deepcopy(s)

    async def get_conversation_meta(self, user_id: str, conv_id: str) -> Tuple[ConversationRecord, MemorySettings]:
        async with self._lock:
            s = copy.deepcopy(self._ensure_settings(user_id))
            conv = self.conversations.get(conv_id)
            if conv is None:
                conv = ConversationRecord(conv_id=conv_id, user_id=user_id)
            return copy.deepcopy(conv), s

    async def get_turns_after(self, user_id: str, conv_id: str, after_turn_seq: int, limit: int = 50) -> List[TurnRecord]:
        async with self._lock:
            rows = [t for t in self.turns.get(conv_id, []) if t.user_id == user_id and t.turn_seq > after_turn_seq]
            return copy.deepcopy(rows[-limit:])

    async def get_turns_in_range(self, user_id: str, conv_id: str, start_seq: int, end_seq: int) -> List[TurnRecord]:
        async with self._lock:
            rows = [
                t for t in self.turns.get(conv_id, [])
                if t.user_id == user_id and start_seq <= t.turn_seq <= end_seq
            ]
            return copy.deepcopy(rows)

    async def get_summary(self, user_id: str, conv_id: str) -> Optional[ConversationSummary]:
        async with self._lock:
            s = self.summaries.get(conv_id)
            if s is None or s.user_id != user_id:
                return None
            return copy.deepcopy(s)

    async def get_active_tasks(self, user_id: str, conv_id: str, subject_id: Optional[str] = None) -> List[PendingTask]:
        async with self._lock:
            out = [
                t for t in self.tasks.values()
                if t.user_id == user_id and t.conv_id == conv_id
                and (subject_id is None or t.subject_id == subject_id)
                and t.status.value in ("COLLECTING", "SUSPENDED", "READY")
            ]
            return copy.deepcopy(out)

    async def get_active_facts(self, user_id: str, subject_id: str, fields: Optional[Sequence[str]] = None) -> List[MemoryFact]:
        async with self._lock:
            field_set = set(fields) if fields is not None else None
            out = [
                f for f in self.facts.values()
                if f.user_id == user_id and f.subject_id == subject_id
                and f.status in (FactStatus.ACTIVE, FactStatus.NEEDS_CONFIRMATION)
                and (field_set is None or f.field in field_set)
            ]
            return copy.deepcopy(out)

    async def get_latest_metrics(
        self,
        user_id: str,
        subject_id: str,
        metrics: Optional[Sequence[str]] = None,
    ) -> Dict[str, BodyMetricObservation]:
        async with self._lock:
            metric_set = set(metrics) if metrics is not None else None
            now = utcnow()
            latest: Dict[str, BodyMetricObservation] = {}
            for obs in self.metrics.values():
                if obs.user_id != user_id or obs.subject_id != subject_id or obs.status != "active":
                    continue
                if obs.expires_at is not None and obs.expires_at <= now:
                    continue
                if metric_set is not None and obs.metric not in metric_set:
                    continue
                cur = latest.get(obs.metric)
                if cur is None or obs.observed_at > cur.observed_at:
                    latest[obs.metric] = obs
            return {k: copy.deepcopy(v) for k, v in latest.items()}

    async def search_episodes(
        self,
        user_id: str,
        query_embedding: List[float],
        *,
        exclude_conv_id: Optional[str] = None,
        topic: Optional[str] = None,
        top_k: int = 3,
        min_score: float = 0.35,
    ) -> List[EpisodicMemory]:
        async with self._lock:
            scored: List[Tuple[float, EpisodicMemory]] = []
            for ep in self.episodes.values():
                if ep.user_id != user_id or ep.subject_scope != "self" or ep.status != "active":
                    continue
                if exclude_conv_id and ep.conv_id == exclude_conv_id:
                    continue
                if topic and ep.topic != topic and ep.topic != "general":
                    continue
                if not ep.embedding or len(ep.embedding) != len(query_embedding):
                    continue
                sim = _cosine(query_embedding, ep.embedding)
                if sim >= min_score:
                    item = copy.deepcopy(ep)
                    item.score = sim
                    scored.append((sim, item))
            scored.sort(key=lambda x: (x[0], x[1].created_at), reverse=True)
            return [item for _, item in scored[:top_k]]

    async def get_receipt(self, user_id: str, conv_id: str, request_id: str) -> Optional[Dict[str, Any]]:
        async with self._lock:
            row = self.receipts.get((user_id, conv_id, request_id))
            return copy.deepcopy(row) if row else None

    async def save_receipt_only(self, user_id: str, conv_id: str, request_id: str, message: str, response: Dict[str, Any]) -> None:
        async with self._lock:
            self.receipts[(user_id, conv_id, request_id)] = {
                "message": message,
                "message_hash": hashlib.sha256(message.encode("utf-8")).hexdigest(),
                "response": copy.deepcopy(response),
            }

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
        async with self._lock:
            settings = self._ensure_settings(user_id)
            now = utcnow()
            # 1. 回执永远记录
            self.receipts[(user_id, conv_id, request_id)] = {
                "message": message,
                "message_hash": hashlib.sha256(message.encode("utf-8")).hexdigest(),
                "response": copy.deepcopy(response),
            }
            if not commit_memory or response.get("status") == "failed":
                existing = self.conversations.get(conv_id)
                return (existing.version if existing else 0), None, False

            # 2. memory_epoch 写栅栏（用户中途点过清空/删除，本轮放弃写回旧记忆，绝不复活）
            if settings.memory_epoch != snapshot_epoch:
                existing = self.conversations.get(conv_id)
                return (existing.version if existing else 0), None, True

            # 3. 会话版本 CAS 校验
            existing_conv = self.conversations.get(conv_id)
            current_ver = existing_conv.version if existing_conv is not None else 0
            if current_ver != expected_version:
                raise ConcurrencyConflictError(f"conversation version mismatch: expected={expected_version}, actual={current_ver}")

            new_version = current_ver + 1
            conv_copy = copy.deepcopy(conversation)
            conv_copy.version = new_version
            if existing_conv is not None:
                # 保留并发后台摘要已推进的游标与版本号，避免前台写回旧值覆盖
                conv_copy.summarized_upto = max(conv_copy.summarized_upto, existing_conv.summarized_upto)
                conv_copy.summary_version = max(conv_copy.summary_version, existing_conv.summary_version)
            conv_copy.last_active_at = now
            conv_copy.updated_at = now
            self.conversations[conv_id] = conv_copy

            # 4. 写入原始轮次
            turn_list = self.turns.setdefault(conv_id, [])
            next_seq = (turn_list[-1].turn_seq + 1) if turn_list else 1
            turn = TurnRecord(
                turn_id=new_id("trn"),
                conv_id=conv_id,
                user_id=user_id,
                turn_seq=next_seq,
                subject_id=subject_id,
                subjects_involved=list(dict.fromkeys(subjects_involved or [subject_id])),
                user_msg=message,
                assistant_msg=str(response.get("response", "")),
                request_id=request_id,
                created_at=now,
            )
            turn_list.append(turn)

            # 5. 执行 WritePlan（带跨会话单值时间戳防旧覆新）
            for old_id, new_id_val in write_plan.facts_to_supersede:
                old_fact = self.facts.get(old_id)
                if old_fact is not None and old_fact.status == FactStatus.ACTIVE:
                    old_fact.status = FactStatus.SUPERSEDED
                    old_fact.valid_to = now
                    old_fact.superseded_by = new_id_val
                    old_fact.updated_at = now

            for fact_id, new_status, new_ver in write_plan.facts_to_update_status:
                f = self.facts.get(fact_id)
                if f is not None:
                    f.status = new_status
                    f.version = new_ver
                    f.valid_to = now
                    f.updated_at = now

            skipped_fact_ids = set()
            for fact in write_plan.facts_to_upsert:
                # 跨会话并发兜底：单值按 field、集合按 (field, canonical_key) 比较请求到达时间防旧覆新
                if fact.status == FactStatus.ACTIVE:
                    if fact.is_single_value:
                        conflict = next(
                            (
                                ex for ex in self.facts.values()
                                if ex.user_id == fact.user_id and ex.subject_id == fact.subject_id
                                and ex.field == fact.field and ex.is_single_value
                                and ex.status == FactStatus.ACTIVE and ex.fact_id != fact.fact_id
                            ),
                            None,
                        )
                    else:
                        conflict = next(
                            (
                                ex for ex in self.facts.values()
                                if ex.user_id == fact.user_id and ex.subject_id == fact.subject_id
                                and ex.field == fact.field and ex.canonical_key == fact.canonical_key
                                and not ex.is_single_value
                                and ex.status == FactStatus.ACTIVE and ex.fact_id != fact.fact_id
                            ),
                            None,
                        )
                    if conflict is not None:
                        if conflict.source_received_at > fact.source_received_at:
                            skipped_fact_ids.add(fact.fact_id)
                            continue
                        conflict.status = FactStatus.SUPERSEDED
                        conflict.valid_to = now
                        conflict.superseded_by = fact.fact_id
                f_copy = copy.deepcopy(fact)
                f_copy.source_turn_id = turn.turn_id
                self.facts[f_copy.fact_id] = f_copy

            for ev in write_plan.fact_events:
                if ev.fact_id in skipped_fact_ids:
                    continue
                ev_copy = copy.deepcopy(ev)
                ev_copy.source_turn_id = turn.turn_id
                self.fact_events.append(ev_copy)

            for obs in write_plan.observations_to_append:
                obs_copy = copy.deepcopy(obs)
                obs_copy.source_turn_id = turn.turn_id
                self.metrics[obs_copy.obs_id] = obs_copy

            # 6. 持久化任务
            for task in tasks_to_save:
                self.tasks[task.task_id] = copy.deepcopy(task)

            # 7. 同事务写入 Outbox 小票（按 dedupe_key 去重在途任务）
            for job in outbox_jobs:
                dup = any(
                    ex.dedupe_key == job.dedupe_key and ex.status in (OutboxStatus.PENDING, OutboxStatus.RUNNING)
                    for ex in self.outbox.values()
                )
                if not dup:
                    j_copy = copy.deepcopy(job)
                    j_copy.epoch = settings.memory_epoch
                    self.outbox[j_copy.event_id] = j_copy

            return new_version, copy.deepcopy(turn), False

    async def claim_outbox_job(self, lease_seconds: int = 60) -> Optional[OutboxJob]:
        async with self._lock:
            now = utcnow()
            candidates = [
                j for j in self.outbox.values()
                if (j.status == OutboxStatus.PENDING and j.next_run_at <= now)
                or (j.status == OutboxStatus.RUNNING and j.lease_until is not None and j.lease_until <= now)
            ]
            if not candidates:
                return None
            candidates.sort(key=lambda x: x.next_run_at)
            job = candidates[0]
            job.status = OutboxStatus.RUNNING
            job.claim_version += 1
            job.attempts += 1
            job.lease_until = now + timedelta(seconds=lease_seconds)
            return copy.deepcopy(job)

    async def renew_outbox_lease(self, event_id: str, claim_version: int, lease_seconds: int = 60) -> bool:
        async with self._lock:
            job = self.outbox.get(event_id)
            if job is None or job.status != OutboxStatus.RUNNING or job.claim_version != claim_version:
                return False
            job.lease_until = utcnow() + timedelta(seconds=lease_seconds)
            return True

    async def complete_summary_job(
        self,
        *,
        event_id: str,
        claim_version: int,
        expected_epoch: int,
        expected_upto: int,
        summary: ConversationSummary,
    ) -> bool:
        async with self._lock:
            job = self.outbox.get(event_id)
            if job is None or job.claim_version != claim_version or job.status != OutboxStatus.RUNNING:
                return False
            settings = self._ensure_settings(job.user_id)
            if settings.memory_epoch != expected_epoch:
                job.status = OutboxStatus.DONE
                job.last_error = "fenced_by_memory_epoch"
                return False
            conv = self.conversations.get(job.conv_id)
            if conv is None or conv.summarized_upto != expected_upto:
                job.status = OutboxStatus.DONE
                job.last_error = "cursor_cas_mismatch"
                return False
            self.summaries[summary.conv_id] = copy.deepcopy(summary)
            conv.summarized_upto = summary.upto_turn_seq
            conv.summary_version += 1
            conv.updated_at = utcnow()
            job.status = OutboxStatus.DONE
            return True

    async def complete_episode_job(
        self,
        *,
        event_id: str,
        claim_version: int,
        expected_epoch: int,
        episode: EpisodicMemory,
    ) -> bool:
        async with self._lock:
            job = self.outbox.get(event_id)
            if job is None or job.claim_version != claim_version or job.status != OutboxStatus.RUNNING:
                return False
            settings = self._ensure_settings(job.user_id)
            if settings.memory_epoch != expected_epoch:
                job.status = OutboxStatus.DONE
                job.last_error = "fenced_by_memory_epoch"
                return False
            # 唯一约束 (conv_id, source_turn_range, subject_scope) 防重复生成
            exists = any(
                ep.conv_id == episode.conv_id
                and ep.source_turn_range == episode.source_turn_range
                and ep.subject_scope == episode.subject_scope
                and ep.status == "active"
                for ep in self.episodes.values()
            )
            if not exists:
                self.episodes[episode.episode_id] = copy.deepcopy(episode)
            job.status = OutboxStatus.DONE
            return True

    async def fail_outbox_job(self, event_id: str, claim_version: int, error: str) -> None:
        async with self._lock:
            job = self.outbox.get(event_id)
            if job is None or job.claim_version != claim_version:
                return
            job.last_error = error[:500]
            if job.attempts >= job.max_attempts:
                job.status = OutboxStatus.FAILED
            else:
                backoff = min(300, 5 * (2 ** max(0, job.attempts - 1)))
                job.status = OutboxStatus.PENDING
                job.next_run_at = utcnow() + timedelta(seconds=backoff)
                job.lease_until = None

    async def mark_outbox_done(self, event_id: str, claim_version: int, note: str = "") -> None:
        async with self._lock:
            job = self.outbox.get(event_id)
            if job is None or job.claim_version != claim_version:
                return
            job.status = OutboxStatus.DONE
            job.lease_until = None
            job.last_error = note[:500] if note else None

    async def enqueue_idle_episode_jobs(self, idle_minutes: int = 30) -> int:
        async with self._lock:
            cutoff = utcnow() - timedelta(minutes=idle_minutes)
            added = 0
            for conv in self.conversations.values():
                if conv.last_active_at > cutoff:
                    continue
                self_turns = [
                    t for t in self.turns.get(conv.conv_id, [])
                    if t.subject_id == "self" and t.subjects_involved == ["self"]
                ]
                if not self_turns:
                    continue
                src_range = f"{self_turns[0].turn_seq}-{self_turns[-1].turn_seq}"
                already_ep = any(
                    ep.conv_id == conv.conv_id and ep.source_turn_range == src_range and ep.subject_scope == "self"
                    for ep in self.episodes.values()
                )
                if already_ep:
                    continue
                dedupe = f"episode:{conv.conv_id}:{src_range}"
                already_q = any(
                    j.dedupe_key == dedupe and j.status in (OutboxStatus.PENDING, OutboxStatus.RUNNING)
                    for j in self.outbox.values()
                )
                if already_q:
                    continue
                settings = self._ensure_settings(conv.user_id)
                job = OutboxJob(
                    event_id=new_id("job"),
                    user_id=conv.user_id,
                    conv_id=conv.conv_id,
                    job_type="episode",
                    source_range=src_range,
                    dedupe_key=dedupe,
                    epoch=settings.memory_epoch,
                )
                self.outbox[job.event_id] = job
                added += 1
            return added

    async def outbox_backlog_count(self) -> int:
        async with self._lock:
            return sum(1 for j in self.outbox.values() if j.status in (OutboxStatus.PENDING, OutboxStatus.RUNNING))

    async def list_user_memory(self, user_id: str) -> Dict[str, Any]:
        async with self._lock:
            settings = self._ensure_settings(user_id)
            facts = [
                {
                    "fact_id": f.fact_id,
                    "subject_id": f.subject_id,
                    "field": f.field,
                    "canonical_key": f.canonical_key,
                    "value": f.value,
                    "stance": f.stance,
                    "status": f.status.value,
                    "evidence": f.evidence,
                    "updated_at": f.updated_at.isoformat(),
                }
                for f in self.facts.values()
                if f.user_id == user_id and f.status in (FactStatus.ACTIVE, FactStatus.NEEDS_CONFIRMATION)
            ]
            metrics = [
                {
                    "obs_id": m.obs_id,
                    "subject_id": m.subject_id,
                    "metric": m.metric,
                    "value": m.value,
                    "unit": m.unit,
                    "observed_at": m.observed_at.isoformat(),
                    "evidence": m.evidence,
                }
                for m in self.metrics.values()
                if m.user_id == user_id and m.status == "active"
            ]
            episodes = [
                {
                    "episode_id": ep.episode_id,
                    "conv_id": ep.conv_id,
                    "topic": ep.topic,
                    "summary": ep.summary,
                    "source_turn_range": ep.source_turn_range,
                    "created_at": ep.created_at.isoformat(),
                }
                for ep in self.episodes.values()
                if ep.user_id == user_id and ep.status == "active"
            ]
            return {
                "user_id": user_id,
                "settings": settings.to_preferences_dict(),
                "memory_epoch": settings.memory_epoch,
                "facts": facts,
                "body_metrics": metrics,
                "episodes": episodes,
            }

    async def forget(self, user_id: str, *, fact_id: Optional[str] = None, scope: str = "all") -> Dict[str, Any]:
        """遗忘记忆：先递增 memory_epoch 阻断一切在途写入，再清理目标范围（绝不误杀未删数据）。"""
        async with self._lock:
            settings = self._ensure_settings(user_id)
            settings.memory_epoch += 1
            settings.updated_at = utcnow()
            deleted_counts = {"facts": 0, "body_metrics": 0, "episodes": 0, "conversations": 0, "tasks": 0}
            affected_convs: List[str] = []

            if fact_id:
                f = self.facts.get(fact_id)
                if f is not None and f.user_id == user_id and f.status != FactStatus.DELETED:
                    old_v = f.version
                    f.status = FactStatus.DELETED
                    f.updated_at = utcnow()
                    deleted_counts["facts"] = 1
                    self.fact_events.append(FactEvent(new_id("evt"), fact_id, user_id, "delete", "user_delete", old_v, old_v + 1, ""))
                affected_convs = [c.conv_id for c in self.conversations.values() if c.user_id == user_id]
                return {
                    "user_id": user_id,
                    "scope": f"fact:{fact_id}",
                    "memory_epoch": settings.memory_epoch,
                    "deleted": deleted_counts,
                    "affected_convs": affected_convs,
                }

            if scope in ("all", "facts"):
                for f in self.facts.values():
                    if f.user_id == user_id and f.status != FactStatus.DELETED:
                        f.status = FactStatus.DELETED
                        deleted_counts["facts"] += 1
            elif scope == "profile":
                for f in self.facts.values():
                    if f.user_id == user_id and f.field != "safety_flag" and f.status != FactStatus.DELETED:
                        f.status = FactStatus.DELETED
                        deleted_counts["facts"] += 1
            elif scope == "health":
                for f in self.facts.values():
                    if f.user_id == user_id and f.field == "safety_flag" and f.status != FactStatus.DELETED:
                        f.status = FactStatus.DELETED
                        deleted_counts["facts"] += 1
            if scope in ("all", "body_metrics"):
                for m in self.metrics.values():
                    if m.user_id == user_id and m.status != "deleted":
                        m.status = "deleted"
                        deleted_counts["body_metrics"] += 1
            if scope in ("all", "episodes"):
                for ep in self.episodes.values():
                    if ep.user_id == user_id and ep.status != "deleted":
                        ep.status = "deleted"
                        deleted_counts["episodes"] += 1
            if scope == "all":
                for cid in [c.conv_id for c in self.conversations.values() if c.user_id == user_id]:
                    affected_convs.append(cid)
                    self.conversations.pop(cid, None)
                    self.turns.pop(cid, None)
                    self.summaries.pop(cid, None)
                    deleted_counts["conversations"] += 1
                for tid in [t.task_id for t in self.tasks.values() if t.user_id == user_id]:
                    self.tasks.pop(tid, None)
                    deleted_counts["tasks"] += 1
                for rk in [k for k in list(self.receipts.keys()) if k[0] == user_id]:
                    self.receipts.pop(rk, None)
                for job in self.outbox.values():
                    if job.user_id == user_id and job.status in (OutboxStatus.PENDING, OutboxStatus.RUNNING):
                        job.status = OutboxStatus.DONE
                        job.lease_until = None
                        job.last_error = "cancelled_by_forget"
            else:
                affected_convs = [c.conv_id for c in self.conversations.values() if c.user_id == user_id]

            return {
                "user_id": user_id,
                "scope": scope,
                "memory_epoch": settings.memory_epoch,
                "deleted": deleted_counts,
                "affected_convs": affected_convs,
            }


class InMemoryCacheStore:
    """内存版缓存与会话锁，供零依赖测试。"""

    def __init__(self) -> None:
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._traces: Dict[str, Dict[str, Any]] = {}
        self._recent_trace_ids: List[str] = []
        self._locks = KeyedLocks()

    async def get_session_cache(self, conv_id: str, *, user_id: str = "") -> Optional[Dict[str, Any]]:
        key = f"{user_id}:{conv_id}" if user_id else conv_id
        val = self._sessions.get(key)
        return copy.deepcopy(val) if val is not None else None

    async def set_session_cache(self, conv_id: str, payload: Dict[str, Any], ttl_s: int = 86400, *, user_id: str = "") -> None:
        key = f"{user_id}:{conv_id}" if user_id else conv_id
        self._sessions[key] = copy.deepcopy(payload)

    async def invalidate_session_cache(self, conv_id: str, *, user_id: str = "") -> None:
        key = f"{user_id}:{conv_id}" if user_id else conv_id
        self._sessions.pop(key, None)

    async def save_trace(self, request_id: str, trace: Dict[str, Any], ttl_s: int = 7 * 86400) -> None:
        from core.redaction import redact
        self._traces[request_id] = copy.deepcopy(redact(trace))
        self._recent_trace_ids = [request_id] + [x for x in self._recent_trace_ids if x != request_id]
        self._recent_trace_ids = self._recent_trace_ids[:200]

    async def get_trace(self, request_id: str) -> Optional[Dict[str, Any]]:
        val = self._traces.get(request_id)
        return copy.deepcopy(val) if val is not None else None

    async def recent_traces(self, limit: int = 20) -> List[Dict[str, Any]]:
        n = max(1, min(limit, 200))
        return [copy.deepcopy(self._traces[rid]) for rid in self._recent_trace_ids[:n] if rid in self._traces]

    @asynccontextmanager
    async def conversation_lock(self, user_id: str, conv_id: str):
        digest = hashlib.sha256(f"{user_id}:{conv_id}".encode("utf-8")).hexdigest()
        async with self._locks.hold(digest):
            yield

    async def close(self) -> None:
        return None
