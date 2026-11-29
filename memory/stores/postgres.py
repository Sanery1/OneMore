"""PostgreSQL + pgvector 生产存储实现（asyncpg，全参数化 SQL，严禁动态拼接用户输入）。"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import pathlib
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

from memory.models import (
    BodyMetricObservation,
    ConversationRecord,
    ConversationSummary,
    EpisodicMemory,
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

logger = logging.getLogger(__name__)


def _vec_literal(vec: Optional[Sequence[float]]) -> Optional[str]:
    if not vec:
        return None
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


class PostgresMemoryStore:
    """PostgreSQL 唯一权威记忆存储。"""

    def __init__(self, dsn: str, *, min_size: int = 2, max_size: int = 10) -> None:
        self._dsn = dsn
        self._min_size = min_size
        self._max_size = max_size
        self._pool = None

    async def _ensure_pool(self):
        if self._pool is None:
            import asyncpg
            self._pool = await asyncpg.create_pool(
                dsn=self._dsn,
                min_size=self._min_size,
                max_size=self._max_size,
            )
        return self._pool

    async def init_schema(self) -> None:
        pool = await self._ensure_pool()
        ddl_path = pathlib.Path(__file__).resolve().parents[2] / "migrations" / "001_memory_v2.sql"
        sql = ddl_path.read_text(encoding="utf-8")
        async with pool.acquire() as conn:
            await conn.execute(sql)
        logger.info("Memory V2 PostgreSQL schema 已初始化")

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def get_settings(self, user_id: str) -> MemorySettings:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT user_id, preferences, memory_epoch, updated_at FROM users_memory_settings WHERE user_id = $1",
                user_id,
            )
            if row is None:
                return MemorySettings(user_id=user_id)
            prefs = json.loads(row["preferences"]) if isinstance(row["preferences"], str) else row["preferences"]
            return MemorySettings.from_row(user_id, prefs, row["memory_epoch"], row["updated_at"])

    async def update_settings(self, user_id: str, preferences: Dict[str, bool]) -> MemorySettings:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                cur = await conn.fetchrow(
                    "SELECT preferences, memory_epoch FROM users_memory_settings WHERE user_id = $1 FOR UPDATE",
                    user_id,
                )
                merged = {"profile": True, "body_metrics": True, "health": True, "metric_auto_reuse": False}
                if cur is not None:
                    raw = json.loads(cur["preferences"]) if isinstance(cur["preferences"], str) else cur["preferences"]
                    merged.update(raw or {})
                for k in ("profile", "body_metrics", "health", "metric_auto_reuse"):
                    if k in preferences:
                        merged[k] = bool(preferences[k])
                row = await conn.fetchrow(
                    """
                    INSERT INTO users_memory_settings (user_id, preferences, memory_epoch, updated_at)
                    VALUES ($1, $2::jsonb, 1, NOW())
                    ON CONFLICT (user_id) DO UPDATE
                    SET preferences = EXCLUDED.preferences, updated_at = NOW()
                    RETURNING user_id, preferences, memory_epoch, updated_at
                    """,
                    user_id,
                    json.dumps(merged),
                )
                prefs = json.loads(row["preferences"]) if isinstance(row["preferences"], str) else row["preferences"]
                return MemorySettings.from_row(user_id, prefs, row["memory_epoch"], row["updated_at"])

    async def get_conversation_meta(self, user_id: str, conv_id: str) -> Tuple[ConversationRecord, MemorySettings]:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            s_row = await conn.fetchrow(
                "SELECT preferences, memory_epoch, updated_at FROM users_memory_settings WHERE user_id = $1",
                user_id,
            )
            if s_row is None:
                settings = MemorySettings(user_id=user_id)
            else:
                prefs = json.loads(s_row["preferences"]) if isinstance(s_row["preferences"], str) else s_row["preferences"]
                settings = MemorySettings.from_row(user_id, prefs, s_row["memory_epoch"], s_row["updated_at"])

            c_row = await conn.fetchrow(
                """
                SELECT conv_id, user_id, version, summary_version, active_subject_id,
                       subject_frames, summarized_upto, last_active_at, updated_at
                FROM conversations
                WHERE conv_id = $1 AND user_id = $2
                """,
                conv_id,
                user_id,
            )
            if c_row is None:
                return ConversationRecord(conv_id=conv_id, user_id=user_id), settings
            frames_raw = json.loads(c_row["subject_frames"]) if isinstance(c_row["subject_frames"], str) else c_row["subject_frames"]
            frames = {k: SubjectFrame.from_dict(v) for k, v in (frames_raw or {}).items()}
            if "self" not in frames:
                frames["self"] = SubjectFrame("self", "本人")
            conv = ConversationRecord(
                conv_id=c_row["conv_id"],
                user_id=c_row["user_id"],
                version=int(c_row["version"]),
                summary_version=int(c_row["summary_version"]),
                active_subject_id=c_row["active_subject_id"],
                subject_frames=frames,
                summarized_upto=int(c_row["summarized_upto"]),
                last_active_at=c_row["last_active_at"],
                updated_at=c_row["updated_at"],
            )
            return conv, settings

    async def get_turns_after(self, user_id: str, conv_id: str, after_turn_seq: int, limit: int = 50) -> List[TurnRecord]:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT turn_id, conv_id, user_id, turn_seq, subject_id, subjects_involved,
                       user_msg, assistant_msg, request_id, created_at
                FROM (
                    SELECT turn_id, conv_id, user_id, turn_seq, subject_id, subjects_involved,
                           user_msg, assistant_msg, request_id, created_at
                    FROM conversation_turns
                    WHERE user_id = $1 AND conv_id = $2 AND turn_seq > $3
                    ORDER BY turn_seq DESC
                    LIMIT $4
                ) sub
                ORDER BY turn_seq ASC
                """,
                user_id, conv_id, after_turn_seq, limit,
            )
            return [self._row_to_turn(r) for r in rows]

    async def get_turns_in_range(self, user_id: str, conv_id: str, start_seq: int, end_seq: int) -> List[TurnRecord]:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT turn_id, conv_id, user_id, turn_seq, subject_id, subjects_involved,
                       user_msg, assistant_msg, request_id, created_at
                FROM conversation_turns
                WHERE user_id = $1 AND conv_id = $2 AND turn_seq BETWEEN $3 AND $4
                ORDER BY turn_seq ASC
                """,
                user_id, conv_id, start_seq, end_seq,
            )
            return [self._row_to_turn(r) for r in rows]

    async def get_summary(self, user_id: str, conv_id: str) -> Optional[ConversationSummary]:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT conv_id, user_id, upto_turn_seq, incremental_count, content, updated_at
                FROM conversation_summaries
                WHERE conv_id = $1 AND user_id = $2
                """,
                conv_id, user_id,
            )
            if row is None:
                return None
            content = json.loads(row["content"]) if isinstance(row["content"], str) else row["content"]
            return ConversationSummary.from_content(
                row["conv_id"], row["user_id"], row["upto_turn_seq"],
                content, row["incremental_count"], row["updated_at"],
            )

    async def get_active_tasks(self, user_id: str, conv_id: str, subject_id: Optional[str] = None) -> List[PendingTask]:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            if subject_id is None:
                rows = await conn.fetch(
                    """
                    SELECT task_id, user_id, conv_id, subject_id, tool_name, slots, status,
                           version, parent_task_id, created_at, updated_at, expires_at
                    FROM task_states
                    WHERE user_id = $1 AND conv_id = $2 AND status IN ('COLLECTING', 'SUSPENDED', 'READY')
                    ORDER BY updated_at DESC
                    """,
                    user_id, conv_id,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT task_id, user_id, conv_id, subject_id, tool_name, slots, status,
                           version, parent_task_id, created_at, updated_at, expires_at
                    FROM task_states
                    WHERE user_id = $1 AND conv_id = $2 AND subject_id = $3
                      AND status IN ('COLLECTING', 'SUSPENDED', 'READY')
                    ORDER BY updated_at DESC
                    """,
                    user_id, conv_id, subject_id,
                )
            out = []
            for r in rows:
                slots = json.loads(r["slots"]) if isinstance(r["slots"], str) else r["slots"]
                out.append(PendingTask.from_slots_json(
                    r["task_id"], r["user_id"], r["conv_id"], r["subject_id"],
                    r["tool_name"], slots, r["status"], r["version"], r["expires_at"],
                    r["parent_task_id"], r["created_at"], r["updated_at"],
                ))
            return out

    async def get_active_facts(self, user_id: str, subject_id: str, fields: Optional[Sequence[str]] = None) -> List[MemoryFact]:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            if fields is not None:
                rows = await conn.fetch(
                    """
                    SELECT fact_id, user_id, subject_id, field, canonical_key, value, stance, status,
                           is_single_value, version, evidence, source_turn_id, source_received_at,
                           valid_from, valid_to, expires_at, superseded_by, created_at, updated_at
                    FROM memory_facts
                    WHERE user_id = $1 AND subject_id = $2
                      AND status IN ('active', 'needs_confirmation')
                      AND field = ANY($3::text[])
                    ORDER BY updated_at DESC
                    """,
                    user_id, subject_id, list(fields),
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT fact_id, user_id, subject_id, field, canonical_key, value, stance, status,
                           is_single_value, version, evidence, source_turn_id, source_received_at,
                           valid_from, valid_to, expires_at, superseded_by, created_at, updated_at
                    FROM memory_facts
                    WHERE user_id = $1 AND subject_id = $2
                      AND status IN ('active', 'needs_confirmation')
                    ORDER BY updated_at DESC
                    """,
                    user_id, subject_id,
                )
            return [self._row_to_fact(r) for r in rows]

    async def get_latest_metrics(
        self,
        user_id: str,
        subject_id: str,
        metrics: Optional[Sequence[str]] = None,
    ) -> Dict[str, BodyMetricObservation]:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            if metrics is not None:
                rows = await conn.fetch(
                    """
                    SELECT DISTINCT ON (metric)
                           obs_id, user_id, subject_id, conv_id, metric, value, unit,
                           is_estimate, scope, status, evidence, source_turn_id, observed_at, expires_at
                    FROM body_metric_observations
                    WHERE user_id = $1 AND subject_id = $2 AND status = 'active'
                      AND (expires_at IS NULL OR expires_at > NOW())
                      AND metric = ANY($3::text[])
                    ORDER BY metric, observed_at DESC
                    """,
                    user_id, subject_id, list(metrics),
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT DISTINCT ON (metric)
                           obs_id, user_id, subject_id, conv_id, metric, value, unit,
                           is_estimate, scope, status, evidence, source_turn_id, observed_at, expires_at
                    FROM body_metric_observations
                    WHERE user_id = $1 AND subject_id = $2 AND status = 'active'
                      AND (expires_at IS NULL OR expires_at > NOW())
                    ORDER BY metric, observed_at DESC
                    """,
                    user_id, subject_id,
                )
            out: Dict[str, BodyMetricObservation] = {}
            for r in rows:
                val = json.loads(r["value"]) if isinstance(r["value"], str) else r["value"]
                out[r["metric"]] = BodyMetricObservation(
                    obs_id=r["obs_id"], user_id=r["user_id"], subject_id=r["subject_id"],
                    conv_id=r["conv_id"], metric=r["metric"], value=val, unit=r["unit"],
                    is_estimate=bool(r["is_estimate"]), scope=r["scope"], status=r["status"],
                    evidence=r["evidence"], source_turn_id=r["source_turn_id"],
                    observed_at=r["observed_at"], expires_at=r["expires_at"],
                )
            return out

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
        if len(query_embedding) != 1024:
            return []  # 严禁将非 1024 维向量送入 pgvector 比较
        pool = await self._ensure_pool()
        vec_str = _vec_literal(query_embedding)
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT episode_id, user_id, conv_id, subject_scope, source_turn_range,
                       topic, summary, importance, embedding_model, status, created_at,
                       1 - (embedding <=> $2::vector) AS similarity
                FROM episodic_memories
                WHERE user_id = $1 AND subject_scope = 'self' AND status = 'active'
                  AND embedding IS NOT NULL
                  AND ($3::text IS NULL OR conv_id <> $3)
                  AND ($4::text IS NULL OR topic IN ($4, 'general'))
                ORDER BY embedding <=> $2::vector ASC
                LIMIT $5
                """,
                user_id, vec_str, exclude_conv_id, topic, top_k,
            )
            out = []
            for r in rows:
                sim = float(r["similarity"]) if r["similarity"] is not None else 0.0
                if math.isnan(sim) or sim < min_score:
                    continue
                out.append(EpisodicMemory(
                    episode_id=r["episode_id"], user_id=r["user_id"], conv_id=r["conv_id"],
                    subject_scope=r["subject_scope"], source_turn_range=r["source_turn_range"],
                    topic=r["topic"], summary=r["summary"], importance=float(r["importance"]),
                    embedding_model=r["embedding_model"], status=r["status"],
                    created_at=r["created_at"], score=sim,
                ))
            return out

    async def get_receipt(self, user_id: str, conv_id: str, request_id: str) -> Optional[Dict[str, Any]]:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT message, message_hash, response
                FROM request_receipts
                WHERE user_id = $1 AND conv_id = $2 AND request_id = $3 AND expires_at > NOW()
                """,
                user_id, conv_id, request_id,
            )
            if row is None:
                return None
            resp = json.loads(row["response"]) if isinstance(row["response"], str) else row["response"]
            return {"message": row["message"], "message_hash": row["message_hash"], "response": resp}

    async def save_receipt_only(self, user_id: str, conv_id: str, request_id: str, message: str, response: Dict[str, Any]) -> None:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO request_receipts (user_id, conv_id, request_id, message_hash, message, response)
                VALUES ($1, $2, $3, $4, $5, $6::jsonb)
                ON CONFLICT (user_id, conv_id, request_id) DO UPDATE
                SET response = EXCLUDED.response, expires_at = NOW() + INTERVAL '24 hours'
                """,
                user_id, conv_id, request_id,
                hashlib.sha256(message.encode("utf-8")).hexdigest(),
                message, json.dumps(response, ensure_ascii=False),
            )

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
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                # 确保用户设置行存在并以 FOR SHARE 锁校验 memory_epoch 写栅栏
                await conn.execute(
                    "INSERT INTO users_memory_settings (user_id) VALUES ($1) ON CONFLICT (user_id) DO NOTHING",
                    user_id,
                )
                s_row = await conn.fetchrow(
                    "SELECT memory_epoch FROM users_memory_settings WHERE user_id = $1 FOR SHARE",
                    user_id,
                )
                current_epoch = int(s_row["memory_epoch"])

                await conn.execute(
                    """
                    INSERT INTO request_receipts (user_id, conv_id, request_id, message_hash, message, response)
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb)
                    ON CONFLICT (user_id, conv_id, request_id) DO UPDATE
                    SET response = EXCLUDED.response, expires_at = NOW() + INTERVAL '24 hours'
                    """,
                    user_id, conv_id, request_id,
                    hashlib.sha256(message.encode("utf-8")).hexdigest(),
                    message, json.dumps(response, ensure_ascii=False),
                )

                if not commit_memory or response.get("status") == "failed":
                    return expected_version, None, False

                if current_epoch != snapshot_epoch:
                    return expected_version, None, True

                frames_json = json.dumps({k: v.to_dict() for k, v in conversation.subject_frames.items()}, ensure_ascii=False)
                if expected_version == 0:
                    c_row = await conn.fetchrow(
                        """
                        INSERT INTO conversations
                            (conv_id, user_id, version, summary_version, active_subject_id, subject_frames, summarized_upto, last_active_at, updated_at)
                        VALUES ($1, $2, 1, 0, $3, $4::jsonb, $5, NOW(), NOW())
                        ON CONFLICT (conv_id) DO NOTHING
                        RETURNING version
                        """,
                        conv_id, user_id, conversation.active_subject_id, frames_json, conversation.summarized_upto,
                    )
                    if c_row is None:
                        raise ConcurrencyConflictError("conversation already created concurrently")
                    new_version = int(c_row["version"])
                else:
                    c_row = await conn.fetchrow(
                        """
                        UPDATE conversations
                        SET version = version + 1,
                            active_subject_id = $3,
                            subject_frames = $4::jsonb,
                            last_active_at = NOW(),
                            updated_at = NOW()
                        WHERE conv_id = $1 AND user_id = $2 AND version = $5
                        RETURNING version
                        """,
                        conv_id, user_id, conversation.active_subject_id, frames_json, expected_version,
                    )
                    if c_row is None:
                        raise ConcurrencyConflictError(f"conversation version CAS conflict: expected={expected_version}")
                    new_version = int(c_row["version"])

                seq_row = await conn.fetchrow(
                    "SELECT COALESCE(MAX(turn_seq), 0) + 1 AS next_seq FROM conversation_turns WHERE conv_id = $1",
                    conv_id,
                )
                next_seq = int(seq_row["next_seq"])
                turn_id = new_id("trn")
                inv = list(dict.fromkeys(subjects_involved or [subject_id]))
                await conn.execute(
                    """
                    INSERT INTO conversation_turns
                        (turn_id, conv_id, user_id, turn_seq, subject_id, subjects_involved, user_msg, assistant_msg, request_id)
                    VALUES ($1, $2, $3, $4, $5, $6::text[], $7, $8, $9)
                    """,
                    turn_id, conv_id, user_id, next_seq, subject_id, inv,
                    message, str(response.get("response", "")), request_id,
                )

                if write_plan.facts_to_upsert or write_plan.facts_to_supersede or write_plan.facts_to_update_status:
                    # 同一用户的事实变更在事务内按用户级咨询锁串行化（提交/回滚自动释放），
                    # 避免 0 行状态下多会话并发 INSERT 绕过 FOR UPDATE 触发 UniqueViolationError
                    await conn.execute(
                        "SELECT pg_advisory_xact_lock(hashtext('mem_facts:' || $1))",
                        user_id,
                    )

                for old_id, new_fact_id in write_plan.facts_to_supersede:
                    await conn.execute(
                        """
                        UPDATE memory_facts
                        SET status = 'superseded', valid_to = NOW(), superseded_by = $2, updated_at = NOW()
                        WHERE fact_id = $1 AND status = 'active'
                        """,
                        old_id, new_fact_id,
                    )

                for fact_id, new_status, new_ver in write_plan.facts_to_update_status:
                    await conn.execute(
                        """
                        UPDATE memory_facts
                        SET status = $2, version = $3, valid_to = NOW(), updated_at = NOW()
                        WHERE fact_id = $1
                        """,
                        fact_id, new_status.value, new_ver,
                    )

                skipped_fact_ids = set()
                for fact in write_plan.facts_to_upsert:
                    if fact.status == FactStatus.ACTIVE:
                        if fact.is_single_value:
                            newer = await conn.fetchrow(
                                """
                                SELECT fact_id, source_received_at FROM memory_facts
                                WHERE user_id = $1 AND subject_id = $2 AND field = $3 AND status = 'active' AND is_single_value = TRUE
                                FOR UPDATE
                                """,
                                fact.user_id, fact.subject_id, fact.field,
                            )
                        else:
                            newer = await conn.fetchrow(
                                """
                                SELECT fact_id, source_received_at FROM memory_facts
                                WHERE user_id = $1 AND subject_id = $2 AND field = $3 AND canonical_key = $4
                                  AND status = 'active' AND is_single_value = FALSE
                                FOR UPDATE
                                """,
                                fact.user_id, fact.subject_id, fact.field, fact.canonical_key,
                            )
                        if newer is not None:
                            if newer["source_received_at"] > fact.source_received_at:
                                skipped_fact_ids.add(fact.fact_id)
                                continue
                            await conn.execute(
                                "UPDATE memory_facts SET status = 'superseded', valid_to = NOW(), superseded_by = $2, updated_at = NOW() WHERE fact_id = $1",
                                newer["fact_id"], fact.fact_id,
                            )
                    await conn.execute(
                        """
                        INSERT INTO memory_facts
                            (fact_id, user_id, subject_id, field, canonical_key, value, stance, status,
                             is_single_value, version, evidence, source_turn_id, source_received_at,
                             valid_from, expires_at)
                        VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9, $10, $11, $12, $13, $14, $15)
                        """,
                        fact.fact_id, fact.user_id, fact.subject_id, fact.field, fact.canonical_key,
                        json.dumps(fact.value, ensure_ascii=False), fact.stance, fact.status.value,
                        fact.is_single_value, fact.version, fact.evidence, turn_id,
                        fact.source_received_at, fact.valid_from, fact.expires_at,
                    )

                for ev in write_plan.fact_events:
                    if ev.fact_id in skipped_fact_ids:
                        continue
                    await conn.execute(
                        """
                        INSERT INTO fact_events
                            (event_id, fact_id, user_id, action, reason, old_version, new_version, source_turn_id)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                        """,
                        ev.event_id, ev.fact_id, ev.user_id, ev.action, ev.reason,
                        ev.old_version, ev.new_version, turn_id,
                    )

                for obs in write_plan.observations_to_append:
                    await conn.execute(
                        """
                        INSERT INTO body_metric_observations
                            (obs_id, user_id, subject_id, conv_id, metric, value, unit, is_estimate,
                             scope, status, evidence, source_turn_id, observed_at, expires_at)
                        VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9, 'active', $10, $11, $12, $13)
                        """,
                        obs.obs_id, obs.user_id, obs.subject_id, obs.conv_id, obs.metric,
                        json.dumps(obs.value, ensure_ascii=False), obs.unit, obs.is_estimate,
                        obs.scope, obs.evidence, turn_id, obs.observed_at, obs.expires_at,
                    )

                for task in tasks_to_save:
                    await conn.execute(
                        """
                        INSERT INTO task_states
                            (task_id, user_id, conv_id, subject_id, tool_name, slots, status, version, parent_task_id, updated_at, expires_at)
                        VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9, NOW(), $10)
                        ON CONFLICT (task_id) DO UPDATE
                        SET slots = EXCLUDED.slots, status = EXCLUDED.status,
                            version = EXCLUDED.version, updated_at = NOW(), expires_at = EXCLUDED.expires_at
                        """,
                        task.task_id, task.user_id, task.conv_id, task.subject_id, task.tool_name,
                        json.dumps(task.to_slots_json(), ensure_ascii=False), task.status.value,
                        task.version, task.parent_task_id, task.expires_at,
                    )

                for job in outbox_jobs:
                    await conn.execute(
                        """
                        INSERT INTO memory_outbox
                            (event_id, user_id, conv_id, job_type, source_range, dedupe_key, payload, status, epoch)
                        VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, 'pending', $8)
                        ON CONFLICT DO NOTHING
                        """,
                        job.event_id, job.user_id, job.conv_id, job.job_type, job.source_range,
                        job.dedupe_key, json.dumps(job.payload, ensure_ascii=False), current_epoch,
                    )

                turn = TurnRecord(
                    turn_id=turn_id, conv_id=conv_id, user_id=user_id, turn_seq=next_seq,
                    subject_id=subject_id, subjects_involved=inv, user_msg=message,
                    assistant_msg=str(response.get("response", "")), request_id=request_id,
                )
                return new_version, turn, False

    async def claim_outbox_job(self, lease_seconds: int = 60) -> Optional[OutboxJob]:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    """
                    SELECT event_id, user_id, conv_id, job_type, source_range, dedupe_key,
                           payload, status, attempts, max_attempts, next_run_at, lease_until,
                           claim_version, epoch, last_error
                    FROM memory_outbox
                    WHERE (status = 'pending' AND next_run_at <= NOW())
                       OR (status = 'running' AND lease_until <= NOW())
                    ORDER BY next_run_at ASC
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                    """
                )
                if row is None:
                    return None
                updated = await conn.fetchrow(
                    """
                    UPDATE memory_outbox
                    SET status = 'running',
                        claim_version = claim_version + 1,
                        attempts = attempts + 1,
                        lease_until = NOW() + ($2 || ' seconds')::interval,
                        updated_at = NOW()
                    WHERE event_id = $1
                    RETURNING claim_version, attempts, lease_until
                    """,
                    row["event_id"], str(lease_seconds),
                )
                payload = json.loads(row["payload"]) if isinstance(row["payload"], str) else row["payload"]
                return OutboxJob(
                    event_id=row["event_id"], user_id=row["user_id"], conv_id=row["conv_id"],
                    job_type=row["job_type"], source_range=row["source_range"], dedupe_key=row["dedupe_key"],
                    payload=payload or {}, status=OutboxStatus.RUNNING, attempts=int(updated["attempts"]),
                    max_attempts=int(row["max_attempts"]), next_run_at=row["next_run_at"],
                    lease_until=updated["lease_until"], claim_version=int(updated["claim_version"]),
                    epoch=int(row["epoch"]), last_error=row["last_error"],
                )

    async def renew_outbox_lease(self, event_id: str, claim_version: int, lease_seconds: int = 60) -> bool:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            res = await conn.execute(
                """
                UPDATE memory_outbox
                SET lease_until = NOW() + ($3 || ' seconds')::interval, updated_at = NOW()
                WHERE event_id = $1 AND status = 'running' AND claim_version = $2
                """,
                event_id, claim_version, str(lease_seconds),
            )
            return res.endswith("1")

    async def complete_summary_job(
        self,
        *,
        event_id: str,
        claim_version: int,
        expected_epoch: int,
        expected_upto: int,
        summary: ConversationSummary,
    ) -> bool:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                j_row = await conn.fetchrow(
                    "SELECT user_id, conv_id FROM memory_outbox WHERE event_id = $1 AND claim_version = $2 AND status = 'running' FOR UPDATE",
                    event_id, claim_version,
                )
                if j_row is None:
                    return False
                s_row = await conn.fetchrow(
                    "SELECT memory_epoch FROM users_memory_settings WHERE user_id = $1 FOR SHARE",
                    j_row["user_id"],
                )
                if s_row is None or int(s_row["memory_epoch"]) != expected_epoch:
                    await conn.execute(
                        "UPDATE memory_outbox SET status = 'done', last_error = 'fenced_by_memory_epoch', updated_at = NOW() WHERE event_id = $1",
                        event_id,
                    )
                    return False
                c_res = await conn.execute(
                    """
                    UPDATE conversations
                    SET summarized_upto = $3, summary_version = summary_version + 1, updated_at = NOW()
                    WHERE conv_id = $1 AND summarized_upto = $2
                    """,
                    j_row["conv_id"], expected_upto, summary.upto_turn_seq,
                )
                if not c_res.endswith("1"):
                    await conn.execute(
                        "UPDATE memory_outbox SET status = 'done', last_error = 'cursor_cas_mismatch', updated_at = NOW() WHERE event_id = $1",
                        event_id,
                    )
                    return False
                await conn.execute(
                    """
                    INSERT INTO conversation_summaries (conv_id, user_id, upto_turn_seq, incremental_count, content, updated_at)
                    VALUES ($1, $2, $3, $4, $5::jsonb, NOW())
                    ON CONFLICT (conv_id) DO UPDATE
                    SET upto_turn_seq = EXCLUDED.upto_turn_seq,
                        incremental_count = EXCLUDED.incremental_count,
                        content = EXCLUDED.content,
                        updated_at = NOW()
                    """,
                    summary.conv_id, summary.user_id, summary.upto_turn_seq,
                    summary.incremental_count, json.dumps(summary.to_content_dict(), ensure_ascii=False),
                )
                await conn.execute(
                    "UPDATE memory_outbox SET status = 'done', updated_at = NOW() WHERE event_id = $1",
                    event_id,
                )
                return True

    async def complete_episode_job(
        self,
        *,
        event_id: str,
        claim_version: int,
        expected_epoch: int,
        episode: EpisodicMemory,
    ) -> bool:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                j_row = await conn.fetchrow(
                    "SELECT user_id FROM memory_outbox WHERE event_id = $1 AND claim_version = $2 AND status = 'running' FOR UPDATE",
                    event_id, claim_version,
                )
                if j_row is None:
                    return False
                s_row = await conn.fetchrow(
                    "SELECT memory_epoch FROM users_memory_settings WHERE user_id = $1 FOR SHARE",
                    j_row["user_id"],
                )
                if s_row is None or int(s_row["memory_epoch"]) != expected_epoch:
                    await conn.execute(
                        "UPDATE memory_outbox SET status = 'done', last_error = 'fenced_by_memory_epoch', updated_at = NOW() WHERE event_id = $1",
                        event_id,
                    )
                    return False
                vec_str = _vec_literal(episode.embedding if episode.embedding and len(episode.embedding) == 1024 else None)
                await conn.execute(
                    """
                    INSERT INTO episodic_memories
                        (episode_id, user_id, conv_id, subject_scope, source_turn_range,
                         topic, summary, importance, embedding, embedding_model, status)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::vector, $10, 'active')
                    ON CONFLICT (conv_id, source_turn_range, subject_scope) DO NOTHING
                    """,
                    episode.episode_id, episode.user_id, episode.conv_id, episode.subject_scope,
                    episode.source_turn_range, episode.topic, episode.summary, episode.importance,
                    vec_str, episode.embedding_model,
                )
                await conn.execute(
                    "UPDATE memory_outbox SET status = 'done', updated_at = NOW() WHERE event_id = $1",
                    event_id,
                )
                return True

    async def fail_outbox_job(self, event_id: str, claim_version: int, error: str) -> None:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT attempts, max_attempts FROM memory_outbox WHERE event_id = $1 AND claim_version = $2",
                event_id, claim_version,
            )
            if row is None:
                return
            if int(row["attempts"]) >= int(row["max_attempts"]):
                await conn.execute(
                    "UPDATE memory_outbox SET status = 'failed', last_error = $3, updated_at = NOW() WHERE event_id = $1 AND claim_version = $2",
                    event_id, claim_version, error[:500],
                )
            else:
                backoff = min(300, 5 * (2 ** max(0, int(row["attempts"]) - 1)))
                await conn.execute(
                    """
                    UPDATE memory_outbox
                    SET status = 'pending', lease_until = NULL,
                        next_run_at = NOW() + ($3 || ' seconds')::interval,
                        last_error = $4, updated_at = NOW()
                    WHERE event_id = $1 AND claim_version = $2
                    """,
                    event_id, claim_version, str(backoff), error[:500],
                )

    async def mark_outbox_done(self, event_id: str, claim_version: int, note: str = "") -> None:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE memory_outbox
                SET status = 'done', lease_until = NULL, last_error = $3, updated_at = NOW()
                WHERE event_id = $1 AND claim_version = $2
                """,
                event_id, claim_version, note[:500] if note else None,
            )

    async def enqueue_idle_episode_jobs(self, idle_minutes: int = 30) -> int:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT c.conv_id, c.user_id, MIN(t.turn_seq) AS s_seq, MAX(t.turn_seq) AS e_seq,
                       COALESCE(u.memory_epoch, 1) AS epoch
                FROM conversations c
                JOIN conversation_turns t
                  ON t.conv_id = c.conv_id
                 AND t.subject_id = 'self'
                 AND t.subjects_involved = ARRAY['self']::TEXT[]
                LEFT JOIN users_memory_settings u ON u.user_id = c.user_id
                WHERE c.last_active_at <= NOW() - ($1 || ' minutes')::interval
                GROUP BY c.conv_id, c.user_id, u.memory_epoch
                """,
                str(idle_minutes),
            )
            added = 0
            for r in rows:
                src_range = f"{r['s_seq']}-{r['e_seq']}"
                # 包含已软删(status='deleted')的记录：用户已主动删过该区间卡片，不再无限重投
                exists = await conn.fetchval(
                    "SELECT 1 FROM episodic_memories WHERE conv_id = $1 AND source_turn_range = $2 AND subject_scope = 'self'",
                    r["conv_id"], src_range,
                )
                if exists:
                    continue
                dedupe = f"episode:{r['conv_id']}:{src_range}"
                res = await conn.execute(
                    """
                    INSERT INTO memory_outbox (event_id, user_id, conv_id, job_type, source_range, dedupe_key, epoch)
                    VALUES ($1, $2, $3, 'episode', $4, $5, $6)
                    ON CONFLICT DO NOTHING
                    """,
                    new_id("job"), r["user_id"], r["conv_id"], src_range, dedupe, int(r["epoch"]),
                )
                if res.endswith("1"):
                    added += 1
            return added

    async def outbox_backlog_count(self) -> int:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            val = await conn.fetchval("SELECT COUNT(*) FROM memory_outbox WHERE status IN ('pending', 'running')")
            return int(val or 0)

    async def list_user_memory(self, user_id: str) -> Dict[str, Any]:
        settings = await self.get_settings(user_id)
        facts = await self.get_active_facts(user_id, "self")
        metrics = await self.get_latest_metrics(user_id, "self")
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            ep_rows = await conn.fetch(
                """
                SELECT episode_id, conv_id, topic, summary, source_turn_range, created_at
                FROM episodic_memories
                WHERE user_id = $1 AND status = 'active'
                ORDER BY created_at DESC LIMIT 50
                """,
                user_id,
            )
        return {
            "user_id": user_id,
            "settings": settings.to_preferences_dict(),
            "memory_epoch": settings.memory_epoch,
            "facts": [
                {
                    "fact_id": f.fact_id, "subject_id": f.subject_id, "field": f.field,
                    "canonical_key": f.canonical_key, "value": f.value, "stance": f.stance,
                    "status": f.status.value, "evidence": f.evidence,
                    "updated_at": f.updated_at.isoformat(),
                }
                for f in facts
            ],
            "body_metrics": [
                {
                    "obs_id": m.obs_id, "subject_id": m.subject_id, "metric": m.metric,
                    "value": m.value, "unit": m.unit, "observed_at": m.observed_at.isoformat(),
                    "evidence": m.evidence,
                }
                for m in metrics.values()
            ],
            "episodes": [
                {
                    "episode_id": r["episode_id"], "conv_id": r["conv_id"], "topic": r["topic"],
                    "summary": r["summary"], "source_turn_range": r["source_turn_range"],
                    "created_at": r["created_at"].isoformat(),
                }
                for r in ep_rows
            ],
        }

    async def forget(self, user_id: str, *, fact_id: Optional[str] = None, scope: str = "all") -> Dict[str, Any]:
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "INSERT INTO users_memory_settings (user_id) VALUES ($1) ON CONFLICT (user_id) DO NOTHING",
                    user_id,
                )
                row = await conn.fetchrow(
                    """
                    UPDATE users_memory_settings
                    SET memory_epoch = memory_epoch + 1, updated_at = NOW()
                    WHERE user_id = $1
                    RETURNING memory_epoch
                    """,
                    user_id,
                )
                new_epoch = int(row["memory_epoch"])
                conv_rows = await conn.fetch("SELECT conv_id FROM conversations WHERE user_id = $1", user_id)
                affected_convs = [r["conv_id"] for r in conv_rows]
                deleted = {"facts": 0, "body_metrics": 0, "episodes": 0, "conversations": 0, "tasks": 0}

                if fact_id:
                    old_row = await conn.fetchrow(
                        "SELECT version FROM memory_facts WHERE fact_id = $1 AND user_id = $2 AND status <> 'deleted'",
                        fact_id, user_id,
                    )
                    res = await conn.execute(
                        "UPDATE memory_facts SET status = 'deleted', updated_at = NOW() WHERE fact_id = $1 AND user_id = $2 AND status <> 'deleted'",
                        fact_id, user_id,
                    )
                    deleted["facts"] = int(res.split()[-1])
                    if deleted["facts"] > 0 and old_row is not None:
                        old_v = int(old_row["version"])
                        await conn.execute(
                            """
                            INSERT INTO fact_events (event_id, fact_id, user_id, action, reason, old_version, new_version, source_turn_id)
                            VALUES ($1, $2, $3, 'delete', 'user_delete', $4, $5, '')
                            """,
                            new_id("evt"), fact_id, user_id, old_v, old_v + 1,
                        )
                    return {"user_id": user_id, "scope": f"fact:{fact_id}", "memory_epoch": new_epoch,
                            "deleted": deleted, "affected_convs": affected_convs}

                if scope in ("all", "facts"):
                    res = await conn.execute("UPDATE memory_facts SET status = 'deleted', updated_at = NOW() WHERE user_id = $1 AND status <> 'deleted'", user_id)
                    deleted["facts"] = int(res.split()[-1])
                elif scope == "profile":
                    res = await conn.execute(
                        "UPDATE memory_facts SET status = 'deleted', updated_at = NOW() WHERE user_id = $1 AND field <> 'safety_flag' AND status <> 'deleted'",
                        user_id,
                    )
                    deleted["facts"] = int(res.split()[-1])
                elif scope == "health":
                    res = await conn.execute(
                        "UPDATE memory_facts SET status = 'deleted', updated_at = NOW() WHERE user_id = $1 AND field = 'safety_flag' AND status <> 'deleted'",
                        user_id,
                    )
                    deleted["facts"] = int(res.split()[-1])
                if scope in ("all", "body_metrics"):
                    res = await conn.execute("UPDATE body_metric_observations SET status = 'deleted' WHERE user_id = $1 AND status <> 'deleted'", user_id)
                    deleted["body_metrics"] = int(res.split()[-1])
                if scope in ("all", "episodes"):
                    res = await conn.execute("UPDATE episodic_memories SET status = 'deleted' WHERE user_id = $1 AND status <> 'deleted'", user_id)
                    deleted["episodes"] = int(res.split()[-1])
                if scope == "all":
                    res_t = await conn.execute("DELETE FROM task_states WHERE user_id = $1", user_id)
                    res_c = await conn.execute("DELETE FROM conversations WHERE user_id = $1", user_id)
                    await conn.execute("DELETE FROM request_receipts WHERE user_id = $1", user_id)
                    await conn.execute(
                        """
                        UPDATE memory_outbox
                        SET status = 'done', lease_until = NULL, last_error = 'cancelled_by_forget', updated_at = NOW()
                        WHERE user_id = $1 AND status IN ('pending', 'running')
                        """,
                        user_id,
                    )
                    deleted["tasks"] = int(res_t.split()[-1])
                    deleted["conversations"] = int(res_c.split()[-1])
                return {"user_id": user_id, "scope": scope, "memory_epoch": new_epoch,
                        "deleted": deleted, "affected_convs": affected_convs}

    @staticmethod
    def _row_to_turn(r) -> TurnRecord:
        return TurnRecord(
            turn_id=r["turn_id"], conv_id=r["conv_id"], user_id=r["user_id"],
            turn_seq=int(r["turn_seq"]), subject_id=r["subject_id"],
            subjects_involved=list(r["subjects_involved"] or ["self"]),
            user_msg=r["user_msg"], assistant_msg=r["assistant_msg"],
            request_id=r["request_id"], created_at=r["created_at"],
        )

    @staticmethod
    def _row_to_fact(r) -> MemoryFact:
        val = json.loads(r["value"]) if isinstance(r["value"], str) else r["value"]
        return MemoryFact(
            fact_id=r["fact_id"], user_id=r["user_id"], subject_id=r["subject_id"],
            field=r["field"], canonical_key=r["canonical_key"], value=val,
            stance=r["stance"], status=FactStatus(r["status"]),
            is_single_value=bool(r["is_single_value"]), version=int(r["version"]),
            evidence=r["evidence"], source_turn_id=r["source_turn_id"],
            source_received_at=r["source_received_at"], valid_from=r["valid_from"],
            valid_to=r["valid_to"], expires_at=r["expires_at"],
            superseded_by=r["superseded_by"], created_at=r["created_at"], updated_at=r["updated_at"],
        )
