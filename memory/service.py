"""MemoryService：EchoMind Memory V2 对外统一门面（prepare / analyze_and_route / compile / commit_turn / forget）。"""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from memory.consolidation import MemoryConsolidator
from memory.context import compile_context_for_role
from memory.extractors import is_numeric_slot_reply
from memory.models import (
    BodyMetricObservation,
    CompiledContext,
    ConversationRecord,
    ConversationSummary,
    KnownKeysCheatSheet,
    MemoryCandidate,
    MemoryFact,
    OutboxJob,
    PendingTask,
    SessionHotState,
    SubjectFrame,
    TurnMemoryBundle,
    TurnRecord,
    new_id,
    utcnow,
)
from memory.policies import (
    active_safety_flags,
    resolve_subject,
)
from memory.retrieval import EpisodeEmbedder, MemoryRouter
from memory.state import (
    BODY_METRIC_TASK_TOOLS,
    advance_pending_tasks,
    ensure_subject_frame,
    expected_body_slots_for_turn,
    finalize_task_after_execution,
    update_focus_stack,
)
from memory.stores.protocols import ConcurrencyConflictError, MemoryStore, SessionCacheStore
from memory.worker import MemoryOutboxWorker
from memory.writer import (
    parse_llm_memory_candidates,
    stage1_static_validate,
    stage2_dynamic_merge,
)

logger = logging.getLogger(__name__)


class MemoryService:
    """
    Domain-aware Memory Engine 统一入口：
      1. conversation(user_id, conv_id) — Redis 会话分布式锁
      2. prepare_turn(user_id, conv_id) — PG 轻量版本校验 + Redis Cache-Aside 热状态加载
      3. process_and_route(...) — 主体裁决 + 两段式 Write-Gate + 参数化 SQL 精确查询 + 任务槽位推进
      4. compile_for_role(bundle, role) — 角色最小权限投影 + 三级水位 Token 预算 + 原生多轮 messages
      5. commit_turn(...) — PG 单事务原子提交（memory_epoch 写栅栏 + CAS + Outbox 小票）+ 刷新 Redis 缓存
      6. list_memory / update_settings / forget — 用户记忆治理 API
    """

    def __init__(
        self,
        store: MemoryStore,
        cache: SessionCacheStore,
        *,
        consolidator: Optional[MemoryConsolidator] = None,
        embedder: Optional[EpisodeEmbedder] = None,
        read_timeout_s: float = 2.0,
        metrics_hook: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> None:
        self.store = store
        self.cache = cache
        self.embedder = embedder or EpisodeEmbedder()
        self.consolidator = consolidator or MemoryConsolidator(embedder=self.embedder)
        self._read_timeout_s = read_timeout_s
        self.router = MemoryRouter(store, embedder=self.embedder, read_timeout_s=read_timeout_s)
        self._metrics_hook = metrics_hook
        self.worker: Optional[MemoryOutboxWorker] = None

    def set_metrics_hook(self, hook: Optional[Callable[[str, Dict[str, Any]], None]]) -> None:
        self._metrics_hook = hook

    def _emit_metric(self, name: str, payload: Dict[str, Any]) -> None:
        if self._metrics_hook is not None:
            try:
                self._metrics_hook(name, payload)
            except Exception:
                pass

    def start_worker(self, *, workers: int = 2) -> MemoryOutboxWorker:
        if self.worker is None:
            self.worker = MemoryOutboxWorker(
                self.store,
                self.cache,
                self.consolidator,
                workers=workers,
            )
        self.worker.start()
        return self.worker

    @asynccontextmanager
    async def conversation(self, user_id: str, conv_id: str):
        async with self.cache.conversation_lock(user_id, conv_id):
            yield

    # ── 幂等回执与轨迹 ────────────────────────────────────────────────────────
    async def get_turn_receipt(self, user_id: str, conv_id: str, request_id: str) -> Optional[Dict[str, Any]]:
        try:
            return await asyncio.wait_for(self.store.get_receipt(user_id, conv_id, request_id), timeout=2.0)
        except Exception as ex:
            logger.warning("读取幂等回执异常: %s", type(ex).__name__)
            return None

    async def save_unsafe_marker(self, user_id: str, conv_id: str, request_id: str, message: str, marker: Dict[str, Any]) -> None:
        await self.store.save_receipt_only(user_id, conv_id, request_id, message, marker)

    async def get_trace(self, request_id: str) -> Optional[Dict[str, Any]]:
        return await self.cache.get_trace(request_id)

    async def recent_traces(self, limit: int = 20) -> List[Dict[str, Any]]:
        return await self.cache.recent_traces(limit)

    # ── 第 1-2 步：轻量版本校验 + Redis Cache-Aside 热状态加载 ────────────────
    async def prepare_turn(self, user_id: str, conv_id: str, *, now: Optional[datetime] = None) -> SessionHotState:
        now = now or utcnow()
        timeout_s = self.router._read_timeout_s
        try:
            conv, settings = await asyncio.wait_for(
                self.store.get_conversation_meta(user_id, conv_id),
                timeout=timeout_s,
            )
        except Exception as ex:
            logger.warning("读取 PG 会话元数据失败，进入降级模式: %s", type(ex).__name__)
            self._emit_metric("degraded", {"stage": "prepare_turn"})
            from memory.models import MemorySettings
            return SessionHotState(
                conversation=ConversationRecord(conv_id=conv_id, user_id=user_id, last_active_at=now),
                settings=MemorySettings(user_id=user_id),
                snapshot_epoch=1,
                request_received_at=now,
                degraded=True,
            )

        cached = await self.cache.get_session_cache(conv_id, user_id=user_id)
        if cached and self._cache_matches(cached, conv, settings):
            recent_turns = [self._dict_to_turn(t) for t in cached.get("recent_turns", [])]
            summary_raw = cached.get("summary")
            summary = (
                ConversationSummary.from_content(
                    conv_id, user_id, summary_raw["upto_turn_seq"],
                    summary_raw["content"], summary_raw.get("incremental_count", 0),
                )
                if summary_raw
                else None
            )
            # 方案 A：用户级小抄不存入单会话缓存，与活跃任务并行从 PG 轻量带出，杜绝跨窗口陈旧
            try:
                active_tasks, cheat_facts = await asyncio.wait_for(
                    asyncio.gather(
                        self.store.get_active_tasks(user_id, conv_id),
                        self.store.get_active_facts(user_id, "self", ["equipment", "general_preference"]),
                    ),
                    timeout=timeout_s,
                )
            except Exception as ex:
                logger.warning("缓存命中后读取活跃任务/小抄超时，进入降级模式: %s", type(ex).__name__)
                self._emit_metric("degraded", {"stage": "prepare_tasks"})
                return SessionHotState(
                    conversation=conv,
                    settings=settings,
                    recent_turns=recent_turns,
                    summary=summary,
                    active_tasks=[],
                    known_keys=KnownKeysCheatSheet(),
                    cache_hit=True,
                    snapshot_epoch=settings.memory_epoch,
                    request_received_at=now,
                    degraded=True,
                )
            known_keys = self._build_known_keys(cheat_facts)
            self._emit_metric("cache", {"hit": True})
            return SessionHotState(
                conversation=conv,
                settings=settings,
                recent_turns=recent_turns,
                summary=summary,
                active_tasks=active_tasks,
                known_keys=known_keys,
                cache_hit=True,
                snapshot_epoch=settings.memory_epoch,
                request_received_at=now,
            )

        # Cache miss 或版本不一致 → 回源 PG 并重建缓存
        self._emit_metric("cache", {"hit": False})
        try:
            recent_turns, summary, active_tasks, known_keys = await asyncio.wait_for(
                self._load_hot_from_pg(user_id, conv),
                timeout=timeout_s,
            )
        except Exception as ex:
            logger.warning("回源 PG 加载热状态失败，进入降级模式: %s", type(ex).__name__)
            self._emit_metric("degraded", {"stage": "prepare_reload"})
            return SessionHotState(
                conversation=conv,
                settings=settings,
                snapshot_epoch=settings.memory_epoch,
                request_received_at=now,
                degraded=True,
            )
        await self._write_session_cache(conv, settings, recent_turns, summary)
        return SessionHotState(
            conversation=conv,
            settings=settings,
            recent_turns=recent_turns,
            summary=summary,
            active_tasks=active_tasks,
            known_keys=known_keys,
            cache_hit=False,
            snapshot_epoch=settings.memory_epoch,
            request_received_at=now,
        )

    async def _load_hot_from_pg(
        self,
        user_id: str,
        conv: ConversationRecord,
    ) -> Tuple[List[TurnRecord], Optional[ConversationSummary], List[PendingTask], KnownKeysCheatSheet]:
        turns_t = self.store.get_turns_after(user_id, conv.conv_id, conv.summarized_upto, limit=50)
        summary_t = self.store.get_summary(user_id, conv.conv_id)
        tasks_t = self.store.get_active_tasks(user_id, conv.conv_id)
        cheat_t = self.store.get_active_facts(user_id, "self", ["equipment", "general_preference"])
        recent_turns, summary, active_tasks, cheat_facts = await asyncio.gather(turns_t, summary_t, tasks_t, cheat_t)
        known_keys = self._build_known_keys(cheat_facts)
        return recent_turns, summary, active_tasks, known_keys

    @staticmethod
    def _build_known_keys(facts: List[MemoryFact]) -> KnownKeysCheatSheet:
        equipment = [
            str(f.value) for f in facts
            if f.field == "equipment" and f.stance in ("owns", "available")
        ]
        prefs = []
        idx = 1
        for f in facts:
            if f.field == "general_preference":
                prefs.append((f"p{idx}", f.fact_id, str(f.value)))
                idx += 1
        return KnownKeysCheatSheet(equipment=list(dict.fromkeys(equipment))[:12], preferences=prefs[:10])

    # ── 第 4-6 步：主体裁决 + 两段式 Write-Gate + 路由查询 + 任务推进 ──────────
    async def process_and_route(
        self,
        *,
        hot: SessionHotState,
        message: str,
        intent_value: str,
        intent_group: str,
        roles: Sequence[str],
        entities: Optional[Dict[str, List[str]]] = None,
        requested_tool: Optional[str] = None,
        subject_hint: Optional[str] = None,
        raw_llm_candidates: Any = None,
        use_rule_profile_fallback: bool = True,
        now: Optional[datetime] = None,
    ) -> TurnMemoryBundle:
        now = now or hot.request_received_at
        user_id = hot.conversation.user_id
        conv_id = hot.conversation.conv_id

        # 1. 主体消解（规则为主 + 模型 subject_hint 为辅 + 当前主体延续）
        numeric_reply = is_numeric_slot_reply(message)
        subj = resolve_subject(
            message,
            hot.conversation,
            active_tasks=hot.active_tasks,
            subject_hint=subject_hint,
            is_numeric_reply=numeric_reply,
            now=now,
        )
        next_turn_seq = (hot.recent_turns[-1].turn_seq + 1) if hot.recent_turns else (hot.conversation.summarized_upto + 1)
        frame = ensure_subject_frame(hot.conversation, subj.subject_id, subj.label, next_turn_seq)
        if entities:
            update_focus_stack(frame, entities)

        # 2. Write-Gate 第一段：容错解析 LLM 候选 + 规则抽取 + 静态安检 + 熔断
        is_multi_subject = subj.reason == "multi_subject"
        expected_slots = (
            set()
            if is_multi_subject
            else expected_body_slots_for_turn(hot.active_tasks, subj.subject_id, requested_tool)
        )
        llm_cands, parse_rejected = parse_llm_memory_candidates(raw_llm_candidates, message, subj.subject_id)
        static_res = stage1_static_validate(
            message=message,
            subject_id=subj.subject_id,
            settings=hot.settings,
            llm_candidates=llm_cands,
            known_keys=hot.known_keys,
            use_rule_profile_fallback=use_rule_profile_fallback,
            expected_metric_slots=expected_slots,
        )
        static_res.rejected = parse_rejected + static_res.rejected

        # 记录被拒原因指标
        for rej in static_res.rejected:
            self._emit_metric("candidate", {"result": "rejected", "reason": rej.get("reason", "unknown")})
        for _ in static_res.valid_candidates:
            self._emit_metric("candidate", {"result": "accepted", "reason": "ok"})

        # 3. Memory Router：一次并行查询（回答所需角色字段 ∪ 待更新旧字段 + 指标 + 按需情景）
        has_open_task = bool(requested_tool or any(t.subject_id == subj.subject_id for t in hot.active_tasks))
        if hot.degraded:
            from memory.retrieval import RetrievalResult
            ret = RetrievalResult(route_decision={"mode": "degraded"}, degraded=True)
        else:
            ret = await self.router.route_and_fetch(
                user_id=user_id,
                conv_id=conv_id,
                subject_id=subj.subject_id,
                message=message,
                intent_value=intent_value,
                intent_group=intent_group,
                roles=roles,
                update_fields=static_res.update_fields,
                needs_metrics_from_write=static_res.needs_metrics,
                has_active_task=has_open_task,
                allow_long_term_read=True,
                settings=hot.settings,
            )
            if ret.degraded:
                self._emit_metric("degraded", {"stage": "route_and_fetch"})

        # 合并当前主体（含本人关闭长期 health 开关时的临时安全记录、以及代问主体）在会话帧内的临时事实
        existing_facts = list(ret.facts)
        if frame.session_facts:
            from memory.models import FactStatus
            existing_keys = {(f.field, f.canonical_key) for f in existing_facts}
            for sf in frame.session_facts:
                if sf.get("action") == "remove":
                    continue
                sf_key = (sf["field"], sf["canonical_key"])
                if sf_key in existing_keys:
                    continue
                raw_status = sf.get("status", FactStatus.ACTIVE.value)
                try:
                    st = FactStatus(raw_status)
                except ValueError:
                    st = FactStatus.ACTIVE
                existing_facts.append(MemoryFact(
                    fact_id=f"sess_{sf['field']}_{sf.get('canonical_key', '')}",
                    user_id=user_id,
                    subject_id=subj.subject_id,
                    field=sf["field"],
                    canonical_key=sf["canonical_key"],
                    value=sf["value"],
                    stance=sf["stance"],
                    status=st,
                    is_single_value=bool(sf.get("is_single_value", False)),
                    evidence=sf.get("evidence", ""),
                ))

        # 4. Write-Gate 第二段：结合旧事实执行动态冲突合并，产出 WritePlan 与本轮临时有效视图
        # 同句多主体（如“我175 70kg，我爸170 80kg”）禁止写入任何长期表，也避免污染会话帧
        write_plan, effective_facts = stage2_dynamic_merge(
            user_id=user_id,
            subject_id=subj.subject_id,
            conv_id=conv_id,
            turn_id="",
            settings=hot.settings,
            static_res=static_res,
            existing_facts=existing_facts,
            received_at=now,
            known_keys=hot.known_keys,
            allow_long_term_write=not is_multi_subject,
        )

        # 合并同会话已记录的临时指标（含代问对象或关闭 body_metrics 开关的本人会话内指标）
        effective_metrics: Dict[str, BodyMetricObservation] = dict(ret.metrics)
        if frame.session_metrics and not is_multi_subject:
            for m_name, info in frame.session_metrics.items():
                if m_name not in effective_metrics:
                    obs_at = (
                        datetime.fromisoformat(info["observed_at"])
                        if info.get("observed_at")
                        else now
                    )
                    effective_metrics[m_name] = BodyMetricObservation(
                        obs_id=f"sess_{subj.subject_id}_{m_name}",
                        user_id=user_id,
                        subject_id=subj.subject_id,
                        conv_id=conv_id,
                        metric=m_name,
                        value=info.get("value"),
                        unit=info.get("unit", ""),
                        scope="session",
                        evidence=info.get("evidence", ""),
                        observed_at=obs_at,
                    )

        # 将本轮新报的身体指标合并进临时视图（保证当轮可见）
        current_metric_values: Dict[str, Tuple[Any, str]] = {}
        for obs in write_plan.observations_to_append:
            effective_metrics[obs.metric] = obs
            current_metric_values[obs.metric] = (obs.value, obs.unit)
        for m_name, info in write_plan.session_only_metrics.items():
            current_metric_values[m_name] = (info["value"], info.get("unit", ""))
            if not is_multi_subject:
                frame.session_metrics[m_name] = info
                effective_metrics[m_name] = BodyMetricObservation(
                    obs_id=f"sess_{subj.subject_id}_{m_name}",
                    user_id=user_id,
                    subject_id=subj.subject_id,
                    conv_id=conv_id,
                    metric=m_name,
                    value=info.get("value"),
                    unit=info.get("unit", ""),
                    scope="session",
                    evidence=info.get("evidence", ""),
                    observed_at=now,
                )
        if write_plan.session_only_facts and not is_multi_subject:
            self._apply_session_facts(frame, write_plan.session_only_facts)

        # 5. 推进 PendingTask 状态机（多主体混句不自动填单主体任务槽位，避免串参）
        if is_multi_subject:
            active_task, tasks_to_save = None, []
        else:
            active_task, tasks_to_save, _ = advance_pending_tasks(
                user_id=user_id,
                conv_id=conv_id,
                subject_id=subj.subject_id,
                message=message,
                existing_tasks=list(hot.active_tasks),
                requested_tool=requested_tool,
                metric_values=current_metric_values,
                historical_metrics=effective_metrics,
                auto_reuse=hot.settings.metric_auto_reuse,
                now=now,
            )

        safety_flags = active_safety_flags(effective_facts, subj.subject_id, now=now)
        if safety_flags:
            self._emit_metric("safety_check", {"outcome": "flag_present"})

        return TurnMemoryBundle(
            hot=hot,
            subject_id=subj.subject_id,
            subject_label=subj.label,
            subject_reason=subj.reason,
            write_plan=write_plan,
            effective_facts=effective_facts,
            effective_safety_flags=safety_flags,
            effective_metrics=effective_metrics,
            episodes=ret.episodes,
            recalled_raw_turns=ret.recalled_raw_turns,
            active_task=active_task,
            tasks_to_save=tasks_to_save,
            route_decision=ret.route_decision,
            degraded=hot.degraded or ret.degraded,
        )

    # ── 第 7 步：按角色编译上下文 ─────────────────────────────────────────────
    async def compile_for_role(self, bundle: TurnMemoryBundle, role: str) -> CompiledContext:
        if role in bundle.compiled_by_role:
            return bundle.compiled_by_role[role]

        hot = bundle.hot
        frame = hot.conversation.subject_frames.get(bundle.subject_id)
        compiled = compile_context_for_role(
            role=role,
            conv_id=hot.conversation.conv_id,
            subject_id=bundle.subject_id,
            subject_label=bundle.subject_label,
            subject_frame=frame,
            recent_turns=hot.recent_turns,
            summary=hot.summary,
            facts=bundle.effective_facts,
            metrics=bundle.effective_metrics,
            episodes=bundle.episodes,
            recalled_raw_turns=bundle.recalled_raw_turns,
            active_task=bundle.active_task,
            auto_reuse_metrics=hot.settings.metric_auto_reuse,
            now=hot.request_received_at,
        )
        # 硬水位直接按完整轮次裁剪保预算并交由后台 Outbox 异步补压，在线热路径不做阻塞式同步 LLM 压缩

        bundle.compiled_by_role[role] = compiled
        self._emit_metric("tokens_injected", {"tokens": compiled.token_estimate, "role": role})
        return compiled

    # ── 第 9 步：PG 单事务提交 + 刷新 Redis 缓存 ─────────────────────────────
    async def commit_turn(
        self,
        *,
        bundle: TurnMemoryBundle,
        request_id: str,
        message: str,
        response: Dict[str, Any],
        tool_traces: Optional[List[Dict[str, Any]]] = None,
        extra_trace: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, bool]:
        hot = bundle.hot
        user_id = hot.conversation.user_id
        conv_id = hot.conversation.conv_id
        failed = response.get("status") == "failed"

        # 依据本轮工具执行结果收口 PendingTask 状态
        if not failed and bundle.active_task is not None:
            finalize_task_after_execution(bundle.active_task, tool_traces or [])
            if bundle.active_task not in bundle.tasks_to_save:
                bundle.tasks_to_save.append(bundle.active_task)

        # 按软水位构造 Outbox 摘要小票
        outbox_jobs: List[OutboxJob] = []
        if not failed:
            for comp in bundle.compiled_by_role.values():
                if comp.outbox_summary_range is not None:
                    s_seq, e_seq = comp.outbox_summary_range
                    src = f"{s_seq}-{e_seq}"
                    outbox_jobs.append(OutboxJob(
                        event_id=new_id("job"),
                        user_id=user_id,
                        conv_id=conv_id,
                        job_type="summarize",
                        source_range=src,
                        dedupe_key=f"summarize:{conv_id}:{src}",
                        epoch=hot.snapshot_epoch,
                    ))
                    break

        subjects_involved = [bundle.subject_id]
        if bundle.subject_reason == "multi_subject":
            subjects_involved = list(dict.fromkeys(["self", bundle.subject_id]))

        commit_error = False
        new_ver = hot.conversation.version
        turn = None
        epoch_fenced = False
        try:
            new_ver, turn, epoch_fenced = await self.store.commit_turn_atomic(
                user_id=user_id,
                conv_id=conv_id,
                request_id=request_id,
                message=message,
                response=response,
                subject_id=bundle.subject_id,
                subjects_involved=subjects_involved,
                conversation=hot.conversation,
                expected_version=hot.conversation.version,
                snapshot_epoch=hot.snapshot_epoch,
                write_plan=bundle.write_plan,
                tasks_to_save=bundle.tasks_to_save,
                outbox_jobs=outbox_jobs,
                commit_memory=not failed and not hot.degraded,
            )
        except Exception as ex:
            if bundle.degraded:
                # 降级模式下数据库不可用：跳过落盘并继续返回可读回复，避免将降级响应打成 500
                logger.warning("降级模式下 PG 提交跳过: %s", type(ex).__name__)
                self._emit_metric("degraded", {"stage": "commit_turn"})
                commit_error = True
            else:
                raise

        # 保存脱敏诊断轨迹（含记忆路由、注入/裁剪 ID 与候选拦截原因）
        trace_payload = dict(extra_trace or {})
        primary_compiled = next(iter(bundle.compiled_by_role.values()), None)
        trace_payload["memory"] = {
            "subject_id": bundle.subject_id,
            "subject_reason": bundle.subject_reason,
            "cache_hit": hot.cache_hit,
            "degraded": bundle.degraded,
            "commit_skipped": commit_error,
            "epoch_fenced": epoch_fenced,
            "route": bundle.route_decision,
            "rejected_candidates": bundle.write_plan.rejected_candidates,
            "facts_written": len(bundle.write_plan.facts_to_upsert),
            "metrics_written": len(bundle.write_plan.observations_to_append),
            "injected_ids": primary_compiled.injected_ids if primary_compiled else [],
            "trimmed_ids": primary_compiled.trimmed_ids if primary_compiled else [],
            "tokens_injected": primary_compiled.token_estimate if primary_compiled else 0,
            "watermark": primary_compiled.watermark_level if primary_compiled else "normal",
        }
        trace_id = response.get("request_id") or request_id
        await self.cache.save_trace(trace_id, trace_payload)

        # PG 提交成功后刷新或失效 Redis 缓存（小抄已解耦至 PG 直查，此处不再额外回查）
        if epoch_fenced:
            await self.cache.invalidate_session_cache(conv_id, user_id=user_id)
        elif not failed and not commit_error and turn is not None:
            hot.conversation.version = new_ver
            updated_turns = list(hot.recent_turns) + [turn]
            await self._write_session_cache(hot.conversation, hot.settings, updated_turns, hot.summary)

        return new_ver, epoch_fenced

    # ── 用户记忆治理 API ──────────────────────────────────────────────────────
    async def list_memory(self, user_id: str) -> Dict[str, Any]:
        return await self.store.list_user_memory(user_id)

    async def update_settings(self, user_id: str, preferences: Dict[str, bool]) -> Dict[str, Any]:
        updated = await self.store.update_settings(user_id, preferences)
        return {"user_id": user_id, "settings": updated.to_preferences_dict(), "memory_epoch": updated.memory_epoch}

    async def forget(self, user_id: str, *, fact_id: Optional[str] = None, scope: str = "all") -> Dict[str, Any]:
        result = await self.store.forget(user_id, fact_id=fact_id, scope=scope)
        for cid in result.get("affected_convs") or []:
            await self.cache.invalidate_session_cache(cid, user_id=user_id)
        return result

    async def close(self) -> None:
        if self.worker is not None:
            await self.worker.close()
        await self.consolidator.close()
        await self.cache.close()
        await self.store.close()

    # ── 会话帧临时事实合并与缓存序列化辅助 ────────────────────────────────────
    @staticmethod
    def _apply_session_facts(frame: SubjectFrame, updates: List[Dict[str, Any]]) -> None:
        """按 (field, canonical_key) 就地覆盖/删除会话内临时事实，避免否认后重复堆积。"""
        current = [dict(sf) for sf in frame.session_facts if sf.get("action") != "remove"]
        for upd in updates:
            action = upd.get("action", "upsert")
            fld = upd.get("field")
            ckey = upd.get("canonical_key")
            if action == "remove":
                current = [sf for sf in current if not (sf.get("field") == fld and sf.get("canonical_key") == ckey)]
                continue
            if upd.get("is_single_value"):
                current = [sf for sf in current if sf.get("field") != fld]
            else:
                current = [sf for sf in current if not (sf.get("field") == fld and sf.get("canonical_key") == ckey)]
            current.append(dict(upd))
        frame.session_facts = current[-20:]

    @staticmethod
    def _cache_matches(cached: Dict[str, Any], conv: ConversationRecord, settings: Any) -> bool:
        return (
            cached.get("version") == conv.version
            and cached.get("summary_version") == conv.summary_version
            and cached.get("memory_epoch") == settings.memory_epoch
            and cached.get("preferences") == settings.to_preferences_dict()
        )

    async def _write_session_cache(
        self,
        conv: ConversationRecord,
        settings: Any,
        recent_turns: List[TurnRecord],
        summary: Optional[ConversationSummary],
    ) -> None:
        payload = {
            "version": conv.version,
            "summary_version": conv.summary_version,
            "memory_epoch": settings.memory_epoch,
            "preferences": settings.to_preferences_dict(),
            "recent_turns": [self._turn_to_dict(t) for t in recent_turns[-30:]],
            "summary": (
                {
                    "upto_turn_seq": summary.upto_turn_seq,
                    "incremental_count": summary.incremental_count,
                    "content": summary.to_content_dict(),
                }
                if summary is not None
                else None
            ),
        }
        await self.cache.set_session_cache(conv.conv_id, payload, user_id=conv.user_id)

    @staticmethod
    def _turn_to_dict(t: TurnRecord) -> Dict[str, Any]:
        return {
            "turn_id": t.turn_id,
            "conv_id": t.conv_id,
            "user_id": t.user_id,
            "turn_seq": t.turn_seq,
            "subject_id": t.subject_id,
            "subjects_involved": list(t.subjects_involved),
            "user_msg": t.user_msg,
            "assistant_msg": t.assistant_msg,
            "request_id": t.request_id,
            "created_at": t.created_at.isoformat(),
        }

    @staticmethod
    def _dict_to_turn(d: Dict[str, Any]) -> TurnRecord:
        return TurnRecord(
            turn_id=d["turn_id"],
            conv_id=d["conv_id"],
            user_id=d["user_id"],
            turn_seq=int(d["turn_seq"]),
            subject_id=d.get("subject_id", "self"),
            subjects_involved=list(d.get("subjects_involved") or ["self"]),
            user_msg=d["user_msg"],
            assistant_msg=d["assistant_msg"],
            request_id=d.get("request_id", ""),
            created_at=datetime.fromisoformat(d["created_at"]) if d.get("created_at") else utcnow(),
        )
