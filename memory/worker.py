"""PostgreSQL Transactional Outbox 后台整理 Worker（租约回收 + 自动续租 + 游标 CAS + epoch 写栅栏）。"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

from memory.consolidation import MemoryConsolidator
from memory.models import OutboxJob
from memory.retrieval import parse_turn_range
from memory.stores.protocols import MemoryStore, SessionCacheStore

logger = logging.getLogger(__name__)


class MemoryOutboxWorker:
    """
    替代易丢任务的进程内 ProfileUpdater：
      - 轮询 PG memory_outbox（同时回收 pending 与 running 已超时租约的任务）；
      - LLM / Embedding 在事务外运行，期间后台协程自动续租；
      - 写回短事务内校验 claim_version + memory_epoch + 摘要游标 CAS；
      - 定期扫描空闲 30 分钟会话并投递跨会话 Episode 任务。
    """

    def __init__(
        self,
        store: MemoryStore,
        cache: SessionCacheStore,
        consolidator: MemoryConsolidator,
        *,
        workers: int = 2,
        poll_interval_s: float = 1.0,
        lease_seconds: int = 60,
        idle_sweep_interval_s: float = 120.0,
        idle_episode_minutes: int = 30,
    ) -> None:
        self._store = store
        self._cache = cache
        self._consolidator = consolidator
        self._worker_count = max(1, workers)
        self._poll_interval_s = poll_interval_s
        self._lease_seconds = lease_seconds
        self._idle_sweep_interval_s = idle_sweep_interval_s
        self._idle_episode_minutes = idle_episode_minutes
        self._tasks: list[asyncio.Task] = []
        self._closed = False
        self.processed_count = 0
        self.failed_count = 0

    def start(self) -> None:
        if self._tasks:
            return
        self._closed = False
        for i in range(self._worker_count):
            self._tasks.append(asyncio.create_task(self._worker_loop(i)))
        self._tasks.append(asyncio.create_task(self._idle_sweep_loop()))
        logger.info("MemoryOutboxWorker 已启动（workers=%d）", self._worker_count)

    async def close(self) -> None:
        self._closed = True
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    async def process_one(self) -> bool:
        """领取并处理单条 Outbox 任务（供测试与后台循环共用）。返回是否领到任务。"""
        job = await self._store.claim_outbox_job(lease_seconds=self._lease_seconds)
        if job is None:
            return False

        renew_task = asyncio.create_task(self._renew_loop(job))
        try:
            await self._execute_job(job)
            self.processed_count += 1
        except Exception as ex:
            self.failed_count += 1
            logger.warning("Outbox 任务 %s (%s) 执行失败: %s", job.event_id, job.job_type, type(ex).__name__)
            await self._store.fail_outbox_job(job.event_id, job.claim_version, str(ex))
        finally:
            renew_task.cancel()
            await asyncio.gather(renew_task, return_exceptions=True)
        return True

    async def drain(self, max_jobs: int = 50) -> int:
        """同步排空当前可领取的 Outbox 任务（用于测试或手动运维）。"""
        count = 0
        while count < max_jobs and await self.process_one():
            count += 1
        return count

    async def _execute_job(self, job: OutboxJob) -> None:
        bounds = parse_turn_range(job.source_range)
        if bounds is None:
            raise ValueError(f"非法 source_range: {job.source_range}")
        start_seq, end_seq = bounds
        settings = await self._store.get_settings(job.user_id)

        if job.job_type == "summarize":
            conv, _ = await self._store.get_conversation_meta(job.user_id, job.conv_id)
            old_summary = await self._store.get_summary(job.user_id, job.conv_id)
            full_rebuild = self._consolidator.needs_full_rebuild(old_summary)
            fetch_start = 1 if full_rebuild else max(start_seq, conv.summarized_upto + 1)
            turns = await self._store.get_turns_in_range(job.user_id, job.conv_id, fetch_start, end_seq)
            if not turns:
                # 目标轮次已被更晚的摘要游标覆盖，直接正常结单而非当作失败重试
                await self._store.mark_outbox_done(job.event_id, job.claim_version, "already_covered_or_empty")
                return
            new_summary = await self._consolidator.summarize_turns(
                user_id=job.user_id,
                conv_id=job.conv_id,
                old_summary=old_summary,
                turns=turns,
                settings=settings,
                full_rebuild=full_rebuild,
            )
            if new_summary is None:
                raise RuntimeError("summary_generation_failed_or_truncated")
            committed = await self._store.complete_summary_job(
                event_id=job.event_id,
                claim_version=job.claim_version,
                expected_epoch=job.epoch,
                expected_upto=conv.summarized_upto,
                summary=new_summary,
            )
            if committed:
                await self._cache.invalidate_session_cache(job.conv_id, user_id=job.user_id)

        elif job.job_type == "episode":
            turns = await self._store.get_turns_in_range(job.user_id, job.conv_id, start_seq, end_seq)
            episode = await self._consolidator.build_episode(
                user_id=job.user_id,
                conv_id=job.conv_id,
                turns=turns,
                settings=settings,
            )
            if episode is None:
                # 全是代问轮次或无有效内容，直接正常结单不重试、不陷入死循环
                await self._store.mark_outbox_done(job.event_id, job.claim_version, "no_self_turns_for_episode")
                return
            await self._store.complete_episode_job(
                event_id=job.event_id,
                claim_version=job.claim_version,
                expected_epoch=job.epoch,
                episode=episode,
            )
        else:
            raise ValueError(f"未知 Outbox 任务类型: {job.job_type}")

    async def _renew_loop(self, job: OutboxJob) -> None:
        interval = max(5.0, self._lease_seconds / 3.0)
        try:
            while True:
                await asyncio.sleep(interval)
                ok = await self._store.renew_outbox_lease(job.event_id, job.claim_version, self._lease_seconds)
                if not ok:
                    return
        except asyncio.CancelledError:
            return

    async def _worker_loop(self, worker_idx: int) -> None:
        while not self._closed:
            try:
                worked = await self.process_one()
                if not worked:
                    await asyncio.sleep(self._poll_interval_s)
            except asyncio.CancelledError:
                return
            except Exception as ex:
                logger.warning("Outbox worker-%d 轮询异常: %s", worker_idx, type(ex).__name__)
                await asyncio.sleep(self._poll_interval_s * 2)

    async def _idle_sweep_loop(self) -> None:
        while not self._closed:
            try:
                await asyncio.sleep(self._idle_sweep_interval_s)
                added = await self._store.enqueue_idle_episode_jobs(self._idle_episode_minutes)
                if added:
                    logger.info("空闲会话扫描入队 %d 条 Episode 任务", added)
            except asyncio.CancelledError:
                return
            except Exception as ex:
                logger.warning("空闲会话扫描异常: %s", type(ex).__name__)
