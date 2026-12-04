"""真实 Redis（Memory V2）：Outbox 并发认领互斥与整理失败时原始对话零丢失回归。

在项目根目录运行：PYTHONPATH=. python tests/verify_memory_concurrency.py
从环境读取 REDIS_URL，仅创建随机测试会话，结束后自动清理。
"""
import asyncio
import os
import types
import uuid
from unittest.mock import AsyncMock

from dotenv import load_dotenv
from redis.asyncio import Redis

from memory.consolidation import MemoryConsolidator
from memory.service import MemoryService
from memory.stores.in_memory import InMemoryMemoryStore
from memory.stores.redis_cache import RedisSessionCacheStore
from memory.worker import MemoryOutboxWorker

load_dotenv()


async def main():
    client = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    store = InMemoryMemoryStore()
    cache = RedisSessionCacheStore(client=client)
    user = "regression-" + uuid.uuid4().hex
    conv = "concurrency"
    started, finish = asyncio.Event(), asyncio.Event()
    llm_calls = 0

    async def generate(**kwargs):
        nonlocal llm_calls
        llm_calls += 1
        started.set()
        await finish.wait()
        return types.SimpleNamespace(content=[{"type": "text", "text": "有效结构化摘要"}], stop_reason="end_turn")

    consolidator = MemoryConsolidator(
        client=types.SimpleNamespace(messages=types.SimpleNamespace(create=generate)),
        model="test",
        embedder=None,
    )
    svc = MemoryService(store=store, cache=cache, consolidator=consolidator)
    worker = MemoryOutboxWorker(store=store, consolidator=consolidator, cache=cache)
    try:
        for i in range(6):
            hot = await svc.prepare_turn(user, conv)
            bundle = await svc.process_and_route(
                hot=hot, message=f"训练消息-{i}", intent_value="training", intent_group="training", roles=["training"]
            )
            await svc.commit_turn(
                bundle=bundle,
                request_id=f"req-{i}",
                message=f"训练消息-{i}",
                response={"response": f"回复-{i}", "status": "success", "request_id": f"req-{i}"},
            )
        # 两个并发 worker 抢占同一 Outbox 摘要任务：最多执行一次，且失败不丢原始轮次
        task_a = asyncio.create_task(worker.run_once())
        await asyncio.wait_for(started.wait(), 2.0)
        task_b = asyncio.create_task(worker.run_once())
        finish.set()
        await asyncio.gather(task_a, task_b)
        assert llm_calls == 1, llm_calls
        assert len(await store.get_turns_after(user, conv, 0)) == 6
        print("PASS: V2 Outbox 并发认领互斥、仅执行一次摘要整理且原始对话完整")

        consolidator._client.messages.create = AsyncMock(side_effect=RuntimeError("model unavailable"))
        for i in range(6, 12):
            hot = await svc.prepare_turn(user, conv)
            bundle = await svc.process_and_route(
                hot=hot, message=f"后续消息-{i}", intent_value="training", intent_group="training", roles=["training"]
            )
            await svc.commit_turn(
                bundle=bundle,
                request_id=f"req-{i}",
                message=f"后续消息-{i}",
                response={"response": f"回复-{i}", "status": "success", "request_id": f"req-{i}"},
            )
        await worker.run_once()
        assert len(await store.get_turns_after(user, conv, 0)) == 12
        print("PASS: V2 摘要模型故障时保留全部 12 轮原始对话")
    finally:
        await cache.invalidate_session_cache(conv, user_id=user)
        await svc.close()


if __name__ == "__main__":
    asyncio.run(main())
