"""容器内运行（Memory V2）：真实 Redis 锁续租与 /chat 串行化回归，不调用真实模型。"""
import asyncio
import os
import uuid
from types import SimpleNamespace

from dotenv import load_dotenv
from redis.asyncio import Redis

import api.main as api
from agents.agent_orchestrator import AgentType, OrchestratorResult
from core.concurrency import redis_lease
from core.intent_recognizer import IntentCategory
from memory.consolidation import MemoryConsolidator
from memory.service import MemoryService
from memory.stores.in_memory import InMemoryMemoryStore
from memory.stores.redis_cache import RedisSessionCacheStore

load_dotenv()


async def main():
    redis = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    store = InMemoryMemoryStore()
    cache = RedisSessionCacheStore(client=redis)
    memory = MemoryService(
        store=store,
        cache=cache,
        consolidator=MemoryConsolidator(client=None, embedder=None),
    )
    user, conv = "regression-" + uuid.uuid4().hex, "request-order"
    lease_key = "regression-lease:" + uuid.uuid4().hex
    try:
        started, finish = asyncio.Event(), asyncio.Event()
        contexts = []

        class Orchestrator:
            def get_tool_trace(self, request_id):
                return None

            async def recognize_intent(self, message, history=None, known_keys_hint="", enable_memory_extraction=False):
                contexts.append((message, history))
                return SimpleNamespace(
                    intent=IntentCategory.FITNESS_GENERAL,
                    intent_group="general",
                    urgency=None,
                    confidence=1.0,
                    entities={},
                    source_scores={},
                    analysis=None,
                )

            async def run(self, req):
                if req.message == "first":
                    started.set()
                    await finish.wait()
                return OrchestratorResult(
                    request_id=uuid.uuid4().hex,
                    response="reply:" + req.message,
                    agent_type=AgentType.GENERAL,
                    intent=req.intent,
                )

        api._memory_v2, api._orchestrator = memory, Orchestrator()
        http_req = SimpleNamespace(state=SimpleNamespace(account=None))
        first = asyncio.create_task(
            api.chat(api.ChatRequest(message="first", user_id=user, conv_id=conv, client_request_id="first"), http_req)
        )
        await started.wait()
        second = asyncio.create_task(
            api.chat(api.ChatRequest(message="second", user_id=user, conv_id=conv, client_request_id="second"), http_req)
        )
        await asyncio.sleep(0.05)
        assert len(contexts) == 1
        finish.set()
        await asyncio.gather(first, second)
        turns = await store.get_turns_after(user, conv, 0)
        assert [(t.user_msg, t.assistant_msg) for t in turns] == [("first", "reply:first"), ("second", "reply:second")]
        assert [m["content"] for m in contexts[1][1]] == ["first", "reply:first"]
        print("PASS: V2 完整 /chat 链路串行化，第二条请求读到第一条回复")
        async with redis_lease(redis, lease_key, lease_s=0.3):
            await asyncio.sleep(0.45)
            assert await redis.exists(lease_key)
        assert not await redis.exists(lease_key)
        print("PASS: 真实 Redis 锁续租及释放")
    finally:
        await cache.invalidate_session_cache(conv, user_id=user)
        await redis.delete(lease_key)
        await memory.close()


if __name__ == "__main__":
    asyncio.run(main())
