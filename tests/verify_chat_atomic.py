"""容器内（Memory V2）：真实 Redis 锁与轨迹 + 原子回执、并发幂等、身份绑定和 401/403 权限校验。"""
import asyncio
import json
import os
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from redis.asyncio import Redis

import api.main as api
from agents.agent_orchestrator import AgentType, OrchestratorResult
from core.intent_recognizer import IntentCategory, UrgencyLevel
from memory.consolidation import MemoryConsolidator
from memory.service import MemoryService
from memory.stores.in_memory import InMemoryMemoryStore
from memory.stores.redis_cache import RedisSessionCacheStore


async def main():
    redis = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    user = "regression-" + uuid.uuid4().hex
    conv = uuid.uuid4().hex
    store = InMemoryMemoryStore()
    cache = RedisSessionCacheStore(client=redis)
    memory = MemoryService(
        store=store,
        cache=cache,
        consolidator=MemoryConsolidator(client=None, embedder=None),
    )
    intent = SimpleNamespace(
        intent=IntentCategory.EXERCISE_TECHNIQUE,
        intent_group="training",
        entities={"exercise_name": ["深蹲"]},
        urgency=UrgencyLevel.MEDIUM,
        confidence=0.9,
        source_scores={},
        analysis=None,
    )
    request_id = uuid.uuid4().hex
    orch = SimpleNamespace(
        recognize_intent=AsyncMock(return_value=intent),
        run=AsyncMock(
            return_value=OrchestratorResult(
                request_id=request_id,
                response="ok",
                agent_type=AgentType.TRAINING,
                intent=intent.intent,
            )
        ),
        get_tool_trace=lambda rid: {
            "request_id": rid,
            "tool_calls": [{"input": {"api_key": "must-remove"}}],
        },
    )
    api._memory_v2, api._orchestrator = memory, orch
    token = "regression-token-with-at-least-24-characters"
    os.environ["ECHOMIND_API_TOKENS"] = json.dumps({token: {"user_id": user, "role": "user"}})
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://localhost") as client:
            assert (await client.get("/trace/tools")).status_code == 401
            headers = {"Authorization": "Bearer " + token}
            assert (await client.get("/trace/tools", headers=headers)).status_code == 403
            body = {"message": "深蹲动作要点", "user_id": "spoofed", "conv_id": conv, "client_request_id": "retry-me"}
            a, b = await asyncio.gather(*(client.post("/chat", json=body, headers=headers) for _ in range(2)))
            assert a.status_code == b.status_code == 200, (a.text, b.text)
            assert a.json() == b.json()
            assert orch.run.await_count == 1
            assert orch.run.call_args.args[0].user_id == user
            turns = await store.get_turns_after(user, conv, 0)
            assert len(turns) == 1 and turns[0].user_msg == "深蹲动作要点" and turns[0].assistant_msg == "ok"
            assert len(await store.get_turns_after("spoofed", conv, 0)) == 0
            trace = await memory.get_trace(request_id)
            assert trace is not None and trace["tool_calls"][0]["input"]["api_key"] == "[REDACTED]"
            body["message"] = "不同消息"
            assert (await client.post("/chat", json=body, headers=headers)).status_code == 409
            print("PASS: V2 atomic turn + receipt; concurrent retry runs once; authenticated identity; 401/403; redacted trace")
    finally:
        await cache.invalidate_session_cache(conv, user_id=user)
        await redis.delete(f"trace:{request_id}")
        await redis.lrem("trace:recent", 0, request_id)
        await memory.close()


if __name__ == "__main__":
    asyncio.run(main())
