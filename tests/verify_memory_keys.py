"""真实 Redis（Memory V2）：会话缓存键与锁键抗歧义隔离、TTL 保留与脱敏轨迹清理。"""
import asyncio
import os
import uuid

from redis.asyncio import Redis

from memory.stores.redis_cache import RedisSessionCacheStore


async def main():
    client = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    cache = RedisSessionCacheStore(client=client)
    u = "key-test-" + uuid.uuid4().hex
    left_key = cache._session_key("c", u + ":b")
    right_key = cache._session_key("b:c", u)
    left_lock = cache._lock_key(u + ":b", "c")
    right_lock = cache._lock_key(u, "b:c")
    try:
        assert left_key != right_key
        assert left_lock != right_lock
        await cache.set_session_cache("c", {"owner": "left"}, ttl_s=120, user_id=u + ":b")
        await cache.set_session_cache("b:c", {"owner": "right"}, ttl_s=120, user_id=u)
        assert (await cache.get_session_cache("c", user_id=u + ":b")) == {"owner": "left"}
        assert (await cache.get_session_cache("b:c", user_id=u)) == {"owner": "right"}
        assert 0 < await client.ttl(left_key) <= 120
        await cache.invalidate_session_cache("c", user_id=u + ":b")
        assert await cache.get_session_cache("c", user_id=u + ":b") is None
        assert (await cache.get_session_cache("b:c", user_id=u)) == {"owner": "right"}
        print("PASS: V2 session/lock keys isolated without colon ambiguity; TTL and invalidation verified")
    finally:
        await client.delete(left_key, right_key, left_lock, right_lock)
        await cache.close()


if __name__ == "__main__":
    asyncio.run(main())
