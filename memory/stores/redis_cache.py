"""Redis 会话热缓存（Cache-Aside + 版本校对）、会话分布式锁与诊断轨迹存储。"""
from __future__ import annotations

import hashlib
import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import redis.asyncio as redis

from core.concurrency import KeyedLocks, redis_lease
from core.redaction import redact

logger = logging.getLogger(__name__)


class RedisSessionCacheStore:
    """
    Redis 只承担三项职责（不承载唯一记忆副本）：
      1. lock:conv:{sha256(user_id, conv_id)} — 会话排队锁（lease）
      2. cache:session:{conv_id} — 近期对话 + 摘要 + 主体帧 + 轻量对齐小抄（带版本号）
      3. trace:{request_id} / trace:recent — 脱敏诊断轨迹
    """

    def __init__(self, redis_url: str = "redis://localhost:6379/0", *, client=None) -> None:
        self._redis = client if client is not None else redis.from_url(redis_url, decode_responses=True)
        self._locks = KeyedLocks()

    @staticmethod
    def _session_key(conv_id: str, user_id: str = "") -> str:
        raw = json.dumps([user_id, conv_id], ensure_ascii=True) if user_id else conv_id
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"cache:session:{digest}"

    @staticmethod
    def _lock_key(user_id: str, conv_id: str) -> str:
        digest = hashlib.sha256(json.dumps([user_id, conv_id], ensure_ascii=True).encode("utf-8")).hexdigest()
        return f"lock:conv:{digest}"

    async def get_session_cache(self, conv_id: str, *, user_id: str = "") -> Optional[Dict[str, Any]]:
        try:
            raw = await self._redis.get(self._session_key(conv_id, user_id))
            return json.loads(raw) if raw else None
        except Exception as ex:
            logger.warning("读取 Redis 会话缓存失败，将回源 PG: %s", type(ex).__name__)
            return None

    async def set_session_cache(self, conv_id: str, payload: Dict[str, Any], ttl_s: int = 86400, *, user_id: str = "") -> None:
        try:
            await self._redis.setex(self._session_key(conv_id, user_id), ttl_s, json.dumps(payload, ensure_ascii=False))
        except Exception as ex:
            logger.warning("写入 Redis 会话缓存失败: %s", type(ex).__name__)

    async def invalidate_session_cache(self, conv_id: str, *, user_id: str = "") -> None:
        try:
            await self._redis.delete(self._session_key(conv_id, user_id))
        except Exception as ex:
            logger.warning("清理 Redis 会话缓存失败: %s", type(ex).__name__)

    async def save_trace(self, request_id: str, trace: Dict[str, Any], ttl_s: int = 7 * 86400) -> None:
        try:
            encoded = json.dumps(redact(trace), ensure_ascii=False)
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.setex(f"trace:{request_id}", ttl_s, encoded)
                pipe.lpush("trace:recent", request_id)
                pipe.ltrim("trace:recent", 0, 199)
                await pipe.execute()
        except Exception as ex:
            logger.warning("写入诊断轨迹失败: %s", type(ex).__name__)

    async def get_trace(self, request_id: str) -> Optional[Dict[str, Any]]:
        try:
            raw = await self._redis.get(f"trace:{request_id}")
            return json.loads(raw) if raw else None
        except Exception:
            return None

    async def recent_traces(self, limit: int = 20) -> List[Dict[str, Any]]:
        try:
            keys = await self._redis.lrange("trace:recent", 0, max(1, min(limit, 200)) - 1)
            if not keys:
                return []
            rows = await self._redis.mget([f"trace:{k}" for k in keys])
            return [json.loads(r) for r in rows if r]
        except Exception:
            return []

    @asynccontextmanager
    async def conversation_lock(self, user_id: str, conv_id: str):
        digest = hashlib.sha256(json.dumps([user_id, conv_id], ensure_ascii=True).encode("utf-8")).hexdigest()
        async with self._locks.hold(digest):
            async with redis_lease(self._redis, f"lock:conv:{digest}"):
                yield

    async def close(self) -> None:
        await self._redis.aclose()
