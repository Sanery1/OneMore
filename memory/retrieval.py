"""MemoryRouter：确定性路由、参数化 SQL 精确查询、pgvector 情景检索、原文回查与 2 秒优雅降级。"""
from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable, Dict, List, Optional, Sequence, Set, Tuple

from core.embeddings import (
    DEFAULT_REMOTE_EMBEDDING_DIM,
    DEFAULT_REMOTE_EMBEDDING_MODEL,
    EmbeddingProvider,
)
from memory.extractors import is_history_query
from memory.models import (
    BodyMetricObservation,
    EpisodicMemory,
    MemoryFact,
    MemorySettings,
    TurnRecord,
)
from memory.policies import (
    ROLE_NEEDS_METRICS,
    ROLE_PROJECTION,
    is_greeting_or_chitchat,
    requires_safety_check,
)
from memory.stores.protocols import MemoryStore

logger = logging.getLogger(__name__)

DEFAULT_READ_TIMEOUT_S = float(os.getenv("MEMORY_READ_TIMEOUT_S", "2.0"))


class EpisodeEmbedder:
    """
    情景记忆向量客户端薄封装：委托 core.embeddings.EmbeddingProvider（默认 1024 维）。
    重要红线：Embedding 失败时返回 None（跳过检索或 Outbox 重试），绝不向 1024 维列写入 256 维本地哈希向量。
    """

    MODEL = DEFAULT_REMOTE_EMBEDDING_MODEL
    DIMS = DEFAULT_REMOTE_EMBEDDING_DIM

    def __init__(
        self,
        *,
        embed_fn: Optional[Callable[[str], Awaitable[Optional[List[float]]]]] = None,
        embedding_provider: Optional[Any] = None,
    ) -> None:
        self._key = (
            os.getenv("RAG_EMBEDDING_API_KEY", "").strip()
            or os.getenv("SILICONFLOW_API_KEY", "").strip()
        )
        self._provider = os.getenv(
            "MEMORY_EMBEDDING_PROVIDER",
            os.getenv("INTENT_EMBEDDING_PROVIDER", "auto"),
        ).strip().lower()
        self._embed_fn = embed_fn
        if embedding_provider is not None:
            self._embedding_provider = embedding_provider
        elif self._provider != "local" and bool(self._key):
            eff_provider = self._provider if self._provider in {"auto", "siliconflow", "openai"} else "auto"
            self._embedding_provider = EmbeddingProvider(
                provider=eff_provider,
                api_key=self._key,
                model=self.MODEL,
                dimension=self.DIMS,
                max_input_chars=2000,
                timeout_s=3.5,
                max_retries=0,
                cooldown_s=45.0,
            )
        else:
            self._embedding_provider = None

    @property
    def enabled(self) -> bool:
        return self._embed_fn is not None or (
            self._embedding_provider is not None and bool(getattr(self._embedding_provider, "is_remote", True))
        )

    async def embed(self, text: str) -> Optional[List[float]]:
        clean = (text or "").strip()
        if not clean or not self.enabled:
            return None
        if self._embed_fn is not None:
            vec = await self._embed_fn(clean)
            return vec if (vec and len(vec) == self.DIMS) else None
        try:
            async with asyncio.timeout(4.0):
                vecs = await self._embedding_provider.embed_texts_async([clean[:2000]])
                if vecs and isinstance(vecs[0], list) and len(vecs[0]) == self.DIMS:
                    return [float(x) for x in vecs[0]]
        except Exception as ex:
            logger.warning("情景记忆 Embedding 失败，本轮跳过向量检索: %s", type(ex).__name__)
        return None


@dataclass
class RetrievalResult:
    facts: List[MemoryFact] = field(default_factory=list)
    metrics: Dict[str, BodyMetricObservation] = field(default_factory=dict)
    episodes: List[EpisodicMemory] = field(default_factory=list)
    recalled_raw_turns: List[TurnRecord] = field(default_factory=list)
    route_decision: Dict[str, Any] = field(default_factory=dict)
    degraded: bool = False
    vector_calls: int = 0


def parse_turn_range(source_turn_range: str) -> Optional[Tuple[int, int]]:
    try:
        parts = str(source_turn_range).split("-")
        if len(parts) == 2:
            return int(parts[0]), int(parts[1])
    except Exception:
        pass
    return None


class MemoryRouter:
    """
    第二阶段读路由器：
      - 根据 意图 + 角色投影表 + 第一段静态校验得到的 update_fields，确定性决定查哪几类数据；
      - 问候/闲聊 0 次长期查询、0 次向量调用；
      - 一次并行 SQL 同时拿齐回答所需事实与待更新旧事实；
      - 读超时 2 秒时纯科普优雅降级。
    """

    def __init__(
        self,
        store: MemoryStore,
        embedder: Optional[EpisodeEmbedder] = None,
        *,
        read_timeout_s: float = DEFAULT_READ_TIMEOUT_S,
    ) -> None:
        self._store = store
        self._embedder = embedder or EpisodeEmbedder()
        self._read_timeout_s = read_timeout_s

    async def route_and_fetch(
        self,
        *,
        user_id: str,
        conv_id: str,
        subject_id: str,
        message: str,
        intent_value: str,
        intent_group: str,
        roles: Sequence[str],
        update_fields: Set[str],
        needs_metrics_from_write: bool = False,
        has_active_task: bool = False,
        allow_long_term_read: bool = True,
        settings: Optional[MemorySettings] = None,
    ) -> RetrievalResult:
        has_candidates = bool(update_fields or needs_metrics_from_write)
        wants_history, wants_detail = is_history_query(message)
        safety_required = requires_safety_check(intent_value, intent_group, message)

        # 问候 / 纯道谢 且无候选改动且非翻旧账 → 零长期记忆查询、零向量调用
        if is_greeting_or_chitchat(intent_value, has_candidates) and not wants_history and not has_active_task:
            return RetrievalResult(
                route_decision={
                    "mode": "skip_chitchat",
                    "fields_fetched": [],
                    "fetch_metrics": False,
                    "fetch_episodes": False,
                    "safety_forced": False,
                    "vector_calls": 0,
                }
            )

        # 确定需要读取的字段并集（回答所需角色字段 ∪ 本轮待更新旧字段）
        role_fields: Set[str] = set()
        role_metrics: Set[str] = set()
        for role in (roles or ["general"]):
            role_fields |= ROLE_PROJECTION.get(role, ROLE_PROJECTION["general"])
            role_metrics |= ROLE_NEEDS_METRICS.get(role, set())

        fields_to_fetch: Set[str] = set(update_fields)
        # 纯常识提问且非翻旧账时，仅强制查安全提醒与待更新字段，不拉全量偏好
        is_pure_knowledge = (
            intent_value in {"fitness_policy"}
            and not has_candidates
            and not has_active_task
            and not wants_history
        )
        if not is_pure_knowledge:
            fields_to_fetch |= role_fields
        if safety_required:
            fields_to_fetch.add("safety_flag")

        fetch_metrics = bool(
            (needs_metrics_from_write or has_active_task or intent_group in {"nutrition", "fitness_general"} or role_metrics)
            and subject_id == "self"
            and allow_long_term_read
        )
        # 账户隐私开关校验：关闭对应开关时不读取跨会话长期数据
        if settings is not None:
            if not settings.profile:
                fields_to_fetch -= {
                    "primary_goal", "equipment", "experience", "location",
                    "diet_preference", "supplement", "general_preference",
                }
            if not settings.health:
                fields_to_fetch.discard("safety_flag")
            if not settings.body_metrics:
                fetch_metrics = False

        # 代问主体不读本人长期档案，也不查本人跨会话情景记忆
        if subject_id != "self":
            fields_to_fetch = set()
            fetch_metrics = False
            wants_history = False

        fetch_episodes = bool(wants_history and subject_id == "self" and allow_long_term_read and self._embedder.enabled)

        decision = {
            "mode": "routed",
            "fields_fetched": sorted(fields_to_fetch),
            "fetch_metrics": fetch_metrics,
            "fetch_episodes": fetch_episodes,
            "wants_raw_detail": wants_detail,
            "safety_forced": safety_required,
            "vector_calls": 0,
        }

        async def _do_fetch() -> RetrievalResult:
            tasks = {}
            if fields_to_fetch:
                tasks["facts"] = asyncio.create_task(
                    self._store.get_active_facts(user_id, subject_id, sorted(fields_to_fetch))
                )
            if fetch_metrics:
                tasks["metrics"] = asyncio.create_task(
                    self._store.get_latest_metrics(user_id, subject_id)
                )
            if fetch_episodes:
                tasks["episodes"] = asyncio.create_task(
                    self._search_episodes_and_raw(
                        user_id=user_id,
                        conv_id=conv_id,
                        message=message,
                        topic=roles[0] if len(roles) == 1 else None,
                        wants_detail=wants_detail,
                        settings=settings,
                    )
                )

            results: Dict[str, Any] = {}
            if tasks:
                gathered = await asyncio.gather(*tasks.values(), return_exceptions=True)
                for key, val in zip(tasks.keys(), gathered):
                    if isinstance(val, Exception):
                        logger.warning("记忆子查询 %s 失败: %s", key, type(val).__name__)
                        raise val
                    results[key] = val

            episodes: List[EpisodicMemory] = []
            raw_turns: List[TurnRecord] = []
            vec_calls = 0
            if "episodes" in results:
                episodes, raw_turns, vec_calls = results["episodes"]
            decision["vector_calls"] = vec_calls
            return RetrievalResult(
                facts=results.get("facts", []),
                metrics=results.get("metrics", {}),
                episodes=episodes,
                recalled_raw_turns=raw_turns,
                route_decision=decision,
                degraded=False,
                vector_calls=vec_calls,
            )

        try:
            return await asyncio.wait_for(_do_fetch(), timeout=self._read_timeout_s)
        except Exception as ex:
            logger.warning("记忆查询超时或异常（已触发优雅降级）: %s", type(ex).__name__)
            decision["degraded"] = True
            decision["error"] = type(ex).__name__
            return RetrievalResult(route_decision=decision, degraded=True)

    async def _search_episodes_and_raw(
        self,
        *,
        user_id: str,
        conv_id: str,
        message: str,
        topic: Optional[str],
        wants_detail: bool,
        settings: Optional[MemorySettings] = None,
    ) -> Tuple[List[EpisodicMemory], List[TurnRecord], int]:
        vec = await self._embedder.embed(message)
        if vec is None:
            return [], [], 0
        episodes = await self._store.search_episodes(
            user_id=user_id,
            query_embedding=vec,
            exclude_conv_id=conv_id,
            topic=topic,
            top_k=3,
            min_score=0.35,
        )
        raw_turns: List[TurnRecord] = []
        if wants_detail and episodes:
            top_ep = episodes[0]
            bounds = parse_turn_range(top_ep.source_turn_range)
            if bounds is not None:
                start_seq, end_seq = bounds
                # 限制单次回查最多 6 轮，防上下文爆炸
                raw_turns = await self._store.get_turns_in_range(
                    user_id, top_ep.conv_id, start_seq, min(end_seq, start_seq + 5)
                )
        if settings is not None and (not settings.health or not settings.body_metrics):
            from memory.consolidation import sanitize_text_by_settings
            for ep in episodes:
                ep.summary = sanitize_text_by_settings(ep.summary, settings)
            for rt in raw_turns:
                rt.user_msg = sanitize_text_by_settings(rt.user_msg, settings)
                rt.assistant_msg = sanitize_text_by_settings(rt.assistant_msg, settings)
        return episodes, raw_turns, 1
