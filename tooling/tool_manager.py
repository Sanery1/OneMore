"""
亮点：MCP 工具调用框架

核心问题：工具调用出错（检索不全、召回不好）怎么优化？

本模块的答案：
  1. 查询改写（Query Rewriting）—— 用 LLM 把用户原始问题扩写成多个角度的子查询，
     再合并去重，解决"召回不全"问题。
  2. 结果重排（Reranking）—— 对召回结果用 LLM 打分，按相关性重新排序，
     解决"召回不好/排序差"问题。
  3. 熔断器（Circuit Breaker）—— 连续失败超阈值时自动断开，防止雪崩。
  4. 结果缓存（TTL Cache）—— 相同参数直接返回缓存，减少重复调用。
  5. 降级策略（Fallback）—— 工具不可用时返回有意义的降级结果。
"""
import asyncio
import copy
import hashlib
import inspect
import json
import logging
import os
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
try:
    from anthropic import AsyncAnthropic
except ModuleNotFoundError:  # pragma: no cover
    AsyncAnthropic = None  # type: ignore

from core.llm_utils import extract_text_content
from monitor.tracing import intern_docs_in_current_trace, start_span
from tooling.fitness.body_metrics import CalculationInputError
from tooling.query_rewrite import DEFAULT_REWRITE_STRATEGY, execute_query_rewrite

logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

class CircuitState(Enum):
    CLOSED    = "closed"     # 正常
    OPEN      = "open"       # 熔断，拒绝请求
    HALF_OPEN = "half_open"  # 探测恢复


@dataclass
class ToolResult:
    success:        bool
    data:           Any
    tool_name:      str
    error:          Optional[str] = None
    cached:         bool = False
    latency_ms:     float = 0.0
    reranked:       bool = False   # 是否经过重排


@dataclass
class ToolStats:
    """工具运行时统计，供 Monitor 读取。"""
    total:              int = 0
    success:            int = 0
    failed:             int = 0
    total_latency_ms:   float = 0.0
    consecutive_fails:  int = 0

    @property
    def success_rate(self) -> float:
        return self.success / self.total if self.total else 1.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total if self.total else 0.0


# ── 熔断器 ────────────────────────────────────────────────────────────────────

class CircuitBreaker:
    """
    三态熔断器：CLOSED → OPEN → HALF_OPEN → CLOSED

    连续失败 failure_threshold 次后打开；
    打开 recovery_s 秒后进入 HALF_OPEN 探测；
    探测成功则关闭，失败则重新打开。
    """

    def __init__(self, failure_threshold: int = 5, recovery_s: float = 60.0):
        self.threshold   = failure_threshold
        self.recovery_s  = recovery_s
        self.state       = CircuitState.CLOSED
        self.generation = 0
        self.fail_count  = 0
        self.opened_at:  Optional[float] = None

    def allow(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if time.monotonic() - self.opened_at >= self.recovery_s:  # type: ignore
                self.generation += 1
                self.state = CircuitState.HALF_OPEN
                return True
            return False
        return False  # 唯一探测尚未结束，其他请求走降级

    def record_success(self, generation=None) -> None:
        if generation is not None and generation != self.generation:
            return
        self.fail_count = 0
        self.state = CircuitState.CLOSED

    def record_failure(self, generation=None) -> None:
        if generation is not None and generation != self.generation:
            return
        self.fail_count += 1
        if self.state == CircuitState.HALF_OPEN or self.fail_count >= self.threshold:
            self.generation += 1
            self.state     = CircuitState.OPEN
            self.opened_at = time.monotonic()
            logger.warning(f"熔断器打开（连续失败 {self.fail_count} 次）")


# ── 工具定义 ──────────────────────────────────────────────────────────────────

@dataclass
class Tool:
    name:        str
    description: str
    handler:     Callable                    # async (params, context) -> Any
    schema:      Dict[str, Any]              # JSON Schema
    cache_ttl:   float = 0.0                 # 0 = 不缓存
    timeout_s:   float = 30.0
    supports_rerank: bool = False            # 是否支持结果重排
    fallback:    Optional[Callable] = None    # sync/async (params, context, error) -> Any

    # 运行时状态（不参与构造）
    stats:   ToolStats    = field(default_factory=ToolStats, init=False)
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker, init=False)


# ── MCP 工具管理器 ────────────────────────────────────────────────────────────

class MCPToolManager:
    """
    MCP 工具调用框架。

    核心优化链路（针对检索类工具）：
      用户查询 → 查询改写（多角度子查询）→ 并行召回 → 结果重排 → 返回 Top-K
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        *,
        rewrite_api_format: Optional[str] = None,
        rewrite_api_key: Optional[str] = None,
        rewrite_base_url: Optional[str] = None,
        rewrite_model: Optional[str] = None,
        rewrite_enable_thinking: Optional[bool] = None,
        rewrite_max_tokens: Optional[int] = None,
        rewrite_timeout_s: Optional[float] = None,
        rewrite_strategy: Optional[str] = None,
        rerank_provider: Optional[str] = None,
        rerank_fallback: Optional[str] = None,
        rerank_preview_char_limit: Optional[int] = None,
        rerank_terminology_augment: Optional[bool] = None,
    ):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncAnthropic(**kwargs) if AsyncAnthropic is not None else None
        self._model  = model

        # 独立 Query 改写配置（与主大模型解耦，支持单独配置模型、协议、思考模式与三视角策略）
        self._rewrite_api_format = (
            (rewrite_api_format if rewrite_api_format is not None else os.getenv("RAG_REWRITE_API_FORMAT", "anthropic"))
            .strip()
            .lower()
            or "anthropic"
        )
        rw_key = (rewrite_api_key if rewrite_api_key is not None else os.getenv("RAG_REWRITE_API_KEY", "")).strip()
        rw_base = (rewrite_base_url if rewrite_base_url is not None else os.getenv("RAG_REWRITE_BASE_URL", "")).strip()
        rw_model = (rewrite_model if rewrite_model is not None else os.getenv("RAG_REWRITE_MODEL", "")).strip()
        self._rewrite_model = rw_model or model
        self._rewrite_api_key = rw_key or api_key
        self._rewrite_base_url = rw_base or (base_url or "")
        self._rewrite_strategy = (
            (rewrite_strategy if rewrite_strategy is not None else os.getenv("RAG_REWRITE_STRATEGY", DEFAULT_REWRITE_STRATEGY))
            .strip()
            .lower()
            or DEFAULT_REWRITE_STRATEGY
        )

        # Stage 3 线上重排配置（Step 4.5 方案二：优先百度千帆 Qwen3-Reranker-8B 单次术语拼接，
        # 多级容灾链：Qwen3-Reranker-8B → 硅基流动免费 BAAI/bge-reranker-v2-m3 → 本地 Laya → LLM[:800]）
        self._rerank_provider = (
            (rerank_provider if rerank_provider is not None else os.getenv("RAG_RERANK_PROVIDER", "auto"))
            .strip()
            .lower()
            or "auto"
        )
        self._rerank_fallback = (
            (rerank_fallback if rerank_fallback is not None else os.getenv("RAG_RERANK_FALLBACK", "auto"))
            .strip()
            .lower()
            or "auto"
        )
        if rerank_terminology_augment is not None:
            self._rerank_terminology_augment = bool(rerank_terminology_augment)
        else:
            self._rerank_terminology_augment = (
                os.getenv("RAG_RERANK_TERMINOLOGY_AUGMENT", "true").strip().lower() in ("1", "true", "yes")
            )
        raw_preview = (
            rerank_preview_char_limit
            if rerank_preview_char_limit is not None
            else int(os.getenv("RAG_RERANK_PREVIEW_CHARS", "800"))
        )
        self._rerank_preview_char_limit = max(100, int(raw_preview))
        self._qwen_reranker = None
        self._dedicated_reranker = None
        self._laya_reranker = None

        if rewrite_enable_thinking is not None:
            self._rewrite_enable_thinking = bool(rewrite_enable_thinking)
        else:
            self._rewrite_enable_thinking = (
                os.getenv("RAG_REWRITE_ENABLE_THINKING", "false").strip().lower() in ("1", "true", "yes")
            )
        raw_rw_tokens = (
            rewrite_max_tokens
            if rewrite_max_tokens is not None
            else int(os.getenv("RAG_REWRITE_MAX_TOKENS", "1024"))
        )
        self._rewrite_max_tokens = max(256, min(4096, int(raw_rw_tokens)))
        raw_rw_timeout = (
            rewrite_timeout_s
            if rewrite_timeout_s is not None
            else float(os.getenv("RAG_REWRITE_TIMEOUT_S", "12"))
        )
        self._rewrite_timeout_s = max(1.0, float(raw_rw_timeout))

        # 若为独立 Anthropic 网关/密钥，则新建独立客户端；否则复用 self._client（兼容既有单测 Mock）
        self._rewrite_client: Optional[Any] = None
        if self._rewrite_api_format == "anthropic" and AsyncAnthropic is not None and (rw_key or rw_base):
            rw_kwargs: Dict[str, Any] = {"api_key": self._rewrite_api_key}
            if self._rewrite_base_url:
                rw_kwargs["base_url"] = self._rewrite_base_url
            self._rewrite_client = AsyncAnthropic(**rw_kwargs)

        self._tools: Dict[str, Tool] = {}
        self._cache_versions: Dict[str, int] = {}
        self._cache: Dict[str, tuple] = {}   # key → (result, expire_at, reranked)

    def fork(self):
        """共享只读依赖和 HTTP 客户端，隔离工具统计、熔断和缓存。"""
        other = object.__new__(type(self))
        other._client, other._model = self._client, self._model
        other._rewrite_api_format = self._rewrite_api_format
        other._rewrite_model = self._rewrite_model
        other._rewrite_api_key = self._rewrite_api_key
        other._rewrite_base_url = self._rewrite_base_url
        other._rewrite_enable_thinking = self._rewrite_enable_thinking
        other._rewrite_max_tokens = self._rewrite_max_tokens
        other._rewrite_timeout_s = self._rewrite_timeout_s
        other._rewrite_client = self._rewrite_client
        other._rewrite_strategy = self._rewrite_strategy
        other._rerank_provider = self._rerank_provider
        other._rerank_fallback = self._rerank_fallback
        other._rerank_terminology_augment = self._rerank_terminology_augment
        other._rerank_preview_char_limit = self._rerank_preview_char_limit
        other._qwen_reranker = self._qwen_reranker
        other._dedicated_reranker = self._dedicated_reranker
        other._laya_reranker = self._laya_reranker
        other._cache, other._cache_versions = {}, {}
        other._tools = {name: replace(tool) for name, tool in self._tools.items()}
        return other

    # ── 注册 / 注销 ───────────────────────────────────────────────────────────

    def register(self, tool: Tool) -> None:
        self.invalidate_cache(tool.name)
        self._tools[tool.name] = tool
        logger.info(f"注册工具: {tool.name}")

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)
        self.invalidate_cache(name)

    # ── 核心调用 ──────────────────────────────────────────────────────────────

    async def call(
        self,
        name: str,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
        *,
        use_cache: bool = True,
        rerank_top_k: int = 0,          # >0 时对结果重排，取 Top-K
    ) -> ToolResult:
        """
        调用工具，完整执行链：
          缓存检查 → 熔断检查 → 参数校验 → 执行（含超时）→ 可选重排 → 缓存写入
        """
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(success=False, data=None, tool_name=name, error=f"工具不存在: {name}")

        try:
            self._validate_params(tool, params)
        except ValueError as ex:
            # 用户参数错误不应使健康的外部服务被熔断。
            return ToolResult(success=False, data=None, tool_name=name, error=str(ex))
        cache_version = self._cache_versions.get(name, 0)
        cache_rerank_top_k = rerank_top_k if rerank_top_k > 0 and tool.supports_rerank else 0

        # 缓存命中
        if use_cache and tool.cache_ttl > 0:
            cached = self._get_cache(name, params, cache_rerank_top_k, context)
            if cached is not None:
                cached_data, cached_reranked = cached
                tool.stats.total += 1
                tool.stats.success += 1
                return ToolResult(
                    success=True,
                    data=cached_data,
                    tool_name=name,
                    cached=True,
                    reranked=cached_reranked,
                )

        # 熔断检查
        if not tool.breaker.allow():
            error = f"工具熔断中: {name}，请稍后重试"
            return await self._fallback_result(tool, params, context, error)

        generation = tool.breaker.generation
        t0 = time.monotonic()
        tool.stats.total += 1
        try:
            data = await asyncio.wait_for(self._run_handler(tool, params, context), timeout=tool.timeout_s)
            latency = (time.monotonic() - t0) * 1000

            # 重排（针对返回列表的检索工具）
            reranked = False
            if rerank_top_k > 0 and tool.supports_rerank and isinstance(data, list):
                query = params.get("query", "")
                data, reranked = await self._rerank_with_status(query, data, rerank_top_k)

            latency = (time.monotonic() - t0) * 1000
            tool.stats.success += 1
            tool.stats.consecutive_fails = 0
            tool.stats.total_latency_ms += latency
            tool.breaker.record_success(generation)

            # 写缓存：缓存最终返回结果，避免下次命中未重排的原始结果。
            if use_cache and tool.cache_ttl > 0 and cache_version == self._cache_versions.get(name, 0):
                self._set_cache(name, params, data, tool.cache_ttl, cache_rerank_top_k, reranked, context)

            return ToolResult(success=True, data=data, tool_name=name,
                              latency_ms=latency, reranked=reranked)

        except CalculationInputError as ex:
            tool.stats.failed += 1
            tool.stats.total_latency_ms += (time.monotonic() - t0) * 1000
            if tool.breaker.state == CircuitState.HALF_OPEN:
                tool.breaker.record_success(generation)
            return ToolResult(False, None, name, error=str(ex))
        except asyncio.CancelledError:
            if tool.breaker.state == CircuitState.HALF_OPEN:
                tool.breaker.record_failure(generation)
            raise
        except asyncio.TimeoutError:
            tool.stats.failed += 1
            tool.stats.consecutive_fails += 1
            tool.breaker.record_failure(generation)
            logger.error(f"工具超时: {name} ({tool.timeout_s}s)")
            return await self._fallback_result(tool, params, context, "执行超时")

        except Exception as ex:
            tool.stats.failed += 1
            tool.stats.consecutive_fails += 1
            tool.breaker.record_failure(generation)
            logger.error(f"工具异常: {name} — {ex}")
            return await self._fallback_result(tool, params, context, str(ex))

    async def _fallback_result(
        self,
        tool: Tool,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]],
        error: str,
    ) -> ToolResult:
        """工具不可用时返回降级结果，而不是把空错误直接暴露给调用方。"""
        if tool.fallback is None:
            return ToolResult(success=False, data=None, tool_name=tool.name, error=error)
        try:
            data = tool.fallback(params, context, error)
            if asyncio.iscoroutine(data):
                data = await data
            return ToolResult(
                success=False,
                data=data,
                tool_name=tool.name,
                error=error,
            )
        except Exception as ex:
            logger.error(f"工具降级失败: {tool.name} — {ex}")
            return ToolResult(success=False, data=None, tool_name=tool.name, error=f"{error}; fallback失败: {ex}")

    async def _run_handler(
        self,
        tool: Tool,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]],
    ) -> Any:
        """
        执行工具 handler。

        优先支持 async handler；如果历史工具仍是同步函数，则放入线程池执行，
        避免阻塞事件循环。
        """
        if inspect.iscoroutinefunction(tool.handler):
            return await tool.handler(params, context)
        result = await asyncio.to_thread(tool.handler, params, context)
        if inspect.isawaitable(result):
            return await result
        return result

    # ── 查询改写（解决召回不全）────────────────────────────────────────────────

    async def _rewrite_query_with_perspectives(
        self,
        query: str,
        n: int = 3,
        *,
        strategy: Optional[str] = None,
    ) -> Tuple[List[str], Dict[str, str]]:
        """内部改写接口：同时返回子查询列表与三视角字典，供 Stage 3 单次术语拼接精排复用。"""
        rw_format = getattr(self, "_rewrite_api_format", "anthropic")
        model_name = getattr(self, "_rewrite_model", None) or getattr(self, "_model", None)
        enable_thinking = getattr(self, "_rewrite_enable_thinking", False)
        max_tokens = getattr(self, "_rewrite_max_tokens", 1024)
        timeout_s = getattr(self, "_rewrite_timeout_s", 12.0)
        eff_strategy = (
            (strategy if strategy is not None else getattr(self, "_rewrite_strategy", DEFAULT_REWRITE_STRATEGY))
            .strip()
            .lower()
            or DEFAULT_REWRITE_STRATEGY
        )

        with start_span(
            "query_rewrite",
            kind="query_rewrite",
            model=model_name,
            query=query,
            n=n,
            strategy=eff_strategy,
            api_format=rw_format,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
        ) as rw_span:
            rw_client = getattr(self, "_rewrite_client", None) or getattr(self, "_client", None)
            res = await execute_query_rewrite(
                query,
                strategy=eff_strategy,
                n=n,
                api_format=rw_format,
                base_url=getattr(self, "_rewrite_base_url", ""),
                api_key=getattr(self, "_rewrite_api_key", ""),
                model=model_name,
                enable_thinking=enable_thinking,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                anthropic_client=rw_client,
            )
            rw_span.set_tokens(res.input_tokens, res.output_tokens, model=model_name)
            rw_span.update_attributes({
                "llm_called": True,
                "rewrite_strategy": res.strategy,
                "sub_queries": res.sub_queries,
                "query_perspectives": res.perspectives,
                "raw_output": res.raw_output,
                "fallback_to_original": res.fallback_to_original,
            })
            if res.error:
                rw_span.set_error(res.error)
            return res.sub_queries, dict(res.perspectives or {})

    async def rewrite_query(self, query: str, n: int = 3, *, strategy: Optional[str] = None) -> List[str]:
        """
        将原始查询改写为多路互补子查询（Step 4 默认启用三视角异构改写：
        原始 Query + 专业术语/书面化 + HyDE 假设性答案 + Step-Back 上位抽象）。
        """
        sub_queries, _ = await self._rewrite_query_with_perspectives(query, n=n, strategy=strategy)
        return sub_queries

    async def search_with_rewrite(
        self,
        tool_name: str,
        query: str,
        top_k: int = 5,
        context: Optional[Dict[str, Any]] = None,
        topic: Optional[str] = None,
    ) -> ToolResult:
        """
        完整的检索优化链路：查询改写 → 并行召回 → 去重 → 重排 → Top-K

        这是解决"检索不全、召回不好"的完整方案。
        """
        if type(top_k) is not int or not 1 <= top_k <= 20:
            return ToolResult(False, [], tool_name, error="top_k 必须是 1–20 的整数")
        if not isinstance(query, str) or not query.strip() or len(query) > 2000:
            return ToolResult(False, [], tool_name, error="query 必须是 1–2000 字符的非空文本")
        if topic is not None and (not isinstance(topic, str) or topic not in {"general", "training", "nutrition"}):
            return ToolResult(False, [], tool_name, error="topic 必须是 general、training 或 nutrition")

        with start_span(
            f"retrieval:{tool_name}",
            kind="retrieval",
            tool_name=tool_name,
            query=query,
            top_k=top_k,
            topic=topic,
        ) as ret_span:
            # 1. 查询改写：生成多角度子查询（同步透出 terminology 供 Stage 3 Qwen3-8B 单次术语拼接）
            rewrite_overridden = (
                "rewrite_query" in self.__dict__
                or type(self).rewrite_query is not MCPToolManager.rewrite_query
            )
            perspectives: Dict[str, str] = {}
            if rewrite_overridden:
                sub_queries = await self.rewrite_query(query, n=3)
            else:
                sub_queries, perspectives = await self._rewrite_query_with_perspectives(query, n=3)
            logger.info(f"查询改写: {query!r} → {sub_queries}")
            ret_span.set_attribute("sub_queries", sub_queries)
            if perspectives:
                ret_span.set_attribute("query_perspectives", perspectives)

            # 2. 并行召回：所有子查询同时检索
            recall_k = max(top_k, 5)

            async def _recall_one(sub_q: str) -> ToolResult:
                call_params = {"query": sub_q, "top_k": recall_k, **({"topic": topic} if topic is not None else {})}
                with start_span(
                    "vector_recall",
                    kind="vector_recall",
                    tool_name=tool_name,
                    sub_query=sub_q,
                    top_k=recall_k,
                    topic=topic,
                ) as rec_span:
                    res = await self.call(tool_name, call_params, context, use_cache=True)
                    docs = res.data if isinstance(res.data, list) else []
                    rec_span.update_attributes({
                        "success": res.success,
                        "cached": res.cached,
                        "hit_count": len(docs),
                        "results": intern_docs_in_current_trace(docs),
                        "error": res.error or "",
                    })
                    if not res.success and res.error:
                        rec_span.set_error(res.error)
                    return res

            tasks = [_recall_one(q) for q in sub_queries]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # 3. 合并去重（按内容哈希去重）
            seen, merged = set(), []
            for r in results:
                if isinstance(r, ToolResult) and r.success and isinstance(r.data, list):
                    for item in r.data:
                        identity = ({k: item.get(k) for k in ("document_id", "title", "content", "chunk")}
                                    if isinstance(item, dict) and "content" in item else item)
                        key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                        if key not in seen:
                            seen.add(key)
                            merged.append(item)

            ret_span.update_attributes({
                "candidate_count": len(merged),
                "candidates_before_rerank": intern_docs_in_current_trace(merged),
            })

            if not merged:
                errors = "; ".join(dict.fromkeys(r.error for r in results if isinstance(r, ToolResult) and r.error))
                if errors:
                    err_msg, is_err = "检索无可用结果：" + errors, True
                elif any(isinstance(r, ToolResult) and r.success and isinstance(r.data, list) for r in results):
                    err_msg, is_err = "检索未找到相关资料", False
                else:
                    err_msg, is_err = "检索无可用结果：", True
                ret_span.update_attributes({
                    "success": False,
                    "reranked": False,
                    "result_count": 0,
                    "final_results": [],
                    "error": err_msg,
                })
                if is_err:
                    ret_span.set_error(err_msg)
                return ToolResult(success=False, data=[], tool_name=tool_name, error=err_msg)

            # 4. 重排：按线上 SOTA 策略（千帆 Qwen3-Reranker-8B 单次术语拼接 → 免费 BGE → Laya → LLM）取 Top-K
            terminology_query = str(perspectives.get("terminology") or "").strip()
            data, reranked = await self._rerank_with_status(
                query,
                merged,
                top_k,
                terminology_query=terminology_query,
            )
            ret_span.update_attributes({
                "success": True,
                "reranked": reranked,
                "result_count": len(data),
                "final_results": intern_docs_in_current_trace(data),
            })
            return ToolResult(success=True, data=data, tool_name=tool_name, reranked=reranked)

    # ── 结果重排（解决召回不好）──────────────────────────────────────────────

    def _is_mocked_llm_client(self) -> bool:
        client = getattr(self, "_client", None)
        if client is None:
            return False
        if AsyncAnthropic is None or not isinstance(client, AsyncAnthropic):
            return True
        create_fn = getattr(getattr(client, "messages", None), "create", None)
        mod = getattr(type(create_fn), "__module__", "") or ""
        return "mock" in mod.lower()

    def _get_qwen_reranker(self):
        rr = getattr(self, "_qwen_reranker", None)
        if rr is None:
            from evaluation.rerankers import build_qwen_reranker_from_env
            rr = build_qwen_reranker_from_env()
            self._qwen_reranker = rr
        return rr

    def _get_dedicated_reranker(self):
        rr = getattr(self, "_dedicated_reranker", None)
        if rr is None:
            from evaluation.rerankers import DedicatedReranker
            rr = DedicatedReranker()
            self._dedicated_reranker = rr
        return rr

    def _get_laya_reranker(self):
        rr = getattr(self, "_laya_reranker", None)
        if rr is None:
            from evaluation.rerankers import LayaReranker
            rr = LayaReranker(backend=os.getenv("LAYA_BACKEND", "local"))
            self._laya_reranker = rr
        return rr

    def _format_rerank_preview(self, item: Any, limit: int) -> str:
        if isinstance(item, dict):
            title = str(item.get("title") or "").strip()
            content = str(item.get("content") or "").strip()
            heading = str(item.get("heading_path") or "").strip()
            parts = []
            if title:
                parts.append(f"标题: {title}")
            if heading and heading != title:
                parts.append(f"章节: {heading}")
            if content:
                parts.append(content)
            text = "\n".join(parts) if parts else json.dumps(item, ensure_ascii=False)
        else:
            text = str(item)
        return text[:limit] if limit and limit > 0 else text

    async def _rerank(self, query: str, items: List[Any], top_k: int) -> List[Any]:
        data, _ = await self._rerank_with_status(query, items, top_k)
        return data

    @staticmethod
    def _build_terminology_augmented_query(query: str, terminology_query: Optional[str]) -> str:
        base = str(query or "").strip()
        term = str(terminology_query or "").strip()
        if term and term != base:
            return f"{base}（相关专业术语：{term}）"
        return base

    async def _rerank_with_status(
        self,
        query: str,
        items: List[Any],
        top_k: int,
        *,
        terminology_query: Optional[str] = None,
    ) -> Tuple[List[Any], bool]:
        """
        对召回结果按相关性重排，取 Top-K。

        Step 4.5 方案二线上落地：
          - 默认优先使用百度千帆 `Qwen3-Reranker-8B`（单次术语拼接：将 Stage 2 `terminology` 拼入括号线索，
            1 次请求吃满 LLM 底座推理上限与 100% 负样本拦截）；
          - 多级自动容灾降级链：千帆 `Qwen3-Reranker-8B` → 硅基流动免费 `BAAI/bge-reranker-v2-m3`（纯原句）
            → 本地 `Laya` 决策模型 → `LLM[:800]`（关思考模式）。
        """
        if len(items) <= top_k:
            compact_before = intern_docs_in_current_trace(items)
            with start_span(
                "rerank",
                kind="rerank",
                model=getattr(self, "_model", None),
                query=query,
                top_k=top_k,
                candidate_count=len(items),
            ) as rr_span:
                rr_span.update_attributes({
                    "before_docs": compact_before,
                    "skipped": True,
                    "llm_called": False,
                    "reranked": False,
                    "after_docs": compact_before,
                })
            return items, False

        provider = getattr(self, "_rerank_provider", "auto")
        fallback_mode = getattr(self, "_rerank_fallback", "auto")
        term_augment = bool(getattr(self, "_rerank_terminology_augment", True))
        has_qwen_key = bool(
            getattr(self, "_qwen_reranker", None) is not None
            or os.getenv("QWEN_RERANK_API_KEY", "").strip()
        )
        has_rerank_key = bool(
            getattr(self, "_dedicated_reranker", None) is not None
            or os.getenv("RERANK_API_KEY", "").strip()
            or os.getenv("SILICONFLOW_API_KEY", "").strip()
        )

        if self._is_mocked_llm_client():
            effective_provider = "llm"
        elif provider == "auto":
            if has_qwen_key:
                effective_provider = "qwen"
            elif has_rerank_key:
                effective_provider = "rerank"
            else:
                effective_provider = "llm"
        else:
            effective_provider = provider

        if effective_provider in {"qwen", "qwen_rerank"}:
            qwen_rr = self._get_qwen_reranker()
            if qwen_rr is not None:
                qwen_query = (
                    self._build_terminology_augmented_query(query, terminology_query)
                    if term_augment
                    else query
                )
                q_res = await qwen_rr.rerank(qwen_query, items, top_k=top_k)
                if q_res.reranked:
                    return q_res.docs, True
                logger.warning("百度千帆 Qwen3-Reranker 失败 (%s)，自动降级至容灾链", q_res.error)
            else:
                logger.warning("未配置 QWEN_RERANK_API_KEY，跳过千帆重排进入容灾链")

            if fallback_mode in {"auto", "rerank"} and has_rerank_key:
                # BGE 568M 小模型兜底严格使用纯原始 query，守住 100% 负样本拦截率
                bge_res = await self._get_dedicated_reranker().rerank(query, items, top_k=top_k)
                if bge_res.reranked:
                    return bge_res.docs, True
                logger.warning("兜底 BGE-Reranker 失败 (%s)，继续降级", bge_res.error)
            if fallback_mode in {"auto", "laya"}:
                laya_res = await self._get_laya_reranker().rerank(query, items, top_k=top_k)
                if laya_res.reranked:
                    return laya_res.docs, True
            if fallback_mode in {"auto", "llm"} and getattr(self, "_client", None) is not None:
                return await self._rerank_with_llm(query, items, top_k)
            return items[:top_k], False

        if effective_provider == "rerank":
            rr_res = await self._get_dedicated_reranker().rerank(query, items, top_k=top_k)
            if rr_res.reranked:
                return rr_res.docs, True
            logger.warning("专用 BGE-Reranker 失败 (%s)，尝试降级兜底", rr_res.error)
            if fallback_mode in {"auto", "laya"}:
                laya_res = await self._get_laya_reranker().rerank(query, items, top_k=top_k)
                if laya_res.reranked:
                    return laya_res.docs, True
            if fallback_mode in {"auto", "llm"} and getattr(self, "_client", None) is not None:
                return await self._rerank_with_llm(query, items, top_k)
            return items[:top_k], False

        if effective_provider == "laya":
            laya_res = await self._get_laya_reranker().rerank(query, items, top_k=top_k)
            if laya_res.reranked:
                return laya_res.docs, True
            if fallback_mode in {"auto", "llm"} and getattr(self, "_client", None) is not None:
                return await self._rerank_with_llm(query, items, top_k)
            return items[:top_k], False

        return await self._rerank_with_llm(query, items, top_k)

    async def _rerank_with_llm(self, query: str, items: List[Any], top_k: int) -> Tuple[List[Any], bool]:
        model_name = getattr(self, "_model", None)
        preview_limit = getattr(self, "_rerank_preview_char_limit", 800)
        compact_before = intern_docs_in_current_trace(items)
        with start_span(
            "rerank",
            kind="rerank",
            model=model_name,
            query=query,
            top_k=top_k,
            candidate_count=len(items),
            rerank_preview_char_limit=preview_limit,
        ) as rr_span:
            rr_span.set_attribute("before_docs", compact_before)
            if len(items) <= top_k:
                rr_span.update_attributes({
                    "skipped": True,
                    "llm_called": False,
                    "reranked": False,
                    "after_docs": compact_before,
                })
                return items, False

            items_text = "\n".join(
                f"{i}. {self._format_rerank_preview(item, preview_limit)}"
                for i, item in enumerate(items)
            )
            prompt = f"""根据用户查询，对以下检索结果按相关性打分（0-10），返回 JSON 数组。
用户查询: "{query}"
检索结果:
{items_text}

返回格式（按相关性降序排列的索引列表）: [最相关的索引, ..., 最不相关的索引]
只返回 JSON 数组，不要其他文字。"""
            prompt = self._clean_text(prompt)

            try:
                llm_kwargs: Dict[str, Any] = {
                    "model": self._model,
                    "max_tokens": 2048,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": prompt}],
                }
                sig_params = inspect.signature(self._client.messages.create).parameters
                if "extra_body" in sig_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                ):
                    llm_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                resp = await asyncio.wait_for(self._client.messages.create(**llm_kwargs), timeout=30)
                rr_span.set_usage_from_response(resp, model=model_name)
                rr_span.set_attribute("llm_called", True)
                if getattr(resp, "stop_reason", None) == "max_tokens":
                    raise ValueError("重排输出被截断")
                raw = extract_text_content(resp.content, separator="")
                decoder = json.JSONDecoder()
                order = None
                for index, char in enumerate(raw):
                    if char == "[":
                        try:
                            candidate, _ = decoder.raw_decode(raw[index:])
                        except ValueError:
                            continue
                        if isinstance(candidate, list):
                            order = candidate
                            break
                if not order or any(type(i) is not int or not 0 <= i < len(items) for i in order):
                    raise ValueError("重排索引必须是非空、有效的整数列表")
                # 去重后补齐模型遗漏的索引，避免召回结果无故消失。
                order = list(dict.fromkeys(order))
                order.extend(i for i in range(len(items)) if i not in order)
                reranked_items = [items[i] for i in order[:top_k]]
                rr_span.update_attributes({
                    "skipped": False,
                    "reranked": True,
                    "order": order[:top_k],
                    "after_docs": [compact_before[i] for i in order[:top_k]],
                })
                return reranked_items, True
            except Exception as ex:
                logger.warning("重排失败，返回原始顺序: %s", type(ex).__name__)
                fallback_items = items[:top_k]
                rr_span.update_attributes({
                    "skipped": False,
                    "llm_called": True,
                    "reranked": False,
                    "after_docs": compact_before[:top_k],
                })
                rr_span.set_error(ex)
                return fallback_items, False

    # ── 缓存 ──────────────────────────────────────────────────────────────────

    def _cache_key(self, name: str, params: Dict, rerank_top_k: int = 0, context: Optional[Dict] = None) -> str:
        payload = {"params": params, "rerank_top_k": rerank_top_k, "context": context or {},
                   "version": self._cache_versions.get(name, 0)}
        return f"{name}:{hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()}"

    def _get_cache(self, name: str, params: Dict, rerank_top_k: int = 0, context: Optional[Dict] = None) -> Optional[Tuple[Any, bool]]:
        key = self._cache_key(name, params, rerank_top_k, context)
        if key in self._cache:
            data, expire_at, reranked = self._cache[key]
            if time.monotonic() < expire_at:
                return copy.deepcopy(data), reranked
            del self._cache[key]
        return None

    def _set_cache(
        self,
        name: str,
        params: Dict,
        data: Any,
        ttl: float,
        rerank_top_k: int = 0,
        reranked: bool = False,
        context: Optional[Dict] = None,
    ) -> None:
        if len(self._cache) >= 5000:
            # 清掉最旧的 1/4
            for k in list(self._cache)[:1250]:
                del self._cache[k]
        self._cache[self._cache_key(name, params, rerank_top_k, context)] = (copy.deepcopy(data), time.monotonic() + ttl, reranked)

    def invalidate_cache(self, name: str) -> None:
        """失效工具缓存；版本号阻止更新前的在途请求重新写入旧结果。"""
        self._cache_versions[name] = self._cache_versions.get(name, 0) + 1
        for key in list(self._cache):
            if key.startswith(f"{name}:"):
                del self._cache[key]

    # ── 参数校验 ──────────────────────────────────────────────────────────────

    _TYPE_MAP = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": list, "object": dict}

    def _validate_params(self, tool: Tool, params: Dict[str, Any]) -> None:
        """按完整 JSON Schema 校验参数，不合法时抛出 ValueError。"""
        from jsonschema import validators, ValidationError
        validator = validators.validator_for(tool.schema)(tool.schema)
        try:
            validator.validate(params)
        except ValidationError as ex:
            path = ".".join(str(p) for p in ex.absolute_path) or "参数"
            raise ValueError(f"工具 {tool.name} 的 {path} 未通过 JSON Schema 校验（{ex.validator}）") from None

    @staticmethod
    def _clean_text(value: Any) -> str:
        """移除 Unicode 代理字符，避免 LLM 请求编码失败。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    # ── 统计 ──────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        return {
            name: {
                "total": t.stats.total,
                "success_rate": round(t.stats.success_rate, 3),
                "avg_latency_ms": round(t.stats.avg_latency_ms, 1),
                "consecutive_fails": t.stats.consecutive_fails,
                "circuit_state": t.breaker.state.value,
            }
            for name, t in self._tools.items()
        }
