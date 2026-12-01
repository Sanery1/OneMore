"""
RAG Stage 3 可插拔三路重排适配器（Step 2）

支持在同一批 Stage 2 召回候选集上进行三方横向对比选型：
  1. LLMReranker        : 沿用现有自回归大模型重排（默认保留 [:200] 截断作为 Step 2 Before 基线，
                          支持调整 preview_char_limit 供 Step 4 实验 E 做对照）
  2. DedicatedReranker  : 标准 /v1/rerank 专用重排 API（默认硅基流动免费 BAAI/bge-reranker-v2-m3，
                          复用 SILICONFLOW_API_KEY，零新增依赖，支持一键切换 Qwen3-Reranker 等）
  3. JevReranker        : TypeSafe AI 官方直连 System One 分类/决策模型（POST /v1/systemone），
                          默认使用 score（4 档位相关性量表）拉开长文档头部区分度，
                          支持 score | noul | both 模式并记录低分阈值过滤统计。
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import httpx

from core.llm_utils import extract_text_content
from monitor.tracing import extract_usage_tokens, intern_docs_in_current_trace, start_span

logger = logging.getLogger(__name__)


# ── 成本单价默认估算（美元 / 1M tokens，可通过环境变量覆盖）──────────────────────

def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_per_1m: float,
    output_per_1m: float,
) -> float:
    return round(
        (max(0, input_tokens) * input_per_1m + max(0, output_tokens) * output_per_1m) / 1_000_000.0,
        8,
    )


def _doc_to_text(doc: Any, *, max_chars: Optional[int] = None) -> str:
    """将候选文档字典整理为可读文本（title + content），供专用 Rerank / Jev 评估。"""
    if isinstance(doc, dict):
        title = str(doc.get("title") or "").strip()
        content = str(doc.get("content") or "").strip()
        text = f"{title}\n{content}".strip() if title and content else (content or title or json.dumps(doc, ensure_ascii=False))
    else:
        text = str(doc)
    text = text.encode("utf-8", errors="ignore").decode("utf-8")
    if max_chars is not None and max_chars > 0:
        return text[:max_chars]
    return text


def _clone_doc_with_meta(doc: Any, extra_fields: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(doc, dict):
        cloned = copy.deepcopy(doc)
    else:
        cloned = {"content": str(doc)}
    cloned.update(extra_fields)
    return cloned


# ── 统一重排结果结构 ──────────────────────────────────────────────────────────

@dataclass
class RerankResult:
    """单次重排执行的标准化返回结果。"""

    reranker_name: str
    model: str
    docs: List[Dict[str, Any]]
    order: List[int]
    reranked: bool
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    filtered_out: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseReranker(ABC):
    """可插拔重排器基类。"""

    name: str = "base"
    model: str = ""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        top_k: int = 5,
    ) -> RerankResult:
        """对候选文档重排并返回 Top-K 结果。"""

    async def aclose(self) -> None:
        """可选异步资源回收。"""
        return None


# ── 1. 大模型（LLM）重排器 ────────────────────────────────────────────────────

class _HttpxAnthropicMessages:
    def __init__(self, client: "_HttpxAnthropicClient") -> None:
        self._owner = client

    async def create(self, **kwargs: Any) -> Any:
        from types import SimpleNamespace

        base = self._owner.base_url.rstrip("/") or "https://api.anthropic.com"
        url = base if base.endswith("/v1/messages") else f"{base}/v1/messages"
        payload: Dict[str, Any] = {
            "model": kwargs["model"],
            "max_tokens": kwargs.get("max_tokens", 2048),
            "messages": kwargs["messages"],
        }
        if "temperature" in kwargs:
            payload["temperature"] = kwargs["temperature"]
        if isinstance(kwargs.get("extra_body"), dict):
            payload.update(kwargs["extra_body"])

        resp = await self._owner.http.post(
            url,
            headers={
                "x-api-key": self._owner.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        resp.raise_for_status()
        body = resp.json()
        usage = body.get("usage") or {}
        blocks = [
            SimpleNamespace(**b) if isinstance(b, dict) else SimpleNamespace(type="text", text=str(b))
            for b in (body.get("content") or [])
        ]
        return SimpleNamespace(
            content=blocks,
            stop_reason=body.get("stop_reason"),
            usage=SimpleNamespace(
                input_tokens=int(usage.get("input_tokens") or 0),
                output_tokens=int(usage.get("output_tokens") or 0),
            ),
        )


class _HttpxAnthropicClient:
    """无 anthropic SDK 时的轻量 Anthropic HTTP 客户端兜底。"""

    def __init__(self, *, api_key: str, base_url: str = "", timeout_s: float = 30.0) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.http = httpx.AsyncClient(timeout=timeout_s, follow_redirects=True)
        self.messages = _HttpxAnthropicMessages(self)

    async def close(self) -> None:
        await self.http.aclose()


class LLMReranker(BaseReranker):
    """
    自回归大模型列表重排器。

    默认严格保留与 MCPToolManager._rerank_with_status() 一致的 [:200] 截断作为 Before 基线；
    Step 4 实验 E 可通过 `preview_char_limit=800` + `structured_format=True` 直接做对照。
    """

    name = "llm"

    def __init__(
        self,
        *,
        client: Any = None,
        model: Optional[str] = None,
        preview_char_limit: int = 200,
        structured_format: bool = False,
        timeout_s: float = 30.0,
        max_tokens: int = 2048,
        enable_thinking: Optional[bool] = None,
        input_cost_per_1m: Optional[float] = None,
        output_cost_per_1m: Optional[float] = None,
    ):
        self._client = client
        self._owns_client = False
        self.model = model or os.getenv("ANTHROPIC_MODEL") or "claude-sonnet-4-20250514"
        self.preview_char_limit = preview_char_limit
        self.structured_format = structured_format
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        if enable_thinking is not None:
            self.enable_thinking = bool(enable_thinking)
        else:
            self.enable_thinking = os.getenv("RAG_RERANK_ENABLE_THINKING", "false").strip().lower() in (
                "1",
                "true",
                "yes",
            )
        self.input_cost_per_1m = (
            input_cost_per_1m
            if input_cost_per_1m is not None
            else _env_float("EVAL_LLM_INPUT_COST_PER_1M", 0.28)
        )
        self.output_cost_per_1m = (
            output_cost_per_1m
            if output_cost_per_1m is not None
            else _env_float("EVAL_LLM_OUTPUT_COST_PER_1M", 0.42)
        )

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("未配置 ANTHROPIC_API_KEY，无法调用 LLM 重排器")
        base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
        try:
            import anthropic

            kwargs: Dict[str, Any] = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            self._client = anthropic.AsyncAnthropic(**kwargs)
            self._owns_client = True
            return self._client
        except ModuleNotFoundError:
            self._client = _HttpxAnthropicClient(api_key=api_key, base_url=base_url)
            self._owns_client = True
            return self._client

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None and hasattr(self._client, "close"):
            try:
                await self._client.close()
            except Exception:
                pass

    def _format_candidate(self, idx: int, item: Any) -> str:
        if self.structured_format:
            text = _doc_to_text(item, max_chars=self.preview_char_limit)
            return f"{idx}. {text}"
        # 严格对齐 tool_manager.py 现状：json.dumps(...)[:200]
        raw = json.dumps(item, ensure_ascii=False)
        if self.preview_char_limit and self.preview_char_limit > 0:
            raw = raw[: self.preview_char_limit]
        return f"{idx}. {raw}"

    async def rerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        top_k: int = 5,
    ) -> RerankResult:
        items = list(candidates)
        t0 = time.monotonic()
        compact_before = intern_docs_in_current_trace(items)

        with start_span(
            "rerank:llm",
            kind="rerank",
            model=self.model,
            reranker="llm",
            query=query,
            top_k=top_k,
            candidate_count=len(items),
            preview_char_limit=self.preview_char_limit,
        ) as rr_span:
            rr_span.set_attribute("before_docs", compact_before)
            if not items:
                rr_span.update_attributes({"skipped": True, "reranked": False, "after_docs": []})
                return RerankResult(
                    reranker_name=self.name,
                    model=self.model,
                    docs=[],
                    order=[],
                    reranked=False,
                    latency_ms=round((time.monotonic() - t0) * 1000, 2),
                )

            if len(items) == 1:
                out_docs = [_clone_doc_with_meta(items[0], {"rerank_rank": 1, "reranker": self.name})]
                rr_span.update_attributes({"skipped": True, "reranked": False, "after_docs": compact_before})
                return RerankResult(
                    reranker_name=self.name,
                    model=self.model,
                    docs=out_docs,
                    order=[0],
                    reranked=False,
                    latency_ms=round((time.monotonic() - t0) * 1000, 2),
                )

            items_text = "\n".join(self._format_candidate(i, item) for i, item in enumerate(items))
            prompt = (
                f"根据用户查询，对以下检索结果按相关性打分（0-10），返回 JSON 数组。\n"
                f'用户查询: "{query}"\n'
                f"检索结果:\n{items_text}\n\n"
                f"返回格式（按相关性降序排列的索引列表）: [最相关的索引, ..., 最不相关的索引]\n"
                f"只返回 JSON 数组，不要其他文字。"
            )
            prompt = prompt.encode("utf-8", errors="ignore").decode("utf-8")

            in_tok = 0
            out_tok = 0
            try:
                client = self._ensure_client()
                create_kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "max_tokens": self.max_tokens,
                    "messages": [{"role": "user", "content": prompt}],
                }
                sig_params = inspect.signature(client.messages.create).parameters
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                )
                extra_body: Dict[str, Any] = {}
                if "temperature" in sig_params or accepts_var_kw:
                    create_kwargs["temperature"] = 0.0
                elif "extra_body" in sig_params:
                    extra_body["temperature"] = 0.0
                if not self.enable_thinking:
                    extra_body["thinking"] = {"type": "disabled"}
                if extra_body and ("extra_body" in sig_params or accepts_var_kw):
                    create_kwargs["extra_body"] = extra_body

                resp = await asyncio.wait_for(
                    client.messages.create(**create_kwargs),
                    timeout=self.timeout_s,
                )
                in_tok, out_tok = extract_usage_tokens(resp)
                rr_span.set_tokens(in_tok, out_tok, model=self.model)
                if getattr(resp, "stop_reason", None) == "max_tokens":
                    raise ValueError("LLM 重排输出被截断 (max_tokens)")

                raw = extract_text_content(resp.content, separator="")
                decoder = json.JSONDecoder()
                order = None
                for idx, ch in enumerate(raw):
                    if ch == "[":
                        try:
                            parsed, _ = decoder.raw_decode(raw[idx:])
                        except ValueError:
                            continue
                        if isinstance(parsed, list):
                            order = parsed
                            break
                if not order or any(type(i) is not int or not 0 <= i < len(items) for i in order):
                    raise ValueError(f"LLM 重排索引无效: {raw[:120]}")

                order = list(dict.fromkeys(order))
                order.extend(i for i in range(len(items)) if i not in order)
                top_order = order[:top_k]
                out_docs = [
                    _clone_doc_with_meta(
                        items[orig_idx],
                        {
                            "rerank_rank": rank + 1,
                            "rerank_score": round(1.0 - rank / max(len(items), 1), 4),
                            "reranker": self.name,
                        },
                    )
                    for rank, orig_idx in enumerate(top_order)
                ]
                latency_ms = round((time.monotonic() - t0) * 1000, 2)
                cost = _estimate_cost_usd(in_tok, out_tok, self.input_cost_per_1m, self.output_cost_per_1m)
                rr_span.update_attributes({
                    "skipped": False,
                    "reranked": True,
                    "order": top_order,
                    "estimated_cost_usd": cost,
                    "after_docs": [compact_before[i] for i in top_order],
                })
                return RerankResult(
                    reranker_name=self.name,
                    model=self.model,
                    docs=out_docs,
                    order=top_order,
                    reranked=True,
                    latency_ms=latency_ms,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    estimated_cost_usd=cost,
                    extra={"preview_char_limit": self.preview_char_limit},
                )
            except Exception as ex:
                latency_ms = round((time.monotonic() - t0) * 1000, 2)
                logger.warning("LLM 重排失败，降级返回原顺序: %s", ex)
                fallback_order = list(range(min(top_k, len(items))))
                out_docs = [
                    _clone_doc_with_meta(items[i], {"rerank_rank": rank + 1, "reranker": self.name})
                    for rank, i in enumerate(fallback_order)
                ]
                rr_span.update_attributes({
                    "skipped": False,
                    "reranked": False,
                    "after_docs": compact_before[:top_k],
                })
                rr_span.set_error(ex)
                return RerankResult(
                    reranker_name=self.name,
                    model=self.model,
                    docs=out_docs,
                    order=fallback_order,
                    reranked=False,
                    latency_ms=latency_ms,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    estimated_cost_usd=_estimate_cost_usd(
                        in_tok, out_tok, self.input_cost_per_1m, self.output_cost_per_1m
                    ),
                    error=f"{type(ex).__name__}: {ex}",
                )


# ── 2. 专用 Rerank 模型适配器（标准 /v1/rerank 协议）───────────────────────────

class DedicatedReranker(BaseReranker):
    """
    标准 `/v1/rerank` 协议专用重排器。

    默认对接硅基流动免费 `BAAI/bge-reranker-v2-m3`（自动复用 `SILICONFLOW_API_KEY`），
    也可通过环境变量无缝切换到 `Qwen/Qwen3-Reranker-8B`、Jina、Cohere 或阿里云百炼兼容接口。
    """

    name = "rerank"

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        instruction: Optional[str] = None,
        max_doc_chars: Optional[int] = 1600,
        timeout_s: float = 25.0,
        max_retries: int = 2,
        cost_per_1m_tokens: Optional[float] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ):
        raw_base = (base_url or os.getenv("RERANK_BASE_URL") or "https://api.siliconflow.cn/v1").strip().rstrip("/")
        self.endpoint = raw_base if raw_base.endswith("/rerank") else f"{raw_base}/rerank"
        self.api_key = (
            api_key
            if api_key is not None
            else (os.getenv("RERANK_API_KEY", "").strip() or os.getenv("SILICONFLOW_API_KEY", "").strip())
        )
        self.model = (model or os.getenv("RERANK_MODEL") or "BAAI/bge-reranker-v2-m3").strip()
        self.instruction = (
            instruction.strip()
            if instruction is not None
            else os.getenv("RERANK_INSTRUCTION", "").strip()
        )
        self.max_doc_chars = max_doc_chars
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        # 硅基流动标准 BAAI/bge-reranker-v2-m3 免费，默认 0.0
        self.cost_per_1m_tokens = (
            cost_per_1m_tokens
            if cost_per_1m_tokens is not None
            else _env_float("EVAL_RERANK_COST_PER_1M", 0.0)
        )
        self._http_client = http_client
        self._owns_client = http_client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=self.timeout_s)
            self._owns_client = True
        return self._http_client

    async def aclose(self) -> None:
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    @staticmethod
    def _extract_tokens(data: Dict[str, Any]) -> Tuple[int, int]:
        usage = data.get("usage")
        if isinstance(usage, dict):
            in_tok = usage.get("prompt_tokens") or usage.get("input_tokens") or usage.get("total_tokens") or 0
            out_tok = usage.get("completion_tokens") or usage.get("output_tokens") or 0
            return int(in_tok), int(out_tok)
        meta = data.get("meta")
        if isinstance(meta, dict):
            tokens = meta.get("tokens") or meta.get("billed_units") or {}
            if isinstance(tokens, dict):
                in_tok = tokens.get("input_tokens") or tokens.get("search_units") or 0
                out_tok = tokens.get("output_tokens") or 0
                return int(in_tok), int(out_tok)
        return 0, 0

    async def rerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        top_k: int = 5,
    ) -> RerankResult:
        items = list(candidates)
        t0 = time.monotonic()
        compact_before = intern_docs_in_current_trace(items)

        with start_span(
            "rerank:dedicated",
            kind="rerank",
            model=self.model,
            reranker="rerank",
            endpoint=self.endpoint,
            query=query,
            top_k=top_k,
            candidate_count=len(items),
        ) as rr_span:
            rr_span.set_attribute("before_docs", compact_before)
            if not items:
                rr_span.update_attributes({"skipped": True, "reranked": False, "after_docs": []})
                return RerankResult(
                    reranker_name=self.name,
                    model=self.model,
                    docs=[],
                    order=[],
                    reranked=False,
                    latency_ms=round((time.monotonic() - t0) * 1000, 2),
                )

            if not self.api_key:
                err = "未配置 RERANK_API_KEY 或 SILICONFLOW_API_KEY"
                rr_span.set_error(err)
                fallback_order = list(range(min(top_k, len(items))))
                return RerankResult(
                    reranker_name=self.name,
                    model=self.model,
                    docs=[_clone_doc_with_meta(items[i], {"reranker": self.name}) for i in fallback_order],
                    order=fallback_order,
                    reranked=False,
                    latency_ms=round((time.monotonic() - t0) * 1000, 2),
                    error=err,
                )

            documents = [_doc_to_text(doc, max_chars=self.max_doc_chars) for doc in items]
            payload: Dict[str, Any] = {
                "model": self.model,
                "query": query,
                "documents": documents,
                "top_n": min(top_k, len(items)),
                "return_documents": False,
            }
            if self.instruction:
                payload["instruction"] = self.instruction
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }

            last_error: Optional[Exception] = None
            data: Optional[Dict[str, Any]] = None
            client = self._get_client()
            dropped_optional = False
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.post(self.endpoint, headers=headers, json=payload, timeout=self.timeout_s)
                    # 兼容部分严格校验字段的网关（如不支持 return_documents / instruction 时自动剥离重试一次）
                    if resp.status_code == 400 and not dropped_optional and (
                        "instruction" in payload or "return_documents" in payload
                    ):
                        dropped_optional = True
                        payload = {
                            "model": self.model,
                            "query": query,
                            "documents": documents,
                            "top_n": min(top_k, len(items)),
                        }
                        continue
                    if resp.status_code in {408, 429, 500, 502, 503, 504} and attempt < self.max_retries:
                        await asyncio.sleep(0.5 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except (httpx.TimeoutException, httpx.TransportError) as ex:
                    last_error = ex
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.5 * (attempt + 1))
                        continue
                except httpx.HTTPStatusError as ex:
                    detail = ex.response.text[:240].strip() if ex.response is not None else ""
                    last_error = RuntimeError(f"HTTP {ex.response.status_code}: {detail}" if detail else str(ex))
                    break
                except Exception as ex:
                    last_error = ex
                    break

            if data is None:
                latency_ms = round((time.monotonic() - t0) * 1000, 2)
                err_msg = f"{type(last_error).__name__}: {last_error}" if last_error else "未知错误"
                logger.warning("专用 Rerank 调用失败，降级返回原顺序: %s", err_msg)
                rr_span.set_error(err_msg)
                fallback_order = list(range(min(top_k, len(items))))
                return RerankResult(
                    reranker_name=self.name,
                    model=self.model,
                    docs=[_clone_doc_with_meta(items[i], {"reranker": self.name}) for i in fallback_order],
                    order=fallback_order,
                    reranked=False,
                    latency_ms=latency_ms,
                    error=err_msg,
                )

            raw_results = data.get("results") or []
            parsed_pairs: List[Tuple[int, float]] = []
            seen_idx = set()
            for row in raw_results:
                if not isinstance(row, dict):
                    continue
                idx = row.get("index")
                score = row.get("relevance_score", row.get("score"))
                if isinstance(idx, int) and 0 <= idx < len(items) and idx not in seen_idx:
                    try:
                        score_val = float(score)
                    except (TypeError, ValueError):
                        score_val = 0.0
                    seen_idx.add(idx)
                    parsed_pairs.append((idx, score_val))

            if not parsed_pairs:
                latency_ms = round((time.monotonic() - t0) * 1000, 2)
                err_msg = "专用 Rerank 返回空的 results 列表"
                rr_span.set_error(err_msg)
                fallback_order = list(range(min(top_k, len(items))))
                return RerankResult(
                    reranker_name=self.name,
                    model=self.model,
                    docs=[_clone_doc_with_meta(items[i], {"reranker": self.name}) for i in fallback_order],
                    order=fallback_order,
                    reranked=False,
                    latency_ms=latency_ms,
                    error=err_msg,
                )

            # 按 relevance_score 降序，同分保留原索引次序
            parsed_pairs.sort(key=lambda pair: (-pair[1], pair[0]))
            top_pairs = parsed_pairs[:top_k]
            top_order = [idx for idx, _ in top_pairs]
            scores_by_idx = {str(idx): round(score, 6) for idx, score in parsed_pairs}
            out_docs = [
                _clone_doc_with_meta(
                    items[idx],
                    {
                        "rerank_rank": rank + 1,
                        "rerank_score": round(score, 6),
                        "reranker": self.name,
                    },
                )
                for rank, (idx, score) in enumerate(top_pairs)
            ]

            in_tok, out_tok = self._extract_tokens(data)
            if in_tok == 0:
                # 部分免费接口不返回 token 统计时按字符数做粗略参考估算（仅用于成本透明展示）
                in_tok = max(1, (len(query) + sum(len(d) for d in documents)) // 2)
            cost = _estimate_cost_usd(in_tok, out_tok, self.cost_per_1m_tokens, 0.0)
            latency_ms = round((time.monotonic() - t0) * 1000, 2)

            rr_span.set_tokens(in_tok, out_tok, model=self.model)
            rr_span.update_attributes({
                "skipped": False,
                "reranked": True,
                "order": top_order,
                "scores_by_idx": scores_by_idx,
                "estimated_cost_usd": cost,
                "after_docs": [compact_before[i] for i in top_order],
            })
            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=out_docs,
                order=top_order,
                reranked=True,
                latency_ms=latency_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=cost,
                extra={"scores_by_idx": scores_by_idx},
            )


# ── 3. TypeSafe AI Jev 分类/决策模型重排器 ─────────────────────────────────────

DEFAULT_JEV_SCORE_CRITERIA = [
    "完全无关：片段未涉及该问题主题，无法提供任何帮助",
    "仅关键词沾边：提到相似词汇但未回答核心问题",
    "部分相关：提供背景或部分要点，但未完整直接回答",
    "直接准确回答：包含回答该用户问题所需的核心依据",
]


class JevReranker(BaseReranker):
    """
    TypeSafe AI Jev（System One 分类/决策模型）官方直连重排器。

    调用 `POST {TYPESAFE_BASE_URL}/v1/systemone`，通过 `asyncio.Semaphore` 并发评估每个候选片段：
      - mode="score"（默认）：4 档位有序量表输出概率加权连续分，适合长文档拉开头部分辨率
      - mode="noul"        ：二元校准概率（0~1），最适合无覆盖负样本的低分阈值过滤
      - mode="both"        ：单次请求同时返回 score（用于排序）+ noul（用于负样本过滤分析）
    """

    name = "jev"

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        mode: Optional[str] = None,
        concurrency: Optional[int] = None,
        filter_threshold: float = 0.2,
        apply_filter: bool = False,
        max_doc_chars: Optional[int] = 2000,
        timeout_s: float = 20.0,
        max_retries: int = 2,
        input_cost_per_1m: Optional[float] = None,
        http_client: Optional[httpx.AsyncClient] = None,
        criteria: Optional[List[str]] = None,
    ):
        raw_base = (base_url or os.getenv("TYPESAFE_BASE_URL") or "https://api.typesafe.ai").strip().rstrip("/")
        if raw_base.endswith("/v1/systemone"):
            self.endpoint = raw_base
        elif raw_base.endswith("/v1"):
            self.endpoint = f"{raw_base}/systemone"
        else:
            self.endpoint = f"{raw_base}/v1/systemone"

        self.api_key = api_key if api_key is not None else os.getenv("TYPESAFE_API_KEY", "").strip()
        self.model = (model or os.getenv("TYPESAFE_DEFAULT_MODEL") or "jev-latest").strip()
        resolved_mode = (mode or os.getenv("JEV_MODE") or "score").strip().lower()
        if resolved_mode not in {"score", "noul", "both"}:
            raise ValueError(f"JEV_MODE 必须是 score、noul 或 both，当前为: {resolved_mode}")
        self.mode = resolved_mode
        self.concurrency = max(1, int(concurrency if concurrency is not None else os.getenv("JEV_CONCURRENCY", "8")))
        self.filter_threshold = filter_threshold
        self.apply_filter = apply_filter
        self.max_doc_chars = max_doc_chars
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        # Jev 按 input_tokens 计费，output 几乎免费（参考官价 ~$0.05/1M input，可用环境变量覆盖）
        self.input_cost_per_1m = (
            input_cost_per_1m
            if input_cost_per_1m is not None
            else _env_float("EVAL_JEV_INPUT_COST_PER_1M", 0.05)
        )
        self._http_client = http_client
        self._owns_client = http_client is None
        self.criteria = list(criteria) if criteria else list(DEFAULT_JEV_SCORE_CRITERIA)

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=self.timeout_s)
            self._owns_client = True
        return self._http_client

    async def aclose(self) -> None:
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    def _build_questions(self) -> Dict[str, Any]:
        # 遵循 Laya 官方 presets 规范：英文指令 + 反引号精确引用 state 字段名，显著提升校准对比度
        score_q = {
            "type": "score",
            "instructions": "How relevant is `passage` for directly answering `query`?",
            "criteria": self.criteria,
        }
        noul_q = {
            "type": "noul",
            "instructions": "Does `passage` contain the direct answer to `query`?",
            "criteria": {
                "false": "unrelated or only mentions similar keywords without answering `query`",
                "true": "directly explains or answers `query`",
            },
        }
        if self.mode == "score":
            return {"relevance": score_q}
        if self.mode == "noul":
            return {"is_relevant": noul_q}
        return {"relevance": score_q, "is_relevant": noul_q}

    @staticmethod
    def _extract_numeric(answer_obj: Any, primary_key: str) -> Optional[float]:
        if isinstance(answer_obj, (int, float)) and not isinstance(answer_obj, bool):
            return float(answer_obj)
        if isinstance(answer_obj, dict):
            for key in (primary_key, "value", "probability", "score", "noul"):
                val = answer_obj.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return float(val)
        return None

    async def _score_one(
        self,
        sem: asyncio.Semaphore,
        idx: int,
        query: str,
        doc: Dict[str, Any],
        questions: Dict[str, Any],
    ) -> Dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        title = str(doc.get("title") or "").strip() if isinstance(doc, dict) else ""
        passage = _doc_to_text(doc, max_chars=self.max_doc_chars)
        payload = {
            "model": self.model,
            "state": {
                "query": query,
                "title": title,
                "passage": passage,
            },
            "questions": questions,
        }
        client = self._get_client()
        async with sem:
            last_error: Optional[Exception] = None
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.post(self.endpoint, headers=headers, json=payload, timeout=self.timeout_s)
                    if resp.status_code in {408, 429, 500, 502, 503, 504, 529} and attempt < self.max_retries:
                        await asyncio.sleep(0.4 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    answers = data.get("answers") or {}
                    score_val = self._extract_numeric(answers.get("relevance"), "score")
                    noul_val = self._extract_numeric(answers.get("is_relevant"), "noul")
                    in_tok, out_tok = extract_usage_tokens(data)
                    primary = score_val if self.mode in {"score", "both"} else noul_val
                    if primary is None:
                        raise ValueError(f"Jev 响应缺少有效分数字段: {answers}")
                    return {
                        "idx": idx,
                        "ok": True,
                        "primary": float(primary),
                        "score": score_val,
                        "noul": noul_val,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "error": None,
                    }
                except (httpx.TimeoutException, httpx.TransportError) as ex:
                    last_error = ex
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.4 * (attempt + 1))
                        continue
                except httpx.HTTPStatusError as ex:
                    detail = ex.response.text[:240].strip() if ex.response is not None else ""
                    last_error = RuntimeError(f"HTTP {ex.response.status_code}: {detail}" if detail else str(ex))
                    break
                except Exception as ex:
                    last_error = ex
                    break
            return {
                "idx": idx,
                "ok": False,
                "primary": None,
                "score": None,
                "noul": None,
                "input_tokens": 0,
                "output_tokens": 0,
                "error": f"{type(last_error).__name__}: {last_error}" if last_error else "未知错误",
            }

    async def rerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        top_k: int = 5,
    ) -> RerankResult:
        items = list(candidates)
        t0 = time.monotonic()
        compact_before = intern_docs_in_current_trace(items)

        with start_span(
            "rerank:jev",
            kind="rerank",
            model=self.model,
            reranker="jev",
            jev_mode=self.mode,
            endpoint=self.endpoint,
            query=query,
            top_k=top_k,
            candidate_count=len(items),
        ) as rr_span:
            rr_span.set_attribute("before_docs", compact_before)
            if not items:
                rr_span.update_attributes({"skipped": True, "reranked": False, "after_docs": []})
                return RerankResult(
                    reranker_name=self.name,
                    model=self.model,
                    docs=[],
                    order=[],
                    reranked=False,
                    latency_ms=round((time.monotonic() - t0) * 1000, 2),
                    extra={"mode": self.mode},
                )

            if not self.api_key:
                err = "未配置 TYPESAFE_API_KEY"
                rr_span.set_error(err)
                fallback_order = list(range(min(top_k, len(items))))
                return RerankResult(
                    reranker_name=self.name,
                    model=self.model,
                    docs=[_clone_doc_with_meta(items[i], {"reranker": self.name}) for i in fallback_order],
                    order=fallback_order,
                    reranked=False,
                    latency_ms=round((time.monotonic() - t0) * 1000, 2),
                    error=err,
                    extra={"mode": self.mode},
                )

            questions = self._build_questions()
            sem = asyncio.Semaphore(self.concurrency)
            rows = await asyncio.gather(
                *(self._score_one(sem, idx, query, doc, questions) for idx, doc in enumerate(items))
            )

            ok_rows = [r for r in rows if r["ok"]]
            failed_rows = [r for r in rows if not r["ok"]]
            in_tok = sum(r["input_tokens"] for r in rows)
            out_tok = sum(r["output_tokens"] for r in rows)
            cost = _estimate_cost_usd(in_tok, out_tok, self.input_cost_per_1m, 0.0)
            latency_ms = round((time.monotonic() - t0) * 1000, 2)

            if not ok_rows:
                err_msg = failed_rows[0]["error"] if failed_rows else "Jev 全部候选评估失败"
                logger.warning("Jev 重排失败，降级返回原顺序: %s", err_msg)
                rr_span.set_error(err_msg)
                fallback_order = list(range(min(top_k, len(items))))
                return RerankResult(
                    reranker_name=self.name,
                    model=self.model,
                    docs=[_clone_doc_with_meta(items[i], {"reranker": self.name}) for i in fallback_order],
                    order=fallback_order,
                    reranked=False,
                    latency_ms=latency_ms,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    estimated_cost_usd=cost,
                    error=err_msg,
                    extra={"mode": self.mode, "failed_count": len(failed_rows)},
                )

            # 按主分降序，失败项垫底并保持原始索引次序
            sorted_rows = sorted(
                rows,
                key=lambda r: (0 if r["ok"] else 1, -(r["primary"] if r["primary"] is not None else -1.0), r["idx"]),
            )

            scores_by_idx = {str(r["idx"]): round(r["primary"], 6) for r in rows if r["primary"] is not None}
            nouls_by_idx = {str(r["idx"]): round(r["noul"], 6) for r in rows if r["noul"] is not None}

            # 统计低于过滤阈值的候选（noul 存在时优先按 noul 判低分，否则按 primary 分）
            kept_rows: List[Dict[str, Any]] = []
            filtered_out_docs: List[Dict[str, Any]] = []
            for r in sorted_rows:
                gate_val = r["noul"] if r["noul"] is not None else r["primary"]
                is_low = gate_val is not None and gate_val < self.filter_threshold
                doc_extra = {
                    "reranker": self.name,
                    "rerank_score": round(r["primary"], 6) if r["primary"] is not None else None,
                    **({"jev_score": round(r["score"], 6)} if r["score"] is not None else {}),
                    **({"jev_noul": round(r["noul"], 6)} if r["noul"] is not None else {}),
                    "below_filter_threshold": is_low,
                }
                if is_low:
                    filtered_out_docs.append(_clone_doc_with_meta(items[r["idx"]], doc_extra))
                    if self.apply_filter:
                        continue
                kept_rows.append((r, doc_extra))

            selected = kept_rows[:top_k]
            top_order = [r["idx"] for r, _ in selected]
            out_docs = [
                _clone_doc_with_meta(items[r["idx"]], {**doc_extra, "rerank_rank": rank + 1})
                for rank, (r, doc_extra) in enumerate(selected)
            ]

            rr_span.set_tokens(in_tok, out_tok, model=self.model)
            rr_span.update_attributes({
                "skipped": False,
                "reranked": True,
                "order": top_order,
                "scores_by_idx": scores_by_idx,
                "nouls_by_idx": nouls_by_idx,
                "filtered_below_threshold_count": len(filtered_out_docs),
                "failed_candidate_count": len(failed_rows),
                "estimated_cost_usd": cost,
                "after_docs": [compact_before[i] for i in top_order],
            })
            if failed_rows:
                rr_span.set_attribute("partial_error", failed_rows[0]["error"])

            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=out_docs,
                order=top_order,
                reranked=True,
                latency_ms=latency_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=cost,
                filtered_out=filtered_out_docs,
                error=failed_rows[0]["error"] if failed_rows else None,
                extra={
                    "mode": self.mode,
                    "filter_threshold": self.filter_threshold,
                    "apply_filter": self.apply_filter,
                    "scores_by_idx": scores_by_idx,
                    "nouls_by_idx": nouls_by_idx,
                    "failed_count": len(failed_rows),
                },
            )


# ── 4. Laya 开源 System One 本地 / API 重排器 ─────────────────────────────────

_LAYA_AGENT_CACHE: Dict[Tuple[str, Optional[str], Optional[str]], Any] = {}
_LAYA_CACHE_LOCK = threading.Lock()


class LayaReranker(BaseReranker):
    """
    Convai Innovations 开源 System One 决策模型（Laya）重排器。

    默认以本地模式（`backend="local"`）加载开源多语言权重
    `convaiinnovations/laya`（`subfolder="multilingual"`），零 API 费用、零封号风险；
    也支持通过 `LAYA_API_KEY` 切换至 Laya Studio 官方 API（`https://api.laya.studio/v1/systemone`）。
    """

    name = "laya"

    def __init__(
        self,
        *,
        backend: Optional[str] = None,
        model: Optional[str] = None,
        subfolder: Optional[str] = None,
        device: Optional[str] = None,
        mode: Optional[str] = None,
        filter_threshold: float = 0.2,
        apply_filter: bool = False,
        max_doc_chars: Optional[int] = 1600,
        criteria: Optional[List[str]] = None,
        agent: Any = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        resolved_backend = (backend or os.getenv("LAYA_BACKEND") or "local").strip().lower()
        if resolved_backend not in {"local", "api"}:
            raise ValueError(f"LAYA_BACKEND 必须是 local 或 api，当前为: {resolved_backend}")
        self.backend = resolved_backend
        self.model = (model or os.getenv("LAYA_MODEL") or "convaiinnovations/laya").strip()
        raw_sub = subfolder if subfolder is not None else os.getenv("LAYA_SUBFOLDER", "multilingual")
        self.subfolder = raw_sub.strip() if isinstance(raw_sub, str) and raw_sub.strip() else None
        raw_dev = device if device is not None else os.getenv("LAYA_DEVICE", "").strip()
        self.device = raw_dev or None
        resolved_mode = (mode or os.getenv("LAYA_MODE") or "noul").strip().lower()
        if resolved_mode not in {"score", "noul", "both"}:
            raise ValueError(f"LAYA_MODE 必须是 score、noul 或 both，当前为: {resolved_mode}")
        self.mode = resolved_mode
        self.filter_threshold = filter_threshold
        self.apply_filter = apply_filter
        self.max_doc_chars = max_doc_chars
        self.criteria = list(criteria) if criteria else [
            "irrelevant: unrelated topic",
            "tangential: mentions keywords only",
            "partial: background info only",
            "exact: directly answers `query`",
        ]
        self._agent = agent
        self._api_delegate: Optional[JevReranker] = None
        if self.backend == "api":
            self._api_delegate = JevReranker(
                base_url=base_url or os.getenv("LAYA_BASE_URL") or "https://api.laya.studio",
                api_key=api_key if api_key is not None else os.getenv("LAYA_API_KEY", "").strip(),
                model=self.model if self.model != "convaiinnovations/laya" else "laya-multilingual",
                mode=self.mode,
                filter_threshold=self.filter_threshold,
                apply_filter=self.apply_filter,
                max_doc_chars=self.max_doc_chars,
                criteria=self.criteria,
            )
            self._api_delegate.name = self.name

    async def aclose(self) -> None:
        if self._api_delegate is not None:
            await self._api_delegate.aclose()

    def _display_model_name(self) -> str:
        return f"{self.model}:{self.subfolder}" if self.subfolder else self.model

    def _ensure_local_agent(self) -> Any:
        if self._agent is not None:
            return self._agent
        cache_key = (self.model, self.subfolder, self.device)
        with _LAYA_CACHE_LOCK:
            cached = _LAYA_AGENT_CACHE.get(cache_key)
            if cached is not None:
                self._agent = cached
                return cached
            import laya

            kwargs: Dict[str, Any] = {}
            if self.subfolder:
                kwargs["subfolder"] = self.subfolder
            if self.device:
                kwargs["device"] = self.device
            agent = laya.load(self.model, **kwargs)
            _LAYA_AGENT_CACHE[cache_key] = agent
            self._agent = agent
            return agent

    def _build_questions(self) -> Dict[str, Any]:
        # 遵循 Laya 官方 presets 规范：英文指令 + 反引号精确引用 state 字段名，显著提升校准对比度
        score_q = {
            "type": "score",
            "instructions": "How relevant is `passage` for directly answering `query`?",
            "criteria": self.criteria,
        }
        noul_q = {
            "type": "noul",
            "instructions": "Does `passage` contain the direct answer to `query`?",
            "criteria": {
                "false": "unrelated or only mentions similar keywords without answering `query`",
                "true": "directly explains or answers `query`",
            },
        }
        if self.mode == "score":
            return {"relevance": score_q}
        if self.mode == "noul":
            return {"is_relevant": noul_q}
        return {"relevance": score_q, "is_relevant": noul_q}

    @staticmethod
    def _extract_laya_numeric(answer_obj: Any, primary_key: str) -> Optional[float]:
        if isinstance(answer_obj, (int, float)) and not isinstance(answer_obj, bool):
            return float(answer_obj)
        if isinstance(answer_obj, dict):
            for key in (primary_key, "probability", "score", "noul", "value", "p_true"):
                val = answer_obj.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return float(val)
        return None

    def _predict_sync(self, query: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        agent = self._ensure_local_agent()
        questions = self._build_questions()
        states = [
            {
                "query": query,
                "passage": _doc_to_text(doc, max_chars=self.max_doc_chars),
            }
            for doc in items
        ]

        raw_outputs: List[Any]
        if hasattr(agent, "predict_batch") and len(states) > 1:
            try:
                raw_outputs = list(agent.predict_batch(states, questions))
            except Exception:
                raw_outputs = [agent.predict(st, questions) for st in states]
        else:
            raw_outputs = [agent.predict(st, questions) for st in states]

        rows: List[Dict[str, Any]] = []
        max_level = max(1, len(self.criteria) - 1)
        for idx, out in enumerate(raw_outputs):
            answers = out.get("answers", out) if isinstance(out, dict) else {}
            raw_score = self._extract_laya_numeric(answers.get("relevance"), "score")
            # Laya score 原始量表为 0..(len(criteria)-1)，归一化到 [0, 1]（若已在 [0, 1] 且无 legend 则保持）
            score_val: Optional[float] = None
            if raw_score is not None:
                rel_obj = answers.get("relevance") if isinstance(answers, dict) else None
                has_legend = isinstance(rel_obj, dict) and isinstance(rel_obj.get("legend"), dict)
                if has_legend or raw_score > 1.0:
                    score_val = max(0.0, min(1.0, raw_score / max_level))
                else:
                    score_val = max(0.0, min(1.0, raw_score))
            noul_val = self._extract_laya_numeric(answers.get("is_relevant"), "noul")
            in_tok, out_tok = extract_usage_tokens(out)
            primary = score_val if self.mode in {"score", "both"} else noul_val
            rows.append({
                "idx": idx,
                "ok": primary is not None,
                "primary": float(primary) if primary is not None else None,
                "score": score_val,
                "raw_score": raw_score,
                "noul": noul_val,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
            })
        return rows

    async def rerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        top_k: int = 5,
    ) -> RerankResult:
        if self.backend == "api" and self._api_delegate is not None:
            return await self._api_delegate.rerank(query, candidates, top_k=top_k)

        items = list(candidates)
        t0 = time.monotonic()
        compact_before = intern_docs_in_current_trace(items)
        model_label = self._display_model_name()

        with start_span(
            "rerank:laya",
            kind="rerank",
            model=model_label,
            reranker="laya",
            laya_mode=self.mode,
            laya_backend=self.backend,
            query=query,
            top_k=top_k,
            candidate_count=len(items),
        ) as rr_span:
            rr_span.set_attribute("before_docs", compact_before)
            if not items:
                rr_span.update_attributes({"skipped": True, "reranked": False, "after_docs": []})
                return RerankResult(
                    reranker_name=self.name,
                    model=model_label,
                    docs=[],
                    order=[],
                    reranked=False,
                    latency_ms=round((time.monotonic() - t0) * 1000, 2),
                    extra={"mode": self.mode, "backend": self.backend},
                )

            try:
                rows = await asyncio.to_thread(self._predict_sync, query, items)
            except Exception as ex:
                latency_ms = round((time.monotonic() - t0) * 1000, 2)
                logger.warning("Laya 本地重排失败，降级返回原顺序: %s", ex)
                rr_span.set_error(ex)
                fallback_order = list(range(min(top_k, len(items))))
                return RerankResult(
                    reranker_name=self.name,
                    model=model_label,
                    docs=[_clone_doc_with_meta(items[i], {"reranker": self.name}) for i in fallback_order],
                    order=fallback_order,
                    reranked=False,
                    latency_ms=latency_ms,
                    error=f"{type(ex).__name__}: {ex}",
                    extra={"mode": self.mode, "backend": self.backend},
                )

            ok_rows = [r for r in rows if r["ok"]]
            in_tok = sum(int(r.get("input_tokens") or 0) for r in rows)
            out_tok = sum(int(r.get("output_tokens") or 0) for r in rows)
            latency_ms = round((time.monotonic() - t0) * 1000, 2)
            if not ok_rows:
                err_msg = "Laya 返回中未解析到有效分数字段"
                rr_span.set_error(err_msg)
                fallback_order = list(range(min(top_k, len(items))))
                return RerankResult(
                    reranker_name=self.name,
                    model=model_label,
                    docs=[_clone_doc_with_meta(items[i], {"reranker": self.name}) for i in fallback_order],
                    order=fallback_order,
                    reranked=False,
                    latency_ms=latency_ms,
                    error=err_msg,
                    extra={"mode": self.mode, "backend": self.backend},
                )

            sorted_rows = sorted(
                rows,
                key=lambda r: (0 if r["ok"] else 1, -(r["primary"] if r["primary"] is not None else -1.0), r["idx"]),
            )
            scores_by_idx = {str(r["idx"]): round(r["primary"], 6) for r in rows if r["primary"] is not None}
            nouls_by_idx = {str(r["idx"]): round(r["noul"], 6) for r in rows if r["noul"] is not None}

            kept_rows: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            filtered_out_docs: List[Dict[str, Any]] = []
            for r in sorted_rows:
                gate_val = r["noul"] if r["noul"] is not None else r["primary"]
                is_low = gate_val is not None and gate_val < self.filter_threshold
                doc_extra = {
                    "reranker": self.name,
                    "rerank_score": round(r["primary"], 6) if r["primary"] is not None else None,
                    **({"laya_score": round(r["score"], 6)} if r["score"] is not None else {}),
                    **({"jev_noul": round(r["noul"], 6), "laya_noul": round(r["noul"], 6)} if r["noul"] is not None else {}),
                    "below_filter_threshold": is_low,
                }
                if is_low:
                    filtered_out_docs.append(_clone_doc_with_meta(items[r["idx"]], doc_extra))
                    if self.apply_filter:
                        continue
                kept_rows.append((r, doc_extra))

            selected = kept_rows[:top_k]
            top_order = [r["idx"] for r, _ in selected]
            out_docs = [
                _clone_doc_with_meta(items[r["idx"]], {**doc_extra, "rerank_rank": rank + 1})
                for rank, (r, doc_extra) in enumerate(selected)
            ]

            rr_span.set_tokens(in_tok, out_tok, model=model_label)
            rr_span.update_attributes({
                "skipped": False,
                "reranked": True,
                "order": top_order,
                "scores_by_idx": scores_by_idx,
                "nouls_by_idx": nouls_by_idx,
                "filtered_below_threshold_count": len(filtered_out_docs),
                "estimated_cost_usd": 0.0,
                "after_docs": [compact_before[i] for i in top_order],
            })
            return RerankResult(
                reranker_name=self.name,
                model=model_label,
                docs=out_docs,
                order=top_order,
                reranked=True,
                latency_ms=latency_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=0.0,
                filtered_out=filtered_out_docs,
                extra={
                    "mode": self.mode,
                    "backend": self.backend,
                    "filter_threshold": self.filter_threshold,
                    "apply_filter": self.apply_filter,
                    "scores_by_idx": scores_by_idx,
                    "nouls_by_idx": nouls_by_idx,
                },
            )


# ── 5. SOTA 双路查询增强重排 & 置信度门控两级级联重排 ─────────────────────────────


def _extract_scores_by_idx(res: RerankResult, candidate_count: int) -> Dict[int, float]:
    """从 RerankResult 中提取按原始候选下标映射的相关性分（0~1）。"""
    out: Dict[int, float] = {}
    raw_map = (res.extra or {}).get("scores_by_idx")
    if isinstance(raw_map, dict):
        for k, v in raw_map.items():
            try:
                idx = int(k)
                if 0 <= idx < candidate_count:
                    out[idx] = float(v)
            except (TypeError, ValueError):
                continue
    if len(out) < len(res.order):
        for pos, orig_idx in enumerate(res.order):
            if 0 <= orig_idx < candidate_count and orig_idx not in out and pos < len(res.docs):
                sc = res.docs[pos].get("rerank_score")
                if isinstance(sc, (int, float)) and not isinstance(sc, bool):
                    out[orig_idx] = float(sc)
    return out


class QueryAugmentedReranker(BaseReranker):
    """
    双路查询增强精排器（Query-Augmented Dual Reranker）：
      复用 Stage 2 异构改写产出的专业术语映射（`terminology`），与原始 Query 并行打分融合：
        1. 原始 Query 打分 S_orig（守住原意与负样本校准底线）；
        2. 增强 Query（原始 Query + 专业术语）并行打分 S_aug（弥合“小翅膀 → 翼状肩胛”类词汇鸿沟）；
        3. 凸组合融合 S = orig_weight * S_orig + (1 - orig_weight) * S_aug；
        4. 绝不直接输入 HyDE 假设答案以杜绝幻觉漂移；增强路失败时优雅回退 S_orig。
    """

    name = "dual_rerank"

    def __init__(
        self,
        inner: BaseReranker,
        *,
        query_augment_fn: Optional[Callable[[str], Optional[str]]] = None,
        orig_weight: float = 0.40,
        name: Optional[str] = None,
        owns_inner: bool = False,
    ) -> None:
        self.inner = inner
        self.query_augment_fn = query_augment_fn
        self.orig_weight = max(0.0, min(1.0, float(orig_weight)))
        self.name = name or f"{inner.name}_dual"
        self.model = f"{inner.model} (dual-query)"
        self._owns_inner = owns_inner

    async def aclose(self) -> None:
        if self._owns_inner:
            await self.inner.aclose()

    async def rerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        top_k: int = 5,
        *,
        terminology_query: Optional[str] = None,
    ) -> RerankResult:
        items = list(candidates)
        if not items:
            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=[],
                order=[],
                reranked=False,
                latency_ms=0.0,
            )

        term = (terminology_query or "").strip()
        if not term and self.query_augment_fn is not None:
            term = str(self.query_augment_fn(query) or "").strip()

        # 无有效术语改写或与原句一致时直接透传单路精排
        if not term or term == query.strip():
            res = await self.inner.rerank(query, items, top_k=top_k)
            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=res.docs,
                order=res.order,
                reranked=res.reranked,
                latency_ms=res.latency_ms,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                estimated_cost_usd=res.estimated_cost_usd,
                filtered_out=res.filtered_out,
                error=res.error,
                extra={**(res.extra or {}), "dual_used": False},
            )

        aug_query = f"{query.strip()}（相关专业术语：{term}）"
        t0 = time.monotonic()
        full_n = len(items)
        res_orig, res_aug = await asyncio.gather(
            self.inner.rerank(query, items, top_k=full_n),
            self.inner.rerank(aug_query, items, top_k=full_n),
        )
        wall_ms = round((time.monotonic() - t0) * 1000, 2)
        total_in = res_orig.input_tokens + res_aug.input_tokens
        total_out = res_orig.output_tokens + res_aug.output_tokens
        total_cost = round(res_orig.estimated_cost_usd + res_aug.estimated_cost_usd, 8)

        # 若增强路失败而原路成功，无缝降级到原路结果
        if res_orig.reranked and not res_aug.reranked:
            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=res_orig.docs[:top_k],
                order=res_orig.order[:top_k],
                reranked=True,
                latency_ms=wall_ms,
                input_tokens=total_in,
                output_tokens=total_out,
                estimated_cost_usd=total_cost,
                extra={**(res_orig.extra or {}), "dual_used": False, "aug_error": res_aug.error},
            )
        if not res_orig.reranked and not res_aug.reranked:
            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=res_orig.docs[:top_k],
                order=res_orig.order[:top_k],
                reranked=False,
                latency_ms=wall_ms,
                input_tokens=total_in,
                output_tokens=total_out,
                estimated_cost_usd=total_cost,
                error=res_orig.error or res_aug.error,
                extra={"dual_used": True},
            )

        scores_orig = _extract_scores_by_idx(res_orig, full_n) if res_orig.reranked else {}
        scores_aug = _extract_scores_by_idx(res_aug, full_n) if res_aug.reranked else {}
        w_orig = self.orig_weight if scores_orig else 0.0
        w_aug = (1.0 - w_orig) if scores_aug else 0.0
        w_sum = w_orig + w_aug or 1.0

        fused_pairs: List[Tuple[int, float, float, float]] = []
        for idx in range(full_n):
            so = scores_orig.get(idx, 0.0)
            sa = scores_aug.get(idx, 0.0)
            fused = (w_orig * so + w_aug * sa) / w_sum
            fused_pairs.append((idx, fused, so, sa))

        fused_pairs.sort(key=lambda row: (-row[1], row[0]))
        top_rows = fused_pairs[:top_k]
        top_order = [r[0] for r in top_rows]
        scores_by_idx = {str(idx): round(f, 6) for idx, f, _, _ in fused_pairs}
        out_docs = [
            _clone_doc_with_meta(
                items[idx],
                {
                    "rerank_rank": rank + 1,
                    "rerank_score": round(fused, 6),
                    "rerank_orig_score": round(so, 6),
                    "rerank_aug_score": round(sa, 6),
                    "reranker": self.name,
                },
            )
            for rank, (idx, fused, so, sa) in enumerate(top_rows)
        ]
        return RerankResult(
            reranker_name=self.name,
            model=self.model,
            docs=out_docs,
            order=top_order,
            reranked=True,
            latency_ms=wall_ms,
            input_tokens=total_in,
            output_tokens=total_out,
            estimated_cost_usd=total_cost,
            extra={
                "dual_used": True,
                "orig_weight": self.orig_weight,
                "aug_query": aug_query,
                "scores_by_idx": scores_by_idx,
            },
        )


class CascadeReranker(BaseReranker):
    """
    置信度门控两级级联精排器（Confidence-Gated Cascade Reranker）：
      Stage 3a（快速/低成本/校准分）→ 3 路置信度门控：
        1. `top1_score < reject_threshold`：直接判无覆盖拒答（守住 100% 负样本拦截，绝不让 LLM 瞎排）；
        2. `top1_score >= accept_threshold and margin >= margin_threshold`：高置信度快速放行（省延迟与成本）；
        3. 中间灰区 / Top-2 分数胶着：仅截取前 `escalate_top_n` 条候选交 Stage 3b 强推理重排器终审。
    """

    name = "cascade_rerank"

    def __init__(
        self,
        fast_reranker: BaseReranker,
        strong_reranker: BaseReranker,
        *,
        reject_threshold: float = 0.25,
        accept_threshold: float = 0.80,
        margin_threshold: float = 0.12,
        escalate_top_n: int = 8,
        name: Optional[str] = None,
        owns_children: bool = False,
    ) -> None:
        self.fast_reranker = fast_reranker
        self.strong_reranker = strong_reranker
        self.reject_threshold = float(reject_threshold)
        self.accept_threshold = float(accept_threshold)
        self.margin_threshold = float(margin_threshold)
        self.escalate_top_n = max(2, int(escalate_top_n))
        self.name = name or f"cascade:{fast_reranker.name}->{strong_reranker.name}"
        self.model = f"{fast_reranker.model} => {strong_reranker.model}"
        self._owns_children = owns_children

    async def aclose(self) -> None:
        if self._owns_children:
            await self.fast_reranker.aclose()
            await self.strong_reranker.aclose()

    async def rerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        top_k: int = 5,
    ) -> RerankResult:
        items = list(candidates)
        if not items:
            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=[],
                order=[],
                reranked=False,
                latency_ms=0.0,
            )

        t0 = time.monotonic()
        stage1_n = min(len(items), max(top_k, self.escalate_top_n))
        fast_res = await self.fast_reranker.rerank(query, items, top_k=stage1_n)
        if not fast_res.reranked or not fast_res.docs:
            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=fast_res.docs[:top_k],
                order=fast_res.order[:top_k],
                reranked=fast_res.reranked,
                latency_ms=round((time.monotonic() - t0) * 1000, 2),
                input_tokens=fast_res.input_tokens,
                output_tokens=fast_res.output_tokens,
                estimated_cost_usd=fast_res.estimated_cost_usd,
                error=fast_res.error,
                extra={"cascade_decision": "fast_failed"},
            )

        scores = [
            float(d["rerank_score"])
            for d in fast_res.docs
            if isinstance(d.get("rerank_score"), (int, float)) and not isinstance(d.get("rerank_score"), bool)
        ]
        s1 = scores[0] if scores else 0.0
        s2 = scores[1] if len(scores) > 1 else 0.0
        margin = round(s1 - s2, 6)

        # Gate 1: 低置信度负样本拦截
        if s1 < self.reject_threshold:
            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=fast_res.docs[:top_k],
                order=fast_res.order[:top_k],
                reranked=True,
                latency_ms=round((time.monotonic() - t0) * 1000, 2),
                input_tokens=fast_res.input_tokens,
                output_tokens=fast_res.output_tokens,
                estimated_cost_usd=fast_res.estimated_cost_usd,
                extra={
                    "cascade_decision": "reject_low_score",
                    "fast_top1_score": round(s1, 6),
                    "fast_margin": margin,
                },
            )

        # Gate 2: 高置信度快速放行
        if s1 >= self.accept_threshold and margin >= self.margin_threshold:
            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=fast_res.docs[:top_k],
                order=fast_res.order[:top_k],
                reranked=True,
                latency_ms=round((time.monotonic() - t0) * 1000, 2),
                input_tokens=fast_res.input_tokens,
                output_tokens=fast_res.output_tokens,
                estimated_cost_usd=fast_res.estimated_cost_usd,
                extra={
                    "cascade_decision": "fast_accept",
                    "fast_top1_score": round(s1, 6),
                    "fast_margin": margin,
                },
            )

        # Gate 3: 灰区升级至强重排器终审
        pruned_indices = fast_res.order[:stage1_n]
        pruned_candidates = [items[i] for i in pruned_indices]
        strong_res = await self.strong_reranker.rerank(query, pruned_candidates, top_k=top_k)
        total_ms = round((time.monotonic() - t0) * 1000, 2)
        total_in = fast_res.input_tokens + strong_res.input_tokens
        total_out = fast_res.output_tokens + strong_res.output_tokens
        total_cost = round(fast_res.estimated_cost_usd + strong_res.estimated_cost_usd, 8)

        if not strong_res.reranked:
            return RerankResult(
                reranker_name=self.name,
                model=self.model,
                docs=fast_res.docs[:top_k],
                order=fast_res.order[:top_k],
                reranked=True,
                latency_ms=total_ms,
                input_tokens=total_in,
                output_tokens=total_out,
                estimated_cost_usd=total_cost,
                extra={
                    "cascade_decision": "escalate_fallback_fast",
                    "fast_top1_score": round(s1, 6),
                    "fast_margin": margin,
                    "strong_error": strong_res.error,
                },
            )

        mapped_order = [pruned_indices[i] for i in strong_res.order if 0 <= i < len(pruned_indices)]
        out_docs = [
            _clone_doc_with_meta(
                doc,
                {
                    "reranker": self.name,
                    "cascade_decision": "escalated",
                    "fast_top1_score": round(s1, 6),
                },
            )
            for doc in strong_res.docs[:top_k]
        ]
        return RerankResult(
            reranker_name=self.name,
            model=self.model,
            docs=out_docs,
            order=mapped_order[:top_k],
            reranked=True,
            latency_ms=total_ms,
            input_tokens=total_in,
            output_tokens=total_out,
            estimated_cost_usd=total_cost,
            extra={
                "cascade_decision": "escalated",
                "fast_top1_score": round(s1, 6),
                "fast_margin": margin,
                "strong_model": strong_res.model,
            },
        )


def build_qwen_reranker_from_env(**overrides: Any) -> Optional[DedicatedReranker]:
    """按 `.env` 中的 `QWEN_RERANK_*` 配置构建百度千帆 / 兼容网关的 Qwen3-Reranker-8B 重排器。"""
    api_key = str(overrides.pop("api_key", None) or os.getenv("QWEN_RERANK_API_KEY", "")).strip()
    if not api_key:
        return None
    base_url = str(
        overrides.pop("base_url", None)
        or os.getenv("QWEN_RERANK_BASE_URL", "https://qianfan.baidubce.com/v2")
    ).strip()
    model = str(
        overrides.pop("model", None)
        or os.getenv("QWEN_RERANK_MODEL", "qwen3-reranker-8b")
    ).strip()
    instruction = overrides.pop("instruction", None)
    if instruction is None:
        instruction = os.getenv("QWEN_RERANK_INSTRUCTION", "").strip()
    rr = DedicatedReranker(
        base_url=base_url,
        api_key=api_key,
        model=model,
        instruction=instruction,
        timeout_s=float(overrides.pop("timeout_s", 45.0)),
        cost_per_1m_tokens=overrides.pop(
            "cost_per_1m_tokens",
            _env_float("EVAL_QWEN_RERANK_COST_PER_1M", 0.0),
        ),
        **overrides,
    )
    rr.name = "qwen_rerank"
    return rr


# ── 工厂函数 ──────────────────────────────────────────────────────────────────

def build_reranker(name: str, **kwargs: Any) -> BaseReranker:
    """按名称构建单个重排器：llm | rerank | jev | laya。"""
    key = name.strip().lower()
    if key == "llm":
        return LLMReranker(**kwargs)
    if key in {"rerank", "dedicated", "bge"}:
        return DedicatedReranker(**kwargs)
    if key == "jev":
        return JevReranker(**kwargs)
    if key == "laya":
        return LayaReranker(**kwargs)
    raise ValueError(f"不支持的重排器类型: {name!r}，可选值: llm, rerank, jev, laya")


def build_rerankers_from_names(
    names: Sequence[str],
    *,
    llm_client: Any = None,
    llm_model: Optional[str] = None,
    llm_preview_char_limit: int = 200,
    jev_mode: Optional[str] = None,
) -> List[BaseReranker]:
    """按名称列表批量构建重排器（用于 Stage 3 三方横评）。"""
    out: List[BaseReranker] = []
    seen = set()
    for raw in names:
        key = raw.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        if key == "llm":
            out.append(
                LLMReranker(
                    client=llm_client,
                    model=llm_model,
                    preview_char_limit=llm_preview_char_limit,
                )
            )
        elif key in {"rerank", "dedicated", "bge"}:
            out.append(DedicatedReranker())
        elif key == "jev":
            out.append(JevReranker(mode=jev_mode))
        elif key == "laya":
            out.append(LayaReranker(mode=jev_mode))
        else:
            raise ValueError(f"不支持的重排器类型: {raw!r}，可选值: llm, rerank, jev, laya")
    return out
