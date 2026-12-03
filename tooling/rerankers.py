"""
生产级 RAG 重排器适配层（从 evaluation/rerankers.py 迁出，解除生产对评测包的反向依赖）。

包含：
  - RerankResult / BaseReranker 统一契约
  - DedicatedReranker（标准 /v1/rerank 协议，支持免费 BAAI/bge-reranker-v2-m3 及 Qwen3-Reranker-8B）
  - build_qwen_reranker_from_env（按 QWEN_RERANK_* 环境变量构造千帆 Qwen3-Reranker-8B）
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from monitor.tracing import intern_docs_in_current_trace, start_span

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
    """将候选文档字典整理为可读文本（title + content），供专用 Rerank 评估。"""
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


# ── 专用 Rerank 模型适配器（标准 /v1/rerank 协议）──────────────────────────────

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
