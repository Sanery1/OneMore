"""
RAG Stage 3 评测重排适配器。

生产级基础重排器（`RerankResult`、`BaseReranker`、`DedicatedReranker`、`build_qwen_reranker_from_env`）
位于 `tooling/rerankers.py`，本模块做向后兼容再导出，并保留离线消融与横评所需的：
  1. LLMReranker            : 自回归大模型重排对照
  2. QueryAugmentedReranker : 双路查询增强精排对照
  3. CascadeReranker        : 置信度门控两级级联对照
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import httpx

from core.llm_utils import extract_text_content
from monitor.tracing import extract_usage_tokens, intern_docs_in_current_trace, start_span
from tooling.rerankers import (
    BaseReranker,
    DedicatedReranker,
    RerankResult,
    _clone_doc_with_meta,
    _doc_to_text,
    _env_float,
    _estimate_cost_usd,
    _extract_scores_by_idx,
    build_qwen_reranker_from_env,
)

logger = logging.getLogger(__name__)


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


# ── 5. SOTA 双路查询增强重排 & 置信度门控两级级联重排 ─────────────────────────────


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


# ── 工厂函数 ──────────────────────────────────────────────────────────────────

def build_reranker(name: str, **kwargs: Any) -> BaseReranker:
    """按名称构建单个重排器：llm | rerank。"""
    key = name.strip().lower()
    if key == "llm":
        return LLMReranker(**kwargs)
    if key in {"rerank", "dedicated", "bge"}:
        return DedicatedReranker(**kwargs)
    raise ValueError(f"不支持的重排器类型: {name!r}，可选值: llm, rerank")


def build_rerankers_from_names(
    names: Sequence[str],
    *,
    llm_client: Any = None,
    llm_model: Optional[str] = None,
    llm_preview_char_limit: int = 200,
) -> List[BaseReranker]:
    """按名称列表批量构建重排器（用于 Stage 3 重排横评）。"""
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
        else:
            raise ValueError(f"不支持的重排器类型: {raw!r}，可选值: llm, rerank")
    return out
