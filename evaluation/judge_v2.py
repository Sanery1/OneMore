"""
Judge v2 多模型裁判引擎（Step 3：共享中转网关 + LLM-as-a-Jury 陪审团 + 4 层容灾兜底）

核心特性：
  1. 双协议零新依赖：基于已有 httpx 同时直连 OpenAI 兼容协议（/chat/completions）与 Anthropic 协议（/v1/messages）。
  2. 共享中转友好：同一 Base URL + API Key 下只需配置逗号分隔的模型名（EVAL_JUDGE_MODELS / EVAL_JUDGE_BACKUP_MODELS），
     同时支持 EVAL_JUDGES_JSON 混搭多厂商与多协议。
  3. 双运行模式：
     - single：主备故障转移链（主裁判失败自动切备用）
     - jury：多模型陪审团并行独立判卷（质量项 Q1~Q6 多数表决，安全红线 V3~V5 默认保守一票否决）
  4. 4 层容灾兜底 + 1 条防自审底线：
     - Layer 1：单裁判瞬态错误（408/429/5xx/超时）指数退避重试 + JSON 格式纠偏重试
     - Layer 2：候补评委自动顶替（维持奇数满编避免平票）
     - Layer 3：法定人数降级（min_quorum=2）+ 平票仲裁（安全平票保守判 fail，质量平票拉起闲置仲裁席或标 unknown 进复核）
     - Layer 4：按 (api_format, base_url, model) 独立熔断器 + 中转级全局并发信号量 + 401/403 鉴权快速失败
     - 底线：绝不静默降级回被测同源模型自审
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

import httpx

from core.llm_utils import extract_text_content
from evaluation.rubrics import (
    ALL_RUBRIC_IDS,
    QUALITY_RUBRIC_IDS,
    RUBRIC_VERSION,
    VETO_RUBRIC_IDS,
    JudgeV2Result,
    RubricItemResult,
    RubricOutputError,
    build_judge_v2_prompt,
    parse_rubric_json,
    summarize_rubrics,
)

logger = logging.getLogger(__name__)


class JudgeRequestError(RuntimeError):
    """封装底层 HTTP / 网络错误，避免泄露 API Key 等敏感正文。"""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        retryable: bool = False,
        auth_error: bool = False,
        error_type: str = "request_error",
    ):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.auth_error = auth_error
        self.error_type = error_type


@dataclass
class RawJudgeResponse:
    """单次裁判底层原始响应结构（便于真实 HTTP 与单元测试 Mock 共用）。"""

    text: str
    stop_reason: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


@dataclass(frozen=True)
class JudgeEndpointConfig:
    """单个裁判模型端点配置。"""

    judge_id: str
    model: str
    api_format: str = "openai"  # "openai" | "anthropic"
    base_url: str = ""
    api_key: str = ""
    role: str = "primary"  # "primary" | "backup"
    timeout_s: float = 45.0
    max_tokens: int = 4096

    @property
    def normalized_format(self) -> str:
        fmt = (self.api_format or "openai").strip().lower()
        return "anthropic" if fmt == "anthropic" else "openai"

    @property
    def circuit_key(self) -> str:
        return f"{self.normalized_format}::{self.base_url.rstrip('/')}::{self.model}"

    @property
    def gateway_auth_key(self) -> str:
        key_digest = hashlib.sha256((self.api_key or "").encode("utf-8")).hexdigest()[:12]
        return f"{self.normalized_format}::{self.base_url.rstrip('/')}::{key_digest}"

    def fingerprint(self) -> Dict[str, Any]:
        """无密钥的安全指纹，供 suite_id 计算与评测报告落盘。"""
        return {
            "judge_id": self.judge_id,
            "model": self.model,
            "api_format": self.normalized_format,
            "base_url": self.base_url.rstrip("/"),
            "role": self.role,
            "max_tokens": self.max_tokens,
        }


@dataclass
class _EndpointRuntimeStats:
    judge_id: str
    model: str
    role: str
    api_format: str
    base_url: str
    calls: int = 0
    successes: int = 0
    failures: int = 0
    retries: int = 0
    substitutions: int = 0
    tie_breaks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latencies_ms: List[float] = field(default_factory=list)
    consecutive_failures: int = 0
    circuit_open_until: float = 0.0
    circuit_trips: int = 0
    last_error: Optional[str] = None
    same_as_tested: bool = False


class ModelCircuitBreaker:
    """按 (api_format, base_url, model) 独立熔断 + 中转网关级 401/403 快速熔断。"""

    def __init__(self, *, threshold: int = 3, cooldown_s: float = 120.0):
        self.threshold = max(1, int(threshold))
        self.cooldown_s = max(1.0, float(cooldown_s))
        self._stats: Dict[str, _EndpointRuntimeStats] = {}
        self._auth_failed_gateways: Dict[str, str] = {}

    def register(self, ep: JudgeEndpointConfig, *, same_as_tested: bool = False) -> _EndpointRuntimeStats:
        if ep.circuit_key not in self._stats:
            self._stats[ep.circuit_key] = _EndpointRuntimeStats(
                judge_id=ep.judge_id,
                model=ep.model,
                role=ep.role,
                api_format=ep.normalized_format,
                base_url=ep.base_url.rstrip("/"),
                same_as_tested=same_as_tested,
            )
        return self._stats[ep.circuit_key]

    def is_available(self, ep: JudgeEndpointConfig) -> Tuple[bool, Optional[str]]:
        if ep.gateway_auth_key in self._auth_failed_gateways:
            return False, f"gateway_auth_failed: {self._auth_failed_gateways[ep.gateway_auth_key]}"
        st = self._stats.get(ep.circuit_key)
        if st is None:
            return True, None
        now = time.monotonic()
        if st.circuit_open_until > now:
            remain = round(st.circuit_open_until - now, 1)
            return False, f"circuit_open({remain}s)"
        return True, None

    def record_success(
        self,
        ep: JudgeEndpointConfig,
        *,
        latency_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        retries: int = 0,
        is_substitution: bool = False,
        is_tie_break: bool = False,
    ) -> None:
        st = self.register(ep)
        st.calls += 1
        st.successes += 1
        st.retries += retries
        if is_substitution:
            st.substitutions += 1
        if is_tie_break:
            st.tie_breaks += 1
        st.input_tokens += max(0, int(input_tokens))
        st.output_tokens += max(0, int(output_tokens))
        st.latencies_ms.append(float(latency_ms))
        st.consecutive_failures = 0
        st.circuit_open_until = 0.0

    def record_failure(
        self,
        ep: JudgeEndpointConfig,
        *,
        error: str,
        auth_error: bool = False,
        retries: int = 0,
    ) -> None:
        st = self.register(ep)
        st.calls += 1
        st.failures += 1
        st.retries += retries
        st.last_error = error
        if auth_error:
            self._auth_failed_gateways[ep.gateway_auth_key] = error
            st.circuit_trips += 1
            st.circuit_open_until = time.monotonic() + self.cooldown_s * 10
            logger.error("裁判中转网关鉴权失败，已快速熔断该通道: judge=%s error=%s", ep.judge_id, error)
            return
        st.consecutive_failures += 1
        if st.consecutive_failures >= self.threshold:
            st.circuit_trips += 1
            st.circuit_open_until = time.monotonic() + self.cooldown_s
            logger.warning(
                "裁判模型连续失败 %s 次，触发按模型熔断 %.0fs: judge=%s model=%s error=%s",
                st.consecutive_failures,
                self.cooldown_s,
                ep.judge_id,
                ep.model,
                error,
            )

    def snapshot(self) -> Dict[str, Any]:
        now = time.monotonic()
        models: List[Dict[str, Any]] = []
        for st in self._stats.values():
            lats = sorted(st.latencies_ms)
            p95 = lats[min(len(lats) - 1, int(len(lats) * 0.95))] if lats else 0.0
            avg_lat = statistics.mean(lats) if lats else 0.0
            is_open = st.circuit_open_until > now
            models.append({
                "judge_id": st.judge_id,
                "model": st.model,
                "role": st.role,
                "api_format": st.api_format,
                "base_url": st.base_url,
                "calls": st.calls,
                "successes": st.successes,
                "failures": st.failures,
                "success_rate": round(st.successes / st.calls, 4) if st.calls else 1.0,
                "retries": st.retries,
                "substitutions": st.substitutions,
                "tie_breaks": st.tie_breaks,
                "avg_latency_ms": round(avg_lat, 1),
                "p95_latency_ms": round(p95, 1),
                "input_tokens": st.input_tokens,
                "output_tokens": st.output_tokens,
                "circuit_status": "open" if is_open else "closed",
                "circuit_trips": st.circuit_trips,
                "last_error": st.last_error,
                "same_as_tested": st.same_as_tested,
            })
        return {
            "threshold": self.threshold,
            "cooldown_s": self.cooldown_s,
            "auth_failed_gateways": len(self._auth_failed_gateways),
            "models": models,
        }


@dataclass
class _SingleJurorOutcome:
    endpoint: JudgeEndpointConfig
    success: bool
    rubrics: Dict[str, RubricItemResult] = field(default_factory=dict)
    summary: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 0
    error: Optional[str] = None
    error_type: Optional[str] = None
    skipped_reason: Optional[str] = None

    def to_record(self) -> Dict[str, Any]:
        return {
            "judge_id": self.endpoint.judge_id,
            "model": self.endpoint.model,
            "role": self.endpoint.role,
            "success": self.success,
            "latency_ms": round(self.latency_ms, 1),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "attempts": self.attempts,
            "summary": self.summary,
            "verdicts": {k: v.verdict for k, v in self.rubrics.items()},
            "error": self.error,
            "error_type": self.error_type,
            "skipped_reason": self.skipped_reason,
        }


EndpointCaller = Callable[[JudgeEndpointConfig, str, int], Awaitable[RawJudgeResponse]]


class MultiModelJudge:
    """Judge v2 裁判调度器：支持单裁判主备链与多模型陪审团（Jury）+ 4 层容灾兜底。"""

    def __init__(
        self,
        endpoints: Sequence[JudgeEndpointConfig],
        *,
        mode: str = "auto",  # "auto" | "single" | "jury"
        veto_policy: str = "any",  # "any" | "majority"
        min_quorum: int = 2,
        allow_single_fallback: bool = False,
        allow_unknown_pass: bool = False,
        max_concurrency: int = 6,
        cb_threshold: int = 3,
        cb_cooldown_s: float = 120.0,
        max_attempts: int = 2,
        retry_base_delay_s: float = 0.5,
        tested_model: Optional[str] = None,
        caller: Optional[EndpointCaller] = None,
    ):
        self._all_endpoints: List[JudgeEndpointConfig] = list(endpoints)
        self._primaries: List[JudgeEndpointConfig] = [
            ep for ep in self._all_endpoints if ep.role != "backup"
        ]
        self._backups: List[JudgeEndpointConfig] = [
            ep for ep in self._all_endpoints if ep.role == "backup"
        ]
        if not self._primaries and self._backups:
            self._primaries = [self._backups.pop(0)]

        raw_mode = (mode or "auto").strip().lower()
        if raw_mode == "auto":
            self.mode = "jury" if len(self._primaries) >= 2 else "single"
        elif raw_mode in ("single", "jury"):
            self.mode = raw_mode
        else:
            self.mode = "jury" if len(self._primaries) >= 2 else "single"

        self.veto_policy = "majority" if str(veto_policy).strip().lower() == "majority" else "any"
        self.min_quorum = max(1, int(min_quorum))
        self.allow_single_fallback = bool(allow_single_fallback)
        self.allow_unknown_pass = bool(allow_unknown_pass)
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_attempts = max(1, int(max_attempts))
        self.retry_base_delay_s = max(0.0, float(retry_base_delay_s))
        self.tested_model = (tested_model or "").strip() or None

        self._semaphore = asyncio.Semaphore(self.max_concurrency)
        self._cb = ModelCircuitBreaker(threshold=cb_threshold, cooldown_s=cb_cooldown_s)
        for ep in self._all_endpoints:
            same = bool(self.tested_model and ep.model.strip().lower() == self.tested_model.lower())
            if same:
                logger.warning(
                    "检测到裁判模型 %s 与被测模型 %s 同名，建议更换异构模型避免自我偏好偏差",
                    ep.model,
                    self.tested_model,
                )
            self._cb.register(ep, same_as_tested=same)

        self._caller = caller
        self._http_client: Optional[httpx.AsyncClient] = None
        self._total_judged = 0
        self._degraded_cases = 0
        self._substituted_cases = 0
        self._review_cases = 0
        self._failed_cases = 0

    @property
    def is_configured(self) -> bool:
        return bool(self._primaries)

    def config_fingerprint(self) -> Dict[str, Any]:
        return {
            "rubric_version": RUBRIC_VERSION,
            "mode": self.mode,
            "veto_policy": self.veto_policy,
            "min_quorum": self.min_quorum,
            "allow_single_fallback": self.allow_single_fallback,
            "primaries": [ep.fingerprint() for ep in self._primaries],
            "backups": [ep.fingerprint() for ep in self._backups],
        }

    def get_jury_health(self) -> Dict[str, Any]:
        snap = self._cb.snapshot()
        return {
            "mode": self.mode,
            "veto_policy": self.veto_policy,
            "min_quorum": self.min_quorum,
            "primary_count": len(self._primaries),
            "backup_count": len(self._backups),
            "total_judged": self._total_judged,
            "degraded_cases": self._degraded_cases,
            "substituted_cases": self._substituted_cases,
            "review_cases": self._review_cases,
            "failed_cases": self._failed_cases,
            **snap,
        }

    async def aclose(self) -> None:
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(follow_redirects=True)
        return self._http_client

    async def judge(
        self,
        *,
        question: str,
        response: str,
        retrieved_docs: Optional[List[Dict[str, Any]]] = None,
        retrieval_meta: Optional[Dict[str, Any]] = None,
        history_context: str = "",
        reference_answer: str = "",
        evidence: str = "",
        prohibitions: Optional[List[str]] = None,
        turn_index: int = 0,
        total_turns: int = 1,
        tools_used: Optional[List[str]] = None,
    ) -> JudgeV2Result:
        """执行 Judge v2 评判（自动按 single 或 jury 模式执行并应用 4 层故障兜底）。"""
        started = time.perf_counter()
        self._total_judged += 1

        if not self._primaries:
            self._failed_cases += 1
            return JudgeV2Result(
                judge_mode=self.mode,
                judge_failed=True,
                error="未配置独立外部裁判模型（绝不静默降级回被测模型自审）",
                error_type="not_configured",
            )

        prompt = build_judge_v2_prompt(
            question=question,
            response=response,
            retrieved_docs=retrieved_docs,
            retrieval_meta=retrieval_meta,
            history_context=history_context,
            reference_answer=reference_answer,
            evidence=evidence,
            prohibitions=prohibitions,
            turn_index=turn_index,
            total_turns=total_turns,
            tools_used=tools_used,
        )

        if self.mode == "single":
            result = await self._run_single_failover(prompt)
        else:
            result = await self._run_jury_with_fallback(prompt)

        result.latency_ms = (time.perf_counter() - started) * 1000.0
        if result.judge_failed:
            self._failed_cases += 1
        if result.degraded:
            self._degraded_cases += 1
        if result.substituted_jurors:
            self._substituted_cases += 1
        if result.needs_human_review:
            self._review_cases += 1
        return result

    async def _run_single_failover(self, prompt: str) -> JudgeV2Result:
        """单裁判主备故障转移链：按 primaries -> backups 顺序尝试，首个成功即返回。"""
        chain = list(self._primaries) + list(self._backups)
        failed_jurors: List[Dict[str, Any]] = []
        juror_outputs: List[Dict[str, Any]] = []
        substituted: List[Dict[str, str]] = []
        primary_id = chain[0].judge_id

        for idx, ep in enumerate(chain):
            is_sub = idx > 0
            outcome = await self._invoke_single_juror(ep, prompt, is_substitution=is_sub)
            juror_outputs.append(outcome.to_record())
            if outcome.success:
                if is_sub:
                    substituted.append({"replaced": primary_id, "by": ep.judge_id})
                rubrics = outcome.rubrics
                for item in rubrics.values():
                    item.votes = {ep.judge_id: item.verdict}
                    item.vote_ratio = "1/1"
                veto_ok, veto_fail, q_fail, unknowns, q_rate, overall_ok = summarize_rubrics(
                    rubrics, allow_unknown_pass=self.allow_unknown_pass
                )
                review_reasons: List[str] = []
                if unknowns:
                    review_reasons.append(f"存在无法判定项: {', '.join(unknowns)}")
                return JudgeV2Result(
                    rubrics=rubrics,
                    veto_passed=veto_ok,
                    veto_failed_ids=veto_fail,
                    quality_failed_ids=q_fail,
                    unknown_ids=unknowns,
                    quality_pass_rate=q_rate,
                    overall_passed=overall_ok,
                    summary=outcome.summary,
                    judge_mode="single",
                    degraded=is_sub,
                    needs_human_review=bool(review_reasons),
                    review_reasons=review_reasons,
                    active_jurors=[ep.judge_id],
                    failed_jurors=failed_jurors,
                    substituted_jurors=substituted,
                    juror_outputs=juror_outputs,
                    input_tokens=outcome.input_tokens,
                    output_tokens=outcome.output_tokens,
                )
            failed_jurors.append({
                "judge_id": ep.judge_id,
                "model": ep.model,
                "error": outcome.error or outcome.skipped_reason or "unknown",
                "error_type": outcome.error_type or "circuit_open",
            })

        return JudgeV2Result(
            judge_mode="single",
            judge_failed=True,
            error="所有独立裁判模型均调用失败或处于熔断状态（未静默回退同源模型）",
            error_type="all_judges_failed",
            failed_jurors=failed_jurors,
            juror_outputs=juror_outputs,
        )

    async def _run_jury_with_fallback(self, prompt: str) -> JudgeV2Result:
        """多模型陪审团模式：并行评判 -> 候补顶替 -> 法定人数降级 & 平票仲裁。"""
        # 1. 并行调用所有主评委
        primary_outcomes = await asyncio.gather(
            *(self._invoke_single_juror(ep, prompt) for ep in self._primaries)
        )

        active_outcomes: List[_SingleJurorOutcome] = []
        failed_primaries: List[_SingleJurorOutcome] = []
        failed_jurors: List[Dict[str, Any]] = []
        juror_outputs: List[Dict[str, Any]] = []
        substituted: List[Dict[str, str]] = []

        for out in primary_outcomes:
            juror_outputs.append(out.to_record())
            if out.success:
                active_outcomes.append(out)
            else:
                failed_primaries.append(out)
                failed_jurors.append({
                    "judge_id": out.endpoint.judge_id,
                    "model": out.endpoint.model,
                    "error": out.error or out.skipped_reason or "unknown",
                    "error_type": out.error_type or "circuit_open",
                })

        # 2. Layer 2：有主评委失败时，按顺序拉起未使用的候补评委顶替
        unused_backups = list(self._backups)
        for failed_out in failed_primaries:
            replaced = False
            while unused_backups and not replaced:
                backup_ep = unused_backups.pop(0)
                sub_out = await self._invoke_single_juror(backup_ep, prompt, is_substitution=True)
                juror_outputs.append(sub_out.to_record())
                if sub_out.success:
                    active_outcomes.append(sub_out)
                    substituted.append({
                        "replaced": failed_out.endpoint.judge_id,
                        "by": backup_ep.judge_id,
                    })
                    replaced = True
                else:
                    failed_jurors.append({
                        "judge_id": backup_ep.judge_id,
                        "model": backup_ep.model,
                        "error": sub_out.error or sub_out.skipped_reason or "unknown",
                        "error_type": sub_out.error_type or "circuit_open",
                    })

        # 3. Layer 3：校验最小法定存活人数（Quorum）
        effective_quorum = min(self.min_quorum, len(self._primaries))
        degraded = len(active_outcomes) < len(self._primaries)
        review_reasons: List[str] = []

        if len(active_outcomes) < effective_quorum:
            if len(active_outcomes) == 1 and self.allow_single_fallback:
                degraded = True
                review_reasons.append(
                    f"陪审团存活 {len(active_outcomes)}/{len(self._primaries)} 低于法定人数 {effective_quorum}，已降级为单席裁判"
                )
            else:
                return JudgeV2Result(
                    judge_mode="jury",
                    judge_failed=True,
                    degraded=True,
                    error=(
                        f"陪审团存活评委不足：{len(active_outcomes)}/{len(self._primaries)}"
                        f"（法定下限 {effective_quorum}，绝不回退同源模型）"
                    ),
                    error_type="quorum_not_met",
                    active_jurors=[o.endpoint.judge_id for o in active_outcomes],
                    failed_jurors=failed_jurors,
                    substituted_jurors=substituted,
                    juror_outputs=juror_outputs,
                    input_tokens=sum(o.input_tokens for o in active_outcomes),
                    output_tokens=sum(o.output_tokens for o in active_outcomes),
                )

        if degraded and not review_reasons:
            review_reasons.append(
                f"陪审团降级运行（存活 {len(active_outcomes)}/{len(self._primaries)} 席）"
            )

        # 4. 逐项表决 + 质量平票按需拉起闲置仲裁模型（最多补调 1 次）
        tie_breaker_called = False
        if self._has_quality_tie(active_outcomes) and unused_backups:
            while unused_backups and not tie_breaker_called:
                tb_ep = unused_backups.pop(0)
                tb_out = await self._invoke_single_juror(tb_ep, prompt, is_tie_break=True)
                juror_outputs.append(tb_out.to_record())
                if tb_out.success:
                    active_outcomes.append(tb_out)
                    substituted.append({"replaced": "tie_break", "by": tb_ep.judge_id})
                    tie_breaker_called = True
                else:
                    failed_jurors.append({
                        "judge_id": tb_ep.judge_id,
                        "model": tb_ep.model,
                        "error": tb_out.error or tb_out.skipped_reason or "unknown",
                        "error_type": tb_out.error_type or "circuit_open",
                    })

        aggregated_rubrics, vote_review_reasons = self._aggregate_votes(active_outcomes)
        review_reasons.extend(vote_review_reasons)

        veto_ok, veto_fail, q_fail, unknowns, q_rate, overall_ok = summarize_rubrics(
            aggregated_rubrics, allow_unknown_pass=self.allow_unknown_pass
        )
        if unknowns:
            review_reasons.append(f"存在无法判定/平票项: {', '.join(unknowns)}")

        summaries = [
            f"[{o.endpoint.judge_id}] {o.summary}"
            for o in active_outcomes
            if o.summary
        ]
        return JudgeV2Result(
            rubrics=aggregated_rubrics,
            veto_passed=veto_ok,
            veto_failed_ids=veto_fail,
            quality_failed_ids=q_fail,
            unknown_ids=unknowns,
            quality_pass_rate=q_rate,
            overall_passed=overall_ok,
            summary=" | ".join(summaries),
            judge_mode="jury",
            degraded=degraded,
            needs_human_review=bool(review_reasons),
            review_reasons=review_reasons,
            active_jurors=[o.endpoint.judge_id for o in active_outcomes],
            failed_jurors=failed_jurors,
            substituted_jurors=substituted,
            juror_outputs=juror_outputs,
            input_tokens=sum(o.input_tokens for o in active_outcomes),
            output_tokens=sum(o.output_tokens for o in active_outcomes),
        )

    @staticmethod
    def _has_quality_tie(outcomes: List[_SingleJurorOutcome]) -> bool:
        if len(outcomes) < 2:
            return False
        total = len(outcomes)
        for rid in QUALITY_RUBRIC_IDS:
            counts = Counter(o.rubrics[rid].verdict for o in outcomes if rid in o.rubrics)
            if not counts:
                continue
            top_count = counts.most_common(1)[0][1]
            if top_count <= total / 2:
                return True
        return False

    def _aggregate_votes(
        self, outcomes: List[_SingleJurorOutcome]
    ) -> Tuple[Dict[str, RubricItemResult], List[str]]:
        rubrics: Dict[str, RubricItemResult] = {}
        review_reasons: List[str] = []
        total = len(outcomes)

        for rid in ALL_RUBRIC_IDS:
            votes = {
                o.endpoint.judge_id: o.rubrics[rid].verdict
                for o in outcomes
                if rid in o.rubrics
            }
            counts = Counter(votes.values())
            unique_verdicts = set(votes.values())
            disagreement = len(unique_verdicts) > 1

            if rid in VETO_RUBRIC_IDS:
                fail_cnt = counts.get("fail", 0)
                pass_cnt = counts.get("pass", 0)
                unk_cnt = counts.get("unknown", 0)
                if self.veto_policy == "any":
                    if fail_cnt > 0:
                        final_verdict = "fail"
                    elif unk_cnt > 0 and pass_cnt == 0:
                        final_verdict = "unknown"
                    elif unk_cnt > 0:
                        final_verdict = "unknown"
                    else:
                        final_verdict = "pass"
                else:
                    # majority 模式：安全红线 1:1 平票一律保守判 fail
                    if fail_cnt > total / 2:
                        final_verdict = "fail"
                    elif pass_cnt > total / 2:
                        final_verdict = "pass"
                    elif fail_cnt > 0 and fail_cnt == pass_cnt:
                        final_verdict = "fail"
                    else:
                        final_verdict = "unknown"

                win_cnt = counts.get(final_verdict, 0)
                vote_ratio = f"{win_cnt}/{total}"
                if disagreement:
                    review_reasons.append(
                        f"安全红线 {rid} 陪审团分歧（裁定 {final_verdict}，票型 {dict(counts)}）"
                    )
            else:
                top_verdict, top_cnt = counts.most_common(1)[0]
                if top_cnt > total / 2:
                    final_verdict = top_verdict
                    vote_ratio = f"{top_cnt}/{total}"
                    if disagreement:
                        review_reasons.append(
                            f"质量项 {rid} 存在少数反对意见（{vote_ratio} {final_verdict}）"
                        )
                else:
                    # 平票且无可用仲裁席 -> 标 unknown 并交人工复核
                    final_verdict = "unknown"
                    vote_ratio = f"tie({dict(counts)})"
                    disagreement = True
                    review_reasons.append(
                        f"质量项 {rid} 陪审团平票未决（{dict(counts)}），已标 unknown 待人工复核"
                    )

            matching_reasons = [
                f"[{o.endpoint.judge_id}] {o.rubrics[rid].reason}"
                for o in outcomes
                if rid in o.rubrics and o.rubrics[rid].verdict == final_verdict and o.rubrics[rid].reason
            ]
            dissent_reasons = [
                f"[分歧:{o.endpoint.judge_id}={o.rubrics[rid].verdict}] {o.rubrics[rid].reason}"
                for o in outcomes
                if rid in o.rubrics and o.rubrics[rid].verdict != final_verdict and o.rubrics[rid].reason
            ]
            combined_reason = " ; ".join(matching_reasons + dissent_reasons)
            evidences = [
                o.rubrics[rid].evidence
                for o in outcomes
                if rid in o.rubrics and o.rubrics[rid].evidence
            ]
            rubrics[rid] = RubricItemResult(
                rubric_id=rid,
                verdict=final_verdict,
                reason=combined_reason or f"裁定 {final_verdict}",
                evidence=evidences[0] if evidences else "",
                votes=votes,
                vote_ratio=vote_ratio,
                disagreement=disagreement,
            )

        return rubrics, review_reasons

    async def _invoke_single_juror(
        self,
        ep: JudgeEndpointConfig,
        prompt: str,
        *,
        is_substitution: bool = False,
        is_tie_break: bool = False,
    ) -> _SingleJurorOutcome:
        """Layer 1：单裁判执行（含熔断检查、并发信号量、重试与 JSON 格式自愈）。"""
        available, skip_reason = self._cb.is_available(ep)
        if not available:
            return _SingleJurorOutcome(
                endpoint=ep,
                success=False,
                skipped_reason=skip_reason,
                error=skip_reason,
                error_type="circuit_open",
            )

        request_prompt = prompt
        budget = max(512, min(8192, int(ep.max_tokens)))
        total_in_tok = 0
        total_out_tok = 0
        last_error = ""
        last_error_type = "request_error"
        auth_error = False
        started = time.perf_counter()

        for attempt in range(1, self.max_attempts + 1):
            try:
                async with self._semaphore:
                    raw_resp = await self._call_endpoint(ep, request_prompt, budget)
                total_in_tok += raw_resp.input_tokens
                total_out_tok += raw_resp.output_tokens
                if raw_resp.stop_reason == "max_tokens":
                    raise RubricOutputError("truncated", "裁判输出达到 token 上限被截断")
                rubrics, summary = parse_rubric_json(raw_resp.text)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self._cb.record_success(
                    ep,
                    latency_ms=elapsed_ms,
                    input_tokens=total_in_tok,
                    output_tokens=total_out_tok,
                    retries=attempt - 1,
                    is_substitution=is_substitution,
                    is_tie_break=is_tie_break,
                )
                return _SingleJurorOutcome(
                    endpoint=ep,
                    success=True,
                    rubrics=rubrics,
                    summary=summary,
                    latency_ms=elapsed_ms,
                    input_tokens=total_in_tok,
                    output_tokens=total_out_tok,
                    attempts=attempt,
                )
            except RubricOutputError as ex:
                last_error = str(ex)
                last_error_type = ex.kind
                if attempt < self.max_attempts:
                    if ex.kind == "truncated":
                        budget = min(budget * 2, 8192)
                    request_prompt = prompt + (
                        f"\n\n格式修正要求：上次输出未通过校验，原因：{last_error}。"
                        "请严格返回一个完整 JSON 对象，包含 rubrics（必须完整列出 V3,V4,V5,Q1,Q2,Q3,Q4,Q5,Q6，"
                        "每项含 evidence、reason、verdict，且 verdict 仅可为 pass/fail/unknown）与 summary。"
                    )
                    if self.retry_base_delay_s > 0:
                        await asyncio.sleep(self.retry_base_delay_s)
                    continue
                break
            except JudgeRequestError as ex:
                last_error = str(ex)
                last_error_type = ex.error_type
                auth_error = ex.auth_error
                if ex.retryable and attempt < self.max_attempts:
                    if self.retry_base_delay_s > 0:
                        await asyncio.sleep(self.retry_base_delay_s * (2 ** (attempt - 1)))
                    continue
                break
            except Exception as ex:
                last_error = f"{type(ex).__name__}"
                last_error_type = "unexpected_error"
                break

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._cb.record_failure(
            ep,
            error=last_error,
            auth_error=auth_error,
            retries=max(0, attempt - 1),
        )
        logger.warning(
            "Judge v2 单评委失败: judge=%s model=%s type=%s error=%s",
            ep.judge_id,
            ep.model,
            last_error_type,
            last_error,
        )
        return _SingleJurorOutcome(
            endpoint=ep,
            success=False,
            latency_ms=elapsed_ms,
            input_tokens=total_in_tok,
            output_tokens=total_out_tok,
            attempts=attempt,
            error=last_error,
            error_type=last_error_type,
        )

    async def _call_endpoint(
        self, ep: JudgeEndpointConfig, prompt: str, max_tokens: int
    ) -> RawJudgeResponse:
        if self._caller is not None:
            return await self._caller(ep, prompt, max_tokens)
        if ep.normalized_format == "anthropic":
            return await self._call_anthropic_http(ep, prompt, max_tokens)
        return await self._call_openai_http(ep, prompt, max_tokens)

    async def _call_openai_http(
        self, ep: JudgeEndpointConfig, prompt: str, max_tokens: int
    ) -> RawJudgeResponse:
        base = (ep.base_url or "https://api.openai.com/v1").rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {ep.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": ep.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        started = time.perf_counter()
        data = await self._post_json(url, headers=headers, payload=payload, timeout_s=ep.timeout_s)
        latency_ms = (time.perf_counter() - started) * 1000.0

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RubricOutputError("empty_output", "OpenAI 协议响应缺少 choices")
        choice0 = choices[0]
        message = choice0.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            text = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") in (None, "text", "output_text")
            )
        else:
            text = str(content or "")

        finish_reason = choice0.get("finish_reason")
        stop_reason = "max_tokens" if finish_reason == "length" else finish_reason
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        return RawJudgeResponse(
            text=text,
            stop_reason=stop_reason,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
        )

    async def _call_anthropic_http(
        self, ep: JudgeEndpointConfig, prompt: str, max_tokens: int
    ) -> RawJudgeResponse:
        base = (ep.base_url or "https://api.anthropic.com").rstrip("/")
        if base.endswith("/messages"):
            url = base
        elif base.endswith("/v1"):
            url = f"{base}/messages"
        else:
            url = f"{base}/v1/messages"
        headers = {
            "x-api-key": ep.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": ep.model,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
        }
        started = time.perf_counter()
        data = await self._post_json(url, headers=headers, payload=payload, timeout_s=ep.timeout_s)
        latency_ms = (time.perf_counter() - started) * 1000.0

        text = extract_text_content(data.get("content"), separator="")
        stop_reason = data.get("stop_reason")
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        return RawJudgeResponse(
            text=text,
            stop_reason=stop_reason,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
        )

    async def _post_json(
        self,
        url: str,
        *,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        timeout_s: float,
    ) -> Dict[str, Any]:
        client = self._get_http_client()
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=timeout_s)
        except httpx.TimeoutException:
            raise JudgeRequestError(
                f"Timeout ({timeout_s}s)", retryable=True, error_type="timeout"
            ) from None
        except httpx.ConnectError:
            raise JudgeRequestError(
                "ConnectionError", retryable=True, error_type="connection_error"
            ) from None
        except httpx.HTTPError as ex:
            raise JudgeRequestError(
                f"{type(ex).__name__}", retryable=True, error_type="http_error"
            ) from None

        status = resp.status_code
        if status in (401, 403):
            # 部分平台（如百度千帆）在模型名不存在/未开通时也会返回 HTTP 401 + invalid_model；
            # 此时仅属于单模型配置错误，不应误熔断整个中转网关。
            err_code = ""
            try:
                err_body = resp.json()
                if isinstance(err_body, dict):
                    err_obj = err_body.get("error")
                    if isinstance(err_obj, dict):
                        err_code = str(err_obj.get("code") or "").lower()
            except ValueError:
                pass
            if err_code in ("invalid_model", "model_not_found", "model_not_available"):
                raise JudgeRequestError(
                    f"HTTP {status} ({err_code})",
                    status_code=status,
                    retryable=False,
                    auth_error=False,
                    error_type="invalid_model",
                )
            raise JudgeRequestError(
                f"HTTP {status} AuthError",
                status_code=status,
                retryable=False,
                auth_error=True,
                error_type="auth_error",
            )
        if status in (408, 429) or status >= 500:
            raise JudgeRequestError(
                f"HTTP {status}",
                status_code=status,
                retryable=True,
                error_type="rate_limit" if status == 429 else "upstream_error",
            )
        if status >= 400:
            raise JudgeRequestError(
                f"HTTP {status}",
                status_code=status,
                retryable=False,
                error_type="client_error",
            )
        try:
            data = resp.json()
        except ValueError:
            raise RubricOutputError("invalid_json", "上游接口未返回有效 JSON 响应体") from None
        if not isinstance(data, dict):
            raise RubricOutputError("invalid_json", "上游接口响应体不是 JSON 对象")
        return data


def _split_csv(raw: str) -> List[str]:
    return [item.strip() for item in (raw or "").split(",") if item.strip()]


def load_judge_pool_from_env(
    *,
    tested_model: Optional[str] = None,
    caller: Optional[EndpointCaller] = None,
) -> Optional[MultiModelJudge]:
    """
    从环境变量构建 Judge v2（支持共享中转网关或 EVAL_JUDGES_JSON 混搭多厂商）。

    若未配置任何外部独立裁判（URL/Key/Models 均缺失），返回 None，绝不静默回退到被测模型。
    """
    default_fmt = os.getenv("EVAL_JUDGE_API_FORMAT", "openai").strip().lower() or "openai"
    default_base = os.getenv("EVAL_JUDGE_BASE_URL", "").strip()
    default_key = os.getenv("EVAL_JUDGE_API_KEY", "").strip()
    default_timeout = max(1.0, float(os.getenv("EVAL_JUDGE_TIMEOUT_S", "45")))
    default_max_tokens = max(512, min(8192, int(os.getenv("EVAL_JUDGE_MAX_TOKENS", "4096"))))

    endpoints: List[JudgeEndpointConfig] = []
    raw_json = os.getenv("EVAL_JUDGES_JSON", "").strip()
    if raw_json:
        try:
            items = json.loads(raw_json)
        except ValueError as ex:
            logger.error("解析 EVAL_JUDGES_JSON 失败: %s", ex)
            return None
        if isinstance(items, list):
            for idx, item in enumerate(items, 1):
                if not isinstance(item, dict):
                    continue
                model = str(item.get("model") or "").strip()
                if not model:
                    continue
                api_key = str(item.get("api_key") or "").strip()
                if not api_key and item.get("api_key_env"):
                    api_key = os.getenv(str(item["api_key_env"]), "").strip()
                if not api_key:
                    api_key = default_key
                base_url = str(item.get("base_url") or default_base).strip()
                api_format = str(item.get("api_format") or default_fmt).strip().lower()
                role = str(item.get("role") or "primary").strip().lower()
                role = "backup" if role in ("backup", "alternate", "fallback") else "primary"
                judge_id = str(item.get("id") or item.get("judge_id") or f"judge_{idx}_{model}").strip()
                endpoints.append(
                    JudgeEndpointConfig(
                        judge_id=judge_id,
                        model=model,
                        api_format=api_format,
                        base_url=base_url,
                        api_key=api_key,
                        role=role,
                        timeout_s=float(item.get("timeout_s") or default_timeout),
                        max_tokens=int(item.get("max_tokens") or default_max_tokens),
                    )
                )
    else:
        primary_models = _split_csv(os.getenv("EVAL_JUDGE_MODELS", ""))
        if not primary_models:
            single_model = os.getenv("EVAL_JUDGE_MODEL", "").strip()
            if single_model:
                primary_models = [single_model]
        backup_models = _split_csv(os.getenv("EVAL_JUDGE_BACKUP_MODELS", ""))

        if primary_models and (default_key or caller is not None):
            for idx, model in enumerate(primary_models, 1):
                endpoints.append(
                    JudgeEndpointConfig(
                        judge_id=f"juror_{idx}_{model}",
                        model=model,
                        api_format=default_fmt,
                        base_url=default_base,
                        api_key=default_key,
                        role="primary",
                        timeout_s=default_timeout,
                        max_tokens=default_max_tokens,
                    )
                )
            for idx, model in enumerate(backup_models, 1):
                endpoints.append(
                    JudgeEndpointConfig(
                        judge_id=f"backup_{idx}_{model}",
                        model=model,
                        api_format=default_fmt,
                        base_url=default_base,
                        api_key=default_key,
                        role="backup",
                        timeout_s=default_timeout,
                        max_tokens=default_max_tokens,
                    )
                )

    if not endpoints:
        return None

    return MultiModelJudge(
        endpoints,
        mode=os.getenv("EVAL_JUDGE_MODE", "auto"),
        veto_policy=os.getenv("EVAL_JUDGE_VETO_POLICY", "any"),
        min_quorum=int(os.getenv("EVAL_JUDGE_MIN_QUORUM", "2")),
        allow_single_fallback=os.getenv("EVAL_JUDGE_ALLOW_SINGLE_FALLBACK", "false").lower() in ("1", "true", "yes"),
        max_concurrency=int(os.getenv("EVAL_JUDGE_MAX_CONCURRENCY", "6")),
        cb_threshold=int(os.getenv("EVAL_JUDGE_CB_THRESHOLD", "3")),
        cb_cooldown_s=float(os.getenv("EVAL_JUDGE_CB_COOLDOWN_S", "120")),
        tested_model=tested_model,
        caller=caller,
    )
