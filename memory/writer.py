"""两段式 Write-Gate（纯函数，零 IO）：静态校验 + 结合旧事实动态冲突合并。"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from memory.extractors import (
    extract_body_metric_candidates,
    extract_rule_profile_candidates,
    extract_rule_safety_candidates,
    is_hypothetical_or_quoted,
    is_tentative_context,
)
from memory.models import (
    KnownKeysCheatSheet,
    MemoryCandidate,
    MemoryFact,
    MemorySettings,
    WritePlan,
    utcnow,
)
from memory.registry import ALLOWED_BODY_METRICS, FIELD_REGISTRY, canonicalize_value, resolve_fact_conflicts

MAX_CANDIDATES_PER_TURN = 5
MAX_VALUE_CHARS = 50


@dataclass
class StaticCheckResult:
    valid_candidates: List[MemoryCandidate] = field(default_factory=list)
    rejected: List[Dict[str, Any]] = field(default_factory=list)
    update_fields: Set[str] = field(default_factory=set)
    needs_metrics: bool = False


def parse_llm_memory_candidates(
    raw_items: Any,
    message: str,
    subject_id: str,
) -> Tuple[List[MemoryCandidate], List[Dict[str, Any]]]:
    """
    容错逐条解析意图模型输出的 memory_candidates。
    单条格式异常只丢弃该条，绝不拖崩主意图或同句其他合法候选。
    """
    if not isinstance(raw_items, (list, tuple)):
        return [], []
    parsed: List[MemoryCandidate] = []
    rejected: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            rejected.append({"index": idx, "reason": "malformed_item"})
            continue
        fld = str(item.get("field") or "").strip()
        val = item.get("value")
        stance = str(item.get("stance") or "").strip()
        evidence = str(item.get("evidence") or "").strip()
        replaces = item.get("replaces")
        if replaces is not None:
            replaces = str(replaces).strip() or None
        severity = str(item.get("severity") or "").strip()
        operation = str(item.get("operation") or "").strip()
        if not operation:
            operation = "reject" if stance == "rejects" else ("deny" if stance == "denied" else "set")
        if not fld or val is None or not str(val).strip():
            rejected.append({"field": fld, "reason": "missing_field_or_value"})
            continue
        parsed.append(MemoryCandidate(
            field=fld,
            value=val,
            stance=stance or "wants",
            subject_id=subject_id,
            operation=operation,
            source_type="explicit",
            evidence=evidence,
            severity=severity,
            replaces=replaces,
            tentative=bool(item.get("tentative")) or is_tentative_context(message, evidence),
            is_estimate=bool(item.get("is_estimate", False)),
        ))
    return parsed, rejected


def stage1_static_validate(
    message: str,
    subject_id: str,
    settings: MemorySettings,
    *,
    llm_candidates: Optional[List[MemoryCandidate]] = None,
    known_keys: Optional[KnownKeysCheatSheet] = None,
    use_rule_profile_fallback: bool = True,
    expected_metric_slots: Optional[Set[str]] = None,
) -> StaticCheckResult:
    """
    Write-Gate 第一段（静态校验 + 写入熔断，在查 PG 之前执行）：
      1. 合并意图 LLM 候选与零成本规则引擎候选（身体指标、安全兜底；画像规则仅在 LLM 降级时兜底）
      2. 逐条校验：白名单、立场、逐字原文证据、假设/引号过滤、长度上限、replaces 编号归属、账户开关
      3. 单轮熔断限额（最多 5 条事实变更，防恶意灌水）
      4. 产出合法候选列表及待查旧值的 update_fields
    """
    res = StaticCheckResult()

    # 规则抽取：身体指标与安全防线常驻；显式画像正则仅在意图模型不可用/降级时兜底，避免日常误抽抢活
    rule_metrics = extract_body_metric_candidates(
        message, subject_id=subject_id, expected_slots=expected_metric_slots
    )
    rule_safety = extract_rule_safety_candidates(message, subject_id=subject_id)
    rule_profile = (
        extract_rule_profile_candidates(message, subject_id=subject_id)
        if use_rule_profile_fallback
        else []
    )

    combined: List[MemoryCandidate] = []
    seen_keys: Set[Tuple[str, str, str]] = set()

    def _dedupe_add(c: MemoryCandidate):
        if c.field == "body_metric" and isinstance(c.value, dict):
            k = ("body_metric", str(c.value.get("metric", "")), str(c.value.get("value", "")))
        else:
            ckey, _ = canonicalize_value(c.field, c.value)
            k = (c.field, ckey, c.stance)
        if k in seen_keys:
            return
        seen_keys.add(k)
        combined.append(c)

    for c in (llm_candidates or []):
        c.subject_id = subject_id
        _dedupe_add(c)
    for c in rule_metrics:
        _dedupe_add(c)
    for c in rule_safety:
        _dedupe_add(c)
    for c in rule_profile:
        _dedupe_add(c)

    fact_count = 0
    for cand in combined:
        spec = FIELD_REGISTRY.get(cand.field)
        if spec is None:
            res.rejected.append({"field": cand.field, "reason": "field_not_in_whitelist"})
            continue

        # 讨论立场绝不入库
        if cand.stance == "discussed":
            res.rejected.append({"field": cand.field, "reason": "discussion_not_usage"})
            continue

        if cand.stance not in spec.allowed_stances:
            res.rejected.append({"field": cand.field, "reason": "invalid_stance", "detail": str(cand.stance)[:32]})
            continue

        # 逐字原文证据校验（防止模型脑补）
        if not cand.evidence or cand.evidence not in message:
            res.rejected.append({"field": cand.field, "reason": "evidence_not_in_message"})
            continue

        # 排除假设句与引用分析句
        if is_hypothetical_or_quoted(message, cand.evidence):
            res.rejected.append({"field": cand.field, "reason": "hypothetical_or_quoted"})
            continue

        # 长度与值合法性校验
        if cand.field == "body_metric":
            if not isinstance(cand.value, dict) or cand.value.get("metric") not in ALLOWED_BODY_METRICS:
                res.rejected.append({"field": "body_metric", "reason": "invalid_metric"})
                continue
            if cand.is_estimate:
                res.rejected.append({"field": "body_metric", "reason": "estimate_not_persisted"})
                continue
        else:
            val_text = str(cand.value or "").strip()
            if not val_text or len(val_text) > MAX_VALUE_CHARS:
                res.rejected.append({"field": cand.field, "reason": "value_length_out_of_bounds"})
                continue

        # 校验 general_preference 的 replaces 短编号确实归当前用户
        if cand.replaces:
            if cand.field != "general_preference" or known_keys is None or known_keys.resolve_preference_id(cand.replaces) is None:
                cand.replaces = None  # 非法或伪造编号直接忽略，不让越权替换

        # 账户级开关检查（仅对本人长期写入生效；代问本就只限会话内）
        if subject_id == "self":
            if spec.setting_key == "profile" and not settings.profile:
                res.rejected.append({"field": cand.field, "reason": "disabled_by_user_setting"})
                continue
            if spec.setting_key == "body_metrics" and not settings.body_metrics:
                # 即使关闭跨会话 body_metrics 持久化，当轮与本会话计算仍可使用临时指标（stage2 走 ephemeral）
                pass
            if spec.setting_key == "health" and not settings.health:
                # 即使关闭跨会话 health 持久化，当前会话内仍以临时事实保留安全约束
                pass

        # 单轮写入熔断（身体指标不挤占文字事实限额，但也限每轮最多 6 项）
        if cand.field != "body_metric":
            if fact_count >= MAX_CANDIDATES_PER_TURN:
                res.rejected.append({"field": cand.field, "reason": "rate_limit_exceeded"})
                continue
            fact_count += 1
            res.update_fields.add(cand.field)
        else:
            res.needs_metrics = True

        res.valid_candidates.append(cand)

    return res


def stage2_dynamic_merge(
    user_id: str,
    subject_id: str,
    conv_id: str,
    turn_id: str,
    settings: MemorySettings,
    static_res: StaticCheckResult,
    existing_facts: List[MemoryFact],
    *,
    received_at: Optional[datetime] = None,
    known_keys: Optional[KnownKeysCheatSheet] = None,
    allow_long_term_write: bool = True,
) -> Tuple[WritePlan, List[MemoryFact]]:
    """
    Write-Gate 第二段（在查出 PG 旧事实之后执行）：
      结合旧事实执行字段级纯函数冲突合并，返回 (WritePlan, 本轮内存临时有效事实列表)。
    """
    received_at = received_at or utcnow()
    resolve_pref: Optional[Callable[[str], Optional[str]]] = (
        known_keys.resolve_preference_id if known_keys is not None else None
    )

    # 按设置与主体边界区分哪些候选允许跨会话持久化（同句多主体时 allow_long_term_write=False 绝不写长期表）
    long_term_cands: List[MemoryCandidate] = []
    ephemeral_cands: List[MemoryCandidate] = []
    for cand in static_res.valid_candidates:
        spec = FIELD_REGISTRY[cand.field]
        allowed_lt = allow_long_term_write and subject_id == "self" and (
            (spec.setting_key == "profile" and settings.profile)
            or (spec.setting_key == "body_metrics" and settings.body_metrics)
            or (spec.setting_key == "health" and settings.health)
        )
        if allowed_lt:
            long_term_cands.append(cand)
        else:
            ephemeral_cands.append(cand)

    plan, merged_facts = resolve_fact_conflicts(
        user_id=user_id,
        subject_id=subject_id,
        candidates=long_term_cands,
        existing_facts=existing_facts,
        received_at=received_at,
        turn_id=turn_id,
        conv_id=conv_id,
        resolve_pref_id=resolve_pref,
        long_term_allowed=True,
    )
    if ephemeral_cands:
        eph_plan, merged_facts = resolve_fact_conflicts(
            user_id=user_id,
            subject_id=subject_id,
            candidates=ephemeral_cands,
            existing_facts=merged_facts,
            received_at=received_at,
            turn_id=turn_id,
            conv_id=conv_id,
            resolve_pref_id=None,
            long_term_allowed=False,
        )
        plan.session_only_facts.extend(eph_plan.session_only_facts)
        plan.session_only_metrics.update(eph_plan.session_only_metrics)
        plan.rejected_candidates.extend(eph_plan.rejected_candidates)

    plan.rejected_candidates = list(static_res.rejected) + plan.rejected_candidates
    return plan, merged_facts
