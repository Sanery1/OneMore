"""字段白名单注册表、归一化函数与字段级冲突解决纯函数（零 IO）。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import re

from memory.models import (
    BodyMetricObservation,
    FactEvent,
    FactStatus,
    MemoryCandidate,
    MemoryFact,
    WritePlan,
    new_id,
    utcnow,
)


@dataclass(frozen=True)
class FieldSpec:
    name: str
    strategy: str  # supersede | set | append_observation | safety_state_machine
    single_value: bool
    allowed_stances: Tuple[str, ...]
    visible_roles: Tuple[str, ...]
    setting_key: str  # profile | body_metrics | health
    max_active: int
    ttl_days: Optional[int] = None


# 严格白名单：LLM 禁止自创持久化字段
FIELD_REGISTRY: Dict[str, FieldSpec] = {
    "primary_goal": FieldSpec(
        name="primary_goal",
        strategy="supersede",
        single_value=True,
        allowed_stances=("wants",),
        visible_roles=("training", "nutrition", "general"),
        setting_key="profile",
        max_active=1,
    ),
    "equipment": FieldSpec(
        name="equipment",
        strategy="set",
        single_value=False,
        allowed_stances=("owns", "available", "rejects"),
        visible_roles=("training", "general"),
        setting_key="profile",
        max_active=20,
    ),
    "experience": FieldSpec(
        name="experience",
        strategy="supersede",
        single_value=True,
        allowed_stances=("owns",),
        visible_roles=("training", "general"),
        setting_key="profile",
        max_active=1,
    ),
    "location": FieldSpec(
        name="location",
        strategy="supersede",
        single_value=True,
        allowed_stances=("uses",),
        visible_roles=("training",),
        setting_key="profile",
        max_active=1,
    ),
    "diet_preference": FieldSpec(
        name="diet_preference",
        strategy="set",
        single_value=False,
        allowed_stances=("prefers", "rejects"),
        visible_roles=("nutrition",),
        setting_key="profile",
        max_active=20,
    ),
    "supplement": FieldSpec(
        name="supplement",
        strategy="set",
        single_value=False,
        allowed_stances=("uses", "rejects"),  # discussed 绝不入库
        visible_roles=("nutrition",),
        setting_key="profile",
        max_active=15,
    ),
    "general_preference": FieldSpec(
        name="general_preference",
        strategy="set",
        single_value=False,
        allowed_stances=("prefers", "rejects"),
        visible_roles=("training", "nutrition", "general"),
        setting_key="profile",
        max_active=15,
    ),
    "safety_flag": FieldSpec(
        name="safety_flag",
        strategy="safety_state_machine",
        single_value=False,
        allowed_stances=("reported", "denied", "self_recovered"),
        visible_roles=("training", "nutrition", "general", "escalation"),
        setting_key="health",
        max_active=10,
        ttl_days=180,
    ),
    "body_metric": FieldSpec(
        name="body_metric",
        strategy="append_observation",
        single_value=False,
        allowed_stances=("observed",),
        visible_roles=("training", "nutrition", "general"),
        setting_key="body_metrics",
        max_active=50,
    ),
}

ALLOWED_BODY_METRICS: Set[str] = {
    "height_cm",
    "weight_kg",
    "waist_cm",
    "hip_cm",
    "age_years",
    "sex",
}

_EQUIPMENT_SYNONYMS: Dict[str, str] = {
    "家用哑铃": "哑铃",
    "哑铃片": "哑铃",
    "可调哑铃": "哑铃",
    "小哑铃": "哑铃",
    "阻力带": "弹力带",
    "拉力带": "弹力带",
    "瑜伽带": "弹力带",
    "徒手": "自重",
    "无器械": "自重",
}

_GOAL_SYNONYMS: Dict[str, str] = {
    "减肥": "减脂",
    "瘦身": "减脂",
    "刷脂": "减脂",
    "长肌肉": "增肌",
    "增重增肌": "增肌",
    "力量提升": "力量",
}


def canonicalize_value(field: str, value: Any) -> Tuple[str, str]:
    """将开放值归一化，返回 (canonical_key, display_value)。"""
    text = re.sub(r"\s+", " ", str(value or "").strip())
    if field == "equipment":
        norm = _EQUIPMENT_SYNONYMS.get(text, text)
        return norm.lower(), norm
    if field == "primary_goal":
        norm = _GOAL_SYNONYMS.get(text, text)
        return "primary_goal", norm
    if field in ("experience", "location"):
        return field, text
    if field == "safety_flag":
        cleaned = re.sub(r"^(?:做过|刚做完|有|患有|出现)\s*", "", text)
        return (cleaned or text).lower(), text
    return text.lower(), text


def _matches_safety_key(existing_key: str, query_key: str) -> bool:
    """按具体伤情关键词匹配安全记录，防止“没做过手术”误删“腰椎骨折”。"""
    ek = (existing_key or "").lower()
    qk = (query_key or "").lower()
    if not ek or not qk:
        return False
    if qk in ("无严重伤情", "无伤情", "无伤病"):
        return True
    return qk in ek or ek in qk


def resolve_fact_conflicts(
    user_id: str,
    subject_id: str,
    candidates: List[MemoryCandidate],
    existing_facts: List[MemoryFact],
    *,
    received_at: datetime,
    turn_id: str,
    conv_id: str,
    resolve_pref_id: Optional[Callable[[str], Optional[str]]] = None,
    long_term_allowed: bool = True,
) -> Tuple[WritePlan, List[MemoryFact]]:
    """
    字段级动态冲突合并纯函数（Write-Gate 第二段）。

    输入：通过静态校验的候选 + PG 查出的当前活跃旧事实。
    输出：(WritePlan, 合并后的本轮临时有效事实列表)。
    """
    plan = WritePlan()
    # 按 (field, canonical_key) 建立旧事实索引
    active_map: Dict[Tuple[str, str], MemoryFact] = {}
    by_id: Dict[str, MemoryFact] = {}
    for fact in existing_facts:
        if fact.subject_id != subject_id:
            continue
        by_id[fact.fact_id] = fact
        if fact.status == FactStatus.ACTIVE:
            active_map[(fact.field, fact.canonical_key)] = fact

    # 记录本轮新创建的 fact_id，防止同轮多次修改同一 key 导致先 supersede 未入库行而触发唯一索引冲突
    in_turn_ids: Set[str] = set()

    def _supersede_fact(old_fact: MemoryFact, new_fact: MemoryFact) -> None:
        if old_fact.fact_id in in_turn_ids:
            in_turn_ids.discard(old_fact.fact_id)
            plan.facts_to_upsert = [f for f in plan.facts_to_upsert if f.fact_id != old_fact.fact_id]
            plan.fact_events = [e for e in plan.fact_events if e.fact_id != old_fact.fact_id]
            # 若 old_fact 曾替代过数据库旧行，将替代指针改指向最终的 new_fact
            plan.facts_to_supersede = [
                (db_old, new_fact.fact_id if tgt == old_fact.fact_id else tgt)
                for db_old, tgt in plan.facts_to_supersede
            ]
            new_fact.version = old_fact.version
        else:
            plan.facts_to_supersede.append((old_fact.fact_id, new_fact.fact_id))

    def _update_fact_status(old_fact: MemoryFact, status: FactStatus, new_ver: int) -> None:
        if old_fact.fact_id in in_turn_ids:
            in_turn_ids.discard(old_fact.fact_id)
            plan.facts_to_upsert = [f for f in plan.facts_to_upsert if f.fact_id != old_fact.fact_id]
            plan.fact_events = [e for e in plan.fact_events if e.fact_id != old_fact.fact_id]
            replaced_db = [db_old for db_old, tgt in plan.facts_to_supersede if tgt == old_fact.fact_id]
            plan.facts_to_supersede = [(db_old, tgt) for db_old, tgt in plan.facts_to_supersede if tgt != old_fact.fact_id]
            for db_old_id in replaced_db:
                db_old = by_id.get(db_old_id)
                plan.facts_to_update_status.append((db_old_id, status, (db_old.version + 1) if db_old else new_ver))
        else:
            plan.facts_to_update_status.append((old_fact.fact_id, status, new_ver))

    for cand in candidates:
        if cand.subject_id != subject_id:
            continue
        spec = FIELD_REGISTRY.get(cand.field)
        if spec is None:
            plan.rejected_candidates.append({"field": cand.field, "reason": "unknown_field"})
            continue

        # 身体指标走独立时序表（只追加）
        if cand.field == "body_metric":
            if cand.is_estimate:
                plan.rejected_candidates.append({"field": "body_metric", "reason": "estimate_not_persisted"})
                continue
            metric_name, metric_val = _unpack_metric(cand)
            if metric_name not in ALLOWED_BODY_METRICS:
                plan.rejected_candidates.append({"field": "body_metric", "reason": "unknown_metric"})
                continue
            obs_time = cand.observed_at or received_at
            obs = BodyMetricObservation(
                obs_id=new_id("obs"),
                user_id=user_id,
                subject_id=subject_id,
                conv_id=conv_id,
                metric=metric_name,
                value=metric_val,
                unit=cand.unit,
                is_estimate=False,
                scope="long_term" if (subject_id == "self" and long_term_allowed) else "session",
                evidence=cand.evidence,
                source_turn_id=turn_id,
                observed_at=obs_time,
                expires_at=None if (subject_id == "self" and long_term_allowed) else (obs_time + timedelta(hours=24)),
            )
            if subject_id == "self" and long_term_allowed:
                plan.observations_to_append.append(obs)
            else:
                plan.session_only_metrics[metric_name] = {
                    "value": metric_val,
                    "unit": cand.unit,
                    "observed_at": obs_time.isoformat(),
                    "evidence": cand.evidence,
                }
            continue

        # 代问主体或已关闭长期持久化的字段：仅写入会话临时帧，绝不写长期表
        if subject_id != "self" or not long_term_allowed:
            ckey, disp = canonicalize_value(cand.field, cand.value)
            if cand.field == "safety_flag" and cand.stance in ("denied", "self_recovered"):
                matched_keys = [
                    (f, k) for (f, k) in list(active_map.keys())
                    if f == "safety_flag" and _matches_safety_key(k, ckey)
                ]
                for mk in matched_keys:
                    active_map.pop(mk, None)
                    plan.session_only_facts.append({
                        "action": "remove",
                        "field": "safety_flag",
                        "canonical_key": mk[1],
                        "subject_id": subject_id,
                    })
                continue

            if cand.operation == "remove":
                active_map.pop((cand.field, ckey), None)
                plan.session_only_facts.append({
                    "action": "remove",
                    "field": cand.field,
                    "canonical_key": ckey,
                    "subject_id": subject_id,
                })
                continue

            stored_val: Any = (
                {"condition": disp, "severity": cand.severity or "post_surgery"}
                if cand.field == "safety_flag"
                else disp
            )
            if spec.single_value:
                for mk in [k for k in list(active_map.keys()) if k[0] == cand.field]:
                    active_map.pop(mk, None)
            plan.session_only_facts.append({
                "action": "upsert",
                "field": cand.field,
                "canonical_key": ckey,
                "value": stored_val,
                "stance": cand.stance,
                "status": FactStatus.ACTIVE.value,
                "is_single_value": spec.single_value,
                "evidence": cand.evidence,
                "subject_id": subject_id,
            })
            temp_fact = MemoryFact(
                fact_id=new_id("tmp"),
                user_id=user_id,
                subject_id=subject_id,
                field=cand.field,
                canonical_key=ckey,
                value=stored_val,
                stance=cand.stance,
                status=FactStatus.ACTIVE,
                is_single_value=spec.single_value,
                evidence=cand.evidence,
                source_turn_id=turn_id,
                source_received_at=received_at,
            )
            active_map[(cand.field, ckey)] = temp_fact
            continue

        ckey, disp = canonicalize_value(cand.field, cand.value)

        if spec.strategy == "supersede":
            old = active_map.get((cand.field, ckey))
            if cand.tentative:
                # 犹豫（如“在考虑减脂”）不替换已确认的旧目标
                pending = MemoryFact(
                    fact_id=new_id("fct"),
                    user_id=user_id,
                    subject_id=subject_id,
                    field=cand.field,
                    canonical_key=f"{ckey}:pending:{new_id()[:6]}",
                    value=disp,
                    stance=cand.stance,
                    status=FactStatus.PENDING_CONFIRM,
                    is_single_value=False,
                    evidence=cand.evidence,
                    source_turn_id=turn_id,
                    source_received_at=received_at,
                )
                plan.facts_to_upsert.append(pending)
                in_turn_ids.add(pending.fact_id)
                plan.fact_events.append(FactEvent(new_id("evt"), pending.fact_id, user_id, "confirm", "explicit", 0, 1, turn_id))
                continue

            if old is not None:
                # 跨会话时间戳防旧覆新：库里已有更晚发来请求的事实，迟到请求跳过
                if old.source_received_at > received_at:
                    plan.rejected_candidates.append({"field": cand.field, "reason": "stale_request_timestamp"})
                    continue
                if old.value == disp and old.stance == cand.stance:
                    continue  # 无实质变化
                new_fact = MemoryFact(
                    fact_id=new_id("fct"),
                    user_id=user_id,
                    subject_id=subject_id,
                    field=cand.field,
                    canonical_key=ckey,
                    value=disp,
                    stance=cand.stance,
                    status=FactStatus.ACTIVE,
                    is_single_value=True,
                    version=old.version + 1,
                    evidence=cand.evidence,
                    source_turn_id=turn_id,
                    source_received_at=received_at,
                )
                _supersede_fact(old, new_fact)
                plan.facts_to_upsert.append(new_fact)
                in_turn_ids.add(new_fact.fact_id)
                plan.fact_events.append(FactEvent(
                    new_id("evt"), new_fact.fact_id, user_id, "supersede", "correction",
                    old.version, new_fact.version, turn_id,
                ))
                active_map[(cand.field, ckey)] = new_fact
            else:
                new_fact = MemoryFact(
                    fact_id=new_id("fct"),
                    user_id=user_id,
                    subject_id=subject_id,
                    field=cand.field,
                    canonical_key=ckey,
                    value=disp,
                    stance=cand.stance,
                    status=FactStatus.ACTIVE,
                    is_single_value=True,
                    version=1,
                    evidence=cand.evidence,
                    source_turn_id=turn_id,
                    source_received_at=received_at,
                )
                plan.facts_to_upsert.append(new_fact)
                in_turn_ids.add(new_fact.fact_id)
                plan.fact_events.append(FactEvent(new_id("evt"), new_fact.fact_id, user_id, "add", "explicit", 0, 1, turn_id))
                active_map[(cand.field, ckey)] = new_fact

        elif spec.strategy == "set":
            # 兜底格 general_preference 支持通过小抄编号 replaces: "p1" 精准替换
            if cand.field == "general_preference" and cand.replaces and resolve_pref_id:
                target_id = resolve_pref_id(cand.replaces)
                if target_id and target_id in by_id:
                    old_pref = by_id[target_id]
                    if old_pref.status == FactStatus.ACTIVE and old_pref.user_id == user_id:
                        if old_pref.source_received_at > received_at:
                            plan.rejected_candidates.append({"field": cand.field, "reason": "stale_request_timestamp"})
                            continue
                        same_key_old = active_map.get((cand.field, ckey))
                        if same_key_old is not None and same_key_old.fact_id != old_pref.fact_id and same_key_old.source_received_at > received_at:
                            plan.rejected_candidates.append({"field": cand.field, "reason": "stale_request_timestamp"})
                            continue
                        new_fact = MemoryFact(
                            fact_id=new_id("fct"),
                            user_id=user_id,
                            subject_id=subject_id,
                            field=cand.field,
                            canonical_key=ckey,
                            value=disp,
                            stance=cand.stance,
                            status=FactStatus.ACTIVE,
                            is_single_value=False,
                            version=old_pref.version + 1,
                            evidence=cand.evidence,
                            source_turn_id=turn_id,
                            source_received_at=received_at,
                        )
                        _supersede_fact(old_pref, new_fact)
                        if same_key_old is not None and same_key_old.fact_id != old_pref.fact_id:
                            _supersede_fact(same_key_old, new_fact)
                        plan.facts_to_upsert.append(new_fact)
                        in_turn_ids.add(new_fact.fact_id)
                        plan.fact_events.append(FactEvent(
                            new_id("evt"), new_fact.fact_id, user_id, "supersede", "correction",
                            old_pref.version, new_fact.version, turn_id,
                        ))
                        active_map.pop((old_pref.field, old_pref.canonical_key), None)
                        active_map[(cand.field, ckey)] = new_fact
                        continue

            old = active_map.get((cand.field, ckey))
            if cand.operation == "remove":
                if old is not None:
                    _update_fact_status(old, FactStatus.SUPERSEDED, old.version + 1)
                    plan.fact_events.append(FactEvent(
                        new_id("evt"), old.fact_id, user_id, "remove", "correction",
                        old.version, old.version + 1, turn_id,
                    ))
                    active_map.pop((cand.field, ckey), None)
                continue

            if old is not None:
                if old.source_received_at > received_at:
                    plan.rejected_candidates.append({"field": cand.field, "reason": "stale_request_timestamp"})
                    continue
                if old.stance == cand.stance and old.value == disp:
                    continue
                new_fact = MemoryFact(
                    fact_id=new_id("fct"),
                    user_id=user_id,
                    subject_id=subject_id,
                    field=cand.field,
                    canonical_key=ckey,
                    value=disp,
                    stance=cand.stance,
                    status=FactStatus.ACTIVE,
                    is_single_value=False,
                    version=old.version + 1,
                    evidence=cand.evidence,
                    source_turn_id=turn_id,
                    source_received_at=received_at,
                )
                _supersede_fact(old, new_fact)
                plan.facts_to_upsert.append(new_fact)
                in_turn_ids.add(new_fact.fact_id)
                action = "reject" if cand.stance == "rejects" else "supersede"
                plan.fact_events.append(FactEvent(
                    new_id("evt"), new_fact.fact_id, user_id, action, "correction",
                    old.version, new_fact.version, turn_id,
                ))
                active_map[(cand.field, ckey)] = new_fact
            else:
                # 控制活跃上限
                current_count = sum(1 for (f, _) in active_map if f == cand.field)
                if current_count >= spec.max_active:
                    oldest = min(
                        (fact for (f, _), fact in active_map.items() if f == cand.field),
                        key=lambda x: x.updated_at,
                    )
                    _update_fact_status(oldest, FactStatus.SUPERSEDED, oldest.version + 1)
                    active_map.pop((oldest.field, oldest.canonical_key), None)

                new_fact = MemoryFact(
                    fact_id=new_id("fct"),
                    user_id=user_id,
                    subject_id=subject_id,
                    field=cand.field,
                    canonical_key=ckey,
                    value=disp,
                    stance=cand.stance,
                    status=FactStatus.ACTIVE,
                    is_single_value=False,
                    version=1,
                    evidence=cand.evidence,
                    source_turn_id=turn_id,
                    source_received_at=received_at,
                )
                plan.facts_to_upsert.append(new_fact)
                in_turn_ids.add(new_fact.fact_id)
                action = "reject" if cand.stance == "rejects" else "add"
                plan.fact_events.append(FactEvent(new_id("evt"), new_fact.fact_id, user_id, action, "explicit", 0, 1, turn_id))
                active_map[(cand.field, ckey)] = new_fact

        elif spec.strategy == "safety_state_machine":
            # 精准匹配已有安全记录（按具体关键词，避免“没做过手术”误删“腰椎骨折”）
            if cand.stance in ("denied", "self_recovered"):
                matched_list = [
                    existing for (f, k), existing in list(active_map.items())
                    if f == "safety_flag" and _matches_safety_key(k, ckey)
                ]
                target_status = FactStatus.USER_DENIED if cand.stance == "denied" else FactStatus.SELF_RECOVERED
                for matched_old in matched_list:
                    _update_fact_status(matched_old, target_status, matched_old.version + 1)
                    plan.fact_events.append(FactEvent(
                        new_id("evt"), matched_old.fact_id, user_id, "state_change", "correction",
                        matched_old.version, matched_old.version + 1, turn_id,
                    ))
                    active_map.pop((matched_old.field, matched_old.canonical_key), None)
                continue

            matched_old = active_map.get((cand.field, ckey))
            # reported: 写入/刷新活跃安全自述（带 180 天复核期）
            expires_at = received_at + timedelta(days=spec.ttl_days or 180)
            payload = {"condition": disp, "severity": cand.severity or "post_surgery"}
            if matched_old is not None:
                if matched_old.source_received_at > received_at:
                    plan.rejected_candidates.append({"field": cand.field, "reason": "stale_request_timestamp"})
                    continue
                if matched_old.value == payload:
                    continue
                new_fact = MemoryFact(
                    fact_id=new_id("saf"),
                    user_id=user_id,
                    subject_id=subject_id,
                    field="safety_flag",
                    canonical_key=ckey,
                    value=payload,
                    stance="reported",
                    status=FactStatus.ACTIVE,
                    is_single_value=False,
                    version=matched_old.version + 1,
                    evidence=cand.evidence,
                    source_turn_id=turn_id,
                    source_received_at=received_at,
                    expires_at=expires_at,
                )
                _supersede_fact(matched_old, new_fact)
                plan.facts_to_upsert.append(new_fact)
                in_turn_ids.add(new_fact.fact_id)
                plan.fact_events.append(FactEvent(
                    new_id("evt"), new_fact.fact_id, user_id, "state_change", "explicit",
                    matched_old.version, new_fact.version, turn_id,
                ))
                active_map[(cand.field, ckey)] = new_fact
            else:
                new_fact = MemoryFact(
                    fact_id=new_id("saf"),
                    user_id=user_id,
                    subject_id=subject_id,
                    field="safety_flag",
                    canonical_key=ckey,
                    value=payload,
                    stance="reported",
                    status=FactStatus.ACTIVE,
                    is_single_value=False,
                    version=1,
                    evidence=cand.evidence,
                    source_turn_id=turn_id,
                    source_received_at=received_at,
                    expires_at=expires_at,
                )
                plan.facts_to_upsert.append(new_fact)
                in_turn_ids.add(new_fact.fact_id)
                plan.fact_events.append(FactEvent(
                    new_id("evt"), new_fact.fact_id, user_id, "add", "explicit", 0, 1, turn_id,
                ))
                active_map[(cand.field, ckey)] = new_fact

    return plan, list(active_map.values())


def _unpack_metric(cand: MemoryCandidate) -> Tuple[str, Any]:
    if isinstance(cand.value, dict) and "metric" in cand.value:
        return str(cand.value["metric"]), cand.value.get("value")
    return "", None
